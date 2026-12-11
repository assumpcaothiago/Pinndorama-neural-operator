"""GWJ-067, two guarded amplitude updates of a frozen conditioned three-patch operator."""
import argparse
from dataclasses import dataclass
import tomllib
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from ...reproducibility.compare import atomic_json
from ..punctures_3d_multipatch import config as patch_config
from . import checkpoint, config, coordinates, global_sampling, pn_core_fit, pn_inputs, pn_model
from . import pn_newton_branch, pn_patch_student as patch, pn_signed_spin_orbit
from . import pn_snapshot_audit, pn_snapshot_patch, pn_snapshot_sensors, pn_train

RANKS = (24, 12)
FORMAT = "pinndorama_snapshot_newton_amplitudes_v1"


@dataclass(frozen=True)
class Settings:
    rank_caps: tuple
    steps: int
    relative_singular_cutoff: float
    minimum_relative_decrease: float
    fractions: tuple

    @classmethod
    def read(cls, path):
        with path.open("rb") as stream:
            data = tomllib.load(stream)
        if data.pop("schema_version", None) != 1:
            raise ValueError("unsupported snapshot Newton settings")
        obj = cls(**data)
        if (tuple(obj.rank_caps) != RANKS or obj.steps not in (1, 2)
                or not 0 < obj.relative_singular_cutoff < 1 or not 0 < obj.minimum_relative_decrease < 1
                or not obj.fractions or obj.fractions[0] != 1 or obj.fractions[-1] <= 0
                or np.any(np.diff(obj.fractions) >= 0) or not np.isfinite(obj.fractions).all()):
            raise ValueError("invalid reduced Newton direction or backtracking settings")
        return obj


def focal_columns(cfg, net, case):
    scales = patch.chart_scales(cfg, case, "stock")
    xyz = np.array([[0., 0., .5*case.inputs[1]], [0., 0., -.5*case.inputs[1]]])
    cols = patch._column_kernel(net.spec, 0)(net.slopes, net.offsets, scales, xyz)
    return cols @ net.modes[0][:, 0, :]


def equation(cfg, net, case, base, shifted):
    patch_cfg = patch_config.load(cfg.run.source_path.parent/cfg.run.global_operator.patch_config)
    run, sampling = pn_train._case_grid(cfg, patch_cfg, case)
    i = cfg.core.grid_stage - 1
    grid = global_sampling.build_global_patch_grid(run, run.architecture.stages[i], sampling,
                                                 run.global_operator.patch_counts[i], shifted=shifted)
    value, lap, robin = pn_snapshot_audit.spatial(net, cfg, case, grid)
    # Rationalized z offsets keep the near-puncture Green factors finite and accurate.
    aa = coordinates.aa_from_xx0(grid["pde"]["xx0"], run.geometry)
    t = grid["pde"]["xx1"]
    b = case.inputs[1]/2
    rho = aa*np.sin(t)
    dz = aa**2*np.cos(t)/(np.hypot(aa, b)+b)
    green = .5/np.column_stack((np.hypot(rho, dz-2*b*np.sin(t/2)**2),
                                np.hypot(rho, dz+2*b*np.cos(t/2)**2)))
    angles = grid["xx2_1d"][:, None]*np.arange(1, net.spec.m_max+1)
    phase = np.column_stack((np.ones(len(angles)), np.stack((np.cos(angles), np.sin(angles)), axis=-1).reshape(len(angles), -1)))
    u, jlap, bc = base.grid_state(grid)
    eq = dict(value=value, lap=lap, robin=robin, phase=phase, green=green, source=grid["src_3d"],
              wi=grid["w_int_2d"], wb=grid["w_bc_1d"], base_field=u, base_lap=jlap,
              base_robin=bc, base_focus=base.focus())
    mass0 = np.asarray(pn_model.bare_masses(case.targets, np.zeros(2), case.inputs[1]))
    n0 = np.linalg.norm(eq["wi"][:, None]*eq["source"]*(1+(green@mass0)[:, None])**-7)
    if not np.isfinite(n0) or n0 <= 0:
        raise ValueError("zero-field equation norm must be finite and positive")
    return jax.tree.map(jnp.asarray, eq), float(n0)


@jax.jit
def residual_norm(amp, eq, foci, targets, separation):
    return pn_core_fit._values(amp, eq, foci, targets, separation)[0]


@jax.jit
def _ring_qr(value, lap, phase, green, source, wi, base_u, base_lap, amplitude, masses, dm):
    u = base_u + (value @ amplitude) @ phase.T
    psi = 1 + u + (green@masses)[:, None]
    force = source*psi**-7
    residual = wi[:, None]*(base_lap+(lap@amplitude)@phase.T+force)
    du = phase @ value + (green@dm)[:, None, :]
    jac = wi[:, None, None]*(phase @ lap - (7*force/psi)[:, :, None]*du)
    augmented = jnp.concatenate((jac.reshape(-1, amplitude.size), residual.reshape(-1, 1)), axis=1)
    return jnp.linalg.qr(augmented, mode="r")


def reduced_system(amp, eq, foci, targets, separation):
    """Return a small triangular factor preserving the entire tall Jacobian and residual norm."""
    focus = eq["base_focus"] + foci @ amp
    masses = pn_model.bare_masses(targets, focus, separation)
    dm = jax.jacfwd(pn_model.bare_masses, argnums=1)(targets, focus, separation) @ foci
    tile = 256
    partial = []
    for start in range(0, len(eq["wi"]), tile):
        n = min(tile, len(eq["wi"]) - start)
        def block(key):
            a = eq[key][start:start+n]
            return jnp.pad(a, [(0, tile-n)] + [(0, 0)]*(a.ndim-1), mode="edge")
        wi = jnp.pad(eq["wi"][start:start+n], (0, tile-n))
        partial.append(_ring_qr(block("value"), block("lap"), eq["phase"], block("green"),
                                block("source"), wi, block("base_field"), block("base_lap"), amp, masses, dm))
    jac = eq["wb"][:, None, None]*(eq["phase"] @ eq["robin"])
    res = eq["wb"][:, None]*(eq["base_robin"]+(eq["robin"]@amp) @ eq["phase"].T)
    bc = jnp.concatenate((jac.reshape(-1, amp.size), res.reshape(-1, 1)), axis=1)
    packed = jnp.concatenate((*partial, bc), axis=0)
    return np.asarray(jnp.linalg.qr(packed, mode="r"))


def direction(packed, rank, cutoff):
    jac, rhs = packed[:, :-1], packed[:, -1]
    scales = np.linalg.norm(jac, axis=0)
    if np.any(scales <= 0) or not np.isfinite(packed).all():
        raise ValueError("invalid or unobserved amplitude in the weighted Jacobian")
    left, s, vt = np.linalg.svd(jac/scales, full_matrices=False)
    n = min(rank, int(np.count_nonzero(s > cutoff*s[0])))
    step = -(vt[:n].T @ ((left[:, :n].T@rhs)/s[:n])) / scales
    return step, n, s


def fit(initial, equations, norms, foci, targets, separation, rank, settings):
    def measure(x):
        return np.array([float(residual_norm(x, eq, foci, targets, separation))/zero
                         for eq, zero in zip(equations, norms, strict=True)])
    amp = np.asarray(initial)
    values = measure(amp)
    if not np.isfinite(values).all():
        raise ValueError("invalid conditioned forward PDE/Robin loss")
    history, weights = [dict(norms=values.tolist())], [amp.copy()]
    for _ in range(settings.steps):
        start = perf_counter()
        packed = reduced_system(amp, equations[0], foci, targets, separation)
        numerical_norm = np.linalg.norm(packed[:, -1])/norms[0]
        np.testing.assert_allclose(numerical_norm, values[0], rtol=1e-9)
        step, n, s = direction(packed, rank, settings.relative_singular_cutoff)
        trials = []
        for fraction in settings.fractions:
            new = amp + fraction*step
            measured = measure(new)
            trials.append(dict(fraction=fraction, norms=[float(x) if np.isfinite(x) else None for x in measured]))
            if np.all(measured < (1.-settings.minimum_relative_decrease)*values):
                amp, values = new, measured
                weights.append(amp.copy())
                break
        else:
            fraction = None
        history.append(dict(retained=n, singular_values=s.tolist(), fraction=fraction, trials=trials,
                            norms=values.tolist(), seconds=perf_counter()-start))
        if fraction is None:
            break
    return np.asarray(weights), history


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("settings", "config", "parent-checkpoint", "decoder", "sensor-head", "pn-table", "output-dir"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--case-index", type=int, required=True)
    args = parser.parse_args(argv)
    config.enable_jax_x64()
    settings = Settings.read(args.settings)
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    net, _ = pn_snapshot_patch.load(cfg, parent, args.decoder)
    head, _ = pn_snapshot_sensors.read(args.sensor_head, cfg, parent, args.decoder)
    train, source = pn_model.load_training_table(cfg)
    cases, other = pn_inputs.load_table(args.pn_table)
    if not 0 <= args.case_index < len(cases):
        raise ValueError("case index is outside the provided PN table")
    case = cases[args.case_index]
    if other != source or case.inputs in [c.inputs for c in train]:
        raise ValueError("the evaluation needs a genuine omitted input from the same PN source")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    then = perf_counter()
    base = pn_signed_spin_orbit.prepare(cfg, parent, case.inputs)
    sig = pn_newton_branch.signature(cfg, parent, case.inputs, base)
    initial = np.asarray(pn_snapshot_sensors.predict_amplitudes("conditioned", head, case.inputs, sig))
    forward = perf_counter()-then
    then = perf_counter()
    focus = focal_columns(cfg, net, case)
    predicted = pn_snapshot_patch.prepare_amplitudes(cfg, parent, net, case.inputs, initial, case, base)
    np.testing.assert_allclose(base.focus()+focus@initial, predicted.focus(), rtol=2e-13, atol=3e-14)
    eqs, norms = zip(*(equation(cfg, net, case, base, shifted) for shifted in (False, True)), strict=True)
    setup = perf_counter()-then
    print(f"Ready, setup {setup:.2f} s per binary", flush=True)
    meta = dict(format=FORMAT, config_sha256=checkpoint.sha256(cfg.path), parent_sha256=parent.sha256,
                decoder_sha256=checkpoint.sha256(args.decoder), sensor_head_sha256=checkpoint.sha256(args.sensor_head),
                pn_table_sha256=checkpoint.sha256(args.pn_table), case_index=args.case_index, inputs=case.inputs,
                settings_sha256=checkpoint.sha256(args.settings), grid_stage=cfg.core.grid_stage, cells=[len(e["wi"]) for e in eqs], zero_norms=norms, forward_seconds=forward,
                setup_seconds=setup, arms={})
    arrays = {}
    for rank in settings.rank_caps:
        start = perf_counter()
        label = "rank"+str(rank)
        pars = (initial, eqs, norms, focus, case.targets, case.inputs[1], rank, settings)
        weights, records = fit(*pars)
        cold = perf_counter()-start
        start = perf_counter()
        second, _ = fit(*pars)
        warm = perf_counter()-start
        np.testing.assert_array_equal(weights, second)
        arrays[label] = weights
        meta["arms"][label] = dict(history=records, solve_seconds=cold, warm_seconds=warm)
        print(label, [rec["norms"] for rec in records], f"warm {warm:.2f} s", flush=True)
    out = args.output_dir/"amplitudes.npz"
    # Wall-clock measurements belong to the research receipt, independently of the numerical weights.
    identity = {key: value for key, value in meta.items() if key not in ("arms", "forward_seconds", "setup_seconds")}
    identity["arms"] = {label: dict(history=[{k: v for k, v in record.items() if k != "seconds"}
                                              for record in arm["history"]]) for label, arm in meta["arms"].items()}
    arrays["metadata_json"] = np.frombuffer(checkpoint._json_bytes(identity), np.uint8)
    sha = checkpoint._atomic_write_npz(out, arrays)
    atomic_json(args.output_dir/"diagnostics.json", dict(**meta, sha256=sha))


if __name__ == "__main__":
    main()
