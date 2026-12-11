"""Independent nonlinear-equation panels and flux checks for the saved shared POD networks."""
import argparse
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ...reproducibility.compare import atomic_json
from ..punctures_3d_multipatch import config as patch_config
from . import checkpoint, multistage, pn_inputs, pn_learned_branch, pn_model, pn_score
from . import pn_residual_audit as audit, pn_signed_spin_orbit, pn_validation_panel as panel
from . import pn_newton_branch, pn_patch_student as patch, pn_snapshot_patch, pn_snapshot_sensors as sensors


def cylindrical_ops(raw, rz, harmonic):
    """Physical field, Cartesian Laplacian and scaled sphere Robin for every Fourier component."""
    rho, z = rz
    er = jnp.array([1., 0.])
    ez = jnp.array([0., 1.])
    val, radial = jax.jvp(raw, (rz,), (er,))
    _, axial = jax.jvp(raw, (rz,), (ez,))
    rr = jax.jvp(lambda p: jax.jvp(raw, (p,), (er,))[1], (rz,), (er,))[1]
    zz = jax.jvp(lambda p: jax.jvp(raw, (p,), (ez,))[1], (rz,), (ez,))[1]
    r = jnp.hypot(rho, z)
    inv = jax.lax.rsqrt(1.+r*r)
    dilate = rho*radial+z*axial
    lap = (rr+zz+radial/rho - (harmonic/rho)**2*val)*inv - 2*dilate*inv**3 - 3*val*inv**5
    robin = (1+r)*(dilate*inv + val*inv**3)
    return val*inv, lap, robin


def spatial(net, cfg, case, grid, extra_stage=None):
    stages = extra_stage if isinstance(extra_stage, tuple) else (() if extra_stage is None else (extra_stage,))
    scales = patch.chart_scales(cfg, case, "stock")
    template = patch._template(net.spec)
    params = {**template, "c06_w": net.slopes, "c06_b": net.offsets}
    nk = max(patch.basis._polar_count(params, m) for m in range(net.spec.m_max+1))
    harmonic = jnp.array([0, *np.repeat(np.arange(1, net.spec.m_max+1), 2)])[:, None]
    def raw(rz):
        xyz = jnp.array([rz[0], 0., rz[1]])
        f = patch._features(params, xyz, scales, nk, net.spec.m_max)
        value = jnp.concatenate([jnp.tensordot(patch.basis._columns(params, m, "cos", f, 1.), jnp.asarray(w),
                                              axes=1) for m, w in enumerate(net.modes)])
        for stage in stages:
            delta = stage.raw(xyz, scales)
            value = value.at[:delta.shape[0]].add(delta)
        return value
    kernel = jax.jit(jax.vmap(lambda rz: cylindrical_ops(raw, rz, harmonic)))
    geometry = pn_model.geometry_for_input(cfg, case.inputs)
    def evaluate(part):
        xyz = patch._xyz(part["xx0"], part["xx1"], geometry)[:, [0, 2]]
        chunks = []
        tile = 64
        for begin in range(0, len(xyz), tile):
            query = xyz[begin:begin+tile]
            padded = np.pad(query, ((0, tile-len(query)), (0, 0)), mode="edge")
            chunks.append(tuple(np.asarray(a)[:len(query)] for a in kernel(padded)))
        return tuple(np.concatenate(a) for a in zip(*chunks, strict=True))
    u, lap, _ = evaluate(grid["pde"])
    _, _, bc = evaluate(grid["rob"])
    return u, grid["pde"]["J"][:, None, None]*lap, bc


def _band_amplitudes(cfg, net, heads, row, signature):
    result = {}
    for arm, (hidden, head) in net.heads.items():
        result[arm] = np.asarray(pn_learned_branch.branch_values(cfg, dict(hidden=hidden, base_degree=net.base_degree), row) @ head)
    for arm in sensors.ARMS:
        result[arm] = np.asarray(sensors.predict_amplitudes(arm, heads, row, signature))
    return result


def amplitudes(cfg, parent, net, heads, row, base, amplitude_stage=None, tail=None):
    signature = pn_newton_branch.signature(cfg, parent, row, base)
    result = _band_amplitudes(cfg, net, heads, row, signature)
    if tail is not None:
        second = _band_amplitudes(cfg, *tail, row, signature)
        result = {k: np.concatenate((v, second[k])) for k, v in result.items()}
    if amplitude_stage is not None:
        result["amplitude_stage"] = np.asarray(amplitude_stage.adjust(row, result["conditioned"]))
    return result


def evaluate_panel(cfg, parent, net, heads, table, excluded, kind, operators=None, extra_stage=None, amplitude_stage=None, tail=None):
    cases, source = pn_inputs.load_table(table)
    rows = np.array([c.inputs for c in cases])
    panel._verify_design(cfg, rows, kind)
    if panel._exclude(cfg, rows, excluded, kind) != source:
        raise ValueError("panel and training orbital sources differ")
    axes = audit._axes()
    phase = np.column_stack((np.ones_like(axes[2]), *[trig(m*axes[2]) for m in range(1, net.spec.m_max+1)
                                                      for trig in (np.cos, np.sin)]))
    records = []
    for c in cases:
        base = pn_signed_spin_orbit.prepare(cfg, parent, c.inputs)
        run = replace(cfg.run, geometry=base.geometry, physics=replace(cfg.run.physics, **c.source_parameters()))
        grid = multistage._precompute_3d_grid_system(*axes, xx0_max=1., geometry=run.geometry,
                                                     physics=run.physics, loss_cfg=run.loss)
        if operators is None:
            operators = spatial(net, cfg, c, grid, extra_stage)
        frozen = tuple(np.asarray(v) for v in base.grid_state(grid))
        src, green = audit._cartesian_source(grid, run)
        def norm(state, focus):
            mass = audit._masses(c.targets, focus, c.inputs[1])
            psi = 1+state[0]+(green@mass)[:, None]
            if np.min(psi) <= 0 or not np.isfinite(psi).all():
                raise ValueError("invalid conformal factor at an independent panel input")
            return np.hypot(np.linalg.norm(grid["w_int_2d"][:, None]*(state[1]+src*psi**-7)),
                            np.linalg.norm(grid["w_bc_1d"][:, None]*state[2]))
        zero = norm(tuple(np.zeros_like(a) for a in frozen), np.zeros(2))
        record = {"frozen": float(norm(frozen, base.focus())/zero)}
        for arm, amp in amplitudes(cfg, parent, net, heads, c.inputs, base, amplitude_stage, tail).items():
            predictor = pn_snapshot_patch.prepare_amplitudes(cfg, parent, net, c.inputs, amp, c, base)
            state = tuple(f + (op @ amp) @ phase.T for f, op in zip(frozen, operators, strict=True))
            record[arm] = float(norm(state, predictor.focus())/zero)
        records.append(record)
    return dict(cases=records, rms={k: float(np.mean([r[k]**2 for r in records])**.5) for k in records[0]},
                table_sha256=checkpoint.sha256(table)), operators


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "parent-checkpoint", "decoder", "sensor-head", "mass-ratio-panel", "spin-panel",
                "excluded-table", "output-dir"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--overlap-stage", type=Path)
    p.add_argument("--exterior-stage", type=Path)
    p.add_argument("--chart-stage", type=Path)
    p.add_argument("--amplitude-stage", type=Path)
    p.add_argument("--tail-decoder", type=Path)
    p.add_argument("--tail-head", type=Path)
    p.add_argument("--second-band-dir", type=Path)
    args = p.parse_args(argv)
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    net, first_info = pn_snapshot_patch.load(cfg, parent, args.decoder)
    heads, _ = sensors.read(args.sensor_head, cfg, parent, args.decoder)
    provenance = dict(parent_sha256=parent.sha256, decoder_sha256=checkpoint.sha256(args.decoder),
                      sensor_head_sha256=checkpoint.sha256(args.sensor_head))
    stages = []
    if args.overlap_stage is not None:
        from . import pn_snapshot_overlap
        stages.append(pn_snapshot_overlap.load(cfg, parent, args.decoder, args.sensor_head, args.overlap_stage))
        provenance["overlap_sha256"] = checkpoint.sha256(args.overlap_stage)
    if args.exterior_stage is not None:
        from . import pn_snapshot_exterior
        stages.append(pn_snapshot_exterior.load(cfg, parent, args.decoder, args.sensor_head, args.exterior_stage))
        provenance["exterior_sha256"] = checkpoint.sha256(args.exterior_stage)
    if args.chart_stage is not None:
        from . import pn_snapshot_charts
        if stages:
            p.error("the independent chart restrictions require their original frozen spatial prefix")
        stages.append(pn_snapshot_charts.load(cfg, parent, args.decoder, args.sensor_head, args.chart_stage))
        provenance["chart_sha256"] = checkpoint.sha256(args.chart_stage)
    amplitude_stage = None
    if args.amplitude_stage is not None:
        from . import pn_snapshot_amplitudes
        amplitude_stage = pn_snapshot_amplitudes.read(args.amplitude_stage, cfg, parent, args.decoder, args.sensor_head)
        provenance["amplitude_stage_sha256"] = checkpoint.sha256(args.amplitude_stage)
    if (args.tail_decoder is None) != (args.tail_head is None):
        p.error("both weights for the additional POD band are required")
    tail = None
    if args.tail_decoder is not None:
        from . import pn_snapshot_rank
        if stages or amplitude_stage is not None:
            p.error("the supplied 24-mode stages require the original 24-amplitude predictor")
        net, tail = pn_snapshot_rank.load_pair(cfg, parent, net, first_info, args.tail_decoder, args.tail_head)
        provenance.update(tail_decoder_sha256=checkpoint.sha256(args.tail_decoder),
                          tail_head_sha256=checkpoint.sha256(args.tail_head))
    if args.second_band_dir is not None:
        from . import pn_snapshot_rank
        if tail is not None or args.chart_stage is None or amplitude_stage is not None:
            p.error("the second chart band requires its original chart prefix")
        net, tail, chart, hashes = pn_snapshot_rank.load_chart_pair(
            cfg, parent, net, first_info, args.sensor_head, args.chart_stage, stages[0], args.second_band_dir)
        stages = [chart]
        provenance.update(hashes)
    base_patch = patch_config.load(cfg.run.source_path.parent/cfg.run.global_operator.patch_config)
    for path, index, name in ((args.excluded_table, 1, "middle"), (args.mass_ratio_panel, 77, "weak77")):
        case = pn_inputs.load_table(path)[0][index]
        base = pn_signed_spin_orbit.prepare(cfg, parent, case.inputs)
        scores = {}
        for arm, amp in amplitudes(cfg, parent, net, heads, case.inputs, base, amplitude_stage, tail).items():
            prediction = pn_snapshot_patch.prepare_amplitudes(cfg, parent, net, case.inputs, amp, case, base)
            for stage in stages:
                prediction = stage.prepare(prediction, amp)
            run, region = pn_inputs.case_configs(cfg.run, base_patch, case, prediction.masses())
            scores[arm] = pn_score._flux(run.geometry, region, prediction.rings)
        atomic_json(args.output_dir/(name+"_flux.json"), dict(provenance=provenance, flux=scores))
    operators = None
    for kind, path in (("mass-ratio", args.mass_ratio_panel), ("spin-faces", args.spin_panel)):
        out, operators = evaluate_panel(cfg, parent, net, heads, path, args.excluded_table, kind,
                                        operators, tuple(stages), amplitude_stage, tail)
        atomic_json(args.output_dir/(kind+".json"), dict(provenance=provenance, **out))
        print(kind, out["rms"], flush=True)


if __name__ == "__main__":
    main()
