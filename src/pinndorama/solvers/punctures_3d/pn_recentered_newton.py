"""Measure an additional physics-only Newton stage about a trained three-patch forward operator."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter
import tomllib

import jax
import jax.numpy as jnp
import numpy as np

from ...reproducibility.compare import atomic_json
from . import checkpoint, config, pn_model, pn_native_map, pn_native_newton, pn_native_newton_score
from . import pn_native_sampling, pn_native_stencil, pn_newton_branch, pn_newton_teacher
from . import pn_patch_student as patch, pn_signed_spin_orbit, pn_spin_orbit
from . import (
    pn_snapshot_audit as audit,
    pn_snapshot_charts as charts,
    pn_snapshot_patch as decoder,
    pn_snapshot_sensors as sensors,
)
from .fourier_pilot import real_fourier_basis


@lru_cache(maxsize=4)
def spatial_kernel(spec, chart_spec):
    """Contract trained POD amplitudes before differentiating all Fourier channels together."""
    template = patch._template(spec)
    nk = max(patch.basis._polar_count(template, m) for m in range(spec.m_max + 1))
    harmonic = jnp.asarray([0, *np.repeat(np.arange(1, spec.m_max + 1), 2)])

    @jax.jit
    def evaluate(rz, slopes, offsets, scales, weights, radii, units, chart_weights):
        params = dict(template, c06_w=slopes, c06_b=offsets)

        def raw(point):
            xyz = jnp.array([point[0], 0.0, point[1]])
            feats = patch._features(params, xyz, scales, nk, spec.m_max)
            modes = jnp.concatenate(
                [patch.basis._columns(params, m, "cos", feats, 1.0) @ w for m, w in enumerate(weights)]
            )
            extra = charts.interpolate(chart_spec, xyz, scales, radii, units, chart_weights)
            return modes.at[: len(extra)].add(extra)

        return jax.vmap(lambda q: audit.cylindrical_ops(raw, q, harmonic))(rz)

    return evaluate


class CombinedField:
    """The deployed branch prediction with a bounded-memory differential evaluator."""

    def __init__(self, forward, *, prior_only_jets=False):
        self.forward = forward
        self.prior_only_jets = prior_only_jets
        chart = forward.patch
        self.core = chart.previous
        self.geometry = self.core.geometry
        if prior_only_jets:
            # The matched stencil operates on the public sum of all trained chart bands.
            return
        self.kernel = spatial_kernel(self.core.spec, chart.stage.spec)
        self.parameters = (
            self.core.slopes,
            self.core.offsets,
            self.core.scales,
            self.core.weights,
            chart.stage.radii,
            chart.stage.units,
            chart.chart_weights,
        )
        self.boundary_cache = {}
        self.max_differentiated_field_difference = 0.0

    def focus(self):
        return self.forward.focus()

    def masses(self):
        return self.forward.masses()

    def rings(self, x, t, phi):
        return self.forward.rings(x, t, phi)

    def _differentials(self, part):
        xyz = patch._xyz(part["xx0"], part["xx1"], self.geometry)[:, (0, 2)]
        values = []
        for start in range(0, len(xyz), 256):
            block = xyz[start : start + 256]
            tile = np.pad(block, ((0, 256 - len(block)), (0, 0)), mode="edge")
            values.append(tuple(np.asarray(v)[: len(block)] for v in self.kernel(tile, *self.parameters)))
        return tuple(np.concatenate(items) for items in zip(*values, strict=True))

    def grid_state(self, grid):
        a, b, c = map(np.asarray, self.forward.frozen.grid_state(grid))
        direct = np.asarray(self.rings(grid["pde"]["xx0"], grid["pde"]["xx1"], grid["xx2_1d"]))
        if self.prior_only_jets:
            return direct, b, c
        phase = real_fourier_basis(grid["xx2_1d"], self.core.spec.m_max)
        u, lap, _ = self._differentials(grid["pde"])
        rob = grid["rob"]
        key = (np.asarray(rob["xx0"]).tobytes(), np.asarray(rob["xx1"]).tobytes())
        if key not in self.boundary_cache:
            self.boundary_cache[key] = self._differentials(rob)[2]
        mismatch = np.max(np.abs(direct - (a + u @ phase)))
        if not np.isfinite(mismatch):
            raise ValueError("nonfinite forward or differentiated field on the equation grid")
        self.max_differentiated_field_difference = max(
            self.max_differentiated_field_difference, float(mismatch)
        )
        return (
            direct,
            b + (grid["pde"]["J"][:, None] * lap) @ phase,
            c + self.boundary_cache[key] @ phase,
        )


def apply_learned_stencil(initial, field, maps):
    """Add only the learned three-patch increment's discrete JΔ and outer Robin action."""
    x, t = initial.x, initial.t
    dx, dt = x[1] - x[0], t[1] - t[0]
    radial = maps[0].evaluate(np.r_[x, x[-1] + dx])[0]
    polar = maps[1].evaluate(t)[0]
    modes = []
    for slab in np.array_split(radial, (len(radial) + 7) // 8):
        xx, tt = np.meshgrid(slab, polar, indexing="ij")
        xx, tt = xx.ravel(), tt.ravel()
        xyz = patch._xyz(xx, tt, field.geometry)
        envelope = np.sqrt(1.0 + np.sum(xyz**2, axis=1))
        modes.append(envelope[:, None] * np.asarray(field.forward.patch.modes(xx, tt)))
    raw = np.concatenate(modes)
    m_max = field.core.spec.m_max
    if raw.shape != ((len(x) + 1) * len(t), 2 * m_max + 1) or not np.isfinite(raw).all():
        raise ValueError("invalid public spatial modes on the mapped cells and outer ghost")
    differentiated = np.empty_like(raw)
    for m in range(m_max + 1):
        sl = slice(0, 1) if m == 0 else slice(2 * m - 1, 2 * m + 1)
        operator = pn_native_stencil.matrix(initial.grid, dx, dt, 0.0, m)
        differentiated[:, sl] = operator @ raw[:, sl]
    phase = real_fourier_basis(initial.phi, m_max)
    return initial._replace(
        lap=initial.lap + differentiated[: -len(t)] @ phase,
        boundary=initial.boundary + differentiated[-len(t) :] @ phase,
    )


def prepare(cfg, parent, net, head, stage, case):
    frozen = pn_signed_spin_orbit.prepare(cfg, parent, case.inputs)
    sig = pn_newton_branch.signature(cfg, parent, case.inputs, frozen)
    amp = sensors.predict_amplitudes("conditioned", head, case.inputs, sig)
    predicted_case = pn_signed_spin_orbit.momentum_case(parent, case.inputs)
    pre = decoder.prepare_amplitudes(cfg, parent, net, case.inputs, amp, predicted_case, frozen)
    return CombinedField(stage.prepare(pre, amp))


def solve(args, cfg, parent, case, field, maps, settings, source):
    shape = source["grid_shape"]
    start = perf_counter()
    matched = source.get("learned_derivatives") == "matched_fourth_order"
    mesh_field = CombinedField(field.forward, prior_only_jets=True) if matched else field
    initial, native, sample = pn_native_sampling.mapped_state(
        cfg, parent, case, shape, maps, prepared=mesh_field
    )
    if matched:
        initial = apply_learned_stencil(initial, field, maps)
    setup = perf_counter() - start
    indices = np.linspace(0, shape[0] * shape[1] - 1, 61, dtype=int)
    ix, it = np.divmod(indices, shape[1])
    direct = np.asarray(field.rings(native[0][ix], native[1][it], initial.phi))
    error = float(np.max(abs(direct - initial.u[indices])))
    np.testing.assert_allclose(direct, initial.u[indices], atol=3e-12, rtol=2e-13)
    primal_difference = None if matched else field.max_differentiated_field_difference
    np.testing.assert_allclose(np.asarray(field.masses()), initial.masses, rtol=0, atol=1e-15)
    start = perf_counter()
    x, t, raw, diag = next(
        pn_newton_teacher.native_steps(initial, source["m_max"], 1, mode_matrix=pn_native_stencil.matrix)
    )
    solve_time = perf_counter() - start
    del initial
    meta = dict(source, diagnostics=diag)
    arrays = dict(
        xx0=x, xx1=t, raw_modes=raw, metadata_json=np.frombuffer(checkpoint._json_bytes(meta), np.uint8)
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    digest = checkpoint._atomic_write_npz(args.output_dir / "increment.npz", arrays)
    pilot = pn_native_map.MappedPilot(arrays, maps)
    start = perf_counter()
    result = pn_native_newton.audit(
        cfg, parent, case, [pilot], settings["audit_shape"], settings["audit_offsets"], prepared=field
    )
    atomic_json(
        args.output_dir / "equation.json",
        dict(
            source=source,
            sha256=digest,
            sampling=sample,
            setup_seconds=setup,
            solve_seconds=solve_time,
            audit_seconds=perf_counter() - start,
            forward_grid_max_absolute=error,
            differentiated_field_max_absolute=primal_difference,
            diagnostics=diag,
            independent=result,
        ),
    )
    print("Fresh correction", digest, setup, solve_time, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("solve", "score"))
    for key in (
        "config",
        "checkpoint",
        "decoder",
        "sensor-head",
        "chart-stage",
        "settings",
        "pn-table",
        "output-dir",
    ):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--case-index", type=int, required=True)
    p.add_argument("--resolution", choices=("fine", "refined"), required=True)
    for key in ("tp-binary", "tp-reference-config", "reference-report", "output"):
        p.add_argument("--" + key, type=Path)
    args = p.parse_args(argv)
    if args.action == "score" and any(
        v is None for v in (args.tp_binary, args.tp_reference_config, args.reference_report, args.output)
    ):
        p.error(
            "independent scoring requires an authenticated TP binary, reference TOML, mass report and output path"
        )
    config.enable_jax_x64()
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.checkpoint, for_training=True)
    case, _ = pn_model.authenticated_case(
        cfg, pn_spin_orbit._score_record(parent)[1], args.pn_table, args.case_index
    )
    net, _ = decoder.load(cfg, parent, args.decoder)
    head, _ = sensors.read(args.sensor_head, cfg, parent, args.decoder)
    stage = charts.load(cfg, parent, args.decoder, args.sensor_head, args.chart_stage)
    field = prepare(cfg, parent, net, head, stage, case)
    with args.settings.open("rb") as f:
        settings = tomllib.load(f)
    shape = settings[args.resolution]
    if (
        settings["schema_version"] != 1
        or shape not in ([160, 160, 40], [256, 256, 48])
        or settings["m_max"] != 10
    ):
        raise ValueError("unsupported recentered correction grid")
    maps = pn_native_map.axes(case, settings)
    source = dict(
        format="pinndorama_recentered_native_target_v1",
        field_values="forward_rings",
        coordinate_map=pn_native_map.map_record(maps),
        grid_shape=shape,
        m_max=settings["m_max"],
        spatial_order=4,
        steps=1,
        inputs=list(case.inputs),
        case_index=args.case_index,
        config_sha256=checkpoint.sha256(cfg.path),
        parent_sha256=parent.sha256,
        decoder_sha256=checkpoint.sha256(args.decoder),
        sensor_sha256=checkpoint.sha256(args.sensor_head),
        chart_sha256=checkpoint.sha256(args.chart_stage),
        settings_sha256=checkpoint.sha256(args.settings),
        pn_table_sha256=checkpoint.sha256(args.pn_table),
    )
    if "learned_derivatives" in settings:
        if settings["learned_derivatives"] != "matched_fourth_order":
            raise ValueError("unsupported learned-field derivative convention")
        source["learned_derivatives"] = settings["learned_derivatives"]
    if args.action == "solve":
        solve(args, cfg, parent, case, field, maps, settings, source)
        return
    path = args.output_dir / "increment.npz"
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(bytes(f["metadata_json"]))
        if any(meta.get(k) != v for k, v in source.items()) or set(f.files) != {
            "xx0",
            "xx1",
            "raw_modes",
            "metadata_json",
        }:
            raise ValueError(
                "fresh correction does not match the requested deployed prefix and physical input"
            )
        pn_model._float_array(f["raw_modes"], (21, shape[0] + 1, shape[1]), "fresh correction")
        pilot = pn_native_map.MappedPilot(f, maps)
    records = [
        (source["chart_sha256"], None, dict(diagnostics=dict(bare_after=np.asarray(field.masses())))),
        (checkpoint.sha256(path), pilot, meta),
    ]
    atomic_json(args.output, pn_native_newton_score.measure(args, cfg, case, field, source, records))


if __name__ == "__main__":
    main()
