"""Measure the rank-48 field attainable on three open binaries using equation-only coordinates."""

import argparse
import json
import tomllib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ...reproducibility import pn_reference
from ...reproducibility.compare import atomic_json
from ...reproducibility.twopunctures import load_tp_reference_metadata
from ..punctures_3d_multipatch import config as patch_config, jax_c06_control
from ..punctures_3d_multipatch import relative_l2_twopunctures as compare
from . import checkpoint, config, global_score, pn_campaign_score, pn_inputs, pn_model, pn_native_map
from . import (
    pn_newton_branch,
    pn_newton_branch_train,
    pn_newton_student as student,
    pn_patch_student as patch,
)
from . import pn_projection_audit, pn_score, pn_signed_spin_orbit, pn_snapshot_branch as branch
from . import pn_snapshot_charts as charts, pn_snapshot_patch as decoder, pn_snapshot_rank as rank
from . import pn_snapshot_sensors as sensors, pn_snapshot_stream as stream
from .fourier_pilot import real_fourier_basis


def constrained_amplitudes(matrix, field, constraints, values):
    """Solve the field least-squares problem in the exact null space of two foci and a monopole."""
    matrix, field = jnp.asarray(matrix), jnp.asarray(field)
    scale = jnp.linalg.norm(matrix, axis=0)
    if np.any(np.asarray(scale) <= 0):
        raise ValueError("rank-48 physical field design has an inactive mode")
    normalized = matrix / scale
    constraints = jnp.asarray(constraints) / scale
    norms = jnp.linalg.norm(constraints, axis=1)
    u, s, vh = jnp.linalg.svd(constraints / norms[:, None], full_matrices=True)
    if not np.all(np.asarray(s) > 1.0e-12 * float(s[0])):
        raise ValueError("the three focal and monopole constraints are dependent")
    particular = vh[:3].T @ ((u.T @ (jnp.asarray(values) / norms)) / s)
    basis = vh[3:].T
    step, _, resolved, singular = jnp.linalg.lstsq(
        normalized @ basis, field - normalized @ particular, rcond=1.0e-12, numpy_resid=False
    )
    if int(resolved) != basis.shape[1]:
        raise ValueError("field fitting failed to resolve all free spatial amplitudes")
    amp = particular + basis @ step
    mismatch = np.asarray(constraints @ amp - values)
    np.testing.assert_allclose(mismatch, 0.0, atol=1.0e-11 * max(1.0, np.linalg.norm(values)), rtol=0)
    return np.asarray(amp / scale), dict(
        free_condition=float(singular[0] / singular[-1]), max_constraint_defect=float(np.max(abs(mismatch)))
    )


def spatial_columns(net, stages, geometry, scales, sample):
    """Differentiate the linear readout analytically by retaining both 24-dimensional mode axes."""
    xyz = patch._xyz(sample["x"], sample["t"], geometry)
    bands = (stages.first, stages.second) if isinstance(stages, rank.SeparateChartBands) else (stages,)
    chart_weights = [jax.device_put(stage.weights) for stage in bands]
    kernel = jax.vmap(patch._forward_kernel(net.spec), in_axes=(None, None, None, -1, None), out_axes=-1)
    modes = jax.device_put(net.modes)
    pieces = []
    for start in range(0, len(xyz), 256):
        tile = xyz[start : start + 256]
        positions = np.pad(tile, ((0, 256 - len(tile)), (0, 0)), mode="edge")
        # The ordinary forward kernel contracts the last feature axis. Evaluate each mode by vmap.
        shared = kernel(net.slopes, net.offsets, scales, modes, positions)
        extra = jnp.concatenate(
            [
                charts.physical_modes(stage.spec, positions, scales, stage.radii, stage.units, weights)
                for stage, weights in zip(bands, chart_weights, strict=True)
            ],
            axis=-1,
        )
        shared = shared.at[:, : extra.shape[1]].add(extra)
        pieces.append(np.asarray(shared)[: len(tile)])
    return np.concatenate(pieces)


def design(sample, columns, source, prior):
    """Balance physical volume in the two near-hole regions, r<15, and the exterior."""
    n = sample["n"]
    field = source.modes(sample["x"], sample["t"]) / np.hypot(1.0, sample["radius"][:, None])
    angles = np.arange(64) * (2 * np.pi / 64)
    phase = real_fourier_basis(angles, source.m_max)
    power = []
    for start in range(0, n, 512):
        sl = slice(start, min(n, start + 512))
        target = prior.rings(sample["x"][sl], sample["t"][sl], angles) + field[sl] @ phase
        power.extend(np.asarray(jnp.mean(target**2, axis=1)))
    weights = np.zeros(n)
    for region in sample["regions"]:
        volume = sample["volume"] * region
        energy = np.dot(volume, power)
        if energy <= 0:
            raise ValueError("empty region in the spatial projection")
        weights += volume / energy
    row_weight = np.sqrt(weights)[:, None] * np.r_[1.0, np.ones(field.shape[1] - 1) / np.sqrt(2.0)]
    # Use the raw monopole at the outer surface, matching the original physical mode metric.
    physical_to_raw = np.hypot(1.0, sample["radius"][n + 2 :])
    outer_weights = sample["quadrature"] * physical_to_raw
    c = np.vstack((columns[n : n + 2, 0], outer_weights @ columns[n + 2 :, 0]))
    values = np.r_[field[n : n + 2, 0], outer_weights @ field[n + 2 :, 0]]
    return (
        (row_weight[..., None] * columns[:n]).reshape(-1, columns.shape[-1]),
        (row_weight * field[:n]).ravel(),
        c,
        values,
    )


def frame_and_sources(args, cfg, parent, cases, first_info, tail_info):
    with np.load(args.templates, allow_pickle=False) as f:
        meta = stream.read_metadata(f)
        sample = {k: f[k] for k in stream.SAMPLES}
        sample["n"] = len(sample["weight"])
        first = f["modes"][-1]
    manifest = json.loads(args.snapshot_manifest.read_text())
    cases_old, _ = pn_model.load_training_table(cfg)
    if (
        len(cases_old) != 283
        or meta["parent_sha256"] != parent.sha256
        or meta["original_manifest_sha256"] != checkpoint.sha256(args.snapshot_manifest)
        or first_info["branch_sha256"] != meta["fold_sha256"][-1]
        or tail_info["branch_sha256"] != checkpoint.sha256(args.tail_mix)
    ):
        raise ValueError("mismatched training-field projection provenance")
    sources, signals = {}, []
    for name, (case, table, path, _) in cases.items():
        with np.load(path, allow_pickle=False) as f:
            identity = stream.read_metadata(f)
            if (
                identity["parent_sha256"] != parent.sha256
                or identity["sampling"] != "horizon"
                or identity["steps"] != 1
                or identity["grid_shape"] != [160, 160, 40]
                or identity["settings_sha256"] != meta["target_settings_sha256"]
                or identity["pn_table_sha256"] != checkpoint.sha256(table)
                or not np.array_equal(identity["inputs"], case.inputs)
            ):
                raise ValueError("unmatched open one-step equation target")
            maps = tuple(pn_native_map.AxisMap(**item) for item in identity["coordinate_map"])
            sources[name] = pn_native_map.MappedPilot(f, maps)
        signals.append(branch.features(sample, sources[name].modes(sample["x"], sample["t"]))[0])
    signals = np.array(signals)
    direct = signals @ first.T
    with np.load(args.tail_mix, allow_pickle=False) as f:
        info = stream.read_metadata(f)
        if (
            info["manifest_sha256"] != meta["original_manifest_sha256"]
            or info["mode_offset"] != 24
            or not np.array_equal(f["rows"], np.arange(283))
        ):
            raise ValueError("unmatched second dictionary mixture")
        mix = f["mix"]
    inner = []
    for i, (case, rec) in enumerate(zip(cases_old, manifest["cases"], strict=True)):
        path = args.snapshot_manifest.parent / f"node_{i:04d}.npz"
        pilot, digest = pn_newton_branch_train._teacher(
            cfg,
            parent,
            path,
            case,
            manifest["pn_table_sha256"],
            i,
            grid_shape=manifest["grid_shape"],
            sampling_settings=branch.sampling_settings(manifest),
            settings_sha256=manifest["settings_sha256"],
        )
        if rec["sha256"] != digest or rec["index"] != i:
            raise ValueError("training dictionary member digest or ordering changed")
        inner.append(signals @ branch.features(sample, pilot.modes(sample["x"], sample["t"]))[0])
    return sources, np.column_stack((direct, np.array(inner).T @ mix))


def native_modes(first, second, info):
    raw = []
    for path, dec in zip((first, second), info, strict=True):
        with np.load(path, allow_pickle=False) as f:
            meta = stream.read_metadata(f)
            if any(meta[k] != dec[k] for k in ("branch_sha256", "parent_sha256", "common_coordinate_map")):
                raise ValueError("native rank-48 coordinates or mode orientation changed")
            if raw:
                np.testing.assert_array_equal(f["xx0"], x)
                np.testing.assert_array_equal(f["xx1"], t)
            x, t = f["xx0"], f["xx1"]
            raw.append(f["raw_modes"])
    return (
        np.concatenate(raw),
        x,
        t,
        tuple(pn_native_map.AxisMap(**m) for m in info[0]["common_coordinate_map"]),
    )


def score_open_fields(cfg, patch_cfg, case, table, name, rec, references, plan, fields):
    report = references / (name + ".pn_target.json")
    if checkpoint.sha256(report) != rec["report_sha256"]:
        raise ValueError("open reference target receipt mismatch")
    tp = load_tp_reference_metadata(references / (name + ".tp_reference.toml"), references / (name + ".bin"))
    bare = np.asarray(
        pn_reference.authenticate_target(
            tp, case, pn_table=table, report=report, expected_revision=cfg.nrpypn_revision
        )["bare_masses"]
    )
    ref_focus, _ = pn_score._reference_focus(tp, bare, case.inputs[1])
    run_cfg, region = pn_inputs.case_configs(cfg.run, patch_cfg, case, bare)
    for dims in [plan["grid"]] + ([plan["fine_grid"]] if rec["refined_grid"] else []):
        grid = pn_score.build_evaluation_grid_3d(*dims, run_cfg, plan["radius"])
        native = jax_c06_control._regional_grid(grid, run_cfg.geometry)
        truth, reader = pn_campaign_score.reference_rings(tp.binary_path, native)
        scores = {}
        target = global_score._field(fields["target"], grid.xx0_2d, grid.xx1_2d, grid.xx2_1d).ravel()
        for k, rings in fields.items():
            field = global_score._field(rings, grid.xx0_2d, grid.xx1_2d, grid.xx2_1d).ravel()
            poles = np.asarray(pn_model.FOCI)
            f = np.asarray(rings(poles[:, 0], poles[:, 1], np.zeros(1))).ravel()
            m = pn_model.bare_masses(case.targets, f, case.inputs[1])
            scores[k] = dict(
                fields=compare.regional_error_metrics(
                    field, truth, native, region.geometry, run_cfg.physics.zPunc
                ),
                equation_difference=compare.regional_error_metrics(
                    field, target, native, region.geometry, run_cfg.physics.zPunc
                ),
                **pn_score._mass_errors(m, bare, case.targets, case.inputs[1], f, ref_focus),
            )
        yield dims, scores, tp.binary_sha256, reader


def run(args):
    config.enable_jax_x64()
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    net, ni = decoder.load(cfg, parent, args.decoder)
    d = args.composition
    head, tail = d / "full.npz", d / "second"
    first_head, _ = sensors.read(head, cfg, parent, args.decoder)
    first_ch = charts.load(cfg, parent, args.decoder, head, d / "chart.npz")
    both, (_, second_head), std, hashes = rank.load_chart_pair(
        cfg, parent, net, ni, head, d / "chart.npz", first_ch, tail
    )
    _, tail_info = decoder.load(cfg, parent, tail / "checkpoint.npz")
    fine_ch = charts.load(cfg, parent, tail / "checkpoint.npz", tail / "full.npz", args.fine_tail)
    if (first_ch.spec.radial_count, first_ch.spec.polar_count) != (192, 64) or first_ch.spec != fine_ch.spec:
        raise ValueError("expected the independently fitted joint-resolution chart on each band")
    models = dict(original_tail=std, fine_tail=rank.join_charts(first_ch, fine_ch))
    modes, x, t, maps = native_modes(args.native_modes, args.tail_modes, (ni, tail_info))
    plan = tomllib.loads(args.reference_plan.read_text())
    patch_cfg = patch_config.load(cfg.run.source_path.parent / cfg.run.global_operator.patch_config)
    cases = {}
    for name, path in zip(
        ("middle60", "weak77_60", "openface8_72"),
        (args.middle_target, args.weak_target, args.face_target),
        strict=True,
    ):
        (rec,) = [r for r in plan["reference"] if r["name"] == name and not r["anchor"]]
        table = args.references / rec["table"]
        cases[name] = pn_inputs.load_table(table)[0][rec["index"]], table, path, rec
    sources, exact = frame_and_sources(args, cfg, parent, cases, ni, tail_info)
    digests = {
        k: checkpoint.sha256(getattr(args, k))
        for k in (
            "decoder",
            "templates",
            "tail_mix",
            "snapshot_manifest",
            "native_modes",
            "tail_modes",
            "fine_tail",
        )
    }
    digests.update(hashes, first_head=checkpoint.sha256(head), first_chart=checkpoint.sha256(d / "chart.npz"))
    for (name, (case, table, path, rec)), projected in zip(cases.items(), exact, strict=True):
        source = sources[name]
        prior = pn_signed_spin_orbit.prepare(cfg, parent, case.inputs)
        old_audit = json.loads((args.projection_dir / (name + ".json")).read_text())
        if (
            old_audit["target_sha256"] != checkpoint.sha256(path)
            or old_audit["template_sha256"] != digests["templates"]
        ):
            raise ValueError("source controls differ from GWJ-089")
        np.testing.assert_allclose(
            projected[:24], old_audit["amplitudes"]["equation"], atol=1.0e-13, rtol=1.0e-11
        )
        readings = pn_newton_branch.signature(cfg, parent, case.inputs, prior)
        learn = np.concatenate(
            [
                np.asarray(sensors.predict_amplitudes("conditioned", h, case.inputs, readings))
                for h in (first_head, second_head)
            ]
        )
        pilot = pn_native_map.MappedPilot(
            dict(xx0=x, xx1=t, raw_modes=np.tensordot(projected, modes, axes=1)), maps
        )
        fields = dict(
            target=pn_projection_audit.native_field(source, prior),
            projected_native=pn_projection_audit.native_field(pilot, prior),
        )
        amp_record = dict(learned=learn.tolist(), projected=projected.tolist())
        diagnostics = {}
        for label, model in models.items():
            controls = {}
            for shifted in (False, True):
                smp = student._samples(cfg, case, branch.UnitRawField(), shifted, cfg.core.grid_stage - 1)
                cols = spatial_columns(
                    both, model, prior.geometry, patch.chart_scales(cfg, case, "stock"), smp
                )
                mat, rhs, constraint, values = design(smp, cols, source, prior)
                if not shifted:
                    fit, diagnostics[label] = constrained_amplitudes(mat, rhs, constraint, values)
                    amp_record[label + "_fit"] = fit.tolist()
                for typ, amp in (("learned", learn), ("projected", projected), ("fit", fit)):
                    pred = model.prepare(
                        decoder.prepare_amplitudes(cfg, parent, both, case.inputs, amp, case, prior), amp
                    )
                    subset = slice(None, None, max(1, len(cols) // 20))
                    np.testing.assert_allclose(
                        pred.patch.modes(smp["x"][subset], smp["t"][subset]),
                        cols[subset] @ amp,
                        rtol=1e-9,
                        atol=3e-13,
                    )
                    fields[label + "_" + typ] = pred.rings
                    controls[typ] = float(np.linalg.norm(mat @ amp - rhs))
                diagnostics[label]["shifted" if shifted else "training"] = controls.copy()
        # Freeze the fitted amplitudes before loading any TwoPunctures data.
        for dims, scores, reference_sha, reader in score_open_fields(
            cfg, patch_cfg, case, table, name, rec, args.references, plan, fields
        ):
            atomic_json(
                args.output_dir / f"{name}_{dims[0]}.json",
                dict(
                    scores=scores,
                    amplitudes=amp_record,
                    fit=diagnostics,
                    grid=dims,
                    reference=name,
                    inputs=case.inputs,
                    source_sha256=digests,
                    target_sha256=checkpoint.sha256(path),
                    reference_sha256=reference_sha,
                    reader_difference=reader,
                ),
            )
            print(
                name,
                dims,
                [
                    (k, v["fields"]["r_lt_15"]["rel_l2"], v["fields"]["all"]["rel_l2"])
                    for k, v in scores.items()
                ],
                flush=True,
            )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for k in (
        "config",
        "parent-checkpoint",
        "decoder",
        "templates",
        "snapshot-manifest",
        "tail-mix",
        "native-modes",
        "tail-modes",
        "composition",
        "fine-tail",
        "reference-plan",
        "references",
        "projection-dir",
        "middle-target",
        "weak-target",
        "face-target",
        "output-dir",
    ):
        parser.add_argument("--" + k, type=Path, required=True)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()
