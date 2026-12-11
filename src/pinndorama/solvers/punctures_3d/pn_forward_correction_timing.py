"""Time and independently score coupled Newton updates starting from a saved two-band operator."""

import argparse
from functools import partial
import json
from pathlib import Path
from time import perf_counter
import tomllib

import numpy as np

from ...reproducibility import pn_reference
from ...reproducibility.compare import atomic_json
from ..punctures_3d_multipatch import config as patch_config
from . import checkpoint, config, global_score, pn_campaign_score, pn_inputs, pn_model
from . import pn_native_map, pn_native_sampling, pn_native_stencil, pn_newton_teacher
from . import pn_recentered_newton, pn_score, pn_signed_spin_orbit, pn_snapshot_charts
from . import pn_snapshot_patch, pn_snapshot_rank, pn_snapshot_sensors, pn_spin_orbit


def load_operator(args, case_inputs, cfg, parent):
    folder = args.model_dir
    head, chart = folder / "full.npz", folder / "chart.npz"
    manifest = json.loads((folder / "composition.json").read_text())
    net, info = pn_snapshot_patch.load(cfg, parent, args.decoder)
    first, _ = pn_snapshot_sensors.read(head, cfg, parent, args.decoder)
    one = pn_snapshot_charts.load(cfg, parent, args.decoder, head, chart)
    both, (_, second), charts, digests = pn_snapshot_rank.load_chart_pair(
        cfg, parent, net, info, head, chart, one, folder / "second"
    )
    actual = {
        "full.npz": checkpoint.sha256(head),
        "chart.npz": checkpoint.sha256(chart),
        "second/checkpoint.npz": digests["tail_decoder"],
        "second/full.npz": digests["tail_head"],
        "second/chart.npz": digests["tail_chart"],
    }
    if (
        actual != manifest["weights"]
        or manifest["sources"]["parent"] != parent.sha256
        or manifest["sources"]["decoder"] != checkpoint.sha256(args.decoder)
    ):
        raise ValueError("the deployed operator differs from its composition manifest")
    return pn_snapshot_rank.prepare(cfg, parent, both, first, second, case_inputs, charts)


def score(args, cfg, case, forward, pilots, settings):
    tp = pn_score.load_tp_reference_metadata(args.reference_metadata, args.reference_binary)
    if tp.binary_sha256 != settings["reference_sha256"]:
        raise ValueError("unexpected reference spectrum")
    authenticated = pn_reference.authenticate_target(
        tp,
        case,
        pn_table=args.pn_table,
        report=args.reference_receipt,
        expected_revision=cfg.nrpypn_revision,
    )
    bare = np.asarray(authenticated["bare_masses"])
    tp_focus, _ = pn_score._reference_focus(tp, bare, case.inputs[1])
    patch = patch_config.load(cfg.run.source_path.parent / cfg.run.global_operator.patch_config)
    run, region = pn_inputs.case_configs(cfg.run, patch, case, bare)
    native = pn_score.build_evaluation_grid_3d(*settings["evaluation_shape"], run, settings["radius"])
    grid = pn_score.jax_c06_control._regional_grid(native, run.geometry)
    truth, reader_error = pn_campaign_score.reference_rings(tp.binary_path, grid)
    axes = (native.xx0_2d, native.xx1_2d, native.xx2_1d)
    baseline = global_score._field(forward.rings, *axes).ravel()
    base_focus = np.asarray(forward.focus())
    foci = np.asarray(pn_model.FOCI)
    results = []
    for pilot in [None, *pilots]:
        values, focus = baseline, base_focus
        if pilot is not None:
            field = partial(pilot.field, geometry=run.geometry)
            values = baseline + global_score._field(field, *axes).ravel()
            focus = base_focus + field(*foci[:, :2].T, [0.0])[:, 0]
        masses = pn_model.bare_masses(case.targets, focus, case.inputs[1])
        metrics = pn_score.comparison.regional_error_metrics(
            values, truth, grid, region.geometry, run.physics.zPunc
        )
        results.append(
            dict(
                fields=metrics,
                **pn_score._mass_errors(masses, bare, case.targets, case.inputs[1], focus, tp_focus),
            )
        )
    return dict(stages=results, reference_sha256=tp.binary_sha256, reader_max_absolute=reader_error)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "config",
        "settings",
        "parent-checkpoint",
        "decoder",
        "model-dir",
        "pn-table",
        "reference-binary",
        "reference-metadata",
        "reference-receipt",
        "output-dir",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--Nxx0", type=int, required=True)
    args = parser.parse_args(argv)
    with args.settings.open("rb") as stream:
        settings = tomllib.load(stream)
    if args.Nxx0 not in settings["meridional_counts"]:
        raise ValueError("choose a registered square meridional grid")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config.enable_jax_x64()
    start = perf_counter()
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint)
    case, _ = pn_model.authenticated_case(
        cfg, pn_spin_orbit._score_record(parent)[1], args.pn_table, settings["case_index"]
    )
    np.testing.assert_array_equal(case.inputs, settings["inputs"])
    forward = load_operator(args, case.inputs, cfg, parent)
    masses = np.asarray(forward.masses())
    ready = perf_counter()
    field = pn_recentered_newton.CombinedField(forward, prior_only_jets=True)
    maps = pn_native_map.axes(case, settings)
    shape = (args.Nxx0, args.Nxx0, settings["azimuth_count"])
    state, native, sampling = pn_native_sampling.mapped_state(
        cfg, parent, case, shape, maps, prepared=field
    )
    state = pn_recentered_newton.apply_learned_stencil(state, field, maps)
    ids = np.linspace(0, shape[0] * shape[1] - 1, 61, dtype=int)
    ix, it = np.divmod(ids, shape[1])
    np.testing.assert_allclose(
        forward.rings(native[0][ix], native[1][it], state.phi), state.u[ids], rtol=2e-13, atol=3e-12
    )
    np.testing.assert_array_equal(masses, state.masses)
    assembled = perf_counter()
    steps = pn_newton_teacher.native_steps(
        state, settings["m_max"], settings["newton_steps"], mode_matrix=pn_native_stencil.matrix
    )
    pilots, records = [], []
    foci = np.asarray(pn_model.FOCI)
    base_focus = np.asarray(forward.focus())
    for step in range(1, settings["newton_steps"] + 1):
        solve_start = perf_counter()
        x, t, raw, diag = next(steps)
        solved = perf_counter()
        pilot = pn_native_map.MappedPilot(dict(xx0=x, xx1=t, raw_modes=raw), maps)
        focus = base_focus + pilot.field(*foci[:, :2].T, [0.0], field.geometry)[:, 0]
        final_masses = np.asarray(pn_model.bare_masses(case.targets, focus, case.inputs[1]))
        np.testing.assert_allclose(final_masses, diag["bare_after"], rtol=1e-12, atol=1e-14)
        done = perf_counter()
        pilots.append(pilot)
        records.append(
            dict(
                step=step,
                solve_seconds=solved - solve_start,
                interpolation_seconds=done - solved,
                cumulative_seconds=done - start,
                bare_masses=final_masses.tolist(),
                diagnostics=diag,
            )
        )
        print("step", step, "seconds from checkpoint load", done - start, flush=True)
    del steps, state
    timing = dict(
        shape=shape,
        case=case.inputs,
        operator_manifest=checkpoint.sha256(args.model_dir / "composition.json"),
        config_sha256=checkpoint.sha256(args.config),
        settings_sha256=checkpoint.sha256(args.settings),
        operator_ready_seconds=ready - start,
        sampling_and_stencil_seconds=assembled - ready,
        sampling=sampling,
        forward_masses=masses.tolist(),
        steps=records,
    )
    atomic_json(args.output_dir / "timing.json", timing)
    evaluation_start = perf_counter()
    result = score(args, cfg, case, forward, pilots, settings)
    result["evaluation_seconds"] = perf_counter() - evaluation_start
    atomic_json(args.output_dir / "score.json", result)
    for i, row in enumerate(result["stages"]):
        print(
            "stage",
            i,
            "inner/full/masses",
            row["fields"]["r_lt_15"]["rel_l2"],
            row["fields"]["all"]["rel_l2"],
            row["bare_relative_errors"],
            flush=True,
        )


if __name__ == "__main__":
    main()
