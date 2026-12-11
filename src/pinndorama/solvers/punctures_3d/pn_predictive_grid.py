"""Blind fourth-grid validation of signed extrapolation from coarser puncture equation targets."""

import argparse
from functools import partial
import json
from pathlib import Path
import tomllib

import numpy as np

from ...reproducibility import pn_reference
from ...reproducibility.compare import atomic_json
from ..punctures_3d_multipatch import config as patch_config
from . import checkpoint, config, global_score, pn_model, pn_native_map, pn_native_newton
from . import pn_inputs, pn_campaign_score, pn_score, pn_signed_spin_orbit, pn_spin_orbit
from . import pn_snapshot_branch, pn_snapshot_stream, pn_target_convergence as convergence


def increment_gain(lo, hi, final, p):
    """Multiplier of (fine minus coarse) to predict one finer mesh or the continuum."""
    if not (0 < lo < hi <= final and p > 0):
        raise ValueError("invalid grid ordering or positive-power model")
    return (1.0 - (hi / final) ** p) / ((hi / lo) ** p - 1.0)


def open_field(directory, name, record, case, parent, settings, n, step):
    path = directory / (name + ".npz")
    if checkpoint.sha256(path) != record["sha256"]:
        raise ValueError("archived equation field hash mismatch")
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(bytes(data["metadata_json"]))
        if (
            meta["format"] != "pinndorama_mapped_target_convergence_v1"
            or meta["parent_sha256"] != parent.sha256
            or meta["inputs"] != list(case.inputs)
            or not meta["cumulative"]
            or meta["steps"] != step
            or meta["m_max"] != settings["m_max"]
            or meta["spatial_order"] != 4
            or meta["grid_shape"] != [n, n, settings["azimuth_count"]]
            or meta["coordinate_map"] != pn_native_map.map_record(pn_native_map.axes(case, settings))
        ):
            raise ValueError("equation fields have incompatible physical maps or discretization")
        return pn_native_map.MappedPilot(data, pn_native_map.axes(case, settings))


def run(args):
    config.enable_jax_x64()
    settings = tomllib.loads(args.settings.read_text())
    spec = settings["case"][args.case]
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    table = args.inputs / spec["table"]
    case, _ = pn_model.authenticated_case(cfg, pn_spin_orbit._score_record(parent)[1], table, spec["index"])
    prior = pn_signed_spin_orbit.prepare(cfg, parent, case.inputs)
    old = json.loads((args.previous_dir / "equation.json").read_bytes())
    frame_sha = checkpoint.sha256(args.templates)
    if (
        old["source"]["inputs"] != list(case.inputs)
        or old["source"]["parent_sha256"] != parent.sha256
        or old["source"]["config_sha256"] != checkpoint.sha256(cfg.path)
        or old["source"]["templates_sha256"] != frame_sha
    ):
        raise ValueError("preceding grid experiment and current inputs differ")
    source = dict(
        parent_sha256=parent.sha256,
        inputs=list(case.inputs),
        settings_sha256=checkpoint.sha256(args.settings),
        previous_sha256=checkpoint.sha256(args.previous_dir / "equation.json"),
        templates_sha256=frame_sha,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.action == "generate":
        pilots, records = convergence.generate(args, cfg, parent, case, table, settings, prior)
        audit = pn_native_newton.audit(
            cfg,
            parent,
            case,
            list(pilots.values()),
            settings["audit_shape"],
            settings["audit_offsets"],
            prepared=prior,
        )
        for i, key in enumerate(pilots, 1):
            records[key]["independent_equation"] = audit["fields"][i]
        atomic_json(args.output_dir / "equation.json", dict(source=source, targets=records))
        return
    current = json.loads((args.output_dir / "equation.json").read_bytes())
    if current["source"] != source:
        raise ValueError("fine-grid fields and scoring configuration differ")
    patch = patch_config.load(cfg.run.source_path.parent / cfg.run.global_operator.patch_config)
    run_cfg, region = pn_inputs.case_configs(cfg.run, patch, case, prior.masses())
    native = pn_score.build_evaluation_grid_3d(*settings["evaluation_shape"], run_cfg, settings["radius"])
    grid = pn_score.jax_c06_control._regional_grid(native, run_cfg.geometry)
    coords = (native.xx0_2d, native.xx1_2d, native.xx2_1d)
    base = global_score._field(prior.rings, *coords).ravel()
    base_focus = np.asarray(prior.focus())

    def errors(x, y):
        return pn_score.comparison.regional_error_metrics(x, y, grid, region.geometry, run_cfg.physics.zPunc)

    def mass(focal):
        return np.asarray(pn_model.bare_masses(case.targets, focal, case.inputs[1]))

    def difference(a, b):
        # The signed overlap with the fine field distinguishes a negative from a positive monopole bias.
        v = a[0] - b[0]
        return dict(
            fields=errors(a[0], b[0]),
            signed_field_projection=float((grid.weights * v) @ b[0] / ((grid.weights * b[0]) @ b[0])),
            signed_bare_relative=(mass(a[1]) / mass(b[1]) - 1).tolist(),
            signed_amplitudes=(a[2] - b[2]).tolist(),
        )

    with np.load(args.templates, allow_pickle=False) as data:
        sample = {k: data[k] for k in pn_snapshot_stream.SAMPLES}
        sample["n"] = len(sample["weight"])
        modes = data["modes"][-1]
    exact = {}
    for directory, records in ((args.previous_dir, old["targets"]), (args.output_dir, current["targets"])):
        for name, rec in records.items():
            n, step = name[1:].split("_step")
            pilot = open_field(directory, name, rec, case, parent, settings, int(n), int(step))
            delta = partial(pilot.field, geometry=run_cfg.geometry)
            signal = pn_snapshot_branch.features(sample, pilot.modes(sample["x"], sample["t"]))[0]
            field = base + global_score._field(delta, *coords).ravel()
            focal = base_focus + delta(*np.array(pn_model.FOCI)[:, :2].T, [0.0])[:, 0]
            np.testing.assert_allclose(mass(focal), rec["diagnostics"]["bare_after"], rtol=1e-12, atol=1e-14)
            exact[name] = (field, focal, modes @ signal)
    comparisons = {}
    models = {}
    weights = {}
    final = settings["meridional_counts"][0]
    for step in range(1, settings["newton_steps"] + 1):
        truth = exact[f"n{final}_step{step}"]
        models[f"n{final}_step{step}"] = truth
        for lo, hi in settings["estimator_pairs"]:
            left, right = (exact[f"n{n}_step{step}"] for n in (lo, hi))
            for grid_size, tag in ((final, "predict"), (np.inf, "limit")):
                w = increment_gain(lo, hi, grid_size, settings["power"])
                name = f"{tag}_{lo}_{hi}_step{step}"
                guess = tuple(y + w * (y - x) for x, y in zip(left, right, strict=True))
                models[name] = guess
                comparisons[name] = difference(guess, truth)
                weights[name] = float(w)
            comparisons[f"n{hi}_step{step}"] = difference(right, truth)
    comparisons["newton_step2_vs_step1"] = difference(exact[f"n{final}_step2"], exact[f"n{final}_step1"])
    atomic_json(
        args.output_dir / "prediction.json",
        dict(source=source, gains=weights, extrapolation_power=settings["power"], comparisons=comparisons),
    )
    refs = [(args.inputs, spec["reference"])]
    if args.refined_dir is not None:
        name = args.refined_name or spec["refined_reference"]
        if Path(name).name != name or name == spec["reference"]:
            raise ValueError("invalid or overlapping refinement label")
        refs.append((args.refined_dir, name))
    prev = None
    for directory, name in refs:
        receipt = directory / (name + ".pn_target.json")
        tp = pn_score.load_tp_reference_metadata(
            directory / (name + ".tp_reference.toml"), directory / (name + ".bin")
        )
        record = pn_reference.authenticate_target(
            tp, case, pn_table=table, report=receipt, expected_revision=cfg.nrpypn_revision
        )
        if prev is not None and record["tp_continuation"]["tp_binary_sha256"] != prev:
            raise ValueError("reference refinement uses a different seed spectrum")
        prev = tp.binary_sha256
        ref, reader = pn_campaign_score.reference_rings(tp.binary_path, grid)
        bare = np.asarray(record["bare_masses"])
        focus, _ = pn_score._reference_focus(tp, bare, case.inputs[1])
        scores = {}
        for key, (value, focal, coeff) in models.items():
            scores[key] = dict(
                fields=errors(value, ref),
                amplitudes=coeff.tolist(),
                **pn_score._mass_errors(mass(focal), bare, case.targets, case.inputs[1], focal, focus),
            )
        atomic_json(
            args.output_dir / (name + ".json"),
            dict(
                source=source,
                reference_sha256=tp.binary_sha256,
                reference_spectral=tp.spectral,
                reference_adm_tol=record["adm_tol"],
                reference_receipt_sha256=checkpoint.sha256(receipt),
                reader_max_abs=reader,
                models=scores,
            ),
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "score"))
    for key in (
        "config",
        "settings",
        "parent-checkpoint",
        "inputs",
        "templates",
        "previous-dir",
        "output-dir",
    ):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--case", choices=("strong_a", "same_sign_face"), required=True)
    parser.add_argument("--refined-dir", type=Path)
    parser.add_argument("--refined-name", help="explicit evaluation-only label for an alternate continuation")
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
