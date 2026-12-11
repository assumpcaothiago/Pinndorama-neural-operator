"""Authenticate a matched-ADM spectral refinement and score the recorded operator and native targets."""

import argparse
import json
from functools import partial
from pathlib import Path
import tomllib

import numpy as np

from dataclasses import replace

from . import pn_reference, pn_reference_defect
from .compare import atomic_json
from ..solvers.punctures_3d import checkpoint, config, global_score, pn_campaign_score, pn_inputs
from ..solvers.punctures_3d import pn_model, pn_native_map, pn_score, pn_signed_spin_orbit
from ..solvers.punctures_3d import pn_snapshot_patch, pn_snapshot_sensors, pn_snapshot_charts, pn_spin_orbit
from ..solvers.punctures_3d_multipatch import config as patch_config


def score(args):
    config.enable_jax_x64()
    settings = tomllib.loads(args.settings.read_text())
    spec = settings["case"][args.case]
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    table = args.inputs / spec["table"]
    case, _ = pn_model.authenticated_case(cfg, pn_spin_orbit._score_record(parent)[1], table, spec["index"])
    coarse_plan = tomllib.loads(args.reference_plan.read_text())["reference"]
    lookup = next(r for r in coarse_plan if r["name"] == spec["coarse"])
    sources = {}
    refs = []
    for tag, directory in (("coarse", args.inputs), ("fine", args.reference_dir)):
        name = spec[tag]
        receipt = directory / (name + ".pn_target.json")
        tp = pn_score.load_tp_reference_metadata(
            directory / (name + ".tp_reference.toml"), directory / (name + ".bin")
        )
        record = pn_reference.authenticate_target(
            tp, case, pn_table=table, report=receipt, expected_revision=cfg.nrpypn_revision
        )
        tolerance = spec.get("seed_newton_tol", spec["newton_tol"]) if tag == "coarse" else spec["newton_tol"]
        if tp.spectral["newton_tol"] != tolerance or record["adm_tol"] != settings["adm_tol"]:
            raise ValueError("reference controls changed the Newton or ADM tolerance")
        if tag == "coarse":
            if (
                lookup["index"] != spec["index"]
                or lookup["table"] != spec["table"]
                or checkpoint.sha256(receipt) != lookup["report_sha256"]
            ):
                raise ValueError("unauthenticated seed spectrum")
        else:
            if (
                [tp.spectral["npoints_" + k] for k in ("A", "B", "phi")] != spec["resolution"]
                or tp.spectral["npoints_phi"] != sources["coarse"]["spectral"]["npoints_phi"]
                or tp.spectral["npoints_A"] <= sources["coarse"]["spectral"]["npoints_A"]
                or record["tp_continuation"]["tp_binary_sha256"] != sources["coarse"]["binary_sha256"]
                or record["tp_continuation"]["tp_target_report_sha256"] != sources["coarse"]["receipt_sha256"]
            ):
                raise ValueError("changed refinement grid or spectral continuation source")
        sources[tag] = dict(
            binary_sha256=tp.binary_sha256,
            receipt_sha256=checkpoint.sha256(receipt),
            spectral=tp.spectral,
            achieved_adm_masses=record["achieved_adm_masses"],
            bare_masses=record["bare_masses"],
            solve_seconds=record["tp_solve_seconds"],
        )
        refs.append(tp)
    chart = patch_config.load(cfg.run.source_path.parent / cfg.run.global_operator.patch_config)
    run, region = pn_inputs.case_configs(cfg.run, chart, case, sources["fine"]["bare_masses"])
    native = pn_score.build_evaluation_grid_3d(*settings["grid"], run, settings["radius"])
    grid = pn_score.jax_c06_control._regional_grid(native, run.geometry)
    coords = native.xx0_2d, native.xx1_2d, native.xx2_1d

    def regional(a, b):
        return pn_score.comparison.regional_error_metrics(a, b, grid, region.geometry, run.physics.zPunc)

    old, _ = pn_campaign_score.reference_rings(refs[0].binary_path, grid)
    fine, reader = pn_campaign_score.reference_rings(refs[1].binary_path, grid)
    masses = np.asarray(sources["fine"]["bare_masses"])
    focus, _ = pn_score._reference_focus(refs[1], masses, case.inputs[1])
    comparison = dict(
        fields=regional(old, fine),
        relative_bare_change=(masses / np.asarray(sources["coarse"]["bare_masses"]) - 1).tolist(),
    )

    if "audit_step_fractions" in settings:
        for tag, tp in zip(("coarse", "fine"), refs, strict=True):
            physics = replace(region.physics, **tp.physics)
            sources[tag]["off_grid_equation"] = pn_reference_defect.audit(tp, physics, case.targets, settings)
        if "strict_same_resolution" in spec:
            name = spec["strict_same_resolution"]
            path = args.inputs / (name + ".pn_target.json")
            sibling = pn_score.load_tp_reference_metadata(
                args.inputs / (name + ".tp_reference.toml"), args.inputs / (name + ".bin")
            )
            saved = pn_reference.authenticate_target(
                sibling, case, pn_table=table, report=path, expected_revision=cfg.nrpypn_revision
            )
            expected = next(r for r in coarse_plan if r["name"] == name)
            if (
                checkpoint.sha256(path) != expected["report_sha256"]
                or sibling.spectral["newton_tol"] != spec["seed_newton_tol"]
                or [sibling.spectral["npoints_" + k] for k in ("A", "B", "phi")] != spec["resolution"]
                or saved["tp_continuation"]["tp_binary_sha256"] != sources["coarse"]["binary_sha256"]
                or saved["adm_tol"] != settings["adm_tol"]
            ):
                raise ValueError("strict same-grid spectrum does not share the recorded seed or settings")
            value, _ = pn_campaign_score.reference_rings(sibling.binary_path, grid)
            comparison["strict_same_resolution"] = dict(
                sha256=sibling.binary_sha256, receipt_sha256=checkpoint.sha256(path),
                fields=regional(value, fine),
                relative_bare_change=(masses / np.asarray(saved["bare_masses"]) - 1).tolist(),
                off_grid_equation=pn_reference_defect.audit(
                    sibling, replace(region.physics, **sibling.physics), case.targets, settings
                ),
            )

    def label(values, focal):
        predmass = pn_model.bare_masses(case.targets, focal, case.inputs[1])
        return dict(
            fields=regional(values, fine),
            **pn_score._mass_errors(predmass, masses, case.targets, case.inputs[1], focal, focus),
        )

    score = {}
    decoder, _ = pn_snapshot_patch.load(cfg, parent, args.decoder)
    head, meta = pn_snapshot_sensors.read(args.head, cfg, parent, args.decoder)
    spatial = pn_snapshot_charts.load(cfg, parent, args.decoder, args.head, args.chart_stage)
    if meta["stage_count"] != 3 or meta["training_count"] != 10000:
        raise ValueError("expected the G86 stage-three 10,000-binary head")
    forward = pn_snapshot_sensors.prepare(cfg, parent, decoder, head, case.inputs, "conditioned", spatial)
    score["G86"] = label(global_score._field(forward.rings, *coords).ravel(), forward.focus())
    equation_hash = None
    if args.native_dir is not None:
        prior = pn_signed_spin_orbit.prepare(cfg, parent, case.inputs)
        base = global_score._field(prior.rings, *coords).ravel()
        poles = np.asarray(pn_model.FOCI)
        equation = args.native_dir / "equation.json"
        equation_hash = checkpoint.sha256(equation)
        record = json.loads(equation.read_text())
        if (
            record["source"]["parent_sha256"] != parent.sha256
            or record["source"]["inputs"] != list(case.inputs)
            or record["source"]["head_sha256"] != checkpoint.sha256(args.head)
            or record["source"]["chart_sha256"] != checkpoint.sha256(args.chart_stage)
        ):
            raise ValueError("native comparison uses a different binary or frozen model")
        for tag, target in record["targets"].items():
            fieldpath = args.native_dir / (tag + ".npz")
            if checkpoint.sha256(fieldpath) != target["sha256"]:
                raise ValueError("stored native field checksum differs")
            with np.load(fieldpath, allow_pickle=False) as f:
                info = json.loads(bytes(f["metadata_json"]))
                if info["format"] != "pinndorama_mapped_target_convergence_v1" or info["inputs"] != list(
                    case.inputs
                ):
                    raise ValueError("invalid native control")
                field = pn_native_map.MappedPilot(
                    f, tuple(pn_native_map.AxisMap(**m) for m in info["coordinate_map"])
                )
            delta = partial(field.field, geometry=run.geometry)
            score[tag] = label(
                base + global_score._field(delta, *coords).ravel(),
                np.asarray(prior.focus()) + delta(*poles[:, :2].T, [0.0])[:, 0],
            )
    atomic_json(
        args.output,
        dict(
            inputs=case.inputs,
            reference=sources,
            reference_change=comparison,
            models=score,
            native_report_sha256=equation_hash,
            config_sha256=checkpoint.sha256(cfg.path),
            settings_sha256=checkpoint.sha256(args.settings),
            reader_max_abs=reader,
            head_sha256=checkpoint.sha256(args.head),
        ),
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "config",
        "settings",
        "parent-checkpoint",
        "decoder",
        "head",
        "chart-stage",
        "inputs",
        "reference-plan",
        "reference-dir",
        "output",
    ):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--native-dir", type=Path, help="also rescore the archived equation targets for this input")
    p.add_argument("--case", required=True, help="case key declared in the refinement settings")
    score(p.parse_args(argv))


if __name__ == "__main__":
    main()
