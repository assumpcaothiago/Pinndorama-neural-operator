"""Generate additional orbital inputs and equation targets for a fixed-spatial-basis coverage control."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import tomllib

import numpy as np

from ...reproducibility.compare import atomic_json
from . import checkpoint, pn_inputs, pn_model, pn_newton_branch_targets, pn_signed_spin_orbit, pn_wide


def new_inputs(cfg, settings, exclusions):
    extra = replace(cfg.wide, design_count=settings["additional_count"], design_seed=settings["design_seed"],
                    refinement=None)
    if "parameter_refinement" in settings:
        extra = pn_wide.settings(dict(q_range=extra.q_range, light_spin_range=extra.light_spin_range,
                                     heavy_spin_range=extra.heavy_spin_range, separation=extra.separation,
                                     branch_degree=extra.degree, design_count=extra.design_count,
                                     design_seed=extra.design_seed, parameter_refinement=settings["parameter_refinement"]))
    if extra.design_count <= 0 or extra.design_seed == cfg.wide.design_seed:
        raise ValueError("coverage expansion requires a separate positive-size design")
    rows = pn_wide.training_inputs(extra)[27:]
    present = [pn_model.load_training_table(cfg)[0], *(pn_inputs.load_table(p)[0] for p in exclusions)]
    excluded = np.asarray([c.inputs for table in present for c in table])[:, pn_wide.ACTIVE]
    # Compare normalized physical coordinates also across libm rounding differences.
    for row in rows[:,pn_wide.ACTIVE]:
        if np.any(np.all(np.isclose(row, excluded, rtol=1e-13, atol=1e-13), axis=1)):
            raise ValueError("additional coverage overlaps an existing training or evaluation input")
    if len(np.unique(rows, axis=0)) != len(rows):
        raise ValueError("additional training inputs are not unique")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("design", "targets", "manifest"))
    for key in ("config", "design-settings", "extra-table", "output-dir"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--exclude", nargs="+", type=Path, required=True)
    parser.add_argument("--nrpypn-checkout", type=Path)
    parser.add_argument("--parent-checkpoint", type=Path)
    parser.add_argument("--target-settings", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    args = parser.parse_args(argv)
    cfg = pn_model.load_config(args.config)
    with args.design_settings.open("rb") as f:
        settings = tomllib.load(f)
    rows = new_inputs(cfg, settings, args.exclude)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.action == "design":
        if args.nrpypn_checkout is None:
            parser.error("the design requires the explicitly pinned NRPyPN checkout")
        pn_inputs.prepare_table(rows, args.nrpypn_checkout, args.extra_table,
                                expected_revision=cfg.nrpypn_revision, method="compiled")
        print("generated additional PN table", len(rows), checkpoint.sha256(args.extra_table), flush=True)
        return
    if args.parent_checkpoint is None or args.target_settings is None:
        parser.error("target generation requires the frozen G23 field and target settings")
    cases, orbit_source = pn_inputs.load_table(args.extra_table)
    got = np.asarray([c.inputs for c in cases])
    np.testing.assert_allclose(got, rows, rtol=5e-15, atol=0)
    if orbit_source != pn_model.load_training_table(cfg)[1]:
        raise ValueError("additional PN table uses a different orbital prescription")
    parent = pn_signed_spin_orbit.read(cfg,args.parent_checkpoint,for_training=True)
    with args.target_settings.open("rb") as f:
        target = tomllib.load(f)
    if (target.get("comparison") != "horizon_sampling" or target["fine"] != [160,160,40]
            or target["m_max"] != 10 or target["identity_spin"] != .9 or target["endpoint_power"] != 8):
        raise ValueError("coverage comparison requires the matched mapped training target")
    stop = len(rows) if args.stop is None else args.stop
    if not 0 <= args.start < stop <= len(rows):
        raise ValueError("invalid additional-row interval")
    if args.action == "manifest" and (args.start != 0 or stop != len(rows)):
        raise ValueError("coverage manifest must authenticate the complete design")
    records = []
    for index in range(args.start,stop):
        path = args.output_dir / f"node_{index:04d}.npz"
        if args.action == "manifest" and not path.exists():
            raise ValueError(f"additional equation target missing at row {index}")
        digest = pn_newton_branch_targets._generate(cfg, parent, cases[index], index, args.target_settings, target,
                                                     "fine", path, pn_table=args.extra_table)
        records.append(dict(index=index, inputs=cases[index].inputs, sha256=digest))
    if args.action == "manifest":
        atomic_json(args.output_dir/"manifest.json", dict(format="pinndorama_additional_mapped_cases_v1",
                  config_sha256=checkpoint.sha256(cfg.path), parent_sha256=parent.sha256,
                  table_sha256=checkpoint.sha256(args.extra_table), original_table_sha256=checkpoint.sha256(cfg.table_path),
                  design_sha256=checkpoint.sha256(args.design_settings), target_settings_sha256=checkpoint.sha256(args.target_settings),
                  exclusions=[checkpoint.sha256(p) for p in args.exclude], cases=records))
    print("verified additional interval",args.start,stop, flush=True)


if __name__ == "__main__":
    main()
