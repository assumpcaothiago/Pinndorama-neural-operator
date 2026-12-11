"""Prepare the resolved spatial readouts and fixed four-fold plan for the broad GWJ-064 comparison."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from ...reproducibility.compare import atomic_json
from . import checkpoint, pn_model, pn_newton_branch as branch
from . import pn_newton_branch_train as pilot, pn_newton_student, pn_signed_spin_orbit


def labels(rows):
    """Preserve GWJ-060's 32 omitted memberships and extend its folds to all 256 interiors."""
    rows = np.asarray(rows)
    original = branch.select_indices(rows)
    result = np.full(len(rows), -2, dtype=int)
    result[original] = branch.folds(rows[original])
    remaining = np.flatnonzero(result == -2)
    spin = np.max(abs(rows[:, [4, 7]]), axis=1)
    qbin = np.digitize(np.log10(rows[:, 0]), [1/3, 2/3])
    sbin = np.where(spin <= .3, 0, np.where(spin < .7, 1, 2))
    strata = 3*qbin + sbin
    rng = np.random.default_rng(150964)
    offset = 0
    for group in range(9):
        take = rng.permutation(remaining[strata[remaining] == group])
        result[take] = (np.arange(len(take)) + offset) % 4
        offset += len(take)
    if not np.array_equal(np.bincount(result[27:]), [64]*4):
        raise ValueError("the four omitted folds must each contain 64 distinct interiors")
    return result


def plan_rows(cfg):
    cases, _ = pn_model.load_training_table(cfg)
    table_sha = checkpoint.sha256(cfg.table_path)
    groups = labels([c.inputs for c in cases])
    return [dict(index=i, fold=int(groups[i]), inputs=c.inputs, pn_table_sha256=table_sha,
                 input_sha256=hashlib.sha256(checkpoint._json_bytes(dict(index=i, inputs=c.inputs))).hexdigest())
            for i, c in enumerate(cases)]


def _array_meta(info):
    return np.frombuffer(checkpoint._json_bytes(info), np.uint8)


def _controls(path, plan, cfg, parent):
    if path is None:
        return {}
    with np.load(path, allow_pickle=False) as data:
        info = json.loads(bytes(data["metadata_json"]))
        rows = branch.select_indices(np.asarray([r["inputs"] for r in plan])).tolist()
        if (info.get("format") != "pn_newton_local_core_proposals_v1" or info.get("rows") != rows
                or info.get("parent_sha256") != parent.sha256 or info.get("config_sha256") != checkpoint.sha256(cfg.path)
                or info.get("spatial_grid_stage") != cfg.core.grid_stage
                or info.get("training_table_sha256") != plan[0]["pn_table_sha256"]):
            raise ValueError("the 59-case cache does not belong to the required pilot")
        weights = pn_model._float_array(data["readouts"], (59, cfg.core.size), "pilot readouts")
        sensors = pn_model._float_array(data["sensors"], (59, branch.N_SENSOR), "pilot sensors")
        return dict(zip(rows, zip(info["teacher_sha256"], weights, sensors, strict=True), strict=True))


def _node(cfg, parent, case, row, path, cache, controls):
    teacher_sha = checkpoint.sha256(path)
    identity = dict(format="pinndorama_newton_single_readout_v1", parent_sha256=parent.sha256,
                    config_sha256=checkpoint.sha256(cfg.path), spatial_grid_stage=cfg.core.grid_stage,
                    pn_table_sha256=row["pn_table_sha256"], input_sha256=row["input_sha256"],
                    case_index=row["index"], teacher_sha256=teacher_sha)
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as data:
            if json.loads(bytes(data["metadata_json"])) != identity:
                raise ValueError(f"readout cache does not match the configured teacher at {cache}")
            weight = pn_model._float_array(data["readout"], (cfg.core.size,), "spatial readout")
            sensor = pn_model._float_array(data["sensor"], (branch.N_SENSOR,), "sensor")
    else:
        teacher, digest = pilot._teacher(cfg, parent, path, case, row["pn_table_sha256"], row["index"])
        if teacher_sha != digest:
            raise ValueError("equation target changed during read")
        if row["index"] in controls:
            saved_sha, weight, sensor = controls[row["index"]]
            if saved_sha != teacher_sha:
                raise ValueError("the matched 59-case control must use the same teacher bytes")
        else:
            weight, _ = pn_newton_student.fit_case(cfg, case, teacher)
            sensor = branch.signature(cfg, parent, case.inputs)
        checkpoint._atomic_write_npz(cache, dict(metadata_json=_array_meta(identity), readout=weight, sensor=sensor))
    return weight, sensor, dict(row, teacher_path=str(path), teacher_sha256=teacher_sha)


def prepare(cfg, parent, targets, output, pilot_cache, wait):
    if parent.corrections:
        raise ValueError("GWJ-064 requires the frozen G23 first-stage prior")
    plan = plan_rows(cfg)
    cases, _ = pn_model.load_training_table(cfg)
    cache_dir = output/"readouts"
    cache_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(output/"selection.json", plan)
    controls = _controls(pilot_cache, plan, cfg, parent)
    prepared = {}
    while len(prepared) < len(plan):
        before = len(prepared)
        for i, row in enumerate(plan):
            path = targets/f"node_{i:04d}.npz"
            if i not in prepared and path.is_file():
                prepared[i] = _node(cfg, parent, cases[i], row, path, cache_dir/path.name, controls)
                if len(prepared) % 10 == 0:
                    print(f"Prepared {len(prepared)} of {len(plan)} spatial readouts", flush=True)
        if len(prepared) < len(plan):
            if not wait:
                return len(prepared)
            if len(prepared) == before:
                time.sleep(5)
    weights, sensors, entries = zip(*(prepared[i] for i in range(len(plan))), strict=True)
    identity = dict(format="pn_newton_local_core_proposals_v1", parent_sha256=parent.sha256,
                    config_sha256=checkpoint.sha256(cfg.path), training_table_sha256=plan[0]["pn_table_sha256"],
                    spatial_grid_stage=cfg.core.grid_stage, rows=list(range(len(plan))),
                    input_sha256=[r["input_sha256"] for r in plan], teacher_sha256=[r["teacher_sha256"] for r in entries])
    checkpoint._atomic_write_npz(output/"local_core_proposals.npz", dict(metadata_json=_array_meta(identity),
                                 readouts=np.asarray(weights), sensors=np.asarray(sensors)))
    atomic_json(output/"plan.json", entries)
    return len(prepared)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "prepare"))
    for key in ("config", "output-dir"):
        parser.add_argument("--"+key, type=Path, required=True)
    for key in ("parent-checkpoint", "teacher-dir", "pilot-cache"):
        parser.add_argument("--"+key, type=Path)
    parser.add_argument("--wait", action="store_true", help="Consume atomic targets as they arrive")
    args = parser.parse_args(argv)
    cfg = pn_model.load_config(args.config)
    if args.action == "plan":
        atomic_json(args.output_dir/"selection.json", plan_rows(cfg))
    else:
        if args.parent_checkpoint is None or args.teacher_dir is None:
            parser.error("prepare requires --teacher-dir and --parent-checkpoint")
        parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
        print(prepare(cfg, parent, args.teacher_dir, args.output_dir, args.pilot_cache, args.wait), flush=True)


if __name__ == "__main__":
    main()
