"""Fit and validate a shared Newton correction readout from precomputed equation targets."""
import argparse
import json
from pathlib import Path

import numpy as np

from ...reproducibility.compare import atomic_json
from . import checkpoint, pn_inputs, pn_model, pn_native_map, pn_newton_branch as branch, pn_newton_student as student
from . import pn_residual_audit, pn_signed_spin_orbit
from .fourier_pilot_field import PilotInterpolator


def _teacher(cfg, parent, path, case, table_sha, index, *, grid_shape=(96, 96, 32), sampling_settings=None,
             settings_sha256=None):
    if tuple(grid_shape) not in ((96, 96, 32), (160, 160, 40)):
        raise ValueError("unsupported registered correction target resolution")
    nr, nt, _ = grid_shape
    expected = dict(format="pinndorama_pn_newton_teacher_v1", parent_sha256=parent.sha256,
                    config_sha256=checkpoint.sha256(cfg.path), case_index=index, inputs=list(case.inputs),
                    pn_table_sha256=table_sha, grid_shape=list(grid_shape), m_max=10, stage_count=1)
    if settings_sha256 is not None:
        expected["settings_sha256"] = settings_sha256
    if sampling_settings is not None:
        maps = pn_native_map.axes(case, sampling_settings)
        expected.update(format=pn_native_map.TARGET_FORMAT, coordinate_map=pn_native_map.map_record(maps),
                        spatial_order=4)
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {"metadata_json", "xx0", "xx1", "raw_modes"}:
            raise ValueError("unexpected teacher archive arrays")
        info = json.loads(bytes(archive["metadata_json"]))
        if any(info.get(k) != v for k, v in expected.items()):
            raise ValueError(f"teacher source, grid, input or frozen field mismatch in {path}")
        for axis, count, extent in (("xx0", nr, 1.), ("xx1", nt, np.pi)):
            values = pn_model._float_array(archive[axis], (count,), axis)
            np.testing.assert_allclose(values, (np.arange(count)+.5)*extent/count, rtol=0, atol=2e-15)
        pn_model._float_array(archive["raw_modes"], (21, nr+1, nt), "raw_modes")
        field = pn_native_map.MappedPilot(archive, maps) if sampling_settings is not None else PilotInterpolator(archive)
        return field, checkpoint.sha256(path)


def _correction_scores(cfg, case, teacher, readouts, frozen):
    """Compare every readout directly to the teacher on the shifted physical-volume quadrature."""
    sample = student._samples(cfg, case, teacher, True, cfg.core.grid_stage-1)
    reference = sample["field"].copy()
    n = sample["n"]
    norms = student._norms(sample)
    f0 = np.asarray(frozen.focus())
    ref_mass = np.asarray(pn_model.bare_masses(case.targets, f0+reference[n:n+2, 0], case.inputs[1]))
    # Common parent in prediction and truth. All regional denominators for total field use it.
    # The rotated isolated field has azimuthal degrees through 12. The standard
    # 64-angle score also resolves the ten teacher modes and the orbital trunk.
    nphi = max(64, 2*teacher.m_max+1, 2*max(s["m_phi_max"] for s in frozen.fourier)+1)
    phi = 2*np.pi*np.arange(nphi)/nphi
    from .fourier_pilot import real_fourier_basis
    modes = real_fourier_basis(phi, teacher.m_max)
    total_energy = []
    for start in range(0, n, 512):
        sl = slice(start, min(start+512, n))
        values = np.asarray(frozen.rings(sample["x"][sl], sample["t"][sl], phi)) + reference[sl] @ modes
        total_energy.extend(np.mean(values**2, axis=1))
    total_norms = np.sqrt([np.dot(sample["volume"]*mask, total_energy) for mask in sample["regions"]])
    records = {}
    for name, readout in readouts.items():
        sample["field"] = reference.copy()
        student._subtract_core(sample, readout)
        diff = student._norms(sample)
        focus = reference[n:n+2, 0] - sample["field"][n:n+2, 0]
        mass = np.asarray(pn_model.bare_masses(case.targets, f0+focus, case.inputs[1]))
        if np.any(norms <= 0) or np.any(total_norms <= 0) or not np.isfinite(mass).all():
            raise ValueError("invalid correction field normalization or derived masses")
        records[name] = dict(delta_relative=(diff/norms).tolist(), total_relative=(diff/total_norms).tolist(),
                             bare_relative=abs(mass/ref_mass-1).tolist())
    return records


def _plan(cfg):
    cases, _ = pn_model.load_training_table(cfg)
    rows = np.asarray([c.inputs for c in cases])
    idx = branch.select_indices(rows)
    labels = branch.folds(rows[idx])
    return [dict(index=int(i), inputs=cases[i].inputs, fold=int(k), filename=f"node_{i:04d}.npz")
            for i, k in zip(idx, labels, strict=True)]


def train(cfg, parent, teacher_dir, output):
    plan = _plan(cfg)
    paths = [teacher_dir/r["filename"] for r in plan]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise ValueError(f"{len(missing)} selected teacher files are missing, first is {missing[0]}")
    output.mkdir(parents=True, exist_ok=True)
    table, _ = pn_model.load_training_table(cfg)
    cases = [table[r["index"]] for r in plan]
    table_sha = checkpoint.sha256(cfg.table_path)
    rows = np.asarray([c.inputs for c in cases])
    labels = np.asarray([r["fold"] for r in plan])
    digests = [checkpoint.sha256(path) for path in paths]
    provenance = dict(training_table_sha256=table_sha, config_sha256=checkpoint.sha256(cfg.path),
                      rows=[r["index"] for r in plan], teacher_sha256=digests)
    identity = dict(format="pn_newton_local_core_proposals_v1", parent_sha256=parent.sha256,
                    **provenance, spatial_grid_stage=cfg.core.grid_stage)
    local = output/"local_core_proposals.npz"
    frozen = [pn_signed_spin_orbit.prepare(cfg, parent, c.inputs) for c in cases]
    if local.is_file():
        with np.load(local, allow_pickle=False) as f:
            if (set(f.files) != {"readouts", "sensors", "metadata_json"}
                    or json.loads(bytes(f["metadata_json"])) != identity):
                raise ValueError("cached spatial readouts do not match the selected input and teacher identities")
            sensors = pn_model._float_array(f["sensors"], (len(cases), branch.N_SENSOR), "sensors")
            weights = pn_model._float_array(f["readouts"], (len(cases), cfg.core.size), "readouts")
    else:
        sensors, weights = [], []
        for row, c, path, base, digest in zip(plan, cases, paths, frozen, digests, strict=True):
            teacher, actual = _teacher(cfg, parent, path, c, table_sha, row["index"])
            if actual != digest:
                raise ValueError("teacher file changed during fitting")
            weight, _ = student.fit_case(cfg, c, teacher)
            weights.append(weight)
            sensors.append(branch.signature(cfg, parent, c.inputs, base))
        sensors, weights = np.asarray(sensors), np.asarray(weights)
        checkpoint._atomic_write_npz(local, dict(readouts=weights, sensors=sensors,
                                     metadata_json=np.frombuffer(checkpoint._json_bytes(identity), np.uint8)))
    provenance["local_readouts_sha256"] = checkpoint.sha256(local)
    snapshots = {}
    held = {arm: np.zeros_like(weights) for arm in branch.ARMS}
    for arm in branch.ARMS:
        head = branch.fit(arm, rows, sensors, weights)
        path = output/(arm+".npz")
        snapshots[arm] = branch.write(path, head, parent_sha=parent.sha256, provenance=provenance)
        restored, _ = branch.read(path, parent_sha=parent.sha256, size=cfg.core.size)
        np.testing.assert_array_equal(branch.readout(restored, rows, sensors), branch.readout(head, rows, sensors))
        for fold in range(4):
            omit = labels == fold
            sub = branch.fit(arm, rows[~omit], sensors[~omit], weights[~omit])
            held[arm][omit] = branch.readout(sub, rows[omit], sensors[omit])
    records = []
    for i in np.where(labels >= 0)[0]:
        teacher, _ = _teacher(cfg, parent, paths[i], cases[i], table_sha, plan[i]["index"])
        preds = {arm: out[i] for arm, out in held.items()}
        preds.update(single_query_oracle=weights[i], frozen=np.zeros(cfg.core.size))
        records.append(dict(index=plan[i]["index"], fold=int(labels[i]),
                            scores=_correction_scores(cfg, cases[i], teacher, preds, frozen[i])))
    groups = {}
    for arm in records[0]["scores"]:
        groups[arm] = {k: np.sqrt(np.mean([np.square(x["scores"][arm][k]) for x in records], axis=0)).tolist()
                       for k in ("delta_relative", "total_relative", "bare_relative")}
    atomic_json(output/"validation.json", dict(source=provenance, parent=parent.sha256,
                                               snapshots=snapshots, regions=["heavy_3M", "light_3M", "r_lt_15", "outer"],
                                               cases=records, rms=groups))
    return groups


def evaluate(cfg, parent, heads_dir, table, index, teacher_path):
    cases, meta = pn_inputs.load_table(table)
    if meta["nrpypn_revision"] != cfg.nrpypn_revision:
        raise ValueError("wrong orbit revision in development table")
    c = cases[index]
    if any(np.array_equal(row["inputs"], c.inputs) for row in _plan(cfg)):
        raise ValueError("development input is in the shared correction fit")
    teacher, digest = _teacher(cfg, parent, teacher_path, c, checkpoint.sha256(table), index)
    parent_field = pn_signed_spin_orbit.prepare(cfg, parent, c.inputs)
    preds = {"frozen": np.zeros(cfg.core.size)}
    sensors = branch.signature(cfg, parent, c.inputs, parent_field)
    defects = {}
    for arm in branch.ARMS:
        head, _ = branch.read(heads_dir/(arm+".npz"), parent_sha=parent.sha256, size=cfg.core.size)
        field = branch.prepare(cfg, parent, head, c.inputs)
        preds[arm] = branch.readout(head, c.inputs, sensors)
        report = pn_residual_audit._measure_effective(cfg, [], c, pn_residual_audit._axes(),
                                                     field.predict(pn_model.FOCI), core=parent_field,
                                                     extra_cores=field.cores[-1:])
        defects[arm] = [r["combined_over_zero"] for r in report["rows"]]
    preds["single_query_oracle"] = student.fit_case(cfg, c, teacher)[0]
    return dict(teacher_sha256=digest, inputs=c.inputs, case_index=index, table_sha256=checkpoint.sha256(table),
                scores=_correction_scores(cfg, c, teacher, preds, parent_field), independent_pde_over_zero=defects)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="action", required=True)
    plan, fit, query = [cmds.add_parser(key) for key in ("plan", "fit", "evaluate")]
    for p in (plan, fit, query):
        p.add_argument("--config", type=Path, required=True)
    for p in (fit, query):
        p.add_argument("--parent-checkpoint", type=Path, required=True)
    for p in (plan, query):
        p.add_argument("--output", type=Path, required=True)
    fit.add_argument("--teacher-dir", type=Path, required=True)
    fit.add_argument("--output-dir", type=Path, required=True)
    query.add_argument("--heads-dir", type=Path, required=True)
    query.add_argument("--pn-table", type=Path, required=True)
    query.add_argument("--case-index", type=int, required=True)
    query.add_argument("--teacher", type=Path, required=True)
    args = parser.parse_args(argv)
    cfg = pn_model.load_config(args.config)
    if args.action == "plan":
        atomic_json(args.output, _plan(cfg))
        return
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    if parent.corrections:
        raise ValueError("shared Newton branch expects the unchanged signed G23 stage-one prior")
    if args.action == "fit":
        print(train(cfg, parent, args.teacher_dir, args.output_dir), flush=True)
    else:
        atomic_json(args.output, evaluate(cfg, parent, args.heads_dir, args.pn_table, args.case_index, args.teacher))


if __name__ == "__main__":
    main()
