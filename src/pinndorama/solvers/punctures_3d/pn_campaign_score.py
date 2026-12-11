"""Score the three saved 10,000-binary forward stages on authenticated open fields and equations."""

import argparse
import json
from pathlib import Path
import tomllib

import numpy as np
from scipy.spatial import cKDTree

from ...reproducibility import pn_reference
from ...reproducibility.compare import atomic_json
from ...reproducibility.twopunctures import load_tp_reference_metadata
from ..punctures_3d_multipatch import config as patch_config, jax_c06_control
from ..punctures_3d_multipatch import relative_l2_twopunctures as reference
from . import checkpoint, config, global_score, pn_inputs, pn_model, pn_score, pn_signed_spin_orbit
from . import pn_snapshot_audit, pn_snapshot_charts, pn_snapshot_patch, pn_snapshot_sensors


def reference_rings(path, grid):
    """Separate the TPSPEC01 meridional polynomials and real azimuthal series on a ring grid."""
    header, coeff = reference.load_tpspec01_coefficients(path)
    nk, nj, ni = coeff.shape
    phi = grid.phi_1d
    basis = np.empty((len(phi), nk))
    half = nk // 2
    basis[:, 0] = .5
    basis[:, half] = .5 * np.cos(half * phi)
    for m in range(1, half):
        basis[:, m] = np.cos(m * phi)
        basis[:, half + m] = np.sin(m * phi)
    xyz = grid.cartesian.reshape(-1, len(phi), 3)[:, 0, :]
    scale = header.physics["zPunc"]
    z = xyz[:, 2] / scale
    rho = np.hypot(xyz[:, 0], xyz[:, 1]) / scale
    q = (z*z + rho*rho - 1.) / 2
    hyp = np.hypot(q, rho)
    a, b = hyp + q, hyp - q
    radial = np.where(q >= 0., a, rho*rho / np.where(b > 0., b, 1.))
    polar = np.where(q < 0., b, rho*rho / np.where(a > 0., a, 1.))
    decay = np.exp(-np.arcsinh(np.sqrt(np.maximum(0., radial))))
    delta = -4 * decay / (1 + decay)
    angle = np.arcsin(np.minimum(1., np.sqrt(np.maximum(0., polar))))
    coord = np.tan(.5 * np.where(z < 0., np.pi - angle, angle) - np.pi / 4)
    result = np.empty((len(z), len(phi)))
    for start in range(0, len(z), 512):
        sl = slice(start, start + 512)
        radial_basis = np.polynomial.chebyshev.chebvander(1 + delta[sl], ni - 1)
        polar_basis = np.polynomial.chebyshev.chebvander(coord[sl], nj - 1)
        radial_basis[:, 0] = polar_basis[:, 0] = .5
        partial = (radial_basis @ coeff.reshape(nk * nj, ni).T).reshape(-1, nk, nj)
        modes = np.einsum("bkj,bj->bk", partial, polar_basis)
        result[sl] = delta[sl, None] * (modes @ basis.T)
    flat = result.ravel()
    test = np.unique(np.r_[np.linspace(0, len(flat) - 1, 4096, dtype=int),
                           np.arange(len(phi)), len(flat) - 1 - np.arange(len(phi))])
    direct = reference.evaluate_tpspec01_cancellation_free(path, grid.cartesian[test], batch_size=512)
    np.testing.assert_allclose(flat[test], direct, atol=8e-15, rtol=2e-12)
    return flat, float(np.max(np.abs(flat[test] - direct)))


def parameter_points(cases):
    return np.asarray([c.inputs for c in cases])[:, [0, 4, 7]]


def run(args):
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    net, net_meta = pn_snapshot_patch.load(cfg, parent, args.decoder)
    original, orbit = pn_model.load_training_table(cfg)
    extra, new_orbit = pn_inputs.load_table(args.extra_table)
    if len(original) != 283 or len(extra) != 9717 or orbit != new_orbit:
        raise ValueError("expected the 10,000-binary training design and original NRPyPN convention")
    xo, xe = parameter_points(original), parameter_points(extra)
    if cKDTree(np.vstack((xo, xe))).query_pairs(1e-12):
        raise ValueError("training contains duplicated physical parameters")
    extra_tree, original_tree = cKDTree(xe), cKDTree(xo)
    with args.reference_plan.open("rb") as stream:
        plan = tomllib.load(stream)
    cases = {}
    tables = {}
    for rec in plan["reference"]:
        table = args.inputs / rec["table"]
        if table not in tables:
            table_cases, table_orbit = pn_inputs.load_table(table)
            if orbit != table_orbit or np.any(extra_tree.query(parameter_points(table_cases))[0] < 1e-12):
                raise ValueError("evaluation inputs overlap additional training rows or use a different NRPyPN revision")
            tables[table] = table_cases
        case = tables[table][rec["index"]]
        shared = original_tree.query(np.asarray(case.inputs)[[0, 4, 7]])[0] < 1e-12
        if shared != rec["anchor"]:
            raise ValueError("incorrect recorded training membership")
        cases[rec["name"]] = case
    if len(set(tuple(c.inputs) for c in cases.values())) != 6:
        raise ValueError("expected six distinct open binaries")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stages = {}
    history = {}
    previous = {}
    prior_sha = None
    target_sha = None
    extra_sha = checkpoint.sha256(args.extra_table)
    stage_directories = {f"stage_{i:02d}": args.training_dir / f"stage_{i:02d}" for i in (1, 2, 3)}
    if args.fourth_stage_dir is not None:
        stage_directories["stage_04"] = args.fourth_stage_dir
    for i, (name, directory) in enumerate(stage_directories.items(), start=1):
        head, chart = directory / "full.npz", directory / "chart.npz"
        pack, stage_meta = pn_snapshot_sensors.read(head, cfg, parent, args.decoder)
        if (stage_meta["training_count"] != 10000 or stage_meta["stage_count"] != i
                or stage_meta["extra_table_sha256"] != extra_sha
                or stage_meta["stage_parent_sha256"] != (prior_sha or stage_meta["frozen_sensor_head_sha256"])):
            raise ValueError("checkpoint training membership or cumulative stage lineage differs")
        if target_sha is not None and target_sha != stage_meta["target_sha256"]:
            raise ValueError("successive stages used different equation targets")
        target_sha = stage_meta["target_sha256"]
        prior_sha = checkpoint.sha256(head)
        spatial = pn_snapshot_charts.load(cfg, parent, args.decoder, head, chart)
        for key, old in previous.items():
            np.testing.assert_array_equal(pack[key], old)
        expected = set(range(2, i + 1))
        if {level for level in (2, 3, 4) if f"stage{level}_weights" in pack} != expected:
            raise ValueError("invalid cumulative stage head")
        if stages:
            prior_spatial = next(iter(stages.values()))[1]
            for key in ("radii", "units", "weights"):
                np.testing.assert_array_equal(getattr(spatial, key), getattr(prior_spatial, key))
        previous = pack
        stages[name] = pack, spatial
        history[name] = {"head_sha256": checkpoint.sha256(head), "chart_sha256": checkpoint.sha256(chart)}
    if args.fourth_stage_dir is not None:
        stages = {k: stages[k] for k in ("stage_03", "stage_04")}
        history = {k: history[k] for k in stages}
    from . import pn_snapshot_rank
    pairs = {}
    pair_dirs = {}
    if args.second_band_dir is not None:
        if args.fourth_stage_dir is not None:
            raise ValueError("evaluate each candidate against its trained prefix separately")
        name = "stage_03"
        directory = stage_directories[name]
        pack, spatial = stages[name]
        combined, tail, charts, hashes = pn_snapshot_rank.load_chart_pair(
            cfg, parent, net, net_meta, directory/"full.npz", directory/"chart.npz", spatial, args.second_band_dir)
        pairs["second_band"] = name, combined, tail[1], charts
        pair_dirs["second_band"] = args.second_band_dir
        stages = {name: (pack, spatial)}
        history = {name: history[name], "second_band": dict(history[name], **hashes)}
    for directory in args.composition_dir:
        name = directory.name
        pair_name = name + "_48"
        if name in history or pair_name in history:
            raise ValueError("duplicate composition name")
        record = json.loads((directory / "composition.json").read_text())
        weights = ("full.npz", "chart.npz", "second/checkpoint.npz", "second/full.npz", "second/chart.npz")
        if (record["sources"]["trained_head"] != history["stage_03"]["head_sha256"]
                or record["sources"]["trained_chart"] != history["stage_03"]["chart_sha256"]
                or set(record["weights"]) != set(weights)
                or any(checkpoint.sha256(directory / fil) != record["weights"][fil] for fil in weights)):
            raise ValueError("composition weights or training prefix mismatch")
        head, chart = directory / "full.npz", directory / "chart.npz"
        pack, stage_meta = pn_snapshot_sensors.read(head, cfg, parent, args.decoder)
        if stage_meta["target_sha256"] != target_sha or stage_meta["extra_table_sha256"] != extra_sha:
            raise ValueError("composed first head uses different equation data")
        spatial = pn_snapshot_charts.load(cfg, parent, args.decoder, head, chart)
        combined, tail, charts, hashes = pn_snapshot_rank.load_chart_pair(
            cfg, parent, net, net_meta, head, chart, spatial, directory / "second")
        stages[name] = pack, spatial
        stage_directories[name] = directory
        history[name] = dict(head_sha256=record["weights"]["full.npz"], chart_sha256=record["weights"]["chart.npz"])
        pairs[pair_name] = name, combined, tail[1], charts
        pair_dirs[pair_name] = directory / "second"
        history[pair_name] = dict(history[name], **hashes)
    if args.fidelity_dir is not None:
        from . import pn_fidelity_stage
        if args.fourth_stage_dir is None or args.composition_dir or args.second_band_dir is not None:
            raise ValueError("paired fidelity scoring requires its original fourth-stage control")
        stages = {"stage_04": stages["stage_04"]}
        history = {"stage_04": history["stage_04"]}
        for arm in pn_fidelity_stage.ARMS:
            directory = args.fidelity_dir / arm
            pack, spatial, hashes = pn_fidelity_stage.authenticate_scoring(
                cfg, parent, args.decoder, args.fourth_stage_dir, stages["stage_04"][0], directory)
            stages[arm] = pack, spatial
            stage_directories[arm] = directory
            history[arm] = hashes
    if args.focal_dir is not None:
        from . import pn_fidelity_stage, pn_focal_stage
        if args.fidelity_dir is None:
            raise ValueError("focal scoring requires the G096 high-defect control")
        baseline = "high_defect"
        selected = json.loads((args.focal_dir/"selection.json").read_text())
        if selected["high_defect_sha256"] != history[baseline]["head_sha256"]:
            raise ValueError("focal selection was made against a different control")
        stages = {baseline: stages[baseline]}
        history = {baseline: history[baseline]}
        for arm in pn_focal_stage.ARMS:
            directory = args.focal_dir / arm
            pack, spatial, hashes = pn_fidelity_stage.authenticate_scoring(
                cfg, parent, args.decoder, stage_directories[baseline], stages[baseline][0], directory, stage=6)
            stages[arm] = pack, spatial
            stage_directories[arm] = directory
            history[arm] = hashes
    patch = patch_config.load(cfg.run.source_path.parent / cfg.run.global_operator.patch_config)
    scores = {}
    for rec in plan["reference"]:
        name = rec["name"]
        report = args.inputs / (name + ".pn_target.json")
        if checkpoint.sha256(report) != rec["report_sha256"]:
            raise ValueError(f"incorrect reference receipt for {name}")
        tp = load_tp_reference_metadata(args.inputs / (name + ".tp_reference.toml"), args.inputs / (name + ".bin"))
        case = cases[name]
        verified = pn_reference.authenticate_target(tp, case, pn_table=args.inputs / rec["table"],
                    report=report, expected_revision=cfg.nrpypn_revision)
        bare = np.asarray(verified["bare_masses"])
        focus, _ = pn_score._reference_focus(tp, bare, case.inputs[1])
        run_cfg, region = pn_inputs.case_configs(cfg.run, patch, case, bare)
        predictions = {k: pn_snapshot_sensors.prepare(cfg, parent, net, pack, case.inputs, "conditioned", spatial)
                       for k, (pack, spatial) in stages.items()}
        for label, (name_first, combined, tail_head, joint_chart) in pairs.items():
            predictions[label] = pn_snapshot_rank.prepare(
                cfg, parent, combined, stages[name_first][0], tail_head, case.inputs, joint_chart)
        for dims in [plan["grid"]] + ([plan["fine_grid"]] if rec["refined_grid"] else []):
            native = pn_score.build_evaluation_grid_3d(*dims, run_cfg, plan["radius"])
            grid = jax_c06_control._regional_grid(native, run_cfg.geometry)
            truth, reader_delta = reference_rings(tp.binary_path, grid)
            record = dict(reference=name, training_anchor=rec["anchor"], inputs=case.inputs,
                          tp_binary_sha256=tp.binary_sha256, target_receipt_sha256=rec["report_sha256"],
                          grid=dims, reader_max_absolute=reader_delta, stages={})
            for stage, pn in predictions.items():
                u = global_score._field(pn.rings, native.xx0_2d, native.xx1_2d, native.xx2_1d)
                fields = reference.regional_error_metrics(u.ravel(), truth, grid, region.geometry, run_cfg.physics.zPunc)
                masses = pn_score._mass_errors(pn.masses(), bare, case.targets, case.inputs[1], pn.focus(), focus)
                if not all(np.isfinite(m["rel_l2"]) for m in fields.values()):
                    raise ValueError("incomplete regional field score")
                record["stages"][stage] = dict(fields=fields, **masses, **history[stage])
            key = name + "_" + str(dims[0])
            atomic_json(args.output_dir / (key + ".json"), record)
            scores[key] = {k: [m["fields"]["r_lt_15"]["rel_l2"], m["fields"]["all"]["rel_l2"],
                               *m["bare_relative_errors"]] for k, m in record["stages"].items()}
            print(key, scores[key], flush=True)
    for stage in stages:
        directory = stage_directories[stage]
        opts = ["--config", args.config, "--parent-checkpoint", args.parent_checkpoint,
                "--decoder", args.decoder, "--sensor-head", directory / "full.npz",
                "--chart-stage", directory / "chart.npz", "--mass-ratio-panel", args.inputs / "pn_validation96.json",
                "--spin-panel", args.inputs / "pn_spin_faces96.json", "--excluded-table", args.inputs / "pn_eval.json",
                "--output-dir", args.output_dir / stage]
        pn_snapshot_audit.main(list(map(str, opts)))
        for label, (name_first, _, _, _) in pairs.items():
            if name_first == stage:
                opts_pair = opts[:-1] + [args.output_dir / label, "--second-band-dir", pair_dirs[label]]
                pn_snapshot_audit.main(list(map(str, opts_pair)))
    atomic_json(args.output_dir / "summary.json", dict(stages=history, scores=scores,
        original_table_sha256=checkpoint.sha256(cfg.table_path), extra_table_sha256=checkpoint.sha256(args.extra_table),
        frozen_parent_sha256=parent.sha256, decoder_sha256=checkpoint.sha256(args.decoder),
        target_sha256=target_sha, reference_plan_sha256=checkpoint.sha256(args.reference_plan),
        distinct_binaries=len(xo)+len(xe)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "parent-checkpoint", "decoder", "training-dir", "inputs", "reference-plan",
                "extra-table", "output-dir"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--fourth-stage-dir", type=Path, help="score the fourth stage against the frozen third stage")
    p.add_argument("--second-band-dir", type=Path, help="score the additional 24 spatial modes against stage three")
    p.add_argument("--fidelity-dir", type=Path, help="score three matched fifth-stage fidelity fits with stage four")
    p.add_argument("--focal-dir", type=Path, help="score registered focal heads after equation-only selection")
    p.add_argument("--composition-dir", type=Path, action="append", default=[],
                   help="score both the 24- and 48-mode forward fields in an authenticated composition")
    args = p.parse_args(argv)
    config.enable_jax_x64()
    run(args)


if __name__ == "__main__":
    main()
