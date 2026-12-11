"""Prepare and independently score interior, mass-ratio and signed-spin validation panels."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from ...reproducibility.compare import atomic_json
from . import checkpoint, pn_inputs, pn_model, pn_residual_audit, pn_wide


SEED = 150940
PER_GROUP = 32
GROUPS = ("interior", "lower_q_face", "upper_q_face")
SPIN_GROUPS = ("lower_light_spin_face", "upper_light_spin_face", "lower_heavy_spin_face", "upper_heavy_spin_face")
PANELS = {"mass-ratio": (GROUPS, PER_GROUP, SEED), "spin-faces": (SPIN_GROUPS, 24, 150942)}


def _stratified(rng, dimensions, count=PER_GROUP):
    ranks = np.column_stack([rng.permutation(count) for _ in range(dimensions)])
    return (ranks + rng.random((count, dimensions))) / count


def panel_inputs(cfg, kind="mass-ratio"):
    """Prescribed disjoint Latin hypercubes at fixed separation in log q and signed spins."""
    if cfg.wide is None:
        raise ValueError("this validation panel requires the wide aligned target-mass family")
    if kind not in PANELS:
        raise ValueError("unknown wide-family validation panel")
    _, count, seed = PANELS[kind]
    rng = np.random.Generator(np.random.PCG64(seed))
    lo, hi = cfg.wide.bounds.T
    if kind == "spin-faces":
        groups = []
        for fixed, free in ((1, 2), (2, 1)):
            for limit in (lo[fixed], hi[fixed]):
                unit = _stratified(rng, 2, count)
                face = np.empty((count, 3))
                face[:, 0] = np.exp(np.log(lo[0]) + unit[:, 0] * (np.log(hi[0]) - np.log(lo[0])))
                face[:, fixed] = limit
                face[:, free] = lo[free] + unit[:, 1] * (hi[free] - lo[free])
                groups.append(face)
        return pn_wide.expand(cfg.wide, np.vstack(groups))
    unit = _stratified(rng, 3)
    interior = lo + unit*(hi-lo)
    interior[:, 0] = np.exp(np.log(lo[0]) + unit[:, 0]*(np.log(hi[0]) - np.log(lo[0])))
    groups = [interior]
    for q in (lo[0], hi[0]):
        spins = lo[1:] + _stratified(rng, 2)*(hi[1:]-lo[1:])
        groups.append(np.column_stack((np.full(PER_GROUP, q), spins)))
    return pn_wide.expand(cfg.wide, np.vstack(groups))


def _require_disjoint(rows, other):
    for row in rows:
        same_spin_and_separation = np.all(row[1:] == other[:, 1:], axis=1)
        same_q = np.abs(row[0] - other[:, 0]) <= 4*np.spacing(row[0])
        if np.any(same_q & same_spin_and_separation):
            raise ValueError("validation parameter panel overlaps an excluded binary")


def _exclude(cfg, rows, excluded, kind="mass-ratio"):
    trained, source = pn_model.load_training_table(cfg)
    queries, query_source = pn_inputs.load_table(excluded)
    if query_source != source or source["nrpypn_revision"] != cfg.nrpypn_revision:
        raise ValueError("training and excluded table must use the same configured NRPyPN source")
    for cases in (trained, queries):
        _require_disjoint(rows, np.array([c.inputs for c in cases]))
    if kind == "spin-faces":
        _require_disjoint(rows, panel_inputs(cfg, "mass-ratio"))
    return source


def _verify_design(cfg, rows, kind="mass-ratio"):
    expected = panel_inputs(cfg, kind)
    endpoints = (expected[:, 0] == cfg.wide.q_range[0]) | (expected[:, 0] == cfg.wide.q_range[1])
    if (rows.shape != expected.shape or not np.isfinite(rows).all() or np.any(rows[:, 1:] != expected[:, 1:])
            or np.any(np.abs(rows[:, 0]-expected[:, 0]) > 4*np.spacing(expected[:, 0]))
            or np.any(rows[endpoints, 0] != expected[endpoints, 0])):
        raise ValueError("validation table differs from the prescribed independent 96-binary design")


def _summarize(rows):
    ratios = np.asarray([r["combined_over_zero"] for r in rows])
    masses = np.asarray([r["bare"] for r in rows])
    return dict(count=len(rows), residual_ratio_rms=float(np.sqrt(np.mean(ratios**2))),
                residual_ratio_median=float(np.median(ratios)), residual_ratio_p95=float(np.quantile(ratios, .95)),
                residual_ratio_worst=float(ratios.max()), worse_than_zero=int(np.count_nonzero(ratios > 1.)),
                min_conformal_factor=min(r["min_psi"] for r in rows), min_regular_field=min(r["min_u"] for r in rows),
                cases_with_negative_regular_field=sum(r["min_u"] < 0 for r in rows),
                cases_with_positive_regular_field=sum(r["min_u"] > 0 for r in rows),
                all_conformal_factors_and_masses_positive=bool(np.all(masses > 0)
                    and all(r["min_psi"] > 0 for r in rows)),
                min_bare_heavy_light=masses.min(axis=0).tolist(),
                all_mass_and_field_values_finite=bool(np.isfinite(masses).all()
                    and all(np.isfinite([r["min_u"], r["max_u"], r["min_psi"]]).all() for r in rows)))


def score(cfg, checkpoint_path, panel, excluded, kind="mass-ratio", *, sensor_branch=False, spin_orbit=False):
    if sensor_branch or spin_orbit:
        if spin_orbit:
            if getattr(cfg, "binary_prior", None) == "isolated_spin_boost_orbit":
                from . import pn_signed_spin_orbit as adapter
            else:
                from . import pn_spin_orbit as adapter
        else:
            from . import pn_sensor_branch as adapter
        stages, meta, sha = adapter.load_for_scoring(cfg,checkpoint_path)
        if meta["source_provenance"]["pn_table_sha256"] != checkpoint.sha256(cfg.table_path):
            raise ValueError("panel requires the original training design")
        measure = adapter.audit_case
    else:
        stages, meta, sha = pn_model.load(cfg, checkpoint_path, for_resume=True)
        measure = pn_residual_audit._measure
    cases, source = pn_inputs.load_table(panel)
    rows = np.array([c.inputs for c in cases])
    _verify_design(cfg, rows, kind)
    groups, per_group, seed = PANELS[kind]
    if _exclude(cfg, rows, excluded, kind) != source:
        raise ValueError("validation table does not use the same pinned source as training")
    identity = pn_residual_audit.verified_config_hashes(cfg, meta)
    case_records = []
    axes = pn_residual_audit._axes()
    start = perf_counter()
    for i, case in enumerate(cases):
        pn_model.validate_query(cfg, case.inputs)
        result = measure(cfg, stages, case, axes)
        prefix_rows = result["rows"]
        # The per-binary report retains enough detail to inspect every tail case.
        keys = ("prefix", "combined", "combined_over_zero", "interior", "robin", "min_psi",
                "min_u", "max_u", "bare", "source_check_relative")
        case_records.append({"index": i, "group": groups[i//per_group], "inputs": case.inputs,
                             "rows": [{k:r[k] for k in keys} for r in prefix_rows]})
        if (i+1) % 8 == 0:
            print(f"validated={i+1}/{len(cases)} elapsed={perf_counter()-start:.2f}s",flush=True)
    summaries = {}
    for group in (*groups, "all"):
        selected = [c for c in case_records if group == "all" or c["group"] == group]
        summaries[group] = [_summarize([c["rows"][prefix] for c in selected]) for prefix in range(len(stages)+1)]
    return {"checkpoint_sha256": sha, **identity, "pn_table_sha256": checkpoint.sha256(cfg.table_path),
            "panel_sha256": checkpoint.sha256(panel), "excluded_table_sha256": checkpoint.sha256(excluded),
            "pn_source": source, "design_seed": seed, "cases_per_group": per_group,
            "grid": pn_residual_audit.COUNTS, "offsets": pn_residual_audit.OFFSETS,
            "seconds": perf_counter()-start, "groups": summaries, "cases": case_records}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    prepare = sub.add_parser("prepare",help="Prepare independent NRPyPN momentum inputs")
    evaluate = sub.add_parser("score",help="Score every saved prefix against the nonlinear equations")
    for p in (prepare, evaluate):
        p.add_argument("--panel-type", choices=tuple(PANELS), default="mass-ratio")
        for name in ("config", "exclude-pn-table", "output"):
            p.add_argument("--"+name,type=Path,required=True)
    prepare.add_argument("--nrpypn-checkout",type=Path,required=True)
    evaluate.add_argument("--panel-table",type=Path,required=True)
    evaluate.add_argument("--checkpoint",type=Path,required=True)
    model_type = evaluate.add_mutually_exclusive_group()
    model_type.add_argument("--spin-orbit", action="store_true", help="Score a frozen spin-orbit prior and its corrections")
    model_type.add_argument("--sensor-branch",action="store_true",help="Score a residual-conditioned wide operator")
    args = parser.parse_args(argv)
    cfg = pn_model.load_config(args.config)
    if args.action == "prepare":
        rows = panel_inputs(cfg, args.panel_type)
        source = _exclude(cfg, rows, args.exclude_pn_table, args.panel_type)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as scratch:
            candidate = Path(scratch)/"panel.json"
            _, actual = pn_inputs.prepare_table(rows,args.nrpypn_checkout,candidate,expected_revision=cfg.nrpypn_revision)
            if source != actual:
                raise ValueError("prepared panel source differs from the training table")
            candidate.replace(args.output)
        print(f"Prepared {len(rows)} independent binaries in {args.output}",flush=True)
    else:
        result = score(cfg,args.checkpoint,args.panel_table,args.exclude_pn_table,args.panel_type,
                       sensor_branch=args.sensor_branch, spin_orbit=args.spin_orbit)
        atomic_json(args.output,result)
        for group, stats in result["groups"].items():
            print(group,[r["residual_ratio_rms"] for r in stats],flush=True)


if __name__ == "__main__":
    main()
