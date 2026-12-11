"""Fit a shared readout on a registered 59- or 283-case design, then score its four omission folds."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ...reproducibility.compare import atomic_json
from . import checkpoint, pn_inputs, pn_model, pn_newton_branch as branch
from . import pn_newton_local_branch as local, pn_newton_branch_projection as projection, pn_newton_branch_train as old, pn_signed_spin_orbit


def case_metrics(cfg, case, base, weight, row, parent, cache_dir, include_pde):
    """Cache each equation/field metric against its teacher, readout and signed parent."""
    identity = hashlib.sha256(b"full_teacher_64phi_v1" + weight.tobytes()
                              + row["teacher_sha256"].encode() + parent.sha256.encode()).hexdigest()
    path = cache_dir/(identity + ".npz")
    if not path.exists():
        teacher, digest = old._teacher(cfg, parent,
                                      Path(row["teacher_path"]), case, row["pn_table_sha256"], row["index"])
        if digest != row["teacher_sha256"]:
            raise ValueError("teacher changed during field metric construction")
        gram = projection.metric(cfg, case, teacher, weight, base)
        checkpoint._atomic_write_npz(path, {"gram": gram})
    with np.load(path, allow_pickle=False) as data:
        field = pn_model._float_array(data["gram"], (7, cfg.core.size, cfg.core.size), "quadratic forms")
    if not include_pde:
        return field, None, None
    from . import pn_newton_equation_metric
    path = cache_dir/("pde_v1_" + identity + ".npz")
    if not path.exists():
        matrix, gradient, norm = pn_newton_equation_metric.metric(cfg, case, base)
        checkpoint._atomic_write_npz(path, {"gram": matrix, "gradient": gradient, "parent_norm": norm})
    with np.load(path, allow_pickle=False) as data:
        hessian = pn_model._float_array(data["gram"], (cfg.core.size, cfg.core.size), "equation metric")
        grad = pn_model._float_array(data["gradient"], (cfg.core.size,), "equation gradient")
    return field, hessian, grad


def run(args):
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    if parent.corrections:
        raise ValueError("the comparison requires the signed G23 first stage")
    lookup = {checkpoint.sha256(p): pn_inputs.load_table(p)[0] for p in args.table}
    plan = json.loads(args.plan.read_text())
    rows = np.asarray([r["inputs"] for r in plan]); folds = np.array([r["fold"] for r in plan])
    ncase = len(plan)
    if (ncase not in (59, 283) or len(np.unique(rows, axis=0)) != ncase or np.any(folds[:27]!=-1)
            or set(folds[27:]) != {0,1,2,3}):
        raise ValueError("invalid correction comparison design")
    original = old._plan(cfg)
    if ncase == 283:
        from .pn_newton_full_train import plan_rows
        registered = plan_rows(cfg)
        if any(any(row[key] != exp[key] for key in ("index", "fold", "pn_table_sha256", "input_sha256"))
               or not np.array_equal(row["inputs"], exp["inputs"])
               for row, exp in zip(plan, registered, strict=True)):
            raise ValueError("the broad correction plan differs from its authenticated training rows or fixed folds")
    with np.load(args.local_readouts, allow_pickle=False) as f:
        weights = pn_model._float_array(f["readouts"], (ncase, cfg.core.size), "spatial readouts")
        sensors = pn_model._float_array(f["sensors"], (ncase, branch.N_SENSOR), "residual sensors")
        note = json.loads(bytes(f["metadata_json"]))
    if (note.get("parent_sha256") != parent.sha256 or note.get("config_sha256") != checkpoint.sha256(cfg.path)
            or note.get("spatial_grid_stage") != cfg.core.grid_stage
            or note.get("teacher_sha256") != [r["teacher_sha256"] for r in plan]
            or note.get("rows") != [r["index"] for r in plan]):
        raise ValueError("local readouts do not match the fixed parent, spatial fit and teacher ordering")
    if ncase == 283 and (note.get("training_table_sha256") != checkpoint.sha256(cfg.table_path)
                         or note.get("input_sha256") != [r["input_sha256"] for r in plan]):
        raise ValueError("broad readouts do not identify the complete original PN design")

    def load_teacher(row, case):
        pilot, digest = old._teacher(cfg, parent, Path(row["teacher_path"]), case, row["pn_table_sha256"], row["index"])
        if row["teacher_sha256"] != digest:
            raise ValueError("teacher bytes differ from the comparison plan")
        return pilot

    cases = [lookup[r["pn_table_sha256"]][r["index"]] for r in plan]
    for row, case in zip(plan, cases, strict=True):
        if not np.array_equal(case.inputs, row["inputs"]) or checkpoint.sha256(Path(row["teacher_path"])) != row["teacher_sha256"]:
            raise ValueError("incorrect PN input or changed teacher in projection plan")
    bases = [pn_signed_spin_orbit.prepare(cfg, parent, c.inputs) for c in cases]
    for i, (c, base) in enumerate(zip(cases, bases, strict=True)):
        np.testing.assert_allclose(sensors[i], branch.signature(cfg,parent,c.inputs,base), rtol=1e-11, atol=1e-13)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics = []
    include_pde = args.objective == "physical_pde"
    pde_grams, pde_gradients = [], []
    if args.objective in ("physical", "physical_pde"):
        args.metric_cache.mkdir(parents=True, exist_ok=True)
        for i, row in enumerate(plan):
            gram, hessian, grad = case_metrics(cfg, cases[i], bases[i], weights[i], row, parent,
                                               args.metric_cache, include_pde)
            metrics.append(gram)
            if include_pde:
                pde_grams.append(hessian)
                pde_gradients.append(grad)
        metrics = np.asarray(metrics)

    def fit(mask):
        if args.objective in ("physical", "physical_pde"):
            tangent = (np.asarray(pde_grams)[mask], np.asarray(pde_gradients)[mask]) if include_pde else None
            return projection.fit(rows[mask], sensors[mask], weights[mask], metrics[mask], pde_tangent=tangent)
        if args.objective == "local":
            fitted = local.fit(rows[mask], weights[mask])
            return fitted, dict(bandwidth=fitted.bandwidth)
        return branch.fit("residual_pca", rows[mask], sensors[mask], weights[mask]), {}
    all_rows = np.ones(ncase, bool)
    complete, diagnostics = fit(all_rows)
    pre = dict(objective=args.objective, rows=[r["index"] for r in plan], input_rows=rows.tolist(),
               teacher_sha256=[r["teacher_sha256"] for r in plan], plan_sha256=checkpoint.sha256(args.plan),
               local_readouts_sha256=checkpoint.sha256(args.local_readouts))
    adapter = local if args.objective == "local" else branch
    name = local.NAME if args.objective == "local" else "residual_pca"
    digest = adapter.write(args.output_dir/(name+".npz"), complete, parent_sha=parent.sha256, provenance=pre)
    records, fold_diag = [], []
    for k in range(4):
        test = folds == k
        sub, diag = fit(~test)
        fold_diag.append(diag)
        for i in np.where(test)[0]:
            update = adapter.readout(sub,rows[i],sensors[i])
            pred = dict(shared=update,frozen=np.zeros_like(update),single_query_oracle=weights[i])
            scores = old._correction_scores(cfg,cases[i],load_teacher(plan[i], cases[i]),pred,bases[i])
            records.append(dict(index=plan[i]["index"],inputs=rows[i].tolist(),fold=k,scores=scores))
    def aggregate(selection):
        return {name:{key:np.sqrt(np.mean([np.square(r["scores"][name][key]) for r in selection],axis=0)).tolist()
                       for key in ("delta_relative","total_relative","bare_relative")} for name in records[0]["scores"]}
    common = {tuple(r["inputs"]) for r in original[27:43]}
    result = dict(provenance=pre, parent=parent.sha256, sha256=digest, cases=records,rms=aggregate(records),
                  common16=aggregate([r for r in records if tuple(r["inputs"]) in common]),fit=diagnostics,folds=fold_diag)
    if ncase == 283:
        shared_indices = {r["index"] for r in original[27:]}
        result["common32"] = aggregate([r for r in records if r["index"] in shared_indices])
        bins = {"weak": [], "intermediate": [], "high": []}
        for r in records:
            spin = max(abs(r["inputs"][4]), abs(r["inputs"][7]))
            bins["weak" if spin <= .3 else "intermediate" if spin < .7 else "high"].append(r)
        result["by_spin"] = {k: dict(count=len(rs), rms=aggregate(rs)) for k, rs in bins.items()}
    if args.baseline_cv is not None:
        baseline=json.loads(args.baseline_cv.read_text());original=baseline["rms"]["residual_pca"]
        result["use_physical"],result["selection"]=projection.better_objective(result["rms"]["shared"],original,baseline["rms"]["frozen"])
    atomic_json(args.output_dir/"validation.json",result)
    return result["rms"]


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("config","parent-checkpoint","plan","local-readouts","metric-cache","output-dir"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--table",type=Path,nargs="+",required=True)
    parser.add_argument("--objective",choices=("raw","physical","physical_pde","local"),required=True)
    parser.add_argument("--baseline-cv",type=Path)
    print(run(parser.parse_args(argv)),flush=True)


if __name__=="__main__":
    main()
