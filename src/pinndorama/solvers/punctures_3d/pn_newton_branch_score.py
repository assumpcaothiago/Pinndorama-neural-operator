"""Score fixed shared Newton readouts and their frozen parent on one open TwoPunctures binary."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from ...reproducibility import pn_reference
from ...reproducibility.compare import atomic_json
from ..punctures_3d_multipatch import config as patch_config
from . import pn_newton_local_branch as local
from . import checkpoint, global_score, pn_inputs, pn_model, pn_newton_branch, pn_score, pn_signed_spin_orbit


def score(args):
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    case = pn_inputs.load_table(args.pn_table)[0][args.case_index]
    tp = pn_score.load_tp_reference_metadata(args.tp_reference_config, args.tp_binary)
    ref = pn_reference.authenticate_target(tp, case, pn_table=args.pn_table, report=args.reference_report,
                                           expected_revision=cfg.nrpypn_revision)
    bare = np.asarray(ref["bare_masses"])
    tp_focus, _ = pn_score._reference_focus(tp, bare, case.inputs[1])
    patch = patch_config.load(cfg.run.source_path.parent/cfg.run.global_operator.patch_config)
    run, region = pn_inputs.case_configs(cfg.run, patch, case, bare)
    native = pn_score.build_evaluation_grid_3d(256, 256, 64, run, 1e6)
    grid = pn_score.jax_c06_control._regional_grid(native, run.geometry)
    truth = pn_score.comparison.evaluate_tpspec01_cancellation_free(tp.binary_path, grid.cartesian, batch_size=2048)
    sampled, points = pn_score._point_samples(native)
    probes = {}
    for arm in ("frozen", *(getattr(args, "arms", None) or pn_newton_branch.ARMS)):
        head = None
        adapter = local if arm == local.NAME else pn_newton_branch
        if arm != "frozen":
            path = args.heads_dir/(arm+".npz")
            head, meta = adapter.read(path, parent_sha=parent.sha256, size=cfg.core.size)
            provenance = meta["provenance"]
            training = provenance.get("input_rows")
            if training is None:
                train_rows = pn_model.load_training_table(cfg)[0]
                training = [train_rows[i].inputs for i in provenance["rows"]]
            if any(np.array_equal(row, case.inputs) for row in training):
                raise ValueError("development case is a shared branch training input")
        def prepare():
            if head is None:
                return pn_signed_spin_orbit.prepare(cfg, parent, case.inputs)
            return adapter.prepare(cfg, parent, head, case.inputs)
        prepared = prepare()
        field = global_score._field(prepared.rings, native.xx0_2d, native.xx1_2d, native.xx2_1d)
        probe, masses = [np.asarray(v) for v in prepared.predict(points)]
        discrepancy = pn_score._check_points(field, sampled, probe)
        value = pn_score._mass_errors(masses, bare, case.targets, case.inputs[1], probe[-2:], tp_focus)
        metrics = pn_score.comparison.regional_error_metrics(field.ravel(), truth, grid, region.geometry, run.physics.zPunc)
        model_region = pn_inputs.case_configs(cfg.run, patch, case, masses)[1]
        start = perf_counter()
        warm = prepare()
        v, m = [np.asarray(a) for a in warm.predict(points)]
        elapsed = perf_counter()-start
        np.testing.assert_allclose(v, probe, rtol=0, atol=1e-14)
        np.testing.assert_allclose(m, masses, rtol=0, atol=1e-14)
        probes[arm] = dict(**value, field_errors=metrics, flux=pn_score._flux(run.geometry, model_region, prepared.rings),
                           query_points_and_masses_seconds=elapsed, warm_point_count=len(points),
                           pointwise_ring_max_abs=discrepancy, sha256=parent.sha256 if head is None else checkpoint.sha256(path))
    return dict(case_index=args.case_index, case_inputs=list(case.inputs), tp_sha256=tp.binary_sha256,
                pn_table_sha256=checkpoint.sha256(args.pn_table), grid=[256, 256, 64], radius=1e6,
                parent_sha256=parent.sha256, arms=probes)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "parent-checkpoint", "heads-dir", "pn-table", "tp-binary",
                "tp-reference-config", "reference-report", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=(*pn_newton_branch.ARMS, local.NAME))
    parser.add_argument("--case-index", type=int, required=True)
    args = parser.parse_args(argv)
    atomic_json(args.output, score(args))


if __name__ == "__main__":
    main()
