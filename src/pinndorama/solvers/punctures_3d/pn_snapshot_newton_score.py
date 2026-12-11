"""Independently reload and score the conditioned and numerically corrected POD fields."""
import argparse
import json
from pathlib import Path

import numpy as np

from ...reproducibility import pn_reference
from ...reproducibility.compare import atomic_json
from ..punctures_3d_multipatch import config as patch_config
from . import checkpoint, global_score, pn_inputs, pn_model, pn_newton_branch, pn_score
from . import pn_signed_spin_orbit, pn_snapshot_newton as newton, pn_snapshot_patch, pn_snapshot_sensors


def saved_amplitudes(path, expected, initial):
    with np.load(path, allow_pickle=False) as data:
        labels = ["rank"+str(n) for n in newton.RANKS]
        if set(data.files) != {"metadata_json", *labels} or data["metadata_json"].dtype != np.uint8:
            raise ValueError("unexpected saved amplitude layout")
        meta = json.loads(bytes(data["metadata_json"]))
        if any(meta.get(k) != val for k, val in expected.items()):
            raise ValueError("saved amplitudes do not match the frozen network and PN query")
        output = {"forward": initial}
        for label in labels:
            history = meta["arms"][label]["history"]
            accepted = [r for r in history[1:] if r["fraction"] is not None]
            if len(history) not in (2, 3) or len(accepted) > 2:
                raise ValueError("invalid correction history")
            value = pn_model._float_array(data[label], (1+len(accepted), len(initial)), "saved POD amplitudes")
            np.testing.assert_allclose(initial, value[0], rtol=1e-13, atol=1e-16)
            for stage, row in enumerate(value[1:], start=1):
                output[f"{label}_step{stage}"] = row
    return output


def score(args):
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    net, _ = pn_snapshot_patch.load(cfg, parent, args.decoder)
    head, _ = pn_snapshot_sensors.read(args.sensor_head, cfg, parent, args.decoder)
    case = pn_inputs.load_table(args.pn_table)[0][args.case_index]
    frozen = pn_signed_spin_orbit.prepare(cfg, parent, case.inputs)
    initial = np.asarray(pn_snapshot_sensors.predict_amplitudes(
        "conditioned", head, case.inputs, pn_newton_branch.signature(cfg, parent, case.inputs, frozen)))
    identity = dict(format=newton.FORMAT, config_sha256=checkpoint.sha256(cfg.path),
                    parent_sha256=parent.sha256, decoder_sha256=checkpoint.sha256(args.decoder),
                    sensor_head_sha256=checkpoint.sha256(args.sensor_head), pn_table_sha256=checkpoint.sha256(args.pn_table),
                    case_index=args.case_index, inputs=list(case.inputs), grid_stage=cfg.core.grid_stage, settings_sha256=checkpoint.sha256(args.settings))
    updates = saved_amplitudes(args.amplitudes, identity, initial)
    tp = pn_score.load_tp_reference_metadata(args.tp_reference_config, args.tp_binary)
    report = pn_reference.authenticate_target(tp, case, pn_table=args.pn_table, report=args.reference_report,
                                              expected_revision=cfg.nrpypn_revision)
    bare = np.asarray(report["bare_masses"])
    foci, _ = pn_score._reference_focus(tp, bare, case.inputs[1])
    patch = patch_config.load(cfg.run.source_path.parent/cfg.run.global_operator.patch_config)
    run, region = pn_inputs.case_configs(cfg.run, patch, case, bare)
    native = pn_score.build_evaluation_grid_3d(256, 256, 64, run, 1e6)
    grid = pn_score.jax_c06_control._regional_grid(native, run.geometry)
    truth = pn_score.comparison.evaluate_tpspec01_cancellation_free(tp.binary_path, grid.cartesian, batch_size=2048)
    sampled, points = pn_score._point_samples(native)
    rows = {}
    for label, amp in updates.items():
        pred = pn_snapshot_patch.prepare_amplitudes(cfg, parent, net, case.inputs, amp, case, frozen)
        field = global_score._field(pred.rings, native.xx0_2d, native.xx1_2d, native.xx2_1d)
        probe, masses = [np.asarray(x) for x in pred.predict(points)]
        difference = pn_score._check_points(field, sampled, probe)
        fields = pn_score.comparison.regional_error_metrics(field.ravel(), truth, grid, region.geometry, run.physics.zPunc)
        mass = pn_score._mass_errors(masses, bare, case.targets, case.inputs[1], probe[-2:], foci)
        model_region = pn_inputs.case_configs(cfg.run, patch, case, masses)[1]
        rows[label] = dict(**mass, field_errors=fields, flux=pn_score._flux(run.geometry, model_region, pred.rings),
                           pointwise_ring_max_abs=difference)
    return dict(identity=identity, amplitudes_sha256=checkpoint.sha256(args.amplitudes), tp_sha256=tp.binary_sha256,
                grid=[256, 256, 64], radius=1e6, rows=rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("settings", "config", "parent-checkpoint", "decoder", "sensor-head", "pn-table", "amplitudes", "tp-binary",
                "tp-reference-config", "reference-report", "output"):
        p.add_argument("--"+key, required=True, type=Path)
    p.add_argument("--case-index", type=int, required=True)
    args = p.parse_args(argv)
    atomic_json(args.output, score(args))


if __name__ == "__main__":
    main()
