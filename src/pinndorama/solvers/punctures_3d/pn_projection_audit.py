"""Attribute field error on the three open GWJ-086 omissions using equation-only amplitudes."""

import argparse
from pathlib import Path
import tomllib

import numpy as np

from ...reproducibility import pn_reference
from ...reproducibility.compare import atomic_json
from ...reproducibility.twopunctures import load_tp_reference_metadata
from ..punctures_3d_multipatch import config as patch_config, jax_c06_control
from ..punctures_3d_multipatch import relative_l2_twopunctures as compare
from . import checkpoint, config, global_score, pn_campaign_score, pn_inputs, pn_model
from . import pn_native_map, pn_newton_branch, pn_score, pn_signed_spin_orbit, pn_snapshot_branch
from . import pn_snapshot_charts, pn_snapshot_patch, pn_snapshot_sensors, pn_snapshot_stream as stream


def native_field(pilot, prior):
    def rings(x, t, phi):
        return prior.rings(x, t, phi) + pilot.field(x, t, phi, prior.geometry)

    return rings


def decompose(args):
    config.enable_jax_x64()
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    net, decoder_info = pn_snapshot_patch.load(cfg, parent, args.decoder)
    stages = []
    for i in (1, 2, 3):
        directory = args.training_dir / f"stage_{i:02d}"
        path = directory / "full.npz"
        pack, meta = pn_snapshot_sensors.read(path, cfg, parent, args.decoder)
        if meta["stage_count"] != i or meta["training_count"] != 10000:
            raise ValueError("expected the three original GWJ-086 checkpoints")
        chart = pn_snapshot_charts.load(cfg, parent, args.decoder, path, directory / "chart.npz")
        stages.append((pack, chart, checkpoint.sha256(path)))

    with np.load(args.templates, allow_pickle=False) as f:
        provenance = stream.read_metadata(f)
        sample = {k: f[k] for k in stream.SAMPLES}
        sample["n"] = len(sample["weight"])
        frame = f["modes"][-1]
    with np.load(args.native_modes, allow_pickle=False) as f:
        spatial = stream.read_metadata(f)
        if (
            provenance["fold_order"] != list(stream.FOLDS)
            or provenance["parent_sha256"] != parent.sha256
            or spatial["parent_sha256"] != parent.sha256
            or provenance["config_sha256"] != checkpoint.sha256(args.config)
            or provenance["fold_sha256"][-1] != spatial["branch_sha256"]
            or spatial["branch_sha256"] != decoder_info["branch_sha256"]
            or provenance["original_manifest_sha256"] != spatial["manifest_sha256"]
        ):
            raise ValueError("physical projection, native modes and spatial decoder differ in provenance")
        raw, x, t = (f[k] for k in ("raw_modes", "xx0", "xx1"))
        maps = tuple(pn_native_map.AxisMap(**v) for v in spatial["common_coordinate_map"])
    plan = tomllib.loads(args.reference_plan.read_text())
    patch = patch_config.load(cfg.run.source_path.parent / cfg.run.global_operator.patch_config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, source in (
        ("middle60", args.middle_target),
        ("weak77_60", args.weak_target),
        ("openface8_72", args.face_target),
    ):
        (rec,) = [r for r in plan["reference"] if r["name"] == name and not r["anchor"]]
        table = args.references / rec["table"]
        case = pn_inputs.load_table(table)[0][rec["index"]]
        with np.load(source, allow_pickle=False) as f:
            target_meta = stream.read_metadata(f)
            if (
                target_meta["parent_sha256"] != parent.sha256
                or target_meta["sampling"] != "horizon"
                or target_meta["settings_sha256"] != provenance["target_settings_sha256"]
                or target_meta["steps"] != 1
                or target_meta["spatial_order"] != 4
                or target_meta["grid_shape"] != [160, 160, 40]
                or target_meta["pn_table_sha256"] != checkpoint.sha256(table)
                or not np.array_equal(target_meta["inputs"], case.inputs)
            ):
                raise ValueError("diagnostic target differs from the specified one-step mapped system")
            pilot = pn_native_map.MappedPilot(
                f, tuple(pn_native_map.AxisMap(**m) for m in target_meta["coordinate_map"])
            )
        signal, _ = pn_snapshot_branch.features(sample, pilot.modes(sample["x"], sample["t"]))
        exact = frame @ signal
        prior = pn_signed_spin_orbit.prepare(cfg, parent, case.inputs)
        readings = pn_newton_branch.signature(cfg, parent, case.inputs, prior)
        fields = {"equation_target": native_field(pilot, prior)}
        amplitudes = {}
        for key, amp, chart in [
            ("equation", exact, stages[0][1]),
            *(
                (
                    f"stage_{i:02d}",
                    np.asarray(
                        pn_snapshot_sensors.predict_amplitudes("conditioned", head, case.inputs, readings)
                    ),
                    chart,
                )
                for i, (head, chart, _) in enumerate(stages, 1)
            ),
        ]:
            amps = np.asarray(amp)
            amplitudes[key] = amps.tolist()
            mapped = pn_native_map.MappedPilot(
                dict(xx0=x, xx1=t, raw_modes=np.tensordot(amps, raw, axes=1)), maps
            )
            fields[key + "_native"] = native_field(mapped, prior)
            net_field = pn_snapshot_patch.prepare_amplitudes(cfg, parent, net, case.inputs, amps, case, prior)
            fields[key + "_chart"] = chart.prepare(net_field, amps).rings

        report = args.references / (name + ".pn_target.json")
        if checkpoint.sha256(report) != rec["report_sha256"]:
            raise ValueError("reference receipt digest changed")
        tp = load_tp_reference_metadata(
            args.references / (name + ".tp_reference.toml"), args.references / (name + ".bin")
        )
        verified = pn_reference.authenticate_target(
            tp, case, pn_table=table, report=report, expected_revision=cfg.nrpypn_revision
        )
        bare = np.asarray(verified["bare_masses"])
        focus, _ = pn_score._reference_focus(tp, bare, case.inputs[1])
        run, region = pn_inputs.case_configs(cfg.run, patch, case, bare)
        grid = pn_score.build_evaluation_grid_3d(*plan["grid"], run, plan["radius"])
        native = jax_c06_control._regional_grid(grid, run.geometry)
        truth, dreader = pn_campaign_score.reference_rings(tp.binary_path, native)
        scores = {}
        deltas = {}
        rendered = {}
        for key, rings in fields.items():
            rendered[key] = global_score._field(rings, grid.xx0_2d, grid.xx1_2d, grid.xx2_1d).ravel()
            poles = np.asarray(pn_model.FOCI)
            f = np.asarray(rings(poles[:, 0], poles[:, 1], np.zeros(1))).ravel()
            m = pn_model.bare_masses(case.targets, f, case.inputs[1])
            scores[key] = dict(
                fields=compare.regional_error_metrics(
                    rendered[key], truth, native, region.geometry, run.physics.zPunc
                ),
                **pn_score._mass_errors(m, bare, case.targets, case.inputs[1], f, focus),
            )
        pairs = [("equation_native", "equation_target"), ("equation_chart", "equation_native")]
        for i in (1, 2, 3):
            key = f"stage_{i:02d}"
            pairs.extend(
                [
                    (key + "_chart", "equation_chart"),
                    (key + "_native", "equation_native"),
                    (key + "_chart", key + "_native"),
                ]
            )
        for a, b in pairs:
            # The same TwoPunctures denominator permits comparing vector components across all controls.
            values = compare.regional_error_metrics(
                truth + (rendered[a] - rendered[b]), truth, native, region.geometry, run.physics.zPunc
            )
            deltas[f"{a}_minus_{b}"] = {region_name: val["rel_l2"] for region_name, val in values.items()}
        atomic_json(
            args.output_dir / (name + ".json"),
            dict(
                reference=name,
                inputs=case.inputs,
                scores=scores,
                relative_field_differences=deltas,
                amplitudes=amplitudes,
                parent_sha256=parent.sha256,
                template_sha256=checkpoint.sha256(args.templates),
                native_mode_sha256=checkpoint.sha256(args.native_modes),
                target_sha256=checkpoint.sha256(source),
                decoder_sha256=checkpoint.sha256(args.decoder),
                stage_head_sha256=[s[2] for s in stages],
                reference_binary_sha256=tp.binary_sha256,
                reference_receipt_sha256=rec["report_sha256"],
                grid=plan["grid"],
                reader_difference=dreader,
            ),
        )
        print(
            name,
            {
                k: [
                    v["fields"]["r_lt_15"]["rel_l2"],
                    v["fields"]["all"]["rel_l2"],
                    *v["bare_relative_errors"],
                ]
                for k, v in scores.items()
            },
            flush=True,
        )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "config",
        "parent-checkpoint",
        "decoder",
        "training-dir",
        "templates",
        "native-modes",
        "references",
        "reference-plan",
        "middle-target",
        "weak-target",
        "face-target",
        "output-dir",
    ):
        p.add_argument("--" + key, type=Path, required=True)
    decompose(p.parse_args(argv))


if __name__ == "__main__":
    main()
