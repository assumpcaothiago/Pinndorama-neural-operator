"""Refit only the residual branch on additional binaries in the frozen original POD basis."""

import argparse
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from ...reproducibility.compare import atomic_json
from . import checkpoint, pn_inputs, pn_model, pn_newton_branch, pn_newton_branch_train, pn_newton_full_train
from . import pn_newton_student as student, pn_signed_spin_orbit, pn_snapshot_branch as branch
from . import pn_snapshot_charts as charts, pn_snapshot_patch as decoder, pn_snapshot_sensors as sensors


def train_heads(inputs, readings, amplitudes):
    mu, std, basis = sensors.sensor_basis(jnp.asarray(readings))
    pack = dict(sensor_mean=mu, sensor_std=std, basis=basis)
    for arm in sensors.ARMS:
        x = sensors.design(arm, inputs, readings, mu, std, basis)
        values = sensors.fit(x, jnp.asarray(amplitudes))
        for k, v in zip(("mean", "std", "bias", "head"), values, strict=True):
            pack[arm + "_" + k] = v
    return pack


def read_batch(path, identity, count, original_count):
    with np.load(path, allow_pickle=False) as data:
        if json.loads(bytes(data["metadata_json"])) != identity:
            raise ValueError("additional physical projections use different training data")
        cross = pn_model._float_array(data["cross"], (count, original_count), "cross-Gram")
        readings = pn_model._float_array(data["sensors"], (count, 96), "additional sensors")
    return cross, readings


def prepare_inputs(cfg, parent, old_cases, extra_cases, meta, old_manifest, extra_manifest, args):
    sample = student._samples(cfg, branch.corner(old_cases, 10.0), branch.UnitRawField(), False)

    def signals(cases, manifest, path, table):
        table_hash = checkpoint.sha256(table)
        sampling = branch.sampling_settings(old_manifest)
        for i, (case, rec) in enumerate(zip(cases, manifest["cases"], strict=True)):
            if rec["index"] != i or not np.array_equal(case.inputs, rec["inputs"]):
                raise ValueError("incorrect physical metric row order")
            pilot, digest = pn_newton_branch_train._teacher(
                cfg,
                parent,
                path.parent / f"node_{i:04d}.npz",
                case,
                table_hash,
                i,
                grid_shape=old_manifest["grid_shape"],
                sampling_settings=sampling,
                settings_sha256=old_manifest["settings_sha256"],
            )
            if digest != rec["sha256"]:
                raise ValueError("equation target hash mismatch")
            yield branch.features(sample, pilot.modes(sample["x"], sample["t"]))[0]

    original = np.stack(list(signals(old_cases, old_manifest, args.original_manifest, cfg.table_path)))
    extra_signals = signals(extra_cases, extra_manifest, args.extra_manifest, args.extra_table)
    with np.load(args.original_snapshot / "metric.npz", allow_pickle=False) as data:
        np.testing.assert_allclose(original @ original.T, data["gram"], atol=1e-12, rtol=2e-11)
    cross, energy, extra_sensors = [], [], []
    for i, (case, signal) in enumerate(zip(extra_cases, extra_signals, strict=True)):
        cross.append(original @ signal)
        energy.append(signal @ signal)
        base = pn_signed_spin_orbit.prepare(cfg, parent, case.inputs)
        extra_sensors.append(pn_newton_branch.signature(cfg, parent, case.inputs, base))
        if (i + 1) % 64 == 0:
            print("projected additional cases", i + 1, flush=True)
    args.inputs.parent.mkdir(parents=True, exist_ok=True)
    digest = checkpoint._atomic_write_npz(
        args.inputs,
        dict(
            cross=np.stack(cross),
            energy=np.asarray(energy),
            sensors=np.stack(extra_sensors),
            metadata_json=np.frombuffer(checkpoint._json_bytes(meta), np.uint8),
        ),
    )
    print("verified projected training data", digest, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "train"))
    for key in (
        "config",
        "parent-checkpoint",
        "original-snapshot",
        "original-manifest",
        "extra-manifest",
        "extra-table",
        "decoder",
        "sensor-head",
        "sensor-bank",
        "inputs",
        "output-dir",
        "chart-stage",
    ):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--previous-batch", nargs=3, type=Path, metavar=("TABLE", "MANIFEST", "INPUTS"),
                   help="also fit the earlier independently projected expansion in its original order")
    args = p.parse_args(argv)
    if args.previous_batch and args.action != "train":
        p.error("prepare builds only the new projections; train may combine two batches")
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    old_cases, orbit = pn_model.load_training_table(cfg)
    extra_cases, other = pn_inputs.load_table(args.extra_table)
    if orbit != other or len(old_cases) != 283 or not len(extra_cases):
        raise ValueError("coverage comparison requires the original 283 binaries and matching orbital physics")
    old_rows = np.array([c.inputs for c in old_cases])
    extra_rows = np.array([c.inputs for c in extra_cases])
    if len(np.unique(np.vstack((old_rows, extra_rows)), axis=0)) != len(old_rows) + len(extra_rows):
        raise ValueError("duplicate physical inputs in expanded design")
    old = json.loads(args.original_manifest.read_text())
    extra = json.loads(args.extra_manifest.read_text())
    _, provenance = decoder.load(cfg, parent, args.decoder)
    _, old_head = sensors.read(args.sensor_head, cfg, parent, args.decoder)
    charts.load(cfg, parent, args.decoder, args.sensor_head, args.chart_stage)
    old_metric = args.original_snapshot / "metric.npz"
    identity = dict(
        format="pinndorama_coverage_projection_v1",
        parent_sha256=parent.sha256,
        original_manifest_sha256=checkpoint.sha256(args.original_manifest),
        extra_manifest_sha256=checkpoint.sha256(args.extra_manifest),
        config_sha256=checkpoint.sha256(cfg.path),
        original_metric_sha256=checkpoint.sha256(old_metric),
        original_table_sha256=checkpoint.sha256(cfg.table_path),
        extra_table_sha256=checkpoint.sha256(args.extra_table),
        sensor_bank_sha256=checkpoint.sha256(args.sensor_bank),
    )
    if (
        old["pn_table_sha256"] != identity["original_table_sha256"]
        or old["parent_sha256"] != parent.sha256
        or provenance["manifest_sha256"] != identity["original_manifest_sha256"]
        or old_head["sensor_bank_sha256"] != identity["sensor_bank_sha256"]
        or extra["format"] != "pinndorama_additional_mapped_cases_v1"
        or extra["parent_sha256"] != parent.sha256
        or extra["original_table_sha256"] != old["pn_table_sha256"]
        or extra["config_sha256"] != identity["config_sha256"]
        or extra["table_sha256"] != identity["extra_table_sha256"]
        or extra["target_settings_sha256"] != old["settings_sha256"]
    ):
        raise ValueError("additional target physics or frozen training sources differ")
    if args.action == "prepare":
        prepare_inputs(cfg, parent, old_cases, extra_cases, identity, old, extra, args)
        return
    cross, new_read = read_batch(args.inputs, identity, len(extra_rows), len(old_rows))
    prior = {}
    if args.previous_batch:
        table_path, manifest_path, inputs_path = args.previous_batch
        cases, previous_orbit = pn_inputs.load_table(table_path)
        previous_rows = np.asarray([c.inputs for c in cases])
        previous_manifest = json.loads(manifest_path.read_text())
        previous_identity = dict(identity, extra_table_sha256=checkpoint.sha256(table_path),
                                 extra_manifest_sha256=checkpoint.sha256(manifest_path))
        if (previous_orbit != orbit or previous_manifest["format"] != extra["format"]
                or previous_manifest["table_sha256"] != previous_identity["extra_table_sha256"]
                or any(previous_manifest[k] != extra[k] for k in ("config_sha256", "parent_sha256",
                       "target_settings_sha256", "original_table_sha256"))
                or not np.array_equal([item["inputs"] for item in previous_manifest["cases"]], previous_rows)):
            raise ValueError("earlier expansion differs from the frozen training problem")
        older_cross, older_read = read_batch(inputs_path, previous_identity, len(previous_rows), len(old_rows))
        extra_rows = np.vstack((previous_rows, extra_rows))
        if len(np.unique(np.vstack((old_rows, extra_rows)), axis=0)) != len(old_rows) + len(extra_rows):
            raise ValueError("expansion batches share physical inputs")
        cross = np.vstack((older_cross, cross))
        new_read = np.vstack((older_read, new_read))
        prior = dict(previous_inputs_sha256=checkpoint.sha256(inputs_path),
                     previous_table_sha256=previous_identity["extra_table_sha256"],
                     previous_manifest_sha256=previous_identity["extra_manifest_sha256"])
    with np.load(old_metric, allow_pickle=False) as data:
        source = json.loads(bytes(data["metadata_json"]))
        if any(provenance.get(k) != v for k, v in source.items()):
            raise ValueError("frozen decoder and physical metric do not match")
        gram, foci, base = [data[k] for k in ("gram", "foci", "baseline")]
    with np.load(args.sensor_bank, allow_pickle=False) as bank:
        old_read = pn_model._float_array(bank["sensors"], (283, 96), "original sensors")
    labels = pn_newton_full_train.labels(old_rows)
    report = {}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for fold in (0, 1, 2, 3, -1):
        name = "full" if fold < 0 else f"fold_{fold}"
        train = np.arange(283) if fold < 0 else np.flatnonzero(labels != fold)
        path = args.original_snapshot / (name + ".npz")
        if fold < 0 and checkpoint.sha256(path) != provenance["branch_sha256"]:
            raise ValueError("training latent amplitudes differ from frozen decoder")
        with np.load(path, allow_pickle=False) as pod:
            if not np.array_equal(pod["rows"], train) or json.loads(bytes(pod["metadata_json"])) != source:
                raise ValueError("frozen POD fold is incompatible")
            mix = pn_model._float_array(pod["mix"], (len(train), branch.RANK), "original modes")
        projected = gram[:, train] @ mix
        new_projected = cross[:, train] @ mix
        pack = train_heads(
            np.vstack((old_rows[train], extra_rows)),
            np.vstack((old_read[train], new_read)),
            np.vstack((projected[train], new_projected)),
        )
        if fold >= 0:
            test = np.flatnonzero(labels == fold)
            report[name] = {}
            for arm in sensors.ARMS:
                pred = sensors.predict_amplitudes(arm, pack, old_rows[test], old_read[test])
                report[name][arm] = branch.score(
                    old_rows, gram, train, test, mix, projected, np.asarray(pred), foci, base
                )
        meta = dict(
            old_head,
            **prior,
            fold=fold,
            additional_inputs_sha256=checkpoint.sha256(args.inputs),
            additional_table_sha256=identity["extra_table_sha256"],
            training_count=len(train) + len(extra_rows),
        )
        checkpoint._atomic_write_npz(
            args.output_dir / (name + ".npz"),
            dict(**pack, metadata_json=np.frombuffer(checkpoint._json_bytes(meta), np.uint8)),
        )
    new_head = args.output_dir / "full.npz"
    sensors.read(new_head, cfg, parent, args.decoder)
    with np.load(args.chart_stage, allow_pickle=False) as data:
        meta = json.loads(bytes(data["metadata_json"]))
        meta.update(
            sensor_head_sha256=checkpoint.sha256(new_head),
            frozen_spatial_stage_sha256=checkpoint.sha256(args.chart_stage),
        )
        new_chart = args.output_dir / "chart.npz"
        checkpoint._atomic_write_npz(
            new_chart,
            dict(
                **{k: data[k] for k in ("weights", "units", "radii")},
                metadata_json=np.frombuffer(checkpoint._json_bytes(meta), np.uint8),
            ),
        )
    charts.load(cfg, parent, args.decoder, new_head, new_chart)
    atomic_json(args.output_dir / "validation.json", report)
    for arm in sensors.ARMS:
        errs = np.concatenate([v[arm]["relative"] for v in report.values()])
        masses = np.concatenate([v[arm]["bare_relative"] for v in report.values()])
        print(
            arm,
            f"{len(old_rows) + len(extra_rows)}-binary design, 256 omissions RMS",
            np.sqrt(np.mean(errs**2)),
            np.sqrt(np.mean(masses**2, axis=0)),
            flush=True,
        )


if __name__ == "__main__":
    main()
