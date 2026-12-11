"""Cross-validate the conditioned correction head as the number of training binaries changes."""

import argparse
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from ...reproducibility.compare import atomic_json
from . import checkpoint, config, pn_model, pn_native_map, pn_newton_full_train
from . import pn_snapshot_branch as branch, pn_snapshot_sensors as sensors


def strata(rows):
    qbin = np.digitize(np.log10(rows[:, 0]), [1 / 3, 2 / 3])
    sbin = np.digitize(np.max(np.abs(rows[:, [4, 7]]), axis=1), [.3, .7])
    return 3 * qbin + sbin


def nested_order(rows, train, anchors):
    """Balance each prefix proportionally by stratum, then maximize parameter-space separation."""
    xyz = np.column_stack((np.log10(rows[:, 0]), (rows[:, [4, 7]] + .9) / 1.8))
    dist2 = np.sum((xyz[:, None] - xyz) ** 2, axis=-1)
    nearest = dist2[:, anchors].min(axis=1)
    remaining = np.zeros(len(rows), dtype=bool)
    remaining[train] = True
    remaining[anchors] = False
    groups = strata(rows)
    totals = np.bincount(groups[remaining], minlength=9)
    count = np.zeros(9, dtype=int)
    order = []
    for size in range(1, totals.sum() + 1):
        deficit = size * totals - count * totals.sum()
        group = np.argmax(np.where(count < totals, deficit, -np.inf))
        choices = np.flatnonzero(remaining & (groups == group))
        index = choices[np.argmax(nearest[choices])]
        order.append(index)
        remaining[index] = False
        count[group] += 1
        nearest = np.minimum(nearest, dist2[index])
    return np.asarray(order)


def field_gram(gram, foci, manifest, directory):
    """Remove the focal and outer-monopole terms from the fitted correction norm for scoring."""
    mu, weights = np.polynomial.legendre.leggauss(32)
    outer = []
    for row in manifest["cases"]:
        path = directory / f"node_{row['index']:04d}.npz"
        if checkpoint.sha256(path) != row["sha256"]:
            raise ValueError(f"equation target changed at {path.name}")
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(bytes(archive["metadata_json"]))
            pilot = pn_native_map.MappedPilot(archive, tuple(
                pn_native_map.AxisMap(**m) for m in meta["coordinate_map"]))
            raw = pilot.modes(np.ones_like(mu), np.arccos(mu))[:, 0]
        outer.append(.5 * weights @ raw)
    return gram - foci @ foci.T - np.outer(outer, outer)


def fold_scores(rows, gram, spatial, foci, baseline, readings, train, test):
    # Restrict the covariance, residual PCA and branch readout before scoring the test rows.
    g = gram[np.ix_(train, train)]
    mix, target = branch.pod(g, np.arange(len(train)))
    mu, std, basis = sensors.sensor_basis(jnp.asarray(readings[train]))
    design = sensors.design("conditioned", rows[train], readings[train], mu, std, basis)
    fields = sensors.fit(design, target)
    pack = dict(sensor_mean=mu, sensor_std=std, basis=basis)
    for k, v in zip(("mean", "std", "bias", "head"), fields, strict=True):
        pack["conditioned_" + k] = v
    pred = np.asarray(sensors.predict_amplitudes("conditioned", pack, rows[test], readings[test]))
    out = branch.score(rows, gram, train, test, mix, gram[:, train] @ mix, pred, foci, baseline)
    applied = pred @ mix.T
    norm2 = np.diag(spatial)[test]
    cross = np.einsum("ij,ij->i", applied, spatial[np.ix_(test, train)])
    pred2 = np.einsum("ij,ij->i", applied @ spatial[np.ix_(train, train)], applied)
    out["field_only_relative"] = np.sqrt(np.maximum(0., (norm2 + pred2 - 2 * cross) / norm2)).tolist()
    return dict(train=train.tolist(), **out)


METRICS = ("relative", "field_only_relative", "projection_relative", "focal_abs", "bare_relative")


def summarize(records):
    values = {key: np.concatenate([np.asarray(record[key]) for record in records]) for key in METRICS}
    return {key: np.sqrt(np.mean(data ** 2, axis=0)).tolist() for key, data in values.items()}


def run(cfg, metric_path, manifest_path, sensor_path, sensor_manifest_path, output_dir):
    cases, _ = pn_model.load_training_table(cfg)
    rows = np.asarray([case.inputs for case in cases])
    labels = pn_newton_full_train.labels(rows)
    manifest = json.loads(manifest_path.read_text())
    sensor_manifest = json.loads(sensor_manifest_path.read_text())
    with np.load(metric_path, allow_pickle=False) as f:
        gram, foci, baseline = (f[k] for k in ("gram", "foci", "baseline"))
        source = json.loads(bytes(f["metadata_json"]))
    with np.load(sensor_path, allow_pickle=False) as f:
        readings = pn_model._float_array(f["sensors"], (len(rows), 96), "residual sensors")
        bank = json.loads(bytes(f["metadata_json"]))
    table_sha, config_sha = checkpoint.sha256(cfg.table_path), checkpoint.sha256(cfg.path)
    for data in (manifest, sensor_manifest):
        if (data["pn_table_sha256"] != table_sha or data["config_sha256"] != config_sha
                or data["parent_sha256"] != source["parent_sha256"] or len(data["cases"]) != len(rows)
                or any(r["index"] != i or not np.array_equal(r["inputs"], rows[i])
                       for i, r in enumerate(data["cases"]))):
            raise ValueError("source manifest differs from the frozen design")
    if (source["manifest_sha256"] != checkpoint.sha256(manifest_path) or source["rank"] != branch.RANK
            or source["table_sha256"] != table_sha or source["config_sha256"] != config_sha
            or bank["teacher_sha256"] != [r["sha256"] for r in sensor_manifest["cases"]]
            or bank["parent_sha256"] != source["parent_sha256"] or bank["rows"] != list(range(len(rows)))
            or bank["config_sha256"] != config_sha or bank["training_table_sha256"] != table_sha
            or bank["format"] != "pn_newton_local_core_proposals_v1"):
        raise ValueError("metric, sensor bank and mapped equation targets are incompatible")
    output_dir.mkdir(parents=True, exist_ok=True)
    spatial = field_gram(gram, foci, manifest, manifest_path.parent)
    anchors = np.flatnonzero(labels < 0)
    sizes = (48, 96, 192)
    folds = {n: [] for n in sizes}
    for k in range(4):
        test = np.flatnonzero(labels == k)
        order = nested_order(rows, np.flatnonzero(labels != k), anchors)
        if len(order) != sizes[-1] or len(anchors) != 27 or len(test) != 64:
            raise ValueError("unexpected anchor or validation membership")
        for size in sizes:
            train = np.sort(np.r_[anchors, order[:size]])
            folds[size].append(fold_scores(rows, gram, spatial, foci, baseline, readings, train, test))
    summary = {n: summarize(records) for n, records in folds.items()}
    for n in sizes:
        print(n + len(anchors), summary[n], flush=True)
    receipt = dict(sizes=list(sizes), fixed_anchors=anchors.tolist(), summary=summary, folds=folds,
                   source=source, metric_sha256=checkpoint.sha256(metric_path),
                   sensor_bank_sha256=checkpoint.sha256(sensor_path),
                   sensor_manifest_sha256=checkpoint.sha256(sensor_manifest_path))
    atomic_json(output_dir / "learning_curve.json", receipt)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "metric", "manifest", "sensor-bank", "sensor-manifest", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args(argv)
    config.enable_jax_x64()
    run(pn_model.load_config(args.config), args.metric, args.manifest, args.sensor_bank,
        args.sensor_manifest, args.output_dir)


if __name__ == "__main__":
    main()
