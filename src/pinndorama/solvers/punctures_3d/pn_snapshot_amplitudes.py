"""Learn a normalized additive correction to the frozen residual-conditioned POD amplitudes."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import tomllib

import jax
import jax.numpy as jnp
import numpy as np

from ...reproducibility.compare import atomic_json
from . import checkpoint, pn_model, pn_newton_branch, pn_newton_full_train, pn_signed_spin_orbit
from . import pn_snapshot_branch as branch, pn_snapshot_patch as decoder, pn_snapshot_sensors as sensors

FORMAT = "pinndorama_pod_amplitude_stage_v1"


def coordinates(inputs):
    rows = jnp.asarray(inputs)
    return jnp.stack((2 * jnp.log10(rows[..., 0]) - 1, rows[..., 4] / .9, rows[..., 7] / .9), axis=-1)


def squared_distances(query, centers):
    return jnp.sum((query[..., None, :] - centers) ** 2, axis=-1)


@jax.jit
def apply_readout(inputs, base, centers, width, weights, floor):
    features = jnp.exp(-.5 * squared_distances(coordinates(inputs), centers) / width**2)
    amplitude = jnp.maximum(jnp.linalg.norm(base, axis=-1, keepdims=True), floor)
    return base + amplitude * (features @ weights)


@dataclass(frozen=True)
class Stage:
    centers: object
    width: float
    weights: object
    floor: float

    def adjust(self, inputs, base):
        return apply_readout(inputs, base, self.centers, self.width, self.weights, self.floor)


def prepare(cfg, parent, net, heads, stage, inputs):
    row = pn_model.validate_query(cfg, inputs)
    frozen = pn_signed_spin_orbit.prepare(cfg, parent, row)
    reading = pn_newton_branch.signature(cfg, parent, row, frozen)
    base = sensors.predict_amplitudes("conditioned", heads, row, reading)
    case = pn_signed_spin_orbit.momentum_case(parent, row)
    return decoder.prepare_amplitudes(cfg, parent, net, row, stage.adjust(row, base), case, frozen)


def fit(inputs, base, targets, neighbor, ridge):
    if not 1 <= neighbor < len(inputs) or not 0 < ridge < 1:
        raise ValueError("invalid Gaussian width neighbor or kernel ridge")
    centers = coordinates(inputs)
    distances = squared_distances(centers, centers)
    width = float(jnp.sqrt(jnp.median(jnp.sort(distances, axis=1)[:, neighbor])))
    if not np.isfinite(width) or width <= 0:
        raise ValueError("training inputs must span a nonzero parameter distance")
    norms = jnp.linalg.norm(base, axis=1, keepdims=True)
    floor = max(1.e-30, 1.e-12 * float(jnp.median(norms)))
    relative_delta = (targets - base) / jnp.maximum(norms, floor)
    features = jnp.exp(-.5 * distances / width**2)
    weights = jnp.linalg.solve(features + ridge*jnp.eye(len(inputs)), relative_delta)
    return Stage(centers, width, weights, floor)


def read(path, cfg, parent, decoder_path, sensor_path):
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != {"centers", "weights", "metadata_json"} or f["metadata_json"].dtype != np.uint8:
            raise ValueError("invalid amplitude stage layout")
        info = json.loads(bytes(f["metadata_json"]))
        if (info["format"] != FORMAT or info["parent_sha256"] != parent.sha256
                or info["config_sha256"] != checkpoint.sha256(cfg.path)
                or info["decoder_sha256"] != checkpoint.sha256(decoder_path)
                or info["sensor_head_sha256"] != checkpoint.sha256(sensor_path)):
            raise ValueError("amplitude stage has a different frozen prefix")
        width, floor = info["width"], info["floor"]
        if not all(np.isfinite(a) and a > 0 for a in (width, floor)):
            raise ValueError("invalid amplitude stage scale")
        centers = pn_model._float_array(f["centers"], (283, 3), "centers")
        weights = pn_model._float_array(f["weights"], (283, branch.RANK), "weights")
    return Stage(centers, width, weights, floor)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "parent-checkpoint", "decoder", "sensor-dir", "sensor-bank", "snapshot-dir",
                "settings", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args(argv)
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    _, model = decoder.load(cfg, parent, args.decoder)
    cases, _ = pn_model.load_training_table(cfg)
    rows = np.asarray([case.inputs for case in cases])
    labels = pn_newton_full_train.labels(rows)
    full_head = args.sensor_dir / "full.npz"
    _, head_info = sensors.read(full_head, cfg, parent, args.decoder)
    if head_info["sensor_bank_sha256"] != checkpoint.sha256(args.sensor_bank):
        raise ValueError("sensor bank does not match the frozen residual branch")
    with np.load(args.sensor_bank, allow_pickle=False) as bank:
        readings = pn_model._float_array(bank["sensors"], (len(cases), 96), "sensors")
    with np.load(args.snapshot_dir / "metric.npz", allow_pickle=False) as f:
        identity = json.loads(bytes(f["metadata_json"]))
        if any(model.get(k) != v for k, v in identity.items()):
            raise ValueError("physical metric and decoder differ")
        gram = pn_model._float_array(f["gram"], (len(cases), len(cases)), "physical Gram")
        foci, baseline = [pn_model._float_array(f[k], (len(cases), 2), k) for k in ("foci", "baseline")]
    with args.settings.open("rb") as stream:
        settings = tomllib.load(stream)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for fold in (0, 1, 2, 3, -1):
        name = "full" if fold < 0 else f"fold_{fold}"
        train = np.arange(len(cases)) if fold < 0 else np.flatnonzero(labels != fold)
        mode_path = args.snapshot_dir / (name + ".npz")
        if fold < 0 and checkpoint.sha256(mode_path) != model["branch_sha256"]:
            raise ValueError("full amplitude correction targets differ from deployed modes")
        with np.load(mode_path, allow_pickle=False) as pod:
            if json.loads(bytes(pod["metadata_json"])) != identity or not np.array_equal(pod["rows"], train):
                raise ValueError("incompatible mode weights or training fold")
            mix = pn_model._float_array(pod["mix"], (len(train), branch.RANK), "POD mixing")
        head_path = args.sensor_dir / (name + ".npz")
        with np.load(head_path, allow_pickle=False) as head:
            meta = json.loads(bytes(head["metadata_json"]))
            if (dict(meta, fold=-1) != head_info or meta["fold"] != fold):
                raise ValueError("sensor fold and equation targets use different training inputs")
            base = np.asarray(sensors.predict_amplitudes("conditioned", head, rows, readings))
        projected = gram[:, train] @ mix
        stage = fit(rows[train], base[train], projected[train], settings["width_neighbor"], settings["kernel_ridge"])
        if fold >= 0:
            test = np.flatnonzero(labels == fold)
            corrected = np.asarray(stage.adjust(rows[test], base[test]))
            report[name] = {k: branch.score(rows, gram, train, test, mix, projected, coeff, foci, baseline)
                            for k, coeff in (("frozen", base[test]), ("corrected", corrected))}
            continue
        info = dict(format=FORMAT, parent_sha256=parent.sha256, config_sha256=checkpoint.sha256(cfg.path),
                    decoder_sha256=checkpoint.sha256(args.decoder), sensor_head_sha256=checkpoint.sha256(full_head),
                    settings_sha256=checkpoint.sha256(args.settings), width=stage.width, floor=stage.floor,
                    metric_sha256=checkpoint.sha256(args.snapshot_dir / "metric.npz"))
        path = args.output_dir / "checkpoint.npz"
        digest = checkpoint._atomic_write_npz(path, dict(centers=np.asarray(stage.centers),
                    weights=np.asarray(stage.weights), metadata_json=np.frombuffer(checkpoint._json_bytes(info), np.uint8)))
        loaded = read(path, cfg, parent, args.decoder, full_head)
        np.testing.assert_array_equal(loaded.adjust(rows, base), stage.adjust(rows, base))
    atomic_json(args.output_dir / "validation.json", dict(folds=report, checkpoint_sha256=digest))
    for k in ("frozen", "corrected"):
        errs = np.concatenate([v[k]["relative"] for v in report.values()])
        mass = np.concatenate([v[k]["bare_relative"] for v in report.values()])
        print(k, "omitted correction RMS", np.sqrt(np.mean(errs**2)),
              "heavy/light bare RMS", np.sqrt(np.mean(mass**2, axis=0)), flush=True)


if __name__ == "__main__":
    main()
