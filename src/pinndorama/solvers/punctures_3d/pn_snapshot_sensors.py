"""Learn a forward residual-to-field map in the shared three-patch POD decoder."""
import argparse
from functools import partial
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ...reproducibility.compare import atomic_json
from . import checkpoint, pn_model, pn_newton_branch as sensors, pn_snapshot_branch as branch
from . import pn_isolated_spin, pn_snapshot_patch, pn_signed_spin_orbit, pn_newton_full_train

ARMS = ("linear", "conditioned")
FORMAT = "pinndorama_pod_residual_readout_v1"
MULTISTAGE_FORMAT = "pinndorama_pod_local_gain_stages_v1"
CUBIC_FORMAT = "pinndorama_pod_cubic_amplitude_stage_v1"
FIDELITY_FORMAT = "pinndorama_pod_fidelity_stage_v1"
FOCAL_FORMAT = "pinndorama_pod_focal_stage_v1"


@jax.jit
def sensor_basis(readings):
    mu = jnp.mean(readings, axis=0)
    std = jnp.std(readings, axis=0)
    std = jnp.where(std > 1e-14, std, 1.)
    _, vals, vectors = jnp.linalg.svd((readings-mu)/std, full_matrices=False)
    basis = vectors[:branch.RANK].T * (jnp.sqrt(readings.shape[0])/vals[:branch.RANK])
    return mu, std, basis


@partial(jax.jit, static_argnames=("arm",))
def design(arm, rows, readings, mu, std, basis):
    z = (readings-mu)/std @ basis
    p = jnp.stack((2*jnp.log10(rows[..., 0])-1, rows[..., 4]/.9, rows[..., 7]/.9), axis=-1)
    terms = [p, z]
    if arm == "conditioned":
        terms += [z*p[..., i:i+1] for i in range(3)]
    return jnp.concatenate(terms, axis=-1)


@jax.jit
def fit(x, amplitudes):
    row_norm = jnp.linalg.norm(amplitudes, axis=1)
    w = jnp.median(row_norm)/row_norm
    mean = jnp.average(x, axis=0, weights=w*w)
    target_mean = jnp.average(amplitudes, axis=0, weights=w*w)
    # Standardization and regularization are fitted separately on the current training fold.
    std = jnp.std(x, axis=0)
    std = jnp.where(std > 1e-14, std, 1.)
    a = w[:, None]*((x-mean)/std)
    u, s, vt = jnp.linalg.svd(a, full_matrices=False)
    shrink = s/(s*s + (sensors.RIDGE*s[0])**2)
    head = (vt.T*shrink) @ (u.T @ (w[:, None]*(amplitudes-target_mean)))
    return mean, std, target_mean, head


@jax.jit
def local_gain_features(linear, centers, width):
    """Localized features of log q, signed spins and the leading eight frozen sensors."""
    delta = (linear[..., None, :3] - centers) / width
    gates = jax.nn.softmax(-.5 * jnp.sum(delta * delta, axis=-1), axis=-1)
    modes = jnp.concatenate((jnp.ones_like(linear[..., :1]), linear[..., 3:11]), axis=-1)
    return (gates[..., :, None] * modes[..., None, :]).reshape((*linear.shape[:-1], -1))


@jax.jit
def cubic_kernel(points, centers):
    distances = (jnp.sum(points * points, axis=-1, keepdims=True) + jnp.sum(centers * centers, axis=-1)
                 - 2 * points @ centers.T)
    return jnp.maximum(distances, 0.) ** 1.5


@jax.jit
def cubic_increment(points, prefix, centers, weights, affine, floor):
    """One forward pass through the cubic radial basis branch and its affine polynomial."""
    normalized = cubic_kernel(points, centers) @ weights + points @ affine[1:] + affine[0]
    scale = jnp.maximum(jnp.linalg.norm(prefix, axis=-1, keepdims=True), floor)
    return scale * normalized


def cubic_coordinates(linear, physical_rows, pack):
    points = linear[..., :3]
    if "stage4_spin_nodes" in pack:
        chi = jnp.asarray(physical_rows)[..., jnp.array([4, 7])]
        warped = pn_isolated_spin.signed_mass_deficit(chi, pack["stage4_spin_nodes"], pack["stage4_spin_coeff"])
        points = jnp.concatenate((points[..., :1], warped), axis=-1)
    return points


def focal_features(points, centers, own, parameters):
    """Cubic-stage coordinates are log q, light spin and heavy spin in that order."""
    lq, ls, lc, interaction = parameters
    q, spin = points[..., 0], points[..., own]
    dq = (q[..., None]-centers[:, 0])/lq
    ds = (spin[..., None]-centers[:, own])/ls
    kernel = jnp.exp(-.5*(dq*dq + ds*ds))
    companion = 3-own
    dc = (points[..., companion, None]-centers[:, companion])/lc
    kernel = kernel*(1.+interaction*jnp.exp(-.5*dc*dc))
    affine = jnp.stack((jnp.ones_like(q), q, spin, spin**2, q*spin, q*spin**2), axis=-1)
    return kernel, affine


def focal_values(points, pack):
    values = []
    for index, own in enumerate((2, 1)):  # Focal order is heavy, light.
        k, p = focal_features(points, pack["stage6_centers"], own, pack["stage6_kernel"])
        values.append(k @ pack["stage6_weights"][:, index] + p @ pack["stage6_polynomial"][:, index])
    return jnp.stack(values, axis=-1)


def predict_amplitudes(arm, pack, inputs, reading):
    x = design(arm, jnp.asarray(inputs), jnp.asarray(reading), pack["sensor_mean"],
               pack["sensor_std"], pack["basis"])
    mean, std, bias, head = (pack[arm+"_"+key] for key in ("mean", "std", "bias", "head"))
    amplitude = ((x-mean)/std) @ head + bias
    if arm == "conditioned":
        for level in (2, 3):
            key = f"stage{level}_"
            if key + "weights" in pack:
                extra = local_gain_features(x, pack[key + "centers"], pack[key + "width"])
                amplitude = amplitude + (extra @ pack[key + "weights"]) * pack[key + "scale"]
        for level in (4, 5):
            name = f"stage{level}_"
            if name+"weights" in pack:
                points = cubic_coordinates(x, inputs, pack)
                increment = cubic_increment(points, amplitude, pack[name+"centers"], pack[name+"weights"],
                                            pack[name+"affine"], pack[name+"floor"])
                if level == 5 and "stage6_weights" in pack:
                    defect = focal_values(points, pack) - increment @ pack["stage6_foci"]
                    increment = increment + defect @ pack["stage6_lift"].T
                amplitude = amplitude + increment
    return amplitude


def read(path, cfg, parent, patch_path, *, fold=-1):
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(bytes(f["metadata_json"]))
        if (meta["format"] not in (FORMAT, MULTISTAGE_FORMAT, CUBIC_FORMAT, FIDELITY_FORMAT, FOCAL_FORMAT)
                or meta["decoder_sha256"] != checkpoint.sha256(patch_path)
                or meta["config_sha256"] != checkpoint.sha256(cfg.path) or meta["parent_sha256"] != parent.sha256
                or meta["rank"] != branch.RANK or meta["ridge"] != sensors.RIDGE or meta["fold"] != fold
                or f["metadata_json"].dtype != np.uint8):
            raise ValueError("incompatible residual branch or three-patch decoder")
        shapes = dict(sensor_mean=(96,), sensor_std=(96,), basis=(96, branch.RANK))
        for arm in ARMS:
            n = 3+branch.RANK*(4 if arm == "conditioned" else 1)
            shapes.update({arm+"_"+k: s for k, s in dict(mean=(n,), std=(n,), bias=(branch.RANK,),
                                                          head=(n, branch.RANK)).items()})
        if meta["format"] != FORMAT:
            stages = meta["stage_count"]
            counts = {MULTISTAGE_FORMAT: (2, 3), CUBIC_FORMAT: (4,), FIDELITY_FORMAT: (5,), FOCAL_FORMAT: (6,)}
            if type(stages) != int or stages not in counts[meta["format"]]:
                raise ValueError("invalid number of saved additive branch stages")
            for level in range(2, min(stages, 3) + 1):
                count = (3 if level == 2 else 5) ** 3
                shapes.update({f"stage{level}_" + k: s for k, s in dict(
                    centers=(count, 3), width=(1,), scale=(branch.RANK,), weights=(9 * count, branch.RANK)).items()})
            if stages >= 4:
                count = meta["training_count"]
                if type(count) != int or count not in (7506, 7507, 10000):
                    raise ValueError("unexpected cubic branch training count")
                shapes.update(stage4_centers=(count, 3), stage4_weights=(count, branch.RANK),
                              stage4_affine=(4, branch.RANK), stage4_floor=(1,))
                mapping = meta.get("cubic_coordinates", "raw")
                if mapping == "isolated_mass_deficit":
                    if float(parent.isolated.spin_factor) != 1.:
                        raise ValueError("spin map requires a spin-factored isolated prior")
                    shapes.update(stage4_spin_nodes=parent.isolated.nodes.shape,
                                  stage4_spin_coeff=parent.isolated.weights[:, 0].shape)
                elif mapping != "raw":
                    raise ValueError("unknown cubic spin coordinates")
            if stages >= 5:
                count = meta["fidelity_fit_count"]
                if (count != 64 or meta["fidelity_arm"] not in ("coarse_only", "increment_only", "high_defect")
                        or fold != -1 or meta["training_count"] != 10000):
                    raise ValueError("unexpected fidelity-stage training contract")
                shapes.update(stage5_centers=(count, 3), stage5_weights=(count, branch.RANK),
                              stage5_affine=(4, branch.RANK), stage5_floor=(1,))
            if stages == 6:
                if meta["fidelity_arm"] != "high_defect" or meta["focal_arm"] not in ("own_spin","companion"):
                    raise ValueError("unexpected sixth-stage focal readout or parent")
                shapes.update(stage6_centers=(count, 3), stage6_weights=(count, 2), stage6_polynomial=(6, 2),
                              stage6_kernel=(4,), stage6_foci=(branch.RANK, 2), stage6_lift=(branch.RANK, 2))
        if set(f.files) != {*shapes, "metadata_json"}:
            raise ValueError("unexpected residual readout layout")
        pack = {k: pn_model._float_array(f[k], s, k) for k, s in shapes.items()}
        if any(np.any(pack[k] <= 0) for k in ("sensor_std", "linear_std", "conditioned_std")):
            raise ValueError("residual branch normalization must be positive")
        if any(np.any(v <= 0) for k, v in pack.items() if k.endswith(("_width", "_scale", "_floor"))):
            raise ValueError("additive branch widths and output scales must be positive")
        if "stage4_spin_nodes" in pack:
            if (not np.array_equal(pack["stage4_spin_nodes"], parent.isolated.nodes)
                    or not np.array_equal(pack["stage4_spin_coeff"], parent.isolated.weights[:, 0])):
                raise ValueError("trained cubic spin coordinates differ from the frozen isolated prior")
        if "stage6_weights" in pack:
            if (min(pack["stage6_kernel"][:3]) <= 0 or pack["stage6_kernel"][3] < 0
                    or (pack["stage6_kernel"][3] == 0) != (meta["focal_arm"] == "own_spin")
                    or not np.array_equal(pack["stage6_centers"], pack["stage5_centers"])
                    or not np.allclose(pack["stage6_lift"].T @ pack["stage6_foci"], np.eye(2), atol=1e-10, rtol=0)):
                raise ValueError("invalid focal kernel or constrained lift")
    return pack, meta


def prepare(cfg, parent, net, pack, inputs, arm, spatial_stage=None):
    row = pn_model.validate_query(cfg, inputs)
    frozen = pn_signed_spin_orbit.prepare(cfg, parent, row)
    amp = predict_amplitudes(arm, pack, row, sensors.signature(cfg, parent, row, frozen))
    case = pn_signed_spin_orbit.momentum_case(parent, row)
    prediction = pn_snapshot_patch.prepare_amplitudes(cfg, parent, net, row, amp, case, frozen)
    return prediction if spatial_stage is None else spatial_stage.prepare(prediction, amp)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "parent-checkpoint", "snapshot-dir", "decoder", "sensor-bank", "manifest", "output-dir"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--sensor-manifest", type=Path, help="original manifest when reusing prior-only sensors on a finer equation grid")
    args = p.parse_args(argv)
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    cases, _ = pn_model.load_training_table(cfg)
    rows = np.array([c.inputs for c in cases])
    folds = pn_newton_full_train.labels(rows)
    _, source = pn_snapshot_patch.load(cfg, parent, args.decoder)
    with np.load(args.snapshot_dir/"metric.npz", allow_pickle=False) as f:
        identity = json.loads(bytes(f["metadata_json"]))
        if (any(source.get(k) != v for k, v in identity.items())
                or identity["manifest_sha256"] != checkpoint.sha256(args.manifest)):
            raise ValueError("POD norm and decoder have different origins")
        gram, foci, baseline = (f[k] for k in ("gram", "foci", "baseline"))
    with np.load(args.sensor_bank, allow_pickle=False) as f:
        bank = json.loads(bytes(f["metadata_json"]))
        sensor_manifest = json.loads((args.sensor_manifest or args.manifest).read_text())
        if (sensor_manifest["parent_sha256"] != parent.sha256 or sensor_manifest["config_sha256"] != source["config_sha256"]
                or sensor_manifest["pn_table_sha256"] != source["table_sha256"]
                or len(sensor_manifest["cases"]) != len(cases)
                or any(rec["index"] != i or not np.array_equal(rec["inputs"], rows[i])
                       for i, rec in enumerate(sensor_manifest["cases"]))):
            raise ValueError("reused residual sensors require exactly the same binary inputs and parent")
        hashes = [r["sha256"] for r in sensor_manifest["cases"]]
        if (bank["format"] != "pn_newton_local_core_proposals_v1" or bank["rows"] != list(range(len(cases)))
                or bank["teacher_sha256"] != hashes or bank["parent_sha256"] != parent.sha256
                or bank["training_table_sha256"] != source["table_sha256"] or bank["config_sha256"] != source["config_sha256"]):
            raise ValueError("sensor rows and frozen fields differ from the POD training design")
        readings = pn_model._float_array(f["sensors"], (len(cases), sensors.N_SENSOR), "sensors")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for fold in (0, 1, 2, 3, -1):
        full = fold == -1
        name = "full" if full else f"fold_{fold}"
        train = np.arange(len(rows)) if full else np.flatnonzero(folds != fold)
        # Fix both the eigenvector orientation and exact mode weights to the decoder's original backend.
        path = args.snapshot_dir/(name+".npz")
        if full and checkpoint.sha256(path) != source["branch_sha256"]:
            raise ValueError("full POD modes are not those compressed into this trunk")
        with np.load(path, allow_pickle=False) as f:
            if json.loads(bytes(f["metadata_json"])) != identity or not np.array_equal(f["rows"], train):
                raise ValueError("mismatched POD train/holdout design")
            mix = pn_model._float_array(f["mix"], (len(train), branch.RANK), "mix")
        projected = gram[:, train] @ mix
        mu, std, basis = sensor_basis(jnp.asarray(readings[train]))
        pack = dict(sensor_mean=mu, sensor_std=std, basis=basis)
        report[name] = {}
        for arm in ARMS:
            x = design(arm, rows[train], readings[train], mu, std, basis)
            sub = fit(x, projected[train])
            pack.update({arm+"_"+k: v for k, v in zip(("mean", "std", "bias", "head"), sub, strict=True)})
            if not full:
                test = np.flatnonzero(folds == fold)
                pred = np.asarray(predict_amplitudes(arm, pack, rows[test], readings[test]))
                report[name][arm] = branch.score(rows, gram, train, test, mix, projected, pred, foci, baseline)
        metadata = dict(identity, format=FORMAT, decoder_sha256=checkpoint.sha256(args.decoder),
                        sensor_bank_sha256=checkpoint.sha256(args.sensor_bank), fold=fold, ridge=sensors.RIDGE)
        if args.sensor_manifest is not None:
            metadata["sensor_manifest_sha256"] = checkpoint.sha256(args.sensor_manifest)
        checkpoint._atomic_write_npz(args.output_dir/(name+".npz"), dict(**pack, metadata_json=np.frombuffer(
                                     checkpoint._json_bytes(metadata), np.uint8)))
        atomic_json(args.output_dir/"validation.json", report)
    read(args.output_dir/"full.npz", cfg, parent, args.decoder)


if __name__ == "__main__":
    main()
