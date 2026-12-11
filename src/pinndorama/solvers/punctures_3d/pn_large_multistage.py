"""Train and cross-validate three cumulative float64 branch stages on 10,000 binaries."""

import argparse
import json
from pathlib import Path
from time import monotonic
import tomllib

import jax
import jax.numpy as jnp
import numpy as np

from ...reproducibility.compare import atomic_json
from . import checkpoint, config, pn_inputs, pn_model, pn_signed_spin_orbit
from . import pn_newton_full_train, pn_snapshot_coverage, pn_snapshot_charts as charts
from . import pn_snapshot_patch as decoder, pn_snapshot_sensors as sensors


@jax.jit
def fit_increment(features, target, prediction, ridge):
    """Scale each remaining mode to unit RMS and weight cases by original correction size."""
    weights = 1 / jnp.maximum(jnp.linalg.norm(target, axis=1), 1e-30)
    weights = weights / jnp.sqrt(jnp.mean(weights**2))
    residual = target - prediction
    rms = jnp.sqrt(jnp.mean((weights[:, None] * residual) ** 2, axis=0))
    scale = jnp.where(rms > 0, rms, 1.0)
    x = weights[:, None] * features
    norm = jnp.sqrt(jnp.mean(x * x, axis=0))
    norm = jnp.where(norm > 1.0e-14, norm, 1.0)
    x = x / norm
    gram = x.T @ x
    reg = ridge**2 * jnp.trace(gram)
    coefficients = jnp.linalg.solve(
        gram + reg * jnp.eye(gram.shape[0]), x.T @ (weights[:, None] * residual / scale)
    )
    return coefficients / norm[:, None], scale


def add_stage(pack, rows, readings, target, level, settings):
    axis_size = settings["centers_per_axis"][level - 2]
    axis = np.linspace(-1.0, 1.0, axis_size)
    centers = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape((-1, 3))
    width = np.array([2 * settings["width_in_grid_spacings"] / (axis_size - 1)])
    linear = sensors.design("linear", rows, readings, pack["sensor_mean"], pack["sensor_std"], pack["basis"])
    features = sensors.local_gain_features(linear, centers, width)
    before = sensors.predict_amplitudes("conditioned", pack, rows, readings)
    weights, scale = fit_increment(features, target, before, settings["ridge"])
    return {
        **pack,
        **{
            f"stage{level}_" + k: v
            for k, v in dict(centers=centers, width=width, weights=weights, scale=scale).items()
        },
    }


@jax.jit
def fit_cubic(centers, normalized_delta, ridge):
    """A conditionally positive cubic radial kernel with affine reproduction in three dimensions."""
    count = len(centers)
    kernel = sensors.cubic_kernel(centers, centers)
    kernel = kernel.at[jnp.diag_indices(count)].set(ridge)
    polynomial = jnp.column_stack((jnp.ones(count), centers))
    system = jnp.block([[kernel, polynomial], [polynomial.T, jnp.zeros((4, 4))]])
    target = jnp.vstack((normalized_delta, jnp.zeros((4, normalized_delta.shape[1]))))
    solution = jnp.linalg.solve(system, target)
    relative_defect = jnp.linalg.norm(system @ solution - target) / jnp.maximum(jnp.linalg.norm(target), 1.e-30)
    return solution[:-4], solution[-4:], relative_defect


def add_cubic_stage(pack, rows, readings, target, settings, isolated_kernel=None):
    linear = sensors.design("linear", rows, readings, pack["sensor_mean"], pack["sensor_std"], pack["basis"])
    prefix = sensors.predict_amplitudes("conditioned", pack, rows, readings)
    mapping = settings.get("coordinates", "raw")
    if mapping == "isolated_mass_deficit":
        if isolated_kernel is None or float(isolated_kernel.spin_factor) != 1.:
            raise ValueError("isolated mass coordinates require the fixed spin-factored kernel")
        pack = dict(pack, stage4_spin_nodes=isolated_kernel.nodes, stage4_spin_coeff=isolated_kernel.weights[:,0])
    centers = sensors.cubic_coordinates(linear, rows, pack)
    norms = jnp.linalg.norm(prefix, axis=1, keepdims=True)
    floor = jnp.maximum(1.e-30, jnp.median(norms) * settings["amplitude_floor_fraction"]).reshape(1)
    correction = (target-prefix) / jnp.maximum(norms, floor)
    # Parameter box volume is eight after the transform to [-1,1]^3.
    ridge = (8. / len(rows)) * settings["ridge_in_spacing_cubes"]
    weights, affine, defect = fit_cubic(centers, correction, ridge)
    defect = float(defect)
    if not np.isfinite(defect) or defect > 2.e-7:
        raise ValueError(f"cubic system exceeds the normalized training-defect tolerance: {defect}")
    return dict(pack, stage4_centers=centers, stage4_weights=weights,
                stage4_affine=affine, stage4_floor=floor), dict(
                    cubic_ridge=ridge, cubic_relative_system_defect=defect, cubic_coordinates=mapping)


def encode(meta):
    return np.frombuffer(checkpoint._json_bytes(meta), np.uint8)


def bind_chart(source, head_path, destination):
    with np.load(source, allow_pickle=False) as data:
        meta = dict(
            json.loads(bytes(data["metadata_json"])),
            sensor_head_sha256=checkpoint.sha256(head_path),
            frozen_spatial_stage_sha256=checkpoint.sha256(source),
        )
        checkpoint._atomic_write_npz(
            destination,
            dict(
                weights=data["weights"], units=data["units"], radii=data["radii"], metadata_json=encode(meta)
            ),
        )


def score(rows, truth, predicted, energy, focus, base, focal_modes):
    omitted = np.maximum(0.0, energy - np.sum(truth**2, axis=1))
    field = np.sqrt((omitted + np.sum((predicted - truth) ** 2, axis=1)) / energy)
    desired = pn_model.target_masses(rows[:, 0])
    actual_m = pn_model.bare_masses(desired, base + predicted @ focal_modes, rows[:, 1])
    target_m = pn_model.bare_masses(desired, base + focus, rows[:, 1])
    return field, np.abs(np.asarray(actual_m / target_m) - 1)


def train(args):
    config.enable_jax_x64()
    all_settings = tomllib.loads(args.settings.read_text())
    settings = all_settings["stage_training"]
    if (
        settings["counts"] != [283, 9717]
        or settings["centers_per_axis"] != [3, 5]
        or settings["sensor_components"] != 8
    ):
        raise ValueError("unexpected campaign or checkpoint architecture")
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    _, spatial = decoder.load(cfg, parent, args.decoder)
    _, old_head = sensors.read(args.sensor_head, cfg, parent, args.decoder)
    charts.load(cfg, parent, args.decoder, args.sensor_head, args.chart_stage)
    original, orbit = pn_model.load_training_table(cfg)
    extra, extra_orbit = pn_inputs.load_table(args.extra_table)
    rows = np.asarray([c.inputs for c in [*original, *extra]])
    if (
        orbit != extra_orbit
        or [len(original), len(extra)] != settings["counts"]
        or len(np.unique(rows, axis=0)) != 10000
    ):
        raise ValueError("campaign requires 10,000 distinct binaries with matched orbital physics")
    metric = args.original_snapshot / "metric.npz"
    with np.load(metric, allow_pickle=False) as f:
        metric_meta = json.loads(bytes(f["metadata_json"]))
        if any(spatial.get(k) != v for k, v in metric_meta.items()):
            raise ValueError("metric provenance differs from decoder")
        gram, old_focus, old_base = (f[k] for k in ("gram", "foci", "baseline"))
    with np.load(args.sensor_bank, allow_pickle=False) as f:
        if checkpoint.sha256(args.sensor_bank) != old_head["sensor_bank_sha256"]:
            raise ValueError("original sensor bank mismatch")
        old_readings = pn_model._float_array(f["sensors"], (283, 96), "original sensors")
    fold_files = [args.original_snapshot / (f"fold_{i}.npz" if i < 4 else "full.npz") for i in range(5)]
    fold_hashes = [checkpoint.sha256(f) for f in fold_files]
    if fold_hashes[-1] != spatial["branch_sha256"]:
        raise ValueError("full amplitudes differ from frozen spatial modes")
    expected = dict(
        config_sha256=checkpoint.sha256(args.config),
        parent_sha256=parent.sha256,
        metric_sha256=checkpoint.sha256(metric),
        extra_table_sha256=checkpoint.sha256(args.extra_table),
        fold_sha256=fold_hashes,
    )
    with np.load(args.targets, allow_pickle=False) as f:
        meta = json.loads(bytes(f["metadata_json"]))
        if any(meta.get(k) != v for k, v in expected.items()) or not np.array_equal(f["inputs"], rows[283:]):
            raise ValueError("compact equation targets do not match the training binary order or physics")
        amps = pn_model._float_array(f["amplitudes"], (9717, 5, 24), "fold projections")
        readings = np.vstack(
            (old_readings, pn_model._float_array(f["sensors"], (9717, 96), "residual sensors"))
        )
        energy = np.r_[
            np.diag(gram), pn_model._float_array(f["energy"], (9717,), "equation correction energy")
        ]
        foci = np.vstack((old_focus, pn_model._float_array(f["foci"], (9717, 2), "puncture values")))
        base = np.vstack((old_base, pn_model._float_array(f["baseline"], (9717, 2), "prior puncture values")))
    if np.any(energy <= 0):
        raise ValueError("zero or negative equation correction energy")
    labels = np.r_[pn_newton_full_train.labels(rows[:283]), np.arange(9717) % 4]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sources = dict(
        settings_sha256=checkpoint.sha256(args.settings),
        target_sha256=checkpoint.sha256(args.targets),
        extra_table_sha256=expected["extra_table_sha256"],
        frozen_sensor_head_sha256=checkpoint.sha256(args.sensor_head),
    )
    levels = (1, 2, 3)
    if args.continuation_dir is not None:
        levels = (4,)
        cubic_settings = tomllib.loads(args.cubic_settings.read_text())
        scalars = {"ridge_in_spacing_cubes", "amplitude_floor_fraction"}
        if (set(cubic_settings)-{"coordinates"} != scalars
                or cubic_settings.get("coordinates", "raw") not in ("raw", "isolated_mass_deficit")
                or not all(0 < cubic_settings[key] < 1 for key in scalars)
        ):
            raise ValueError("invalid cubic correction settings")
    results = {}
    for fold, file in enumerate(fold_files):
        full = fold == 4
        original_indices = np.arange(283) if full else np.flatnonzero(labels[:283] != fold)
        train_rows = np.arange(len(rows)) if full else np.flatnonzero(labels != fold)
        test = np.array([], dtype=int) if full else np.flatnonzero(labels == fold)
        with np.load(file, allow_pickle=False) as f:
            if (
                not np.array_equal(f["rows"], original_indices)
                or json.loads(bytes(f["metadata_json"])) != metric_meta
            ):
                raise ValueError("POD rows or fold metadata mismatch")
            mix = pn_model._float_array(f["mix"], (len(original_indices), 24), "training spatial modes")
        target = np.vstack((gram[:, original_indices] @ mix, amps[:, fold]))
        prefix_hash = sources["frozen_sensor_head_sha256"]
        if levels == (4,):
            previous_path = args.continuation_dir / ("full.npz" if full else f"fold_{fold}.npz")
            pack, previous_info = sensors.read(previous_path, cfg, parent, args.decoder, fold=-1 if full else fold)
            if (previous_info["stage_count"] != 3 or previous_info["training_count"] != len(train_rows)
                    or any(previous_info.get(k) != v for k,v in sources.items())):
                raise ValueError("original stage three was trained on different cases, equation targets or settings")
            if full:
                charts.load(cfg, parent, args.decoder, previous_path, args.continuation_dir / "chart.npz")
            prefix_hash = checkpoint.sha256(previous_path)
        for stage in levels:
            start = monotonic()
            additional = {}
            if stage == 1:
                pack = pn_snapshot_coverage.train_heads(
                    rows[train_rows], readings[train_rows], target[train_rows]
                )
            elif stage < 4:
                pack = add_stage(
                    pack, rows[train_rows], readings[train_rows], target[train_rows], stage, settings
                )
            else:
                pack, additional = add_cubic_stage(pack, rows[train_rows], readings[train_rows],
                                                  target[train_rows], cubic_settings, parent.isolated)
                additional["cubic_settings_sha256"] = checkpoint.sha256(args.cubic_settings)
            directory = args.output_dir / f"stage_{stage:02d}"
            directory.mkdir(parents=True, exist_ok=True)
            head = directory / ("full.npz" if full else f"fold_{fold}.npz")
            info = dict(
                old_head,
                **sources,
                **additional,
                stage_count=stage,
                stage_parent_sha256=prefix_hash,
                training_count=len(train_rows),
                fold=(-1 if full else fold),
            )
            if stage > 1:
                info["format"] = sensors.CUBIC_FORMAT if stage == 4 else sensors.MULTISTAGE_FORMAT
            prefix_hash = checkpoint._atomic_write_npz(head, dict(**pack, metadata_json=encode(info)))
            if full:
                loaded, _ = sensors.read(head, cfg, parent, args.decoder)
                bind_chart(args.chart_stage, head, directory / "chart.npz")
                charts.load(cfg, parent, args.decoder, head, directory / "chart.npz")
                np.testing.assert_allclose(
                    sensors.predict_amplitudes("conditioned", loaded, rows[:4], readings[:4]),
                    sensors.predict_amplitudes("conditioned", pack, rows[:4], readings[:4]),
                    rtol=1e-13,
                    atol=1e-13,
                )
            else:
                pred = np.asarray(sensors.predict_amplitudes("conditioned", pack, rows[test], readings[test]))
                field, masses = score(
                    rows[test],
                    target[test],
                    pred,
                    energy[test],
                    foci[test],
                    base[test],
                    mix.T @ old_focus[original_indices],
                )
                if not np.isfinite(field).all() or not np.isfinite(masses).all():
                    raise ValueError("non-finite omitted correction or mass")
                results[f"stage_{stage:02d}_fold_{fold}"] = dict(
                    rows=test.tolist(),
                    relative=field.tolist(),
                    bare_relative=masses.tolist(),
                    checkpoint_sha256=prefix_hash,
                )
            print(
                "fold",
                fold,
                "stage",
                stage,
                "training binaries",
                len(train_rows),
                "seconds",
                monotonic() - start,
                flush=True,
            )
        if not full:
            atomic_json(args.output_dir / "cross_validation.json", results)
    summary = {}
    for stage in levels:
        records = [results[f"stage_{stage:02d}_fold_{fold}"] for fold in range(4)]
        omitted = np.concatenate([part["rows"] for part in records])
        if not np.array_equal(np.sort(omitted), np.flatnonzero(labels >= 0)):
            raise ValueError("cross-validation omitted-row coverage changed")
        relative = np.concatenate([r["relative"] for r in records])
        bare = np.concatenate([r["bare_relative"] for r in records])
        summary[stage] = {}
        for name, which in (
            ("all", omitted >= 0),
            ("original", omitted < 283),
            ("additional", omitted >= 283),
            ("weak", np.max(abs(rows[omitted][:, [4, 7]]), axis=1) <= 0.3),
            ("strong", np.max(abs(rows[omitted][:, [4, 7]]), axis=1) >= 0.7),
            ("high_q", rows[omitted, 0] >= 8),
        ):
            summary[stage][name] = dict(
                count=int(which.sum()),
                correction_rms=float(np.sqrt(np.mean(relative[which] ** 2))),
                bare_mass_rms=np.sqrt(np.mean(bare[which] ** 2, axis=0)).tolist(),
            )
    atomic_json(
        args.output_dir / "training_report.json",
        dict(sources=sources, training_count=len(rows), device=str(jax.devices()[0]), stage_scores=summary),
    )
    print("Completed stages", levels, "on 10,000 binaries", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "config",
        "settings",
        "extra-table",
        "targets",
        "parent-checkpoint",
        "decoder",
        "sensor-head",
        "chart-stage",
        "original-snapshot",
        "sensor-bank",
        "output-dir",
    ):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--continuation-dir", type=Path, help="frozen stage_03 head directory for a fourth stage")
    parser.add_argument("--cubic-settings", type=Path)
    args = parser.parse_args(argv)
    if (args.cubic_settings is None) != (args.continuation_dir is None):
        parser.error("the cubic correction needs both its settings and its frozen stage directory")
    train(args)


if __name__ == "__main__":
    main()
