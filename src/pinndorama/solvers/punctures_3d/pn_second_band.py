"""Refit the second spatial band on compact equation measurements, keeping the first field frozen."""

import argparse
import json
from pathlib import Path
import tomllib

import numpy as np

from ...reproducibility.compare import atomic_json
from . import checkpoint, config, pn_inputs, pn_large_multistage as large, pn_model
from . import pn_signed_spin_orbit, pn_snapshot_branch as branch, pn_snapshot_coverage as coverage
from . import pn_snapshot_patch as decoder, pn_snapshot_sensors as sensors


def recover(gram, first, other, tail, full_amp, other_amp, energy, cutoff):
    """Return measured-span tail amplitudes and a Cauchy--Schwarz error bound per target."""
    overlap = first.T @ gram @ other
    complement = other - first @ overlap
    metric = complement.T @ gram @ complement
    eig, vec = np.linalg.eigh(0.5 * (metric + metric.T))
    resolved = eig > cutoff * eig[-1]
    whitening = vec[:, resolved] / np.sqrt(eig[resolved])
    basis = complement @ whitening
    projections = (other_amp - full_amp @ overlap) @ whitening
    np.testing.assert_allclose(basis.T @ gram @ basis, np.eye(resolved.sum()), rtol=0, atol=1.0e-5)
    np.testing.assert_allclose(first.T @ gram @ tail, 0.0, rtol=0, atol=1.0e-6)
    # Use the small physical Gram to correct roundoff from whitening nearly parallel modes.
    combined = np.column_stack((first, basis))
    h = combined.T @ gram @ combined
    measured = np.column_stack((full_amp, projections))
    dual = np.linalg.solve(0.5 * (h + h.T), measured.T).T
    coeff = combined.T @ gram @ tail
    estimate = dual @ coeff
    residual = tail - combined @ np.linalg.solve(0.5 * (h + h.T), coeff)
    uncertainty = residual.T @ gram @ residual
    max_variance = np.linalg.eigvalsh(0.5 * (uncertainty + uncertainty.T))[-1]
    unused_energy = energy - np.sum(measured * dual, axis=-1)
    if (
        np.any(unused_energy < -1e-8 * energy)
        or max_variance < 0
        or not np.isfinite(estimate).all()
        or not np.isfinite(unused_energy).all()
    ):
        raise ValueError("inconsistent measured field energy or missing-mode bound")
    bound = np.sqrt(np.maximum(0.0, unused_energy + 1e-8 * energy) * max_variance)
    return estimate, bound, int(resolved.sum())


def fit(rows, readings, targets, settings):
    pack = coverage.train_heads(rows, readings, targets)
    for level in (2, 3):
        pack = large.add_stage(pack, rows, readings, targets, level, settings)
    return pack


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "config",
        "settings",
        "branch-settings",
        "extra-table",
        "targets",
        "parent-checkpoint",
        "original-snapshot",
        "sensor-bank",
        "prefix-decoder",
        "prefix-head",
        "prefix-chart",
        "tail-modes",
        "tail-decoder",
        "output-dir",
    ):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args(argv)
    config.enable_jax_x64()
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    _, first_info = decoder.load(cfg, parent, args.prefix_decoder)
    _, tail_info = decoder.load(cfg, parent, args.tail_decoder)
    _, first_head = sensors.read(args.prefix_head, cfg, parent, args.prefix_decoder)
    from . import pn_snapshot_charts

    pn_snapshot_charts.load(cfg, parent, args.prefix_decoder, args.prefix_head, args.prefix_chart)
    if (
        tail_info.get("mode_offset") != 24
        or tail_info["prior_branch_sha256"] != first_info["branch_sha256"]
        or first_head.get("stage_count") != 3
        or first_head.get("training_count") != 10000
        or checkpoint.sha256(args.tail_modes) != tail_info["branch_sha256"]
    ):
        raise ValueError("mismatched first or second spatial band")
    cases, orbit = pn_model.load_training_table(cfg)
    extra, orbit_extra = pn_inputs.load_table(args.extra_table)
    rows = np.array([c.inputs for c in [*cases, *extra]])
    if (
        orbit != orbit_extra
        or len(extra) != 9717
        or len(cases) != 283
        or len(np.unique(rows, axis=0)) != 10000
    ):
        raise ValueError("expected the 10,000 distinct original binaries")
    settings = tomllib.loads(args.settings.read_text())
    schedule = tomllib.loads(args.branch_settings.read_text())["stage_training"]
    metric = args.original_snapshot / "metric.npz"
    with np.load(metric, allow_pickle=False) as f:
        g, focal = f["gram"], f["foci"]
    with np.load(args.tail_modes, allow_pickle=False) as f:
        if not np.array_equal(f["rows"], np.arange(283)):
            raise ValueError("second band requires the original full-training spatial orientation")
        tail = pn_model._float_array(f["mix"], (283, 24), "second spatial band")
    fold_paths = [
        args.original_snapshot / (s + ".npz") for s in ("fold_0", "fold_1", "fold_2", "fold_3", "full")
    ]
    modes = []
    for path in fold_paths:
        with np.load(path, allow_pickle=False) as f:
            m = np.zeros((283, 24))
            m[f["rows"]] = f["mix"]
            modes.append(m)
    first = modes[-1]
    with np.load(args.targets, allow_pickle=False) as f:
        info = json.loads(bytes(f["metadata_json"]))
        if (
            info["fold_sha256"] != [checkpoint.sha256(v) for v in fold_paths]
            or info["extra_table_sha256"] != checkpoint.sha256(args.extra_table)
            or info["parent_sha256"] != parent.sha256
            or info["metric_sha256"] != checkpoint.sha256(metric)
            or info["fold_sha256"][-1] != first_info["branch_sha256"]
            or not np.array_equal(rows[283:], f["inputs"])
        ):
            raise ValueError("compact observations differ from the frozen frames")
        energy, allamp, new_read, truth_f, base = (
            f[k] for k in ("energy", "amplitudes", "sensors", "foci", "baseline")
        )
    if (
        first_head["target_sha256"] != checkpoint.sha256(args.targets)
        or first_head["sensor_bank_sha256"] != checkpoint.sha256(args.sensor_bank)
        or first_head["settings_sha256"] != checkpoint.sha256(args.branch_settings)
    ):
        raise ValueError("different physical targets, sensor rows or training schedule")
    estimated, bound, count = recover(
        g,
        first,
        np.column_stack(modes[:4]),
        tail,
        allamp[:, -1],
        allamp[:, :4].reshape(len(extra), 96),
        energy,
        settings["relative_eigenvalue_cutoff"],
    )
    uncertainty = np.sqrt(np.mean(bound**2 / energy) / np.mean(np.sum(estimated**2, axis=1) / energy))
    if uncertainty > settings["maximum_projection_uncertainty"]:
        raise ValueError(f"tail label error bound {uncertainty:.4g} exceeds registration")
    with np.load(args.sensor_bank, allow_pickle=False) as f:
        reads = np.vstack((f["sensors"], new_read))
    targets = np.vstack((g @ tail, estimated))
    primary = np.vstack((g @ first, allamp[:, -1]))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for fold in (0, 1, 2, 3, -1):
        outside = np.arange(len(extra)) % 4 == fold
        train = np.r_[np.arange(283), 283 + np.flatnonzero(~outside)]
        test = np.flatnonzero(outside)
        pack = fit(rows[train], reads[train], targets[train], schedule)
        if fold >= 0:
            # Every old spatial dictionary row is a training anchor in this experiment.
            # Neither parameter head sees these extra validation binaries.
            control = fit(rows[train], reads[train], primary[train], schedule)
            values = [
                np.asarray(
                    sensors.predict_amplitudes("conditioned", h, rows[283 + test], reads[283 + test])
                )
                for h in (control, pack)
            ]
            a, b = values
            e = energy[test]
            old_sq = np.maximum(0.0, e - np.sum(allamp[test, -1] ** 2, axis=1)) + np.sum(
                (a - allamp[test, -1]) ** 2, axis=1
            )
            new_sq = old_sq + np.sum(b * b - 2 * b * estimated[test], axis=1)
            allowance = 2 * np.linalg.norm(b, axis=1) * bound[test]
            masses = []
            target_masses = pn_model.target_masses(rows[283 + test, 0])
            for focus in (
                truth_f[test],
                a @ (first.T @ focal),
                a @ (first.T @ focal) + b @ (tail.T @ focal),
            ):
                masses.append(
                    np.asarray(pn_model.bare_masses(target_masses, base[test] + focus, rows[283 + test, 1]))
                )
            report[fold] = dict(
                rows=test.tolist(),
                before=np.sqrt(old_sq / e).tolist(),
                after=np.sqrt(np.maximum(0.0, new_sq) / e).tolist(),
                upper=np.sqrt(np.maximum(0.0, new_sq + allowance) / e).tolist(),
                lower=np.sqrt(np.maximum(0.0, new_sq - allowance) / e).tolist(),
                bare_before=np.abs(masses[1] / masses[0] - 1).tolist(),
                bare_after=np.abs(masses[2] / masses[0] - 1).tolist(),
            )
        else:
            meta = dict(
                first_head,
                decoder_sha256=checkpoint.sha256(args.tail_decoder),
                first_head_sha256=checkpoint.sha256(args.prefix_head),
                first_chart_sha256=checkpoint.sha256(args.prefix_chart),
                second_band_settings_sha256=checkpoint.sha256(args.settings),
                format=sensors.MULTISTAGE_FORMAT,
                recovered_from_fold_frames=True,
            )
            # This is a separate three-fit amplitude head, bound to the frozen prefix.
            meta.pop("stage_parent_sha256", None)
            head = args.output_dir / "full.npz"
            checkpoint._atomic_write_npz(head, dict(**pack, metadata_json=large.encode(meta)))
            sensors.read(head, cfg, parent, args.tail_decoder)
    atomic_json(args.output_dir / "omissions.json", report)
    summary = dict(
        stable_dimensions=count,
        relative_label_uncertainty_bound=uncertainty,
        extra_omissions=sum(len(r["rows"]) for r in report.values()),
    )
    for key in ("before", "after", "upper", "lower", "bare_before", "bare_after"):
        a = np.concatenate([f[key] for f in report.values()])
        summary[key] = np.sqrt(np.mean(a * a, axis=0)).tolist()
    atomic_json(args.output_dir / "training.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
