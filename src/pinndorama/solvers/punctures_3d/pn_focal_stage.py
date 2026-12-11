"""Learn the two focal defects independently, retaining the GWJ-096 field tangent to both constraints."""
import argparse
import json
from pathlib import Path
import tomllib

import jax.numpy as jnp
import numpy as np

from ...reproducibility.compare import atomic_json
from . import checkpoint, config, pn_large_multistage as stages, pn_model, pn_signed_spin_orbit
from . import pn_snapshot_charts, pn_snapshot_sensors as sensors, pn_snapshot_stream as stream

ARMS = ("own_spin", "companion")


def lift(frame):
    foci = frame[:, -3:-1]
    weighted = np.linalg.solve(frame @ frame.T, foci)
    lift = np.linalg.solve(foci.T @ weighted, weighted.T).T
    np.testing.assert_allclose(lift.T @ foci, np.eye(2), atol=1.e-12, rtol=0)
    return foci, lift


def fit_foci(centers, target, params, ridge):
    weights, polynomial = [], []
    for i, own in enumerate((2, 1)):
        kernel, p = sensors.focal_features(centers, centers, own, params)
        system = jnp.block([[kernel + ridge*jnp.eye(len(centers)), p], [p.T, jnp.zeros((6, 6))]])
        rhs = jnp.r_[target[:, i], jnp.zeros(6)]
        solution = jnp.linalg.solve(system, rhs)
        np.testing.assert_allclose(system @ solution, rhs, rtol=1.e-8, atol=1.e-13)
        weights.append(solution[:-6])
        polynomial.append(solution[-6:])
    return jnp.column_stack(weights), jnp.column_stack(polynomial)


def signed_metrics(amplitudes, quantities, foci, gram, inputs, base):
    energy, rhs, actual_focus = quantities
    mismatch = energy - 2*np.sum(rhs*amplitudes, axis=1) + np.einsum("ni,ij,nj->n", amplitudes, gram, amplitudes)
    field = np.sqrt(np.maximum(0., mismatch)/energy)
    adm = pn_model.target_masses(inputs[:, 0])
    fixed = pn_model.bare_masses(adm, base + actual_focus, inputs[:, 1])
    model = pn_model.bare_masses(adm, base + amplitudes @ foci, inputs[:, 1])
    return np.column_stack((field, np.asarray(model/fixed-1)))


def select(metrics, omitted, limit):
    rms = {name:np.sqrt(np.mean(values[omitted]**2, axis=0)) for name, values in metrics.items()}
    baseline = rms["high_defect"]
    eligible = [name for name in ARMS if rms[name][0] <= limit*baseline[0]
                and np.all(rms[name][1:] < baseline[1:])]
    selected = min(eligible, key=lambda name:max(rms[name][1:])) if eligible else "high_defect"
    return selected, {k:v.tolist() for k,v in rms.items()}


def train(args):
    settings = tomllib.loads(args.settings.read_text())
    positive = ("q_length", "own_spin_length", "companion_spin_length", "companion_prior_variance", "kernel_ridge")
    if any(not np.isfinite(settings[k]) or settings[k] <= 0 for k in positive):
        raise ValueError("focal scales, interaction variance and ridge must be finite and positive")
    if not np.isfinite(settings["maximum_relative_field_rms_ratio"]) or settings["maximum_relative_field_rms_ratio"] <= 0:
        raise ValueError("focal selection must preserve the high-fidelity omission field metric")
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    head, chart = args.high_defect/"full.npz", args.high_defect/"chart.npz"
    pack, meta = sensors.read(head, cfg, parent, args.decoder)
    pn_snapshot_charts.load(cfg, parent, args.decoder, head, chart)
    original_report = json.loads(args.fidelity_report.read_text())
    design = args.targets/"design.npz"
    if (meta["stage_count"] != 5 or meta["fidelity_arm"] != "high_defect"
            or meta["fidelity_design_sha256"] != checkpoint.sha256(design)
            or original_report["fidelity_design_sha256"] != meta["fidelity_design_sha256"]):
        raise ValueError("expected frozen G096 high-defect head and matching equations")
    with np.load(design, allow_pickle=False) as data:
        keys = ("fit", "bands", "indices", "inputs", "sensor_values", "prefix", "baseline", "frame")
        fit, bands, indices, inputs, readings, coarse_prefix, base, frame = [data[k] for k in keys]
    if (list(fit) != original_report["fit"] or list(indices) != original_report["indices"]
            or fit.sum() != 64 or (~fit).sum() != 16):
        raise ValueError("changed fidelity split")
    rows = original_report["equation_target_sha256"]
    if [sha for sha, include in zip(rows, fit, strict=True) if include] != meta["fidelity_row_sha256"]:
        raise ValueError("changed high-fidelity training targets")
    foci, lifting = lift(frame)
    gram = frame @ frame.T
    energy, rhs, target_foci = [], [], []
    for i, sha in enumerate(rows):
        path = args.targets/f"node_{i:04d}.npz"
        if checkpoint.sha256(path) != sha:
            raise ValueError("changed paired equation row")
        with np.load(path, allow_pickle=False) as data:
            energy.append(data["high_energy"])
            rhs.append(data["high_rhs"])
            target_foci.append(data["high_foci"])
    quantities = tuple(map(np.stack, (energy, rhs, target_foci)))
    focal_change = quantities[2] - coarse_prefix @ foci
    frozen = np.asarray(sensors.predict_amplitudes("conditioned", pack, inputs, readings))
    metrics = {"high_defect": signed_metrics(frozen, quantities, foci, gram, inputs, base)}
    np.testing.assert_allclose(np.abs(metrics["high_defect"]), original_report["high_defect"], atol=1.e-10, rtol=1.e-6)
    linear = sensors.design("linear", inputs, readings, pack["sensor_mean"], pack["sensor_std"], pack["basis"])
    points = sensors.cubic_coordinates(linear, inputs, pack)
    centers = pack["stage5_centers"]
    np.testing.assert_allclose(points[fit], centers, atol=1.e-14, rtol=1.e-13)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, variance in zip(ARMS, (0., settings["companion_prior_variance"]), strict=True):
        spec = np.array([settings[k] for k in ("q_length", "own_spin_length", "companion_spin_length")] + [variance])
        weights, polynomial = fit_foci(centers, focal_change[fit], spec, settings["kernel_ridge"])
        updated = dict(pack, stage6_centers=centers, stage6_weights=weights, stage6_polynomial=polynomial,
                       stage6_kernel=spec, stage6_foci=foci, stage6_lift=lifting)
        info = dict(meta, format=sensors.FOCAL_FORMAT, stage_count=6, focal_arm=name,
                    focal_settings_sha256=checkpoint.sha256(args.settings), stage_parent_sha256=checkpoint.sha256(head),
                    frozen_chart_sha256=checkpoint.sha256(chart))
        path = args.output_dir/name
        path.mkdir(exist_ok=True)
        checkpoint._atomic_write_npz(path/"full.npz", dict(updated, metadata_json=stream.metadata(info)))
        stages.bind_chart(chart, path/"full.npz", path/"chart.npz")
        restored, _ = sensors.read(path/"full.npz", cfg, parent, args.decoder)
        predicted = np.asarray(sensors.predict_amplitudes("conditioned", restored, inputs, readings))
        focal_update = np.asarray(sensors.focal_values(points, restored))
        # The stored coarse prefix was evaluated on another platform and may differ at roundoff.
        np.testing.assert_allclose((predicted-coarse_prefix) @ foci, focal_update, atol=3.e-9, rtol=1.e-7)
        metrics[name] = signed_metrics(predicted, quantities, foci, gram, inputs, base)
    selected, rms = select(metrics, ~fit, settings["maximum_relative_field_rms_ratio"])
    report = dict(selected=selected, omission_rms=rms, fit=fit.tolist(), bands=bands.tolist(), indices=indices.tolist(),
                  parameters=inputs[:, [0, 4, 7]].tolist(), signed={k:v.tolist() for k,v in metrics.items()},
                  omitted_signed_columns=["relative_equation_correction_in_physical_metric",
                                          "predicted_heavy_mass_over_high_target_minus_one",
                                          "predicted_light_mass_over_high_target_minus_one"],
                  design_sha256=meta["fidelity_design_sha256"], high_defect_sha256=checkpoint.sha256(head),
                  settings_sha256=checkpoint.sha256(args.settings), fidelity_report_sha256=checkpoint.sha256(args.fidelity_report))
    atomic_json(args.output_dir/"selection.json", report)
    print("equation-only selection", selected, rms, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "parent-checkpoint", "decoder", "settings", "high-defect", "targets", "fidelity-report",
                "output-dir"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args(argv)
    config.enable_jax_x64()
    train(args)


if __name__ == "__main__":
    main()
