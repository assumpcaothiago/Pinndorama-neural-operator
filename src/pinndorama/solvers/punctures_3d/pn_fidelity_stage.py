"""Learn and compare matched coarse, signed increment and absolute high-fidelity readouts."""
import argparse
from pathlib import Path
import tomllib

import jax.numpy as jnp
import numpy as np

from ...reproducibility.compare import atomic_json
from . import checkpoint, config, pn_large_multistage as stages, pn_model, pn_signed_spin_orbit
from . import pn_snapshot_sensors as sensors, pn_snapshot_stream as stream

ARMS = ("coarse_only", "increment_only", "high_defect")


def fit_update(pack, rows, readings, prefix, delta, settings):
    linear = sensors.design("linear", rows, readings, pack["sensor_mean"], pack["sensor_std"], pack["basis"])
    points = sensors.cubic_coordinates(linear, rows, pack)
    norm = np.linalg.norm(prefix, axis=1, keepdims=True)
    floor = max(1.e-30, np.median(norm) * settings["amplitude_floor_fraction"])
    scaled = delta/np.maximum(norm, floor)
    weights, affine, defect = stages.fit_cubic(points, jnp.asarray(scaled),
                                              settings["ridge_in_spacing_cubes"] * 8 / len(rows))
    if not np.isfinite(defect) or float(defect) > 1.e-8:
        raise ValueError("ill-conditioned fidelity readout")
    return dict(pack, stage5_centers=points, stage5_weights=weights, stage5_affine=affine,
                stage5_floor=np.array([floor])), float(defect)


def equation_metrics(pred, gram, rhs, energy, foci, true_foci, baseline, rows):
    ratio = np.maximum(0., energy - 2*np.sum(rhs*pred, axis=1) + np.einsum("ni,ij,nj->n", pred, gram, pred))
    relative = np.sqrt(ratio / energy)
    target = pn_model.target_masses(rows[:, 0])
    masses = np.asarray(pn_model.bare_masses(target, baseline + pred @ foci, rows[:, 1]))
    actual = np.asarray(pn_model.bare_masses(target, baseline + true_foci, rows[:, 1]))
    return np.column_stack((relative, np.abs(masses/actual-1)))


def train(args):
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    pack, meta = sensors.read(args.head, cfg, parent, args.decoder)
    design = args.targets/"design.npz"
    with np.load(design, allow_pickle=False) as data:
        info = stream.read_metadata(data)
        if any(info[key] != checkpoint.sha256(getattr(args, key)) for key in
               ("config", "parent_checkpoint", "decoder", "head", "chart", "settings")):
            raise ValueError("paired target data and fitting prefix differ")
        frame, fit, bands, indices = [data[key] for key in ("frame", "fit", "bands", "indices")]
        inputs, readings, prefix, baseline = [data[key] for key in ("inputs", "sensor_values", "prefix", "baseline")]
    if (fit.dtype != bool or fit.sum() != 64 or (~fit).sum() != 16 or len(np.unique(indices)) != 80
            or meta["stage_count"] != 4):
        raise ValueError("expected frozen fourth-stage control and disjoint 64/16 fidelity design")
    replay = np.asarray(sensors.predict_amplitudes("conditioned", pack, inputs, readings))
    np.testing.assert_allclose(replay, prefix, rtol=5.e-7, atol=2.e-10)
    settings = tomllib.loads(args.settings.read_text())
    target_keys = ("hi", "lo", "high_foci", "high_energy", "high_rhs")
    archive = {key: [] for key in target_keys}
    digests = []
    direct_checks = []
    design_sha = checkpoint.sha256(design)
    for j, index in enumerate(indices):
        path = args.targets / f"node_{j:04d}.npz"
        with np.load(path, allow_pickle=False) as data:
            record = stream.read_metadata(data)
            if record["index"] != index or record["design_sha256"] != design_sha:
                raise ValueError("paired equation targets differ from fitted design")
            for key in target_keys:
                archive[key].append(data[key])
            if "audit_relative_field" in data:
                if fit[j]:
                    raise ValueError("the independent 512 audit requires an omitted case")
                direct_checks.append(dict(index=int(index), band=int(bands[j]),
                    physical_metric_correction_relative=float(data["audit_relative_field"]),
                    bare_mass_relative=data["audit_relative_masses"].tolist()))
        digests.append(checkpoint.sha256(path))
    if sorted(x["band"] for x in direct_checks) != sorted(settings["audit_omitted_bands"]):
        raise ValueError("missing independent 512 prediction checks")
    hi, lo, true_foci, energy, rhs = (np.stack(archive[key]) for key in target_keys)
    if not all(np.all(np.isfinite(v)) for v in (hi, lo, true_foci, energy, rhs)) or np.any(energy <= 0):
        raise ValueError("nonfinite high-fidelity training record")
    gram, foci = frame @ frame.T, frame[:, -3:-1]
    report = {"fidelity_design_sha256": design_sha, "equation_target_sha256":digests, "indices":indices.tolist(),
              "bands":bands.tolist(), "fit":fit.tolist(), "direct_512_checks":direct_checks,
              "columns":["relative_equation_correction_in_physical_metric", "heavy_mass", "light_mass"]}
    for name, prediction in (("frozen", replay), ("high_oracle", hi)):
        report[name] = equation_metrics(prediction, gram, rhs, energy, foci, true_foci, baseline, inputs).tolist()
    predictions = {}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for arm, delta in zip(ARMS, (lo-prefix, hi-lo, hi-prefix), strict=True):
        new, defect = fit_update(pack, inputs[fit], readings[fit], prefix[fit], delta[fit], settings)
        output = args.output_dir/arm
        output.mkdir(exist_ok=True)
        final_meta = dict(meta, format=sensors.FIDELITY_FORMAT, stage_count=5, fidelity_arm=arm,
                          fidelity_fit_count=int(fit.sum()), fidelity_design_sha256=design_sha,
                          fidelity_row_sha256=[d for d, keep in zip(digests, fit, strict=True) if keep],
                          stage_parent_sha256=info["head"], frozen_chart_sha256=info["chart"],
                          fidelity_relative_system_defect=defect)
        checkpoint._atomic_write_npz(output/"full.npz", dict(new, metadata_json=stream.metadata(final_meta)))
        stages.bind_chart(args.chart, output/"full.npz", output/"chart.npz")
        reloaded, _ = sensors.read(output/"full.npz", cfg, parent, args.decoder)
        prediction = np.asarray(sensors.predict_amplitudes("conditioned", reloaded, inputs, readings))
        predictions[arm] = prediction
        report[arm] = equation_metrics(prediction, gram, rhs, energy, foci, true_foci, baseline, inputs).tolist()
        data = np.asarray(report[arm])
        print(arm, "omitted RMS", np.sqrt(np.mean(data[~fit]**2, axis=0)), flush=True)
    np.testing.assert_allclose(predictions["high_defect"], predictions["coarse_only"]+predictions["increment_only"]-replay,
                               rtol=2.e-10, atol=1.e-13)
    atomic_json(args.output_dir/"fidelity_report.json", report)


def authenticate_scoring(cfg, parent, decoder, prefix_dir, prefix_pack, candidate_dir, *, stage=5):
    """Authenticate a named fidelity or focal arm against its complete frozen parent."""
    from . import pn_snapshot_charts
    source, head, chart = prefix_dir/"full.npz", candidate_dir/"full.npz", candidate_dir/"chart.npz"
    pack, info = sensors.read(head, cfg, parent, decoder)
    arm_key = "fidelity_arm" if stage == 5 else "focal_arm"
    if (info["stage_count"] != stage or info["stage_parent_sha256"] != checkpoint.sha256(source)
            or info[arm_key] != candidate_dir.name
            or info["frozen_chart_sha256"] != checkpoint.sha256(prefix_dir/"chart.npz")):
        raise ValueError("incorrect fidelity arm or fourth-stage parent")
    for key, value in prefix_pack.items():
        np.testing.assert_array_equal(pack[key], value)
    with np.load(chart, allow_pickle=False) as data, np.load(prefix_dir/"chart.npz", allow_pickle=False) as old:
        for key in ("weights", "radii", "units"):
            np.testing.assert_array_equal(data[key], old[key])
    return (pack, pn_snapshot_charts.load(cfg, parent, decoder, head, chart),
            dict(head_sha256=checkpoint.sha256(head), chart_sha256=checkpoint.sha256(chart)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "parent-checkpoint", "decoder", "head", "chart", "settings", "targets", "output-dir"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args(argv)
    config.enable_jax_x64()
    train(args)


if __name__ == "__main__":
    main()
