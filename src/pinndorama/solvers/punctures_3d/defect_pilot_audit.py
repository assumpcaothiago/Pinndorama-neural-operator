"""Evaluate predicted axisymmetric corrections against TwoPunctures after training."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from ...reproducibility.compare import atomic_json
from ...reproducibility.twopunctures import assert_same_tp_physics, load_tp_reference_metadata
from ..punctures_3d_multipatch import jax_c06_control, relative_l2_twopunctures
from . import checkpoint, config, defect_pilot
from .relative_l2_twopunctures import build_evaluation_grid_3d


def localization_metrics(estimate, truth, volumes):
    """Use a fixed top decile by ring count and physical-volume error contributions."""
    mass = volumes * truth**2
    estimated_mass = volumes * estimate**2
    truth_sum = mass.sum()
    estimate_sum = estimated_mass.sum()
    if (not np.isfinite(truth_sum) or not np.isfinite(estimate_sum)
            or truth_sum <= 0 or np.any(volumes <= 0)):
        raise ValueError("expected finite data, positive volumes and a nonzero reference defect")
    count = (mass.size + 9) // 10

    def share(ordering):
        indices = np.argsort(-ordering, kind="stable")[:count]
        return float(mass[indices].sum() / truth_sum)

    share_est = share(estimated_mass)
    return {
        "ring_count": int(mass.size),
        "top_ring_count": count,
        "weighted_l2_estimate_over_truth": float(np.sqrt(estimate_sum / truth_sum)),
        "weighted_l2_mismatch_over_truth": float(np.sqrt(np.dot(volumes, (truth - estimate)**2) / truth_sum)),
        "weighted_cosine": (float(np.dot(volumes * truth, estimate) / np.sqrt(truth_sum * estimate_sum))
                            if estimate_sum else None),
        "top_decile_true_energy_share": share_est,
        "top_decile_enrichment_over_random": float(share_est / (count / mass.size)),
        "volume_only_top_decile_true_energy_share": share(volumes),
        "oracle_top_decile_true_energy_share": share(mass),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "checkpoint", "tp-binary", "tp-reference-config", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args(argv)
    run = config.load(args.config)
    params, _, parent_sha = checkpoint.load_for_run(run, args.checkpoint)
    tp = load_tp_reference_metadata(args.tp_reference_config, args.tp_binary)
    assert_same_tp_physics(tp, config.source_parameter_dict(run.physics))
    grid = build_evaluation_grid_3d(256, 256, 64, run, 15.0)
    reference = relative_l2_twopunctures.evaluate_tpspec01_cancellation_free(
        tp.binary_path, grid.cartesian, batch_size=2048
    )
    parent = jax_c06_control._fixed_field(params, grid, run.geometry)
    truth = (reference - parent).reshape(-1, grid.nxx2).mean(axis=1)
    volumes = grid.weights.reshape(-1, grid.nxx2).sum(axis=1)
    results = {}
    for n0, n1, n2 in ((144, 112, 32), (288, 224, 32)):
        x0, x1, correction, _, _ = defect_pilot.estimate_correction(run, params["stages"], (n0, n1, n2))
        # Even reflection across each symmetry face makes the cell-centered
        # linear interpolant constant between the face and its nearest center.
        points = (np.clip(grid.xx0_2d, x0[0], x0[-1]), np.clip(grid.xx1_2d, x1[0], x1[-1]))
        sampled = RegularGridInterpolator((x0, x1), correction)(points)
        results[f"{n0}x{n1}x{n2}"] = localization_metrics(sampled, truth, volumes)
    atomic_json(args.output, {
        "config": str(args.config), "config_sha256": checkpoint.sha256(args.config),
        "parent": str(args.checkpoint), "parent_sha256": parent_sha,
        "tp_binary": str(tp.binary_path), "tp_binary_sha256": tp.binary_sha256,
        "tp_metadata": str(tp.path), "tp_metadata_sha256": checkpoint.sha256(tp.path),
        "evaluation_grid": [256, 256, 64], "radius_limit": 15.0,
        "true_correction": "mean_phi(u_TwoPunctures - u_parent)",
        "ranking": "ring_volume * estimated_correction**2; top ceil(10% of rings)",
        "results": results,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
