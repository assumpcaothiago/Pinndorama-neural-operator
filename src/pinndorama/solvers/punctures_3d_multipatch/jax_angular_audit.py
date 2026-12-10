"""Decompose checkpoint field error by azimuthal mode on the C06 development grid."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from ...reproducibility.compare import atomic_json
from ...reproducibility.twopunctures import assert_same_tp_physics, load_tp_reference_metadata
from . import checkpoint, config, jax_checkpoint, jax_config, jax_tensor_evaluate
from . import relative_l2_twopunctures as comparison


def azimuthal_error_metrics(prediction, reference, grid, geometry, z_punc):
    """Resolve error on each retained meridian using its equally weighted native phi samples.

    Each mode's relative squared error uses the region's full reference norm.
    The m=0 term includes every radial and polar variation of the phi mean.
    """
    n_phi = grid.phi_1d.size
    shape = (grid.rho_2d.size, n_phi)
    ref = np.asarray(reference, dtype=np.float64).reshape(shape)
    error = np.asarray(prediction, dtype=np.float64).reshape(shape) - ref
    if not np.isfinite(error).all() or not np.isfinite(ref).all():
        raise ValueError("field audit requires finite prediction and reference values")
    weights = grid.weights.reshape(shape)
    ring_weight = weights.sum(axis=1)
    # For a real field, count both signs of m except at zero and the even-grid Nyquist mode.
    power = np.abs(np.fft.rfft(error, axis=1, norm="forward")) ** 2
    power[:, 1 : -1 if n_phi % 2 == 0 else None] *= 2.0
    m = np.arange(power.shape[1])
    groups = {"m0": m == 0, "m1": m == 1, "m2": m == 2, "m_gt_2": m > 2}
    regions = {}
    for name, mask in comparison.regional_meridian_masks(grid, geometry, z_punc).items():
        modal = ring_weight[mask] @ power[mask]
        numerator = float(np.sum(weights[mask] * error[mask] ** 2))
        denominator = float(np.sum(weights[mask] * ref[mask] ** 2))
        if not math.isclose(float(modal.sum()), numerator, rel_tol=1e-12):
            raise ValueError(f"azimuthal energy does not reproduce squared field error in {name}")
        energy = {key: float(modal[selection].sum()) for key, selection in groups.items()}
        regions[name] = {
            "sample_count": int(mask.sum()) * n_phi,
            "relative_l2": math.sqrt(numerator / denominator) if denominator else None,
            "weighted_error_squared": numerator,
            "weighted_reference_squared": denominator,
            "relative_l2_squared_by_mode": {
                key: value / denominator if denominator else None for key, value in energy.items()
            },
            "error_fraction_by_mode": {
                key: value / numerator if numerator else None for key, value in energy.items()
            },
        }
    return regions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "checkpoint", "tp-binary", "tp-reference-config", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--Nxx0", type=comparison._positive_int, default=96)
    parser.add_argument("--Nxx1", type=comparison._positive_int, default=96)
    parser.add_argument("--Nxx2", type=comparison._positive_int, default=24)
    parser.add_argument("--radius", type=comparison._positive_float, default=15.0)
    args = parser.parse_args(argv)
    try:
        run = jax_config.load(args.config)
        tp = load_tp_reference_metadata(args.tp_reference_config, args.tp_binary)
        assert_same_tp_physics(tp, config.source_parameter_dict(run.physics))
        stages, _, digest = jax_checkpoint.load(run, args.checkpoint)
        grid = comparison.build_c06_evaluation_grid_3d(
            args.Nxx0, args.Nxx1, args.Nxx2, z_punc=run.physics.zPunc, radius_limit=args.radius
        )
        reference = comparison.evaluate_tpspec01_cancellation_free(tp.binary_path, grid.cartesian)
        prediction = jax_tensor_evaluate.predict_grid(run, stages, grid)
        regions = azimuthal_error_metrics(prediction, reference, grid, run.geometry, run.physics.zPunc)
        atomic_json(args.output, {
            "config_sha256": checkpoint.sha256(args.config),
            "checkpoint_sha256": digest,
            "tp_binary_sha256": tp.binary_sha256,
            "tp_reference_config_sha256": checkpoint.sha256(tp.path),
            "tp_evaluator": "python_cancellation_free",
            "grid": {"kind": "C06_SinhSymTP", "Nxx0": args.Nxx0, "Nxx1": args.Nxx1,
                     "Nxx2": args.Nxx2, "radius_limit": args.radius},
            "max_resolved_m": args.Nxx2 // 2,
            "regions": regions,
        })
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
