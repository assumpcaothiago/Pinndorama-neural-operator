"""Evaluate a reference-free Fourier pilot added to its frozen network parent."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ...reproducibility.compare import atomic_json
from ...reproducibility.twopunctures import assert_same_tp_physics, load_tp_reference_metadata
from ..punctures_3d_multipatch import config as patch_config
from ..punctures_3d_multipatch import jax_c06_control as control
from ..punctures_3d_multipatch import jax_config
from ..punctures_3d_multipatch import relative_l2_twopunctures as comparison
from . import checkpoint, config
from .c06_sweep_score import modal_error
from .fourier_pilot_field import PilotInterpolator
from .relative_l2_twopunctures import build_evaluation_grid_3d


def _modal_spectra(field, weights, inner):
    return {
        "all": modal_error(field, weights),
        "r_lt_15": modal_error(field[inner], weights[inner]) if np.any(inner) else None,
    }


def _score(predicted, reference, grid, region, inner, weights):
    regions = comparison.regional_error_metrics(
        predicted.ravel(), reference.ravel(), grid, region.geometry, region.physics.zPunc
    )
    for metrics in regions.values():
        if not metrics["count"]:
            metrics.update(rel_l2=None, max_abs=None)
    return {"regions": regions, "azimuthal_error": _modal_spectra(predicted - reference, weights, inner)}


def main(argv=None):
    from .fourier_pilot_run import load_pilot

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "checkpoint", "region-config", "tp-binary", "tp-reference-config", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, action="append", required=True)
    for key, default in (("Nxx0", 256), ("Nxx1", 256), ("Nxx2", 64)):
        parser.add_argument(f"--{key}", type=comparison._positive_int, default=default)
    parser.add_argument("--radius", type=comparison._positive_float, required=True)
    args = parser.parse_args(argv)

    run = config.load(args.config)
    region = jax_config.load(args.region_config)
    if not run.is_multistage or run.global_operator is not None:
        parser.error("the parent must be a native multistage punctures-3d configuration")
    if region.geometry.AMAX != run.geometry.AMAX:
        parser.error("global and regional geometry must share AMAX")
    params, _, parent_digest = checkpoint.load_for_run(run, args.checkpoint)
    artifacts = [load_pilot(p, run, parent_digest) for p in args.pilot]
    if any(args.Nxx2 <= 2 * p["metadata"]["m_max"] for p in artifacts):
        parser.error("Nxx2 must resolve both phases of every requested Fourier mode")
    tp = load_tp_reference_metadata(args.tp_reference_config, args.tp_binary)
    assert_same_tp_physics(tp, config.source_parameter_dict(run.physics))
    assert_same_tp_physics(tp, patch_config.source_parameter_dict(region.physics))
    native = build_evaluation_grid_3d(args.Nxx0, args.Nxx1, args.Nxx2, run, args.radius)
    grid = control._regional_grid(native, run.geometry)
    mask = comparison.regional_meridian_masks(grid, region.geometry, run.physics.zPunc)["r_lt_15"]
    shape = (native.xx0_2d.size, native.nxx2)
    weights = grid.weights.reshape(shape)
    reference = comparison.evaluate_tpspec01_cancellation_free(tp.binary_path, grid.cartesian, batch_size=2048).reshape(shape)
    parent = control._fixed_field(params, native, run.geometry).reshape(shape)
    if not np.isfinite(parent).all() or not np.isfinite(reference).all():
        raise ValueError("nonfinite parent or reference field")

    results = []
    for path, pilot in zip(args.pilot, artifacts, strict=True):
        interp = PilotInterpolator(pilot)
        du = interp.field(native.xx0_2d, native.xx1_2d, native.xx2_1d, run.geometry)
        if not np.isfinite(du).all():
            raise ValueError(f"nonfinite pilot field in {path}")
        results.append({
            "pilot": str(path), "pilot_sha256": checkpoint.sha256(path),
            "pilot_grid": pilot["metadata"]["grid_shape"], "m_max": interp.m_max,
            "correction_energy": _modal_spectra(du, weights, mask),
            **_score(parent + du, reference, grid, region, mask, weights),
        })
    atomic_json(args.output, {
        "config": str(args.config), "config_sha256": checkpoint.sha256(args.config),
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": parent_digest,
        "region_config": str(args.region_config), "region_config_sha256": checkpoint.sha256(args.region_config),
        "tp_binary": str(tp.binary_path), "tp_binary_sha256": tp.binary_sha256,
        "tp_sidecar": str(tp.path), "tp_sidecar_sha256": checkpoint.sha256(tp.path),
        "grid": {"Nxx0": args.Nxx0, "Nxx1": args.Nxx1, "Nxx2": args.Nxx2, "radius_limit": args.radius},
        "interpolation": "raw real mode coefficients, tensor cubic spline, axis half-turn reflection, outer Robin ghost",
        "parent": _score(parent, reference, grid, region, mask, weights), "pilots": results,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
