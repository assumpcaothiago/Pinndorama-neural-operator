"""Evaluate all saved operator prefixes at one bare-mass ratio against TwoPunctures."""
from __future__ import annotations

import argparse
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from ...reproducibility.compare import atomic_json
from ...reproducibility.twopunctures import assert_same_tp_physics, load_tp_reference_metadata
from ..punctures_3d_multipatch import config as patch_config
from ..punctures_3d_multipatch import jax_c06_control, jax_config
from ..punctures_3d_multipatch import relative_l2_twopunctures as comparison
from . import checkpoint, config, global_score, mass_ratio_model
from .relative_l2_twopunctures import build_evaluation_grid_3d


def _case_region(cfg, q, region, tp):
    """Require both native and multipatch physical inputs to match the TP header."""
    physics = mass_ratio_model.physics_for_ratio(cfg, q)
    assert_same_tp_physics(tp, config.source_parameter_dict(physics))
    region = replace(region, physics=replace(region.physics, bare_mass_0=physics.bare_mass_0,
                                             bare_mass_1=physics.bare_mass_1))
    assert_same_tp_physics(tp, patch_config.source_parameter_dict(region.physics))
    if region.geometry.AMAX != cfg.run.geometry.AMAX:
        raise ValueError("regional and native geometries must share AMAX")
    return region


def _point_check(cfg, stages, q, native, field):
    indices = np.linspace(0, field.size - 1, min(113, field.size), dtype=int)
    meridian, angle = np.divmod(indices, native.nxx2)
    points = np.column_stack((native.xx0_2d[meridian], native.xx1_2d[meridian], native.xx2_1d[angle]))
    values = np.asarray(mass_ratio_model.predict(cfg, stages, q, points)).ravel()
    discrepancy = float(np.max(np.abs(values - field.ravel()[indices])))
    if not np.isfinite(discrepancy) or discrepancy > 1e-9:
        raise ValueError(f"point and ring evaluation differ by {discrepancy}")
    return discrepancy


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "region-config", "checkpoint", "tp-binary", "tp-reference-config", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--q", type=comparison._positive_float, required=True, help="Bare mass 0 / bare mass 1.")
    parser.add_argument("--flux-output", type=Path, help="Also audit the integrated source and outer flux.")
    parser.add_argument("--fixed-control", type=Path, help="Score one G08 checkpoint held constant across ratios.")
    for key, default in (("Nxx0", 256), ("Nxx1", 256), ("Nxx2", 64)):
        parser.add_argument(f"--{key}", type=comparison._positive_int, default=default)
    parser.add_argument("--radius", type=comparison._positive_float, required=True)
    args = parser.parse_args(argv)
    config.enable_jax_x64()
    cfg = mass_ratio_model.load_config(args.config)
    tp = load_tp_reference_metadata(args.tp_reference_config, args.tp_binary)
    region = _case_region(cfg, args.q, jax_config.load(args.region_config), tp)
    stages, meta, digest = mass_ratio_model.load(cfg, args.checkpoint)
    if not stages:
        raise ValueError("checkpoint must contain at least one stage")

    native = build_evaluation_grid_3d(args.Nxx0, args.Nxx1, args.Nxx2, cfg.run, args.radius)
    grid = jax_c06_control._regional_grid(native, cfg.run.geometry)
    reference = comparison.evaluate_tpspec01_cancellation_free(tp.binary_path, grid.cartesian, batch_size=2048)
    if not np.isfinite(reference).all():
        raise ValueError("TwoPunctures returned nonfinite reference values")
    provenance = {
        "bare_mass_ratio": args.q, "bare_mass_0": region.physics.bare_mass_0,
        "bare_mass_1": region.physics.bare_mass_1, "prediction_kind": "mass_ratio_operator",
        "prediction_sha256": digest, "prediction_path": str(args.checkpoint),
        "prediction_config_sha256": checkpoint.sha256(args.config), "reference_kind": "twopunctures",
        "reference_sha256": tp.binary_sha256, "reference_path": str(tp.binary_path),
        "tp_reference_config_sha256": checkpoint.sha256(tp.path), "region_config_sha256": checkpoint.sha256(args.region_config),
        "eval_Nxx0": args.Nxx0, "eval_Nxx1": args.Nxx1, "eval_Nxx2": args.Nxx2,
        "radius_limit": args.radius, "checkpoint_completed_stages": meta["completed_stages"],
        "checkpoint_sweep": meta["sweep"],
    }
    if args.flux_output:
        flux_grid, counts = global_score._flux_grid(region)
    control_metrics = None
    if args.fixed_control:
        from . import global_model

        fixed_stages, _, fixed_digest = global_model.load(cfg.run, args.fixed_control)
        fixed_field = global_score._field(partial(global_model.predict_rings, cfg.run, fixed_stages),
                                          native.xx0_2d, native.xx1_2d, native.xx2_1d)
        control_metrics = comparison.regional_error_metrics(fixed_field.ravel(), reference, grid, region.geometry,
                                                           region.physics.zPunc)
        provenance.update(fixed_control_sha256=fixed_digest, fixed_control_path=str(args.fixed_control))
        del fixed_field
    rows, fluxes = [], []
    for count in range(1, len(stages) + 1):
        prefix = stages[:count]
        predict_rings = partial(mass_ratio_model.predict_rings, cfg, prefix, args.q)
        field = global_score._field(predict_rings, native.xx0_2d, native.xx1_2d, native.xx2_1d)
        discrepancy = _point_check(cfg, prefix, args.q, native, field)
        metrics = comparison.regional_error_metrics(field.ravel(), reference, grid, region.geometry, region.physics.zPunc)
        for name, stat in metrics.items():
            row = {**provenance, "prediction_stage": count, "region": name, "sample_count": stat["count"],
                   "relative_l2": stat["rel_l2"], "max_abs_error": stat["max_abs"],
                   "pointwise_ring_max_abs": discrepancy}
            if control_metrics is not None:
                row["fixed_control_relative_l2"] = control_metrics[name]["rel_l2"]
            rows.append(row)
        if args.flux_output:
            flux = global_score._measure_flux(cfg.run.geometry, flux_grid, counts, field=predict_rings,
                                              surface_field=predict_rings)
            fluxes.append({"prediction_stage": count, **flux})
    comparison.write_tsv(args.output, rows)
    if args.flux_output:
        atomic_json(args.flux_output, {**provenance, "grid_kind": "one_third_cell_offset", "collocation": counts,
                                      "outer_radius": cfg.run.geometry.AMAX, "prefixes": fluxes})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
