"""Score global branch–trunk checkpoints against TwoPunctures on the C06 grid."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from functools import partial
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ...reproducibility.compare import atomic_json
from ...reproducibility.twopunctures import assert_same_tp_physics, load_tp_reference_metadata
from ..punctures_3d_multipatch import config as patch_config
from ..punctures_3d_multipatch import jax_c06_control as control
from ..punctures_3d_multipatch import jax_config, jax_flux
from ..punctures_3d_multipatch import multistage as patch_grid
from ..punctures_3d_multipatch import operator as patch_operator
from ..punctures_3d_multipatch import relative_l2_twopunctures as comparison
from . import checkpoint, config, coordinates
from .relative_l2_twopunctures import build_evaluation_grid_3d


def _field(predict_rings, xx0, xx1, phi, batch_size=512):
    values = np.empty((len(xx0), len(phi)), dtype=np.float64)
    for start in range(0, len(xx0), batch_size):
        rows = slice(start, start + batch_size)
        values[rows] = predict_rings(xx0[rows], xx1[rows], phi)
    if not np.isfinite(values).all():
        raise ValueError("checkpoint returned a nonfinite field")
    return values


def _forward_error(run, stages, native, values):
    """Cross-check separated grid evaluation against ordinary pointwise inference."""
    from . import global_model

    flat = values.reshape(-1)
    samples = np.linspace(0, len(flat) - 1, min(len(flat), 113), dtype=int)
    ring, angle = np.divmod(samples, native.nxx2)
    points = np.column_stack((native.xx0_2d[ring], native.xx1_2d[ring], native.xx2_1d[angle]))
    point_values = np.asarray(global_model.predict(run, stages, points)).reshape(-1)
    discrepancy = float(np.max(np.abs(point_values - flat[samples])))
    if not np.isfinite(discrepancy) or discrepancy > 1e-9:
        raise ValueError(f"pointwise and separated forward fields disagree by {discrepancy}")
    return discrepancy


def _surface_data(field, geometry, xx0, xx1, phi, radius, angular_weight):
    """Evaluate outer flux and retain the finite-sphere field and radial derivative."""
    dr0, dr1, dth0, dth1 = coordinates.spherical_jacobian_from_xx(xx0, xx1, geometry)
    determinant = dr0 * dth1 - dr1 * dth0
    tangent = (radius * dth1 / determinant, -radius * dth0 / determinant)
    values, r_du_dr = jax.jvp(
        lambda radial, polar: field(radial, polar, phi),
        (jnp.asarray(xx0), jnp.asarray(xx1)),
        tuple(jnp.asarray(component) for component in tangent),
    )
    values, r_du_dr = np.asarray(values), np.asarray(r_du_dr)
    amp = radius * np.sum(angular_weight[:, None] * values)
    flux = -radius * np.sum(angular_weight[:, None] * r_du_dr)
    return float(amp), float(flux), values, r_du_dr


def _surface(field, geometry, xx0, xx1, phi, radius, angular_weight):
    amp, flux, _, _ = _surface_data(field, geometry, xx0, xx1, phi, radius, angular_weight)
    return float(amp), float(flux)


def _flux_grid(region):
    # GWJ-021 fine independent rule, including its one-third-cell offset.
    fine = jax_config.with_overrides(region, Nxx0=144, Nxx1=64, Nxx2=24)
    counts = asdict(fine.collocation)
    grid = patch_grid.get_grid_system(
        **counts, geometry=fine.geometry, physics=fine.physics, loss_cfg=fine.loss, kind="audit"
    )
    return grid, counts


def _measure_flux(geometry, grid, counts, *, field, surface_field, surface_increment=None):
    """Integrate the model's nonlinear source and its JAX radial derivative on the same audit rule."""
    from . import global_sampling

    phi = grid["phi_1d"]
    density = []
    min_psi = float("inf")
    for patch, source in zip(grid["patches"], grid["sources"], strict=True):
        pu = patch["pu"]
        xx0, xx1 = global_sampling.native_meridian(pu["rho"], pu["z"], geometry)
        values = _field(field, xx0, xx1, phi)
        nonlinear, _, positive, minimum = patch_operator.evaluate_nonlinear_source_and_du(values, source)
        if not positive:
            raise ValueError("nonpositive conformal factor on independent flux grid")
        density.append(nonlinear)
        min_psi = min(min_psi, minimum)
    source = jax_flux.source_monopole(grid["patches"], density)

    robin = grid["rob"]
    radius = float(geometry.AMAX)
    xx0, xx1 = global_sampling.native_meridian(
        robin["r"] * robin["sin_theta"], robin["r"] * robin["cos_theta"], geometry
    )
    angular_weight = robin["sin_theta"] * (math.pi / counts["ext_n1"]) * grid["dphi"] / (4 * math.pi)
    amp, flux = _surface(surface_field, geometry, xx0, xx1, phi, radius, angular_weight)
    if surface_increment is not None:
        delta_amp, delta_flux = surface_increment(geometry, xx0, xx1, phi, radius, angular_weight)
        amp += delta_amp
        flux += delta_flux
    return {
        "source_integral_over_4pi": source, "minus_outward_flux_over_4pi": flux,
        "hamiltonian_source_minus_flux": source - flux, "outer_robin_amplitude": amp,
        "boundary_robin_minus_flux": amp - flux, "min_psi": min_psi,
        "solid_angle_over_4pi": float(len(phi) * np.sum(angular_weight)),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "region-config", "tp-binary", "tp-reference-config", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, action="append", type=Path)
    parser.add_argument("--c06-config", type=Path)
    parser.add_argument("--c06-checkpoint", action="append", default=[], type=Path)
    parser.add_argument("--flux-output", type=Path, help="Also measure physical flux and source on the GWJ fine rule.")
    for key, default in (("Nxx0", 256), ("Nxx1", 256), ("Nxx2", 64)):
        parser.add_argument(f"--{key}", type=comparison._positive_int, default=default)
    parser.add_argument("--radius", type=comparison._positive_float, required=True)
    args = parser.parse_args(argv)
    if bool(args.c06_config) != bool(args.c06_checkpoint):
        parser.error("pass both --c06-config and --c06-checkpoint for same-stage C06 control scores")

    from . import global_model

    config.enable_jax_x64()
    run = config.load(args.config)
    region = jax_config.load(args.region_config)
    tp = load_tp_reference_metadata(args.tp_reference_config, args.tp_binary)
    assert_same_tp_physics(tp, config.source_parameter_dict(run.physics))
    assert_same_tp_physics(tp, patch_config.source_parameter_dict(region.physics))
    if region.geometry.AMAX != run.geometry.AMAX:
        raise ValueError("regional and global geometries must share AMAX")
    native = build_evaluation_grid_3d(args.Nxx0, args.Nxx1, args.Nxx2, run, args.radius)
    grid = control._regional_grid(native, run.geometry)
    tp_values = comparison.evaluate_tpspec01_cancellation_free(tp.binary_path, grid.cartesian, batch_size=2048)
    if not np.isfinite(tp_values).all():
        raise ValueError("TwoPunctures evaluation returned a nonfinite field")
    tp_id = {"reference_kind": "twopunctures", "reference_sha256": tp.binary_sha256, "reference_path": str(tp.binary_path)}
    provenance = {
        "tp_reference_config_sha256": checkpoint.sha256(tp.path), "tp_binary_sha256": tp.binary_sha256,
        "region_config_sha256": checkpoint.sha256(args.region_config), "eval_Nxx0": args.Nxx0,
        "eval_Nxx1": args.Nxx1, "eval_Nxx2": args.Nxx2, "radius_limit": args.radius,
    }
    rows = []

    def record(identity, values, ref_id, ref_values, forward_error=None):
        metrics = comparison.regional_error_metrics(values.ravel(), ref_values.ravel(), grid, region.geometry, run.physics.zPunc)
        for name, stat in metrics.items():
            rows.append({
                **identity, **ref_id, **provenance, "region": name, "sample_count": stat["count"],
                "relative_l2": stat["rel_l2"], "max_abs_error": stat["max_abs"],
                "pointwise_ring_max_abs": forward_error,
            })

    controls = {}
    if args.c06_config:
        historical = config.load(args.c06_config)
        assert_same_tp_physics(tp, config.source_parameter_dict(historical.physics))
        if historical.geometry != run.geometry:
            raise ValueError("historical C06 field and operator must share native coordinates")
        for path in args.c06_checkpoint:
            params, _, digest = checkpoint.load_for_run(historical, path)
            count = len(params["stages"])
            fields = control._fixed_field(params, native, historical.geometry)
            record({"prediction_kind": "c06", "prediction_stage": count, "prediction_sha256": digest,
                    "prediction_path": str(path), "prediction_config_sha256": checkpoint.sha256(args.c06_config)},
                   fields, tp_id, tp_values)
            if count in controls:
                raise ValueError(f"duplicate C06 control for stage {count}")
            controls[count] = ({"reference_kind": "c06", "reference_sha256": digest, "reference_path": str(path)}, fields)

    fluxes = []
    if args.flux_output:
        flux_grid, counts = _flux_grid(region)
    for path in args.checkpoint:
        stages, _, digest = global_model.load(run, path)
        count = len(stages)
        field = partial(global_model.predict_rings, run, stages)
        values = _field(field, native.xx0_2d, native.xx1_2d, native.xx2_1d)
        forward_error = _forward_error(run, stages, native, values)
        identity = {"prediction_kind": "global_operator", "prediction_stage": count, "prediction_sha256": digest,
                    "prediction_path": str(path), "prediction_config_sha256": checkpoint.sha256(args.config)}
        record(identity, values, tp_id, tp_values, forward_error)
        if count in controls:
            record(identity, values, *controls[count], forward_error=forward_error)
        if args.flux_output:
            fluxes.append({**identity, **_measure_flux(run.geometry, flux_grid, counts, field=field, surface_field=field)})
    comparison.write_tsv(args.output, rows)
    if args.flux_output:
        atomic_json(args.flux_output, {
            "grid_kind": "one_third_cell_offset", "collocation": counts, "outer_radius": run.geometry.AMAX,
            "region_config_sha256": checkpoint.sha256(args.region_config), "checkpoints": fluxes,
        })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
