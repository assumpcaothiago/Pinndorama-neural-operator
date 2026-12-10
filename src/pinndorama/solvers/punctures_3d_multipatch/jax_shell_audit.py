"""Compare frozen JAX shell modes to the equation-only, finite-Robin Green integral."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander

from ...reproducibility.compare import atomic_json
from ...reproducibility.twopunctures import assert_same_tp_physics, load_tp_reference_metadata
from . import checkpoint, config, jax_checkpoint, jax_config, jax_flux, jax_grid, jax_tensor_evaluate, multistage, operator
from .relative_l2_twopunctures import evaluate_tpspec01_cancellation_free

RADII = np.array([8.0, 10.0, 12.0, 14.0])
ORDERS = np.arange(5)
RADIAL_WEIGHTS = RADII**2 * 2.0  # Four 2-unit shells centered at RADII.
MODE_NORM = 2 * ORDERS + 1


def radial_kernel(radii, source_radius, outer_radius):
    """Return K_l(R,s) for Δu=−N, regular at zero, with Rmax*u_r+u=0.

    Axial coefficients of u are obtained by integrating N P_l(z/s) K_l dV/(4π).
    The homogeneous correction cancels the finite-boundary Robin row of
    s^l/R^(l+1) for each source inside the outer sphere.
    """
    r = np.asarray(radii)[:, None, None]
    s = np.asarray(source_radius)[None, :, None]
    hi = np.maximum(r, s)
    free = (np.minimum(r, s) / hi) ** ORDERS / hi
    image = ((r / outer_radius) * (s / outer_radius)) ** ORDERS
    return free + image * (ORDERS / (ORDERS + 1)) / outer_radius


def green_coefficients(run, stages):
    """Compute only from the frozen model and physical source quadrature."""
    domain = multistage.get_grid_system(
        **asdict(run.collocation), geometry=run.geometry, physics=run.physics, loss_cfg=run.loss,
        kind="audit",
    )
    phi = domain["phi_1d"]
    green = np.zeros((RADII.size, ORDERS.size))
    for patch, source in zip(domain["patches"], domain["sources"], strict=True):
        pu = patch["pu"]
        u = jax_tensor_evaluate.predict_rings(run, stages, pu["rho"], pu["z"], phi)
        density, _, positive, _ = operator.evaluate_nonlinear_source_and_du(u, source)
        if not positive or not np.isfinite(density).all():
            raise ValueError("invalid frozen nonlinear source")
        radius = pu["r_ext"]
        mu = np.divide(pu["z"], radius, out=np.zeros_like(radius), where=radius > 0)
        dvolume = patch["p_coverage"] * patch["J"] * patch["dxi"]
        angular_source = density.sum(axis=1) * dvolume / (4.0 * math.pi)
        green += np.einsum(
            "p,pl,rpl->rl", angular_source, legvander(mu, int(ORDERS[-1])),
            radial_kernel(RADII, radius, run.geometry.AMAX),
        )
    return green


def shell_samples(ntheta, nphi):
    """Cartesian directions, polar abscissas and normalized dΩ weights."""
    mu, weights = leggauss(ntheta)
    phi = 2 * math.pi * (np.arange(nphi) + 0.5) / nphi
    directions = jax_grid._cartesian(np.sqrt(1.0 - mu**2), mu, phi)
    return directions, np.repeat(mu, nphi), np.repeat(weights / (2 * nphi), nphi)


def shell_metrics(values, reference, mu, weights, green):
    basis = legvander(mu, int(ORDERS[-1]))
    projector = weights[:, None] * basis * MODE_NORM
    model, tp = values @ projector, reference @ projector
    error = np.sum(RADIAL_WEIGHTS * (((values - reference) ** 2) @ weights))
    mode_measure = RADIAL_WEIGHTS[:, None] / MODE_NORM
    modal_error = np.sum(mode_measure * (model - tp) ** 2, axis=0)
    replaced = np.sum(mode_measure * (green - tp) ** 2, axis=0)
    removed = modal_error - replaced

    def fractions(a, b):
        # A zero comparison norm has no defined fractional improvement.
        return [float(x / y) if y > 0 else None for x, y in zip(a, np.broadcast_to(b, a.shape))]

    return {
        "model_coefficients": model.tolist(),
        "reference_coefficients": tp.tolist(),
        "green_coefficients": green.tolist(),
        "full_error_energy": float(error),
        "axial_low_mode_error_energy": float(modal_error.sum()),
        "mode_error_energy": modal_error.tolist(),
        "mode_error_fraction_of_full": fractions(modal_error, error),
        "mode_error_after_green": replaced.tolist(),
        "fraction_mode_error_removed": fractions(removed, modal_error),
        "fraction_low_band_error_removed": fractions(removed, modal_error.sum()),
        "full_error_fraction_remaining": fractions(error - removed, error),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "checkpoint", "tp-binary", "tp-reference-config", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--grid-config", type=Path, help="Use this config's collocation counts before resolution overrides.")
    parser.add_argument("--Nxx0", type=int, default=72, help="coarse exterior radial count")
    parser.add_argument("--Nxx1", type=int, default=32, help="coarse exterior polar count")
    parser.add_argument("--Nxx2", type=int, default=24, help="source azimuth count on both grids")
    args = parser.parse_args(argv)
    run = jax_config.load(args.config)
    source_grid = jax_flux.evaluation_grid_run(run, args.grid_config)
    if RADII[-1] >= run.geometry.AMAX:
        parser.error("shells must lie inside the outer Robin sphere")
    ref = load_tp_reference_metadata(args.tp_reference_config, args.tp_binary)
    assert_same_tp_physics(ref, config.source_parameter_dict(run.physics))
    stages, _, digest = jax_checkpoint.load(run, args.checkpoint)
    levels = []
    for factor, ntheta, nphi in ((1, 32, 32), (2, 64, 48)):
        grid_run = jax_config.with_overrides(
            source_grid, Nxx0=factor * args.Nxx0, Nxx1=factor * args.Nxx1, Nxx2=args.Nxx2,
        )
        green = green_coefficients(grid_run, stages)
        dirs, mu, weights = shell_samples(ntheta, nphi)
        xyz = (RADII[:, None, None] * dirs).reshape(-1, 3)
        values = jax_checkpoint.predict(run, stages, xyz).reshape(RADII.size, -1)
        tp = evaluate_tpspec01_cancellation_free(args.tp_binary, xyz, batch_size=512).reshape(values.shape)
        levels.append({
            "source_counts": asdict(grid_run.collocation),
            "shell_ntheta": ntheta, "shell_nphi": nphi,
            **shell_metrics(values, tp, mu, weights, green),
        })
    changes = [np.array(level["green_coefficients"]) - level["model_coefficients"] for level in levels]
    measure = RADIAL_WEIGHTS[:, None] / MODE_NORM
    drift_norm = np.sqrt(np.sum(measure * (changes[1] - changes[0])**2, axis=0))
    correction_norm = np.sqrt(np.sum(measure * changes[1]**2, axis=0))
    drift_fraction = [float(d/c) if c > 0 else None for d, c in zip(drift_norm, correction_norm)]
    candidates = []
    for l, drift in enumerate(drift_fraction):
        if drift is not None and drift < 0.1 and all(
            (level["mode_error_fraction_of_full"][l] or 0.0) >= 0.5
            and (level["fraction_mode_error_removed"][l] or 0.0) >= 0.5
            for level in levels
        ):
            candidates.append(l)
    atomic_json(args.output, {
        "config_sha256": checkpoint.sha256(args.config), "checkpoint_sha256": digest,
        "grid_config_sha256": checkpoint.sha256(args.grid_config or args.config),
        "tp_binary_sha256": checkpoint.sha256(args.tp_binary),
        "tp_reference_sha256": checkpoint.sha256(args.tp_reference_config),
        "radii": RADII.tolist(), "radial_measure": RADIAL_WEIGHTS.tolist(),
        "axisymmetric_orders": ORDERS.tolist(), "outer_radius": run.geometry.AMAX,
        "levels": levels, "correction_drift_over_fine_correction": drift_fraction,
        "orders_passing_mode_specific_gate": candidates,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
