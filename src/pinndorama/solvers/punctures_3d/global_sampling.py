"""Sample a single global SinhSymTP field with three overlapping spherical charts."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..punctures_3d_multipatch import coordinates as patch_coordinates
from ..punctures_3d_multipatch import config as patch_settings
from . import multistage, operator


@dataclass(frozen=True)
class HorizonSampling:
    """Per-binary spherical quadrature, including (target mass, horizon proxy) on each ball."""
    geometry: patch_settings.Geometry
    physics: patch_settings.Physics
    loss: patch_settings.LossConfig
    heavy: tuple[float, float]
    light: tuple[float, float]


def native_meridian(rho, z, geometry):
    """Invert the prolate map without subtractive cancellation near the focal segment."""
    rho, z = np.broadcast_arrays(np.asarray(rho, dtype=np.float64), np.asarray(z, dtype=np.float64))
    b = geometry.bScale
    delta = rho * rho + (np.abs(z) - b) * (np.abs(z) + b)
    discriminant = np.hypot(delta, 2 * b * rho)
    root = np.sqrt((discriminant + np.abs(delta)) / 2)
    # For delta < 0, rationalize A² = (delta + discriminant)/2.
    a = np.where(delta < 0, np.divide(b * rho, root, out=np.zeros_like(root), where=root > 0), root)
    cos_theta = z / np.hypot(a, b)
    sin_on_segment = np.sqrt(np.maximum((1 - cos_theta) * (1 + cos_theta), 0))
    sin_theta = np.where(a > 0, np.divide(rho, a, out=np.zeros_like(a), where=a > 0), sin_on_segment)
    s = geometry.SINHWAA * np.arcsinh(a * (math.sinh(1 / geometry.SINHWAA) / geometry.AMAX))
    return s, np.arctan2(sin_theta, cos_theta)


def _extend_to_outer_spheroid(rho, z, volume, *, outer_radius, focal_length, ball_extent):
    """Match the angular radius of the native xx0=1 spheroid beyond both patch supports."""
    r = np.hypot(rho, z)
    cos_theta = z / r
    # Exact polar-ray intersection with the ellipsoid of axes (A, A, hypot(A,b)).
    t = (focal_length / math.hypot(outer_radius, focal_length) * cos_theta) ** 2
    root = np.sqrt(1 - t)
    delta_radius = outer_radius * t / (root * (1 + root))
    # A quadratic radial displacement vanishes with its derivative inside the balls.
    frac = np.maximum(r - ball_extent, 0) / (outer_radius - ball_extent)
    stretch = 1 + delta_radius * frac**2 / r
    radial_derivative = 1 + 2 * delta_radius * frac / (outer_radius - ball_extent)
    return rho * stretch, z * stretch, volume * stretch**2 * radial_derivative


def build_global_patch_grid(run, stage_spec, patch_config, counts, *, shifted=False, xp=np):
    """Construct C06's global operator with three-chart interior quadrature.

    The native objective averages (J_native R_H)² / D in native coordinates,
    D=max(tanh,1e-4) max(sin,1e-6). For a patch volume dV including its
    partition weight, dV/J_native is the corresponding native coordinate
    volume. Boundary nodes and weights are identical to the native arm.
    """
    col = run.collocation
    limits = (col.xx0_min, col.xx0_max, col.xx1_min, col.xx1_max, col.xx2_min, col.xx2_max)
    if limits != (0, 1, 0, math.pi, -math.pi, math.pi):
        raise ValueError("three-patch sampling requires the full native SinhSymTP domain")
    if run.loss.residual_weighting != "cylindrical_axis_balanced":
        raise ValueError("three-patch sampling requires the C06 cylindrical-axis-balanced objective")
    g = patch_config.geometry
    z_punc = run.physics.zPunc
    if g.AMAX != run.geometry.AMAX or z_punc != patch_config.physics.zPunc:
        raise ValueError("native and patch sampling domains must have the same AMAX and puncture separation")
    br, bt, er, et = counts
    nphi = int(stage_spec["Nxx2"])
    ball_extent = z_punc + max(g.R2_0, g.R2_1)
    if ball_extent >= g.AMAX:
        raise ValueError("both sampling balls must be interior to the global boundary")

    coords, volumes, active = [], [], []
    horizons = ({"ball_0": patch_config.heavy, "ball_1": patch_config.light}
                if isinstance(patch_config, HorizonSampling) else {})
    for chart, nr, nt in (("ball_0", br, bt), ("ball_1", br, bt), ("ext", er, et)):
        patch = patch_coordinates.build_patch_meridian_grid(
            chart, nr, nt, nphi, g, z_punc, patch_config.loss, shifted=shifted,
            inner_horizon=horizons.get(chart),
        )
        rho, z = patch["pu"]["rho"], patch["pu"]["z"]
        volume = patch["p_coverage"] * patch["J"] * patch["dxi"]
        if chart == "ext":
            rho, z, volume = _extend_to_outer_spheroid(
                rho, z, volume, outer_radius=g.AMAX,
                focal_length=run.geometry.bScale, ball_extent=ball_extent,
            )
        coords.append(native_meridian(rho, z, run.geometry))
        volumes.append(volume)
        active.append(rho.size * nphi)
    xx0, xx1 = (np.concatenate(values) for values in zip(*coords, strict=True))
    pde = operator.precompute_2d_meridian_coefficients(xx0, xx1, run.geometry, run.physics, xp=xp)
    phi = multistage._cell_centers_1d(col.xx2_min, col.xx2_max, nphi)
    outer_theta = multistage._cell_centers_1d(col.xx1_min, col.xx1_max, int(stage_spec["Nxx1"]))
    if shifted:
        phi = multistage._midpoint_periodic_1d(phi, col.xx2_min, col.xx2_max)
        outer_theta = multistage._midpoint_1d(outer_theta, col.xx1_min, col.xx1_max)
    rob = operator.precompute_outer_robin_2d_coefficients(
        np.full_like(outer_theta, col.xx0_max), outer_theta, run.geometry, xp=xp,
    )
    denominator = xp.maximum(pde["tanh0"], 1e-4) * xp.maximum(pde["sin1"], 1e-6)
    weights = xp.sqrt(
        run.loss.interior_weight * xp.asarray(np.concatenate(volumes))
        / ((2 * math.pi**2) * denominator * pde["J"])
    )
    return {
        "xx0_flat": xx0, "xx1_flat": xx1, "out_xx1": outer_theta, "xx2_1d": phi,
        "xx0_max": col.xx0_max, "pde": pde, "rob": rob, "counts": tuple(active),
        "src_3d": operator.evaluate_source_coeff_on_phi_grid(pde["src_modes"], phi, xp=xp),
        "w_int_2d": weights,
        "w_bc_1d": multistage._outer_robin_weights_1d(
            outer_theta.size, nphi, outer_robin_weight=run.loss.outer_robin_weight,
        ),
    }
