"""Cartesian rows for the JAX PINN on the existing three-chart quadrature."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from . import config, multistage

if TYPE_CHECKING:
    from .jax_config import NeuralRun


def _cartesian(rho: np.ndarray, z: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Expand a meridian with azimuth varying fastest, matching the source layout."""
    x = rho[:, None] * np.cos(phi)
    y = rho[:, None] * np.sin(phi)
    return np.column_stack((x.ravel(), y.ravel(), np.repeat(z, phi.size)))


def c06_physical_weight(rho, z, *, focal_length, outer_radius):
    """C06's cylindrical-axis-balanced squared residual density per unit physical volume.

    The native cell mean of (J R_H)²/[tanh(s/h) sin(theta)] equals the
    physical integral of q R_H² with q=J/[2π² tanh(s/h) sin(theta)].
    The factor 2π² is the native coordinate volume. Use C06's fixed h=.07
    and both numerical denominator floors, including their limits on the axis.
    """
    h = 0.07
    b = focal_length
    rho, z = np.broadcast_arrays(np.asarray(rho, dtype=float), np.asarray(z, dtype=float))
    delta = rho**2 + (np.abs(z) - b) * (np.abs(z) + b)
    focal_product = np.hypot(delta, 2 * b * rho)
    # A²=(delta + d0*d1)/2. Rationalize the negative-delta branch to retain
    # the small positive A on approach to the focal line segment.
    root = np.sqrt((focal_product + np.abs(delta)) / 2)
    small_root = np.divide(b * rho, root, out=np.zeros_like(root), where=root > 0)
    a = np.where(delta < 0, small_root, root)
    unit = outer_radius / math.sinh(1 / h)
    sinh_derivative = np.hypot(a, unit)
    tanh = a / sinh_derivative
    sin_theta = np.divide(rho, a, out=np.zeros_like(a), where=a > 0)
    # In the unclipped ratio, the common factors A and sin(theta) cancel.
    q = sinh_derivative**2 * focal_product / (2 * math.pi**2 * h * np.hypot(a, b))
    return q * np.minimum(tanh / 1e-4, 1.0) * np.minimum(sin_theta / 1e-6, 1.0)


def build_rows(
    geometry: config.Geometry,
    physics: config.Physics,
    loss: config.LossConfig,
    *,
    ball_n0: int,
    ball_n1: int,
    ext_n0: int,
    ext_n1: int,
    n_phi: int,
    kind: str = "train",
    residual_weighting: str = "mp01",
    sinhw_0: float | None = None,
    sinhw_1: float | None = None,
    sinhw_ext: float | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Flatten MP01 collocation, factored source and quadrature into point batches.

    On balls the source is a2_hat * r / (8 * (psi_hat_bg + r*u)**7).
    On the exterior it is a2 / (8 * (psi_bg + u)**7). Thus a single
    prescription applies over both grids. The row weights already account
    for chart coverage, the physical weight and the full cell volume.
    """
    if loss.outer_robin_mode != "monopole_first_order":
        raise ValueError("the neural pilot requires the scaled first-order Robin operator")
    if residual_weighting not in ("mp01", "c06_cylindrical_axis_balanced"):
        raise ValueError(f"unknown neural residual weighting {residual_weighting!r}")
    system = multistage.get_grid_system(
        ball_n0, ball_n1, ext_n0, ext_n1, n_phi, geometry, physics, loss, kind=kind,
        sinhw_0=sinhw_0, sinhw_1=sinhw_1, sinhw_ext=sinhw_ext,
    )
    phi = system["phi_1d"]
    patches = []
    for index, (patch, source) in enumerate(zip(system["patches"], system["sources"], strict=True)):
        if source["factored"]:
            scale = source["r_local"]
            bg = source["psi_hat_bg"]
            prefactor = 0.125 * scale[:, None] * source["a2_hat_3d"]
        else:
            bg = source["psi_bg"]
            scale = np.ones_like(bg)
            prefactor = 0.125 * source["a2_3d"]
        row_weight = patch["row_weight_on_rh"]
        extra = {}
        if residual_weighting == "c06_cylindrical_axis_balanced":
            volume = patch["p_coverage"] * patch["J"] * patch["dxi"]
            q = c06_physical_weight(
                patch["pu"]["rho"], patch["pu"]["z"],
                focal_length=physics.zPunc, outer_radius=geometry.AMAX,
            )
            row_weight = np.sqrt(volume * q)
            extra["volume_over_4pi"] = np.repeat(volume / (4 * math.pi), phi.size)
        patches.append({
            "xyz": _cartesian(patch["pu"]["rho"], patch["pu"]["z"], phi),
            "weight_on_rh": np.repeat(row_weight, phi.size),
            "jacobian": np.repeat(patch["J"], phi.size),
            "source_prefactor": prefactor.ravel(),
            "psi_bg_scaled": np.repeat(bg, phi.size),
            "u_scale": np.repeat(scale, phi.size),
            "patch_index": np.full(prefactor.size, index, dtype=np.int32),
            **extra,
        })
    interior = {key: np.concatenate([patch[key] for patch in patches]) for key in patches[0]}
    robin = system["rob"]
    boundary = {
        "xyz": _cartesian(robin["r"] * robin["sin_theta"], robin["r"] * robin["cos_theta"], phi),
        "row_weight": np.repeat(robin["row_weight"], phi.size),
    }
    return interior, boundary


def build_grid(
    run: NeuralRun,
    kind: str = "train",
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    sizes = run.collocation
    return build_rows(
        run.geometry,
        run.physics,
        run.loss,
        ball_n0=sizes.ball_n0,
        ball_n1=sizes.ball_n1,
        ext_n0=sizes.ext_n0,
        ext_n1=sizes.ext_n1,
        n_phi=sizes.n_phi,
        kind=kind,
        residual_weighting=getattr(run, "residual_weighting", "mp01"),
        **run.sampling_widths.to_dict(),
    )
