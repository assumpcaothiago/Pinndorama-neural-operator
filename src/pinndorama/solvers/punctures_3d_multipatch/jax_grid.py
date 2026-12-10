"""Cartesian rows for the JAX PINN on the existing three-chart quadrature."""

from __future__ import annotations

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
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Flatten MP01 collocation, factored source and quadrature into point batches.

    On balls the source is a2_hat * r / (8 * (psi_hat_bg + r*u)**7).
    On the exterior it is a2 / (8 * (psi_bg + u)**7). Thus a single
    prescription applies over both grids. The row weights already account
    for chart coverage, the physical weight and the full cell volume.
    """
    if loss.outer_robin_mode != "monopole_first_order":
        raise ValueError("the neural pilot requires the scaled first-order Robin operator")
    system = multistage.get_grid_system(
        ball_n0, ball_n1, ext_n0, ext_n1, n_phi, geometry, physics, loss, kind=kind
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
        patches.append({
            "xyz": _cartesian(patch["pu"]["rho"], patch["pu"]["z"], phi),
            "weight_on_rh": np.repeat(patch["row_weight_on_rh"], phi.size),
            "jacobian": np.repeat(patch["J"], phi.size),
            "source_prefactor": prefactor.ravel(),
            "psi_bg_scaled": np.repeat(bg, phi.size),
            "u_scale": np.repeat(scale, phi.size),
            "patch_index": np.full(prefactor.size, index, dtype=np.int32),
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
    )
