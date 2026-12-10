"""Physical quadrature and boundary derivative for the global Hamiltonian moment."""

import math

import jax
import numpy as np

from . import coordinates


def physical_quadrature(run, grid):
    """Recover p_coverage J dξ / (4π) and dΩ / (4π) on exactly the fitted rows."""
    interior, boundary = grid
    volume = interior.get("volume_over_4pi")
    if volume is None:
        q = coordinates.physical_weight_q(
            np.linalg.norm(interior["xyz"], axis=1), run.geometry, run.loss
        )
        volume = interior["weight_on_rh"] ** 2 / (q * (4 * math.pi))
    solid_angle = boundary["row_weight"] ** 2 / run.loss.outer_robin_weight
    return volume, solid_angle


def outward_flux(values, radius):
    """Build the per-angle outward R² u_r for a stage, differentiated in Cartesian space."""

    @jax.jit
    def evaluate(params, xyz):
        _, radial = jax.jvp(lambda x: values(params, x), (xyz,), (xyz,))
        return radius * radial

    return evaluate


def gauss_defect(volume, density, flux):
    """Integral of N dV / (4π) plus the signed outward surface flux / (4π).

    The same contraction accepts a density derivative vector and flux Jacobian
    when volume is premultiplied by dN/du and density contains field columns.
    """
    return volume @ density + flux
