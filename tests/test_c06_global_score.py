"""Validate the independent flux derivative in the global operator's native coordinates."""

import math

import jax.numpy as jnp
import numpy as np

from pinndorama.solvers.punctures_3d import config, coordinates, global_sampling, global_score


def test_fixed_radius_native_jvp_includes_both_coordinate_directions():
    config.enable_jax_x64()
    geometry = config.Geometry(AMAX=1e6, bScale=5.0, SINHWAA=0.07)
    radius = 6.0
    mu, weights = np.polynomial.legendre.leggauss(16)
    phi = np.linspace(-math.pi, math.pi, 12, endpoint=False)
    xx0, xx1 = global_sampling.native_meridian(radius * np.sqrt(1 - mu**2), radius * mu, geometry)

    def field(radial, theta, azimuth):
        x, _, _ = coordinates.xx_to_cart(radial[:, None], theta[:, None], azimuth[None, :], geometry, xp=jnp)
        r = coordinates.spherical_radius_from_xx(radial, theta, geometry, xp=jnp)
        return 1 - r[:, None]**2 / 6 + x

    amp, flux = global_score._surface(field, geometry, xx0, xx1, phi, radius, weights / (2 * len(phi)))
    np.testing.assert_allclose([amp, flux], [radius * (1 - radius**2 / 6), radius**3 / 3], rtol=2e-14)
