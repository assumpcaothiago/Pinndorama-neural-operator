"""Check the PDE, Robin and flux audit against the Cartesian field 2 + r² + y."""

import jax
import jax.numpy as jnp
import numpy as np

from pinndorama.solvers.punctures_3d import config, coordinates, global_sampling, operator
from pinndorama.solvers.punctures_3d.fourier_pilot_field import real_harmonics
from pinndorama.solvers.punctures_3d.fourier_pilot_physics import (
    _correction_field_operator, _robin_modes, _surface_increment,
)


def test_cartesian_polynomial_has_known_laplacian_robin_and_flux():
    config.enable_jax_x64()
    geo = config.Geometry(AMAX=8.0, bScale=1.0, SINHWAA=0.45)

    class Polynomial:
        m_max = 1

        def modes(self, xx0, xx1, dx=0, dy=0):
            def fn(x, t):
                a = coordinates.aa_from_xx0(x, geo, xp=jnp)
                r = coordinates.spherical_radius_from_xx(x, t, geo, xp=jnp)
                return jnp.stack((2 + r*r, 0.0, a*jnp.sin(t))) * jnp.hypot(1, r)
            for arg in [0] * dx + [1] * dy:
                fn = jax.jacfwd(fn, argnums=arg)
            return np.asarray(jax.vmap(fn)(xx0, xx1))

        def field(self, xx0, xx1, phi, geometry):
            r = coordinates.spherical_radius_from_xx(xx0, xx1, geometry)
            y = coordinates.aa_from_xx0(xx0, geometry)[:, None] * np.sin(xx1)[:, None] * np.sin(phi)
            return 2 + r[:, None]**2 + y

    radius = 4.0
    mu, w = np.polynomial.legendre.leggauss(5)
    phi = np.linspace(-np.pi, np.pi, 8, endpoint=False)
    xx0, xx1 = global_sampling.native_meridian(radius*np.sqrt(1-mu**2), radius*mu, geo)
    poly = Polynomial()
    ops = operator.precompute_2d_meridian_coefficients(xx0, xx1, geo, compute_source=False)
    field, lin = _correction_field_operator(poly, ops, phi)
    np.testing.assert_allclose(field, poly.field(xx0, xx1, phi, geo), atol=2e-13)
    np.testing.assert_allclose(lin, np.broadcast_to(6*ops["J"][:, None], lin.shape), rtol=2e-13)
    rob = operator.precompute_outer_robin_2d_coefficients(xx0, xx1, geo)
    b = _robin_modes(poly, rob) @ real_harmonics(phi, 1)
    y = field - 2 - radius**2
    np.testing.assert_allclose(b, (1+radius)*(2+3*radius**2+2*y), rtol=3e-13)
    amp, flux = _surface_increment(poly, geo, xx0, xx1, phi, radius, w/(2*len(phi)))
    np.testing.assert_allclose([amp, flux], [radius*(2+radius**2), -2*radius**3], rtol=3e-13)
