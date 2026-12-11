"""Physical volume, radial derivative, and sign checks for the high-order flux audit."""

from dataclasses import replace

import jax.numpy as jnp
import numpy as np

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import coordinates, pn_flux_audit as flux, pn_inputs, pn_model


def test_prolate_sphere_integral_and_analytic_outer_flux():
    cfg = pn_model.load_config(solver_config_dir("punctures_3d") / "G13_pn_target.toml")
    case = pn_inputs.PNCase(cfg.center, .093, .001)
    radius = 24.
    geom = replace(cfg.run.geometry, AMAX=radius, bScale=case.inputs[1]/2, SINHWAA=.4)
    rule = (89, 89, 17, .371)
    grid, weights, *_ = flux._quadrature(geom, *rule)
    pde = grid["pde"]
    r = coordinates.spherical_radius_from_xx(pde["xx0"], pde["xx1"], geom)
    assert np.max(r) < radius
    dvol = weights*pde["J"]*rule[2]
    np.testing.assert_allclose(np.sum(dvol), radius**3/3, rtol=2e-14)

    # u=(4+r²)^(-1/2) has -laplacian(u)=12(4+r²)^(-5/2).
    exact_flux = radius**3 / (4 + radius**2)**1.5
    integrated = np.sum(dvol * 12*(4 + r*r)**-2.5)
    np.testing.assert_allclose(integrated, exact_flux, rtol=5e-11)
    def rings(xx0, xx1, phi):
        r = coordinates.spherical_radius_from_xx(xx0, xx1, geom, xp=jnp)
        return jnp.broadcast_to((4 + r*r)[:, None]**-.5, (len(xx0), len(phi)))
    foci = np.full(2, 1/np.hypot(2., geom.bScale))
    data = flux.prepare_flux(replace(cfg.run, geometry=geom), case, rings, foci, rule)
    np.testing.assert_allclose(data.flux, exact_flux, rtol=2e-14)
    np.testing.assert_array_equal(data.focus_u, foci)
    np.testing.assert_array_equal(data.targets, case.targets)
    assert data.u.shape == data.weighted_source.shape == (rule[0]*rule[1], rule[2])
    assert data.greens.shape == (rule[0]*rule[1], 2)
    # Install the manufactured regular field's physical RHS to evaluate the
    # complete Green identity at the displaced foci, including the finite sphere.
    rhs = (weights*pde["J"]*12*(4 + r*r)**-2.5)[:, None] * (1 + data.u)**7
    measured = flux._measure(replace(data, weighted_source=rhs), np.zeros(2), rule)
    np.testing.assert_allclose(measured["focal_green_field"], foci, rtol=2e-10, atol=2e-12)
    assert np.min(np.abs(data.focal_boundary)) > 1e-5
