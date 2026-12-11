from types import SimpleNamespace

import numpy as np

from pinndorama.solvers.punctures_3d import pn_campaign_score as score


def test_ring_contraction_matches_general_reference_including_foci_and_far_field(monkeypatch):
    rng = np.random.default_rng(150986)
    tensor = rng.normal(size=(10, 11, 12))
    header = SimpleNamespace(physics={"zPunc": 5.}, npoints_phi=10, npoints_B=11, npoints_A=12)
    monkeypatch.setattr(score.reference, "load_tpspec01_coefficients", lambda _: (header, tensor))
    phi = (np.arange(32) + .5) * (2 * np.pi / 32) - np.pi
    rho = np.array([0., 0., .03, 1., 20., 5e5])
    z = np.array([5., -5., -4.97, .1, -30., 6e5])
    cart = np.stack(np.broadcast_arrays(rho[:, None] * np.cos(phi), rho[:, None] * np.sin(phi), z[:, None]),
                    axis=-1).reshape(-1, 3)
    # The direct evaluator's azimuth at the two axis points is zero. Only the axisymmetric
    # coefficient is regular for arbitrary meridional polynomials at those points.
    tensor[1:] = 0.
    grid = SimpleNamespace(phi_1d=phi, cartesian=cart)
    out, _ = score.reference_rings("synthetic", grid)
    np.testing.assert_allclose(out, score.reference.evaluate_tpspec01_cancellation_free("synthetic", cart),
                               rtol=2e-12, atol=8e-15)
    tensor[1:] = rng.normal(size=tensor[1:].shape) / 30
    grid.cartesian = cart[2 * len(phi):]
    out, _ = score.reference_rings("synthetic", grid)
    np.testing.assert_allclose(out, score.reference.evaluate_tpspec01_cancellation_free("synthetic", grid.cartesian),
                               rtol=2e-12, atol=8e-15)
