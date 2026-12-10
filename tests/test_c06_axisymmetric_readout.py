"""An m=0 update must still fit every mode of the nonlinear residual."""
import numpy as np
import pytest

from pinndorama.solvers.punctures_3d.axisymmetric_readout import ring_linear_system


@pytest.mark.parametrize("constant_derivative", [False, True])
def test_ring_reduction_matches_explicit_jacobian(constant_derivative):
    rng = np.random.default_rng(903)
    points, nphi, nfeatures, nboundary = 17, 9, 7, 5
    field, linear = rng.normal(size=(2, nfeatures, points))
    robin = rng.normal(size=(nfeatures, nboundary))
    derivative = rng.normal(size=(points, nphi))
    if constant_derivative:
        derivative[:] = 4.0
    jac = linear.T[:, None, :] + derivative[:, :, None] * field.T[:, None, :]
    residual = rng.normal(size=(points, nphi))
    boundary = rng.normal(size=(nboundary, nphi))
    wi = rng.uniform(size=points)
    wb = rng.uniform(size=nboundary)
    eps = 0.37
    a = np.vstack(((eps*wi[:, None, None]*jac).reshape(-1, nfeatures),
                   np.repeat((eps*wb[:, None]*robin.T), nphi, axis=0)))
    b = np.concatenate(((wi[:, None]*residual).ravel(), (wb[:, None]*boundary).ravel()))
    ac, bc = ring_linear_system((field, linear, robin), (residual, boundary, derivative),
                                {"w_int_2d": wi, "w_bc_1d": wb}, eps)
    np.testing.assert_allclose(ac.T @ ac, a.T @ a, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(ac.T @ bc, a.T @ b, atol=1e-12, rtol=1e-12)
