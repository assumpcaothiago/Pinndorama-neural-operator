import jax
import numpy as np

from pinndorama.solvers.punctures_3d.pn_chart_attainability import constrained_amplitudes


def test_spatial_fit_obeys_focal_and_monopole_constraints():
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(97)
    design = rng.normal(size=(70, 12))
    constraints = rng.normal(size=(3, 12))
    planted = rng.normal(size=12)
    target = design @ planted + 0.02 * rng.normal(size=70)
    controls = constraints @ planted
    fit, info = constrained_amplitudes(design, target, constraints, controls)
    np.testing.assert_allclose(constraints @ fit, controls, atol=2e-13, rtol=0.0)
    projected_gradient = design.T @ (design @ fit - target)
    _, _, vh = np.linalg.svd(constraints, full_matrices=True)
    np.testing.assert_allclose(vh[3:] @ projected_gradient, 0.0, atol=2e-12, rtol=0.0)
    assert info["free_condition"] < 10.0
