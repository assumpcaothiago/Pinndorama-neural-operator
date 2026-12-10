import jax
import numpy as np

from pinndorama.solvers.punctures_3d import pn_aligned_train, pn_model


def test_integrated_equation_recovers_scale_with_field_dependent_masses():
    jax.config.update("jax_enable_x64", True)
    expected = 1.003
    targets = np.array([.55, .45])
    focus = np.array([.07, .12])
    greens = np.array([[.11, .7], [.21, .18], [.16, .08]])
    field = np.array([[.01, .012], [.006, .005], [.002, .003]])
    source = np.array([[.05, .1], [.03, .06], [.3, .02]])
    masses = np.asarray(pn_model.bare_masses(targets, expected * focus, 10.))
    psi = 1 + (greens @ masses)[:, None] + expected * field
    flux = np.sum(source / psi**7) / expected
    scale, final, initial = pn_aligned_train._physical_scale(field, focus, flux, source, greens, 10., targets)
    np.testing.assert_allclose(scale, expected, atol=1e-14, rtol=0)
    assert abs(final) < 1e-14 and abs(initial) > 1e-3
