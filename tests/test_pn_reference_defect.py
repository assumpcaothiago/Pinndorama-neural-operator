import numpy as np

from pinndorama.reproducibility.pn_reference_defect import laplacian4


def test_off_grid_laplacian_is_fourth_order_with_variable_physical_spacing():
    x = np.random.default_rng(814).uniform(-0.8, 1, (80, 3))
    h = np.linspace(0.06, 0.11, len(x))
    def field(z):
        return (z[:, 0]**6 + 0.3*z[:, 1]**4 + z[:, 2]**2 + z[:, 0]*z[:, 1]*z[:, 2])
    exact = 30*x[:, 0]**4 + 3.6*x[:, 1]**2 + 2
    coarse, fine = [laplacian4(field, x, scale*h, field(x)) for scale in (1, 0.5)]
    np.testing.assert_allclose(coarse - exact, 16*(fine - exact), rtol=1e-6, atol=1e-11)
