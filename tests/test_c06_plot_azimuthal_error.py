"""Check physical ring alignment and averaging for the meridional error maps."""

from types import SimpleNamespace

import numpy as np

from pinndorama.solvers.punctures_3d import plot_azimuthal_error as plots


def test_average_preserves_sign_changing_errors_and_separate_stages(monkeypatch):
    geom = SimpleNamespace(bScale=5.0, AMAX=1e6, SINHWAA=0.07)
    rho = np.array([[0.125, 2.0], [20.0, 1200.0]])
    z = np.array([[-5.0, 0.75], [19.0, -900.0]])

    def reference(path, xyz, *, batch_size):
        x, y, z = xyz.T
        return x + 2 * y + z

    def prediction(amplitude, xx0, xx1, phi, geometry):
        a = geometry.AMAX * np.sinh(xx0 / geometry.SINHWAA) / np.sinh(1 / geometry.SINHWAA)
        rho = (a * np.sin(xx1))[:, None]
        z = (np.hypot(a, geometry.bScale) * np.cos(xx1))[:, None]
        return rho * (np.cos(phi) + 2 * np.sin(phi)) + z + amplitude * np.cos(phi)

    monkeypatch.setattr(plots, "evaluate_tpspec01_cancellation_free", reference)
    monkeypatch.setattr(plots.model, "forward_meridian_phi_numpy", prediction)
    maps = plots.mean_absolute_ring_errors(SimpleNamespace(geometry=geom), [1, 0], None, rho, z, 4)
    np.testing.assert_allclose(maps[0], np.full(rho.shape, np.sqrt(0.5)), atol=1e-10, rtol=0)
    np.testing.assert_allclose(maps[1], np.zeros_like(rho), atol=1e-10)
