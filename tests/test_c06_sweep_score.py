"""Finite-ring Parseval and normalization tests for sweep checkpoint comparisons."""

import numpy as np
import pytest

from pinndorama.solvers.punctures_3d.c06_sweep_score import modal_error


@pytest.mark.parametrize("n_phi", [7, 8])
def test_modal_squared_error_uses_ring_weight_and_nyquist(n_phi):
    phi = 2 * np.pi * np.arange(n_phi) / n_phi
    top = n_phi // 2
    error = np.stack((1 + 2 * np.cos(2 * phi), 3 * np.cos(top * phi)))
    weights = np.broadcast_to(np.array([[2.], [5.]]), error.shape)
    result = modal_error(error, weights)
    expected = np.zeros(top + 1)
    expected[[0, 2, top]] = [2, 4, 45 if n_phi % 2 == 0 else 22.5]
    np.testing.assert_allclose(result["squared_error_by_m"], n_phi * expected, atol=1e-12)
    np.testing.assert_allclose(result["fraction_by_m"], expected / expected.sum(), atol=1e-14)
    assert result["squared_error"] == pytest.approx(np.sum(weights * error**2))


def test_zero_error_has_no_relative_modal_fractions():
    assert modal_error(np.zeros((1, 4)), np.ones((1, 4)))["fraction_by_m"] is None
