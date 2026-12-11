import numpy as np

from pinndorama.solvers.punctures_3d import pn_second_band


def test_measured_span_bounds_unobserved_tail_and_recovers_observed_modes():
    rng = np.random.default_rng(9090)
    first = np.eye(14)[:, :3]
    other = rng.normal(size=(14, 6)) + first @ rng.normal(size=(3, 6))
    other[:, 4:] = other[:, :2]  # two redundant measurements
    tail, _ = np.linalg.qr((np.eye(14) - first @ first.T) @ other[:, :4])
    tail = np.column_stack((tail[:, :2], np.eye(14)[:, -1]))
    truth = rng.normal(size=(37, 14))
    estimate, bound, count = pn_second_band.recover(
        np.eye(14), first, other, tail, truth @ first, truth @ other,
        np.sum(truth**2, axis=1), 1e-8)
    assert count == 4
    np.testing.assert_allclose(estimate[:, :2], truth @ tail[:, :2], atol=2e-12)
    assert np.all(np.linalg.norm(truth @ tail-estimate, axis=1) <= bound)
