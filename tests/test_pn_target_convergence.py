import numpy as np

from pinndorama.solvers.punctures_3d.pn_target_convergence import delta_projection


def test_signed_native_grid_increment_keeps_frozen_orientation_and_unresolved_energy():
    modes = np.eye(4)[:2]
    change = np.array([-1.0, 2.0, -3.0, 4.0])
    amplitudes, outside = delta_projection(modes, change)
    np.testing.assert_array_equal(amplitudes, [-1.0, 2.0])
    np.testing.assert_allclose(outside, 5 / np.sqrt(30))
    np.testing.assert_array_equal(delta_projection(modes, -change)[0], -amplitudes)
    np.testing.assert_equal(delta_projection(modes, np.zeros(4))[1], 0.0)


def test_signed_extrapolation_predicts_a_distinct_finer_grid_and_continuum():
    from pinndorama.solvers.punctures_3d.pn_predictive_grid import increment_gain

    limit = np.array([0.7, -1.1, 0.0])
    direction = np.array([-33.2, 8.9, 100.0])
    value = lambda n: limit + direction / n**2.5
    for n in (384, 512, np.inf):
        guess = value(256) + increment_gain(160, 256, n, 2.5) * (value(256) - value(160))
        np.testing.assert_allclose(guess, value(n), rtol=0, atol=3e-16)
