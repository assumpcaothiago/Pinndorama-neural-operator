import numpy as np

from pinndorama.solvers.punctures_3d.pn_target_convergence import delta_projection


def test_signed_native_grid_increment_keeps_frozen_orientation_and_unresolved_energy():
    modes = np.eye(4)[:2]
    change = np.array([-1., 2., -3., 4.])
    amplitudes, outside = delta_projection(modes, change)
    np.testing.assert_array_equal(amplitudes, [-1., 2.])
    np.testing.assert_allclose(outside, 5 / np.sqrt(30))
    np.testing.assert_array_equal(delta_projection(modes, -change)[0], -amplitudes)
    np.testing.assert_equal(delta_projection(modes, np.zeros(4))[1], 0.)
