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


def test_third_coupled_newton_step_advances_field_foci_masses_and_robin(monkeypatch):
    from pinndorama.solvers.punctures_3d import pn_newton_teacher as teacher
    # Synthetic actions make every state update observable without a production-sized solve.
    values = {key: 0.0 for key in teacher.NativeState._fields}
    init = teacher.NativeState(**values)
    history = []

    def step(*args, mode_matrix):
        current = teacher.NativeState(*args[:-1])
        history.append((current.u, current.lap, current.boundary, current.focus, current.masses))
        return 2.0, 3.0, 4.0, current.boundary+5.0, 6.0, current.masses+7.0, {}

    monkeypatch.setattr(teacher, "_step", step)
    assert [r[2] for r in teacher.native_steps(init, 0, 3)] == [2.0, 4.0, 6.0]
    assert history == [(0., 0., 0., 0., 0.), (3., 4., 5., 6., 7.), (6., 8., 10., 12., 14.)]


def test_signed_forecast_and_preregistered_joint_gate():
    from pinndorama.solvers.punctures_3d.pn_predictive_newton import Field, trust
    coarse = Field(np.array([3., -4.]), np.array([1., -2.]), np.array([4., 8.]))
    fine = Field(np.array([4., -6.]), np.array([3., -1.]), np.array([3., 4.]))
    result = fine.forecast(coarse, 0.5)
    np.testing.assert_array_equal(result.value, [4.5, -7.])
    np.testing.assert_array_equal(result.focus, [4., -0.5])
    np.testing.assert_array_equal(result.amplitude, [2.5, 2.])
    def error(values):
        return dict(fields={k: {"rel_l2": v} for k,v in zip(("r_lt_15","all"), values[:2])},
                    signed_bare_relative=values[2:])
    settings = dict(field_and_mass_tolerance=1e-5, minimum_improvement=2.)
    assert trust(error([5e-6,4e-6,-1e-5,4e-6]), error([2e-5,1e-5,1e-6,1e-6]), settings)
    assert not trust(error([5e-6,4e-6,-1e-5,4e-6]), error([1.9e-5,1e-5,1e-6,1e-6]), settings)
    assert not trust(error([5e-6,4e-6,1e-6,-1.1e-5]), error([5e-5,1e-5,1e-6,1e-6]), settings)
