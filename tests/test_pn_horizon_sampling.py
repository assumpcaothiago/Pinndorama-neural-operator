"""Verify the isolated-hole length scale and the volume rule for spin-adapted quadrature."""
import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import pn_core, pn_inputs, pn_model, pn_train
from pinndorama.solvers.punctures_3d_multipatch import config as patch_config
from pinndorama.solvers.punctures_3d_multipatch import coordinates


def test_two_scale_map_derivatives_and_center_limit():
    mass, chi = .4, .9
    radius = pn_core.single_hole_horizon_radius(mass, chi)
    def mapped(s):
        radial = coordinates.sinh_map_r_and_derivs(s, length=3.7, width=.22)
        return coordinates.focus_inner_shells(radial, mass, radius)
    r = np.array([0., .12, mass/2, .30, mass, .55])
    s = coordinates.sinh_map_s_from_r(r, length=3.7, width=.22)
    value, first, second, ratio = mapped(s)
    np.testing.assert_allclose(value[[0, 2, 4, 5]], [0, radius, mass, .55])
    np.testing.assert_allclose(ratio[0], first[0]**-2)
    np.testing.assert_allclose(ratio[1:], s[1:]/(value[1:]*first[1:]))
    step = 1e-6
    plus, minus = mapped(s+step), mapped(s-step)
    np.testing.assert_allclose((plus[0]-minus[0])/(2*step), first, rtol=1e-8)
    inside = [0,1,3,5]
    np.testing.assert_allclose(((plus[1]-minus[1])/(2*step))[inside], second[inside], atol=1e-7)
    assert np.all(mapped(np.linspace(0, 1, 500))[1] > 0)
    with pytest.raises(ValueError):
        pn_core.single_hole_horizon_radius(mass, 1.)


def test_per_hole_spin_order_and_quadrature():
    cfg = pn_model.load_config(solver_config_dir('punctures_3d')/'G18_wide_horizon_sampling.toml')
    patch = patch_config.load(cfg.run.source_path.parent/cfg.run.global_operator.patch_config)
    case = pn_inputs.PNCase((10.,10.,0.,0.,.9,0.,0.,0.),.034,.001)
    _, grid = pn_train._case_grid(cfg, patch, case)
    heavy, light = case.targets
    assert grid.heavy == (heavy, heavy/2)
    assert grid.light[0] == light
    np.testing.assert_allclose(grid.light[1], .5*light*np.sqrt(.19))
    assert pn_core.single_hole_horizon_radius(light,.9)==pn_core.single_hole_horizon_radius(light,-.9)
    for shifted in (False,True):
        args = ('ball_1', 73, 27, 24, grid.geometry, 5., grid.loss)
        baseline = coordinates.build_patch_meridian_grid(*args, shifted=shifted)
        focused = coordinates.build_patch_meridian_grid(*args, shifted=shifted,inner_horizon=grid.light)
        old, new = baseline['r_local'], focused['r_local']
        np.testing.assert_array_equal(new[old>=light],old[old>=light])
        assert np.count_nonzero(new < grid.light[1]) == np.count_nonzero(old < light/2)
        np.testing.assert_allclose(focused['J'], new**2 * focused['dr_ds'] * focused['sin_local'])
        neutral = coordinates.build_patch_meridian_grid(*args, shifted=shifted,inner_horizon=(light,light/2))
        np.testing.assert_array_equal(neutral['J'],baseline['J'])


def test_core_and_fourier_stages_use_their_configured_grids():
    directory = solver_config_dir('punctures_3d')
    cfg = pn_model.load_config(directory/'G19_wide_horizon_core_mass_corrections.toml')
    mass_cfg = pn_model.load_config(directory/'G17_wide_short_scale_core.toml')
    horizon_cfg = pn_model.load_config(directory/'G18_wide_horizon_sampling.toml')
    patch = patch_config.load(cfg.run.source_path.parent/cfg.run.global_operator.patch_config)
    case = pn_inputs.PNCase((10.,10.,0.,0.,.9,0.,0.,-.9),.034,.001)
    assert pn_train._case_grid(cfg, patch, case) == pn_train._case_grid(horizon_cfg, patch, case)
    assert pn_train._case_grid(cfg, patch, case, fourier=True) == pn_train._case_grid(mass_cfg, patch, case)
    assert pn_train._case_grid(horizon_cfg, patch, case, fourier=True) == pn_train._case_grid(horizon_cfg, patch, case)
