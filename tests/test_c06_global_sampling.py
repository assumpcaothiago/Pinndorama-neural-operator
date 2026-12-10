"""Check that changing C06 sampling preserves the native PDE and Robin measure."""

import math

import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import config, coordinates, global_sampling, multistage
from pinndorama.solvers.punctures_3d_multipatch import config as patch_config
from pinndorama.solvers.punctures_3d_multipatch import coordinates as patch_coords
from pinndorama.solvers.punctures_3d_multipatch import jax_grid


@pytest.fixture(scope="module")
def cases():
    native = config.load(solver_config_dir("punctures_3d") / "C06_multistage_3d.toml")
    patch = patch_config.load(
        solver_config_dir("punctures_3d_multipatch") / "MP01_gw150914_monopole_robin_3d.toml"
    )
    return native, patch


def test_prolate_inverse_near_axis_segment_and_punctures(cases):
    run, _ = cases
    rho = np.array([0., 0., 1e-13, 1e-12, 1e-8, 1e-7, .5, 4e5])
    z = np.array([-5., .25, 0., 4.99, 5., -5.000001, -8.5, 7e5])
    s, theta = global_sampling.native_meridian(rho, z, run.geometry)
    new_rho, _, new_z = coordinates.xx_to_cart(s, theta, 0., run.geometry)
    np.testing.assert_allclose(new_rho, rho, rtol=2e-11, atol=2e-15)
    np.testing.assert_allclose(new_z, z, rtol=2e-15, atol=3e-15)


def test_exterior_chart_terminates_on_native_spheroid_with_correct_volume():
    radius, b, extent = 20., 5., 9.
    r = np.array([1., 11., 20.])
    angles = np.array([.1, 1.2, 2.4])
    def mapped(rad):
        return global_sampling._extend_to_outer_spheroid(
            rad * np.sin(angles), rad * np.cos(angles), np.ones_like(rad),
            outer_radius=radius, focal_length=b, ball_extent=extent,
        )
    rho, z, volume = mapped(r)
    np.testing.assert_allclose((rho[-1] / radius)**2 + z[-1]**2 / (radius**2 + b**2), 1.)
    np.testing.assert_allclose((rho[0], z[0], volume[0]), (r[0]*np.sin(angles[0]), r[0]*np.cos(angles[0]), 1.))
    plus, minus = mapped(r + 1e-4), mapped(r - 1e-4)
    derivative = (np.hypot(*plus[:2]) - np.hypot(*minus[:2])) / 2e-4
    np.testing.assert_allclose(volume, (np.hypot(rho, z) / r)**2 * derivative, rtol=1e-9)


@pytest.mark.parametrize("shifted", [False, True])
def test_patch_row_weight_matches_physical_c06_density_and_native_robin(cases, shifted):
    run, patch = cases
    spec = dict(run.architecture.stages[0], Nxx1=14, Nxx2=12)
    counts = (12, 9, 32, 15)
    grid = global_sampling.build_global_patch_grid(run, spec, patch, counts, shifted=shifted)
    nphi = spec["Nxx2"]
    assert sum(grid["counts"]) == grid["xx0_flat"].size * nphi
    assert grid["src_3d"].shape == (grid["xx0_flat"].size, nphi)
    assert np.all(np.isfinite(grid["src_3d"]))
    angles = multistage._cell_centers_1d(0, math.pi, spec["Nxx1"])
    if shifted:
        angles = multistage._midpoint_1d(angles, 0, math.pi)
    np.testing.assert_array_equal(grid["rob"]["xx1"], angles)
    np.testing.assert_allclose(grid["w_bc_1d"], 1 / np.sqrt(angles.size * nphi))
    # Check per-row density via an independently implemented analytic physical weight.
    # The patch and spheroid differ in the far field by O((b/AMAX)^2).
    physical = []
    for chart, nr, nt in (("ball_0", 12, 9), ("ball_1", 12, 9), ("ext", 32, 15)):
        rows = patch_coords.build_patch_meridian_grid(
            chart, nr, nt, nphi, patch.geometry, run.physics.zPunc, patch.loss, shifted=shifted
        )
        q = jax_grid.c06_physical_weight(
            rows["pu"]["rho"], rows["pu"]["z"], focal_length=run.geometry.bScale,
            outer_radius=run.geometry.AMAX,
        )
        physical.append(np.sqrt(q * rows["p_coverage"] * rows["dxi"] * rows["J"]))
    np.testing.assert_allclose(
        grid["w_int_2d"] * grid["pde"]["J"], np.concatenate(physical), rtol=2e-10,
    )
    if not shifted:
        # Removing the C06 axis factor leaves a uniform native-coordinate integral.
        # Its exact mean for sin²(πs) sin²(theta) is 1/4.
        pde = grid["pde"]
        measure = grid["w_int_2d"]**2 * np.maximum(pde["tanh0"], 1e-4) * np.maximum(pde["sin1"], 1e-6)
        probe = np.sin(np.pi * pde["xx0"])**2 * pde["sin1"]**2
        np.testing.assert_allclose(nphi * (measure @ probe), 0.25, rtol=5e-4)
