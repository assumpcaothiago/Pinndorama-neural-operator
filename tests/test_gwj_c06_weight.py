"""Compare the physical loss density to the native C06 operator weights."""

import math
from dataclasses import replace

import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import config as native_config, coordinates as native
from pinndorama.solvers.punctures_3d import multistage as native_fit
from pinndorama.solvers.punctures_3d_multipatch import jax_config, jax_grid, jax_moment


def test_physical_density_reproduces_native_c06_rows_and_merit():
    run = native_config.load(solver_config_dir("punctures_3d") / "C06_multistage_3d.toml")
    g = run.geometry
    n0, n1, nphi = (run.architecture.stages[0][key] for key in ("Nxx0", "Nxx1", "Nxx2"))
    s, theta = np.meshgrid(
        (np.arange(n0) + 0.5) / n0, (np.arange(n1) + 0.5) * math.pi / n1, indexing="ij"
    )
    s, theta = s.ravel(), theta.ravel()
    rho, _, z = native.xx_to_cart(s, theta, np.zeros_like(s), g)
    jac = native.volume_element_from_xx(s, theta, g)
    weight = native_fit._interior_row_weights_2d(
        np.sin(theta), np.tanh(s / g.SINHWAA), n_phi=nphi,
        interior_weight=1.0, residual_weighting=run.loss.residual_weighting,
    )
    q = jax_grid.c06_physical_weight(rho, z, focal_length=g.bScale, outer_radius=g.AMAX)
    cell = (2 * math.pi**2) / (n0 * n1 * nphi)
    np.testing.assert_allclose(np.sqrt(q * jac * cell), weight * jac, rtol=3e-13)
    residual = np.cos(2 * theta) / (1 + rho**2 + z**2)**1.5
    np.testing.assert_allclose(np.sum(q * jac * cell * residual**2),
                               np.sum((weight * jac * residual)**2), rtol=2e-14)


def test_native_axis_clipping_and_focal_limits():
    g = native_config.load(
        solver_config_dir("punctures_3d") / "C06_multistage_3d.toml"
    ).geometry
    s = np.array([1e-11, 1e-8, 0.13, 0.6])
    theta = np.array([0.7, math.pi - 0.3, 1e-9, math.pi - 2e-8])
    rho, _, z = native.xx_to_cart(s, theta, np.zeros_like(s), g)
    expected = native.volume_element_from_xx(s, theta, g) / (
        2 * math.pi**2 * np.maximum(np.tanh(s / g.SINHWAA), 1e-4)
        * np.maximum(np.sin(theta), 1e-6)
    )
    q = jax_grid.c06_physical_weight(rho, z, focal_length=g.bScale, outer_radius=g.AMAX)
    np.testing.assert_allclose(q, expected, rtol=1e-12, atol=0)
    axis_z = np.array([-g.AMAX, -g.bScale, 0., g.bScale, g.AMAX])
    np.testing.assert_array_equal(
        jax_grid.c06_physical_weight(0., axis_z, focal_length=g.bScale, outer_radius=g.AMAX),
        np.zeros_like(axis_z),
    )


@pytest.mark.parametrize("kind", ["train", "guard", "audit"])
def test_only_residual_weights_change_across_multipatch_grids(kind):
    path = solver_config_dir("punctures_3d_multipatch")
    base = jax_config.load(path / "GWJ14_c06_guard_frozen.toml")
    weighted = jax_config.load(path / "GWJ16_c06_weight.toml")
    assert weighted.stages == base.stages and weighted.collocation == base.collocation
    small = jax_config.GridSizes(9, 7, 16, 9, 12)
    base, weighted = (replace(run, collocation=small) for run in (base, weighted))
    plain, changed = (jax_grid.build_grid(run, kind) for run in (base, weighted))
    a, b = plain[0], changed[0]
    for key in a.keys() - {"weight_on_rh"}:
        np.testing.assert_array_equal(a[key], b[key])
    for key in plain[1]:
        np.testing.assert_array_equal(plain[1][key], changed[1][key])
    v0, omega0 = jax_moment.physical_quadrature(base, plain)
    v1, omega1 = jax_moment.physical_quadrature(weighted, changed)
    np.testing.assert_allclose(v1, v0, rtol=3e-12, atol=0)
    np.testing.assert_array_equal(omega1, omega0)
    x, y, z = b["xyz"].T
    q = jax_grid.c06_physical_weight(np.hypot(x, y), z, focal_length=base.physics.zPunc,
                                     outer_radius=base.geometry.AMAX)
    np.testing.assert_allclose(b["weight_on_rh"]**2, q * v0 * (4 * math.pi), rtol=3e-12)
    assert not np.allclose(a["weight_on_rh"], b["weight_on_rh"])
