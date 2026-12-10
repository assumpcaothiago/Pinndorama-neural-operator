"""Known Fourier quadratures across the three-chart operator and checkpoint contract."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d_multipatch import (
    coordinates,
    jax_checkpoint,
    jax_config,
    jax_model,
    jax_train,
)


def _case():
    run = jax_config.load(
        solver_config_dir("punctures_3d_multipatch") / "GWJ05_cold.toml"
    )
    spec = replace(
        run.stages[0], feature_map="fourier_output", m_max=2, width=7, depth=1, rank=1
    )
    return replace(run, stages=(spec,))


def _known_field(xyz, run):
    # Independent polar formula for one sine hidden unit, one cosine bias per
    # patch and a monopole contributed by the unallocated final hidden unit.
    x, y, z = xyz.T
    rho = np.hypot(x, y)
    phi = np.arctan2(y, x)
    b = run.physics.zPunc
    lengths = np.array([run.geometry.R0_0, run.geometry.R0_1, run.geometry.R0_ext])
    z_centers = np.array([b, -b, 0.0])
    denom = np.sqrt(lengths**2 + rho[:, None] ** 2 + (z[:, None] - z_centers) ** 2)
    u_gate = (lengths[:2] / denom[:, :2]).mean(axis=1) / np.sqrt(1 + b * b)
    pu = coordinates.partition_of_unity_meridian(rho, z, run.geometry, b)
    chi = np.column_stack((pu["chi_0"], pu["chi_1"], pu["chi_ext"]))
    normalized_rho = rho[:, None] / denom
    dipole = normalized_rho * np.sin(phi)[:, None]
    quadrupole = (
        normalized_rho**2 * np.cos(2 * phi)[:, None] * np.array([0.3, -0.5, 0.8])
    )
    amplitudes = 0.125 + (dipole + quadrupole) * lengths / denom
    return u_gate * np.sum(chi * amplitudes, axis=1)


def test_known_modes_cartesian_axis_centers_and_partition_derivatives():
    run = _case()
    p = jax_train._initial_stage(run, 0)
    assert p["trunk_1_b"].shape == (3, 5, 1)
    for key in p:
        p[key] = np.zeros_like(p[key])
    p["branch_1_b"][:] = 1
    p["trunk_0_b"][:] = np.arctanh(0.5)
    p["trunk_1_w"][:, 2, 0] = 2.0
    p["trunk_1_w"][:, -1, 0] = 0.25
    p["trunk_1_b"][:, 3, 0] = [0.3, -0.5, 0.8]
    xyz = np.array(
        [
            [0.0, 0.0, 5.0],
            [0.0, 0.0, -5.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 4.4],
            [0.2, 0.1, 4.9],
            [2.1, 0.6, 5.0],
            [-0.5, 2.4, -5.0],
            [1.1, -4.0, 2.0],
            [4.0, 0.8, 10.0],
        ]
    )
    values, jets, _ = jax_model.make_stage_functions(run.geometry, run.physics)
    expected = _known_field(xyz, run)
    field, laplacian = jets(p, xyz)
    np.testing.assert_allclose(field, expected, rtol=2e-13, atol=1e-14)
    np.testing.assert_allclose(values(p, xyz), expected, rtol=2e-13, atol=1e-14)
    h = 0.001
    lap = np.zeros(len(xyz))
    for shift in h * np.eye(3):
        lap += (
            -_known_field(xyz + 2 * shift, run)
            + 16 * _known_field(xyz + shift, run)
            - 30 * expected
            + 16 * _known_field(xyz - shift, run)
            - _known_field(xyz - 2 * shift, run)
        ) / (12 * h * h)
    np.testing.assert_allclose(laplacian, lap, rtol=1e-6, atol=1e-8)


def test_zero_head_and_bandlimit_and_stage_contract(tmp_path):
    run = _case()
    spec = run.stages[0]
    xyz = np.array([[1.1, 0.5, 4.8], [0.4, 0.8, -4.7], [3.0, 2.5, 0.6]])
    field, _, _ = jax_model.make_stage_functions(run.geometry, run.physics)
    for kind, m_max in (("two_center", 0), ("fourier_output", 2)):
        stage = replace(spec, feature_map=kind, m_max=m_max, zero_trunk_head=True)
        this_run = replace(run, stages=(stage,))
        params = jax_train._initial_stage(this_run, 0)
        np.testing.assert_array_equal(field(params, xyz), np.zeros(len(xyz)))
        gradients = jax.grad(lambda active: jnp.sum(field(active, xyz)))(params)
        assert np.linalg.norm(gradients["trunk_1_w"]) > 0
        assert np.linalg.norm(gradients["trunk_1_b"]) > 0
        assert np.linalg.norm(gradients["branch_1_b"]) == 0

    p = jax_model.init_stage(19, 7, 1, depth=1, feature_map="fourier_output", m_max=2)
    path = tmp_path / "fourier.npz"
    jax_checkpoint.save(run, [p], path, None, [])
    loaded, _, _ = jax_checkpoint.load(run, path)
    phi = 0.29 + 2 * np.pi * np.arange(23) / 23
    ring = np.column_stack(
        (2.3 * np.cos(phi), 2.3 * np.sin(phi), np.full_like(phi, 5.0))
    )
    u = np.asarray(field(loaded[0], ring))
    np.testing.assert_array_equal(u, field(p, ring))
    assert np.max(np.abs(np.fft.rfft(u)[3:])) < 1e-12 * np.max(np.abs(u))
    with pytest.raises(ValueError, match="incompatible"):
        jax_checkpoint.load(replace(run, stages=(replace(spec, m_max=1),)), path)
    with pytest.raises(ValueError, match="n_phi"):
        jax_config.with_overrides(run, Nxx2=4)
