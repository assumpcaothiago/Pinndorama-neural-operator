"""Check the three-chart C06 trunk against its native radial and angular definitions."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import model as original_model
from pinndorama.solvers.punctures_3d.multistage import init_stage_trunk
from pinndorama.solvers.punctures_3d_multipatch import (
    coordinates,
    jax_c06_basis as basis,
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
        run.stages[0],
        feature_map="c06_tensor",
        m_max=2,
        n_core=3,
        n_outer=2,
        k_full=1,
        k_max=3,
        core_max=0.14,
        omega=36.0,
        width=4,
        depth=1,
        rank=2,
    )
    return replace(run, stages=(spec,))


def _original_spec(s):
    return dict(
        arch="azimuthal_fourier_rf_tanh",
        radial_basis="overlap",
        n_core=s.n_core,
        n_outer=s.n_outer,
        k_full=s.k_full,
        k_max=s.k_max,
        m_phi_max=s.m_max,
        omega=s.omega,
        core_max=s.core_max,
    )


def _numpy_field(run, params, coefficients, xyz):
    # Literal trig expressions independent of the polynomial recurrence and JAX AD.
    g, b, spec = run.geometry, run.physics.zPunc, run.stages[0]
    rho = np.hypot(xyz[:, 0], xyz[:, 1])
    phi = np.arctan2(xyz[:, 1], xyz[:, 0])
    poly = coordinates.partition_of_unity_meridian(rho, xyz[:, 2], g, b)
    coverage = np.column_stack((poly["chi_0"], poly["chi_1"], poly["chi_ext"]))
    radii = np.hypot(rho[:, None], xyz[:, 2, None] - np.array([b, -b, 0]))
    lengths = np.asarray((g.R0_0, g.R0_1, g.R0_ext))
    denom = np.sqrt(lengths**2 + radii**2)
    reciprocal = lengths / denom
    u_gate = np.mean(reciprocal[:, :2], axis=1) / np.sqrt(1 + b * b)
    values = np.zeros(len(xyz))
    for i, (radius, width) in enumerate(
        ((g.R2_0, g.sinhw_0), (g.R2_1, g.sinhw_1), (g.AMAX, g.sinhw_ext))
    ):
        s = coordinates.sinh_map_s_from_r(radii[:, i], length=radius, width=width)
        theta = np.arctan2(rho, xyz[:, 2] - (b, -b, 0)[i])
        a = s[:, None] * np.asarray(params["c06_w"])[i]
        offset = np.asarray(params["c06_b"])[i]
        radial = np.column_stack(
            (np.ones(len(xyz)), (np.tanh(offset + a) + np.tanh(offset - a)) / 2)
        )
        for m, trig, kf, km, nrf, nrc in original_model.azimuthal_mode_layout(
            _original_spec(spec)
        ):
            azimuth = (np.cos(m * phi) if trig == "cos" else np.sin(m * phi)) * (
                rho / denom[:, i]
            ) ** m
            c = np.asarray(coefficients[m, trig]).reshape(3, -1)[i]
            offset = 0
            for k in range(km + 1):
                nr = nrf if k <= kf else nrc
                polar = (radii[:, i] / denom[:, i]) ** k * np.cos(k * theta)
                damping = reciprocal[:, i] if m + k else 1.0
                values += (
                    coverage[:, i]
                    * azimuth
                    * polar
                    * damping
                    * (radial[:, :nr] @ c[offset : offset + nr])
                )
                offset += nr
    return spec.scale * u_gate * values


def test_original_c06_layout_initialization_and_checkpoint_contract(tmp_path):
    run = _case()
    p = jax_train._initial_stage(run, 0)
    spec = _original_spec(run.stages[0])
    seed = np.random.SeedSequence(run.seed).generate_state(4)[0]
    np.testing.assert_array_equal(
        np.r_[p["c06_w"][0], p["c06_b"][0]], init_stage_trunk(spec, int(seed))
    )
    c = basis.effective_coefficients(p, run.physics)
    for m, trig, kf, km, nrf, nrc in original_model.azimuthal_mode_layout(spec):
        assert len(c[m, trig]) == 3 * ((kf + 1) * nrf + (km - kf) * nrc)
        np.testing.assert_array_equal(c[m, trig], 0.0)
    path = tmp_path / "cold.npz"
    jax_checkpoint.save(run, [p], path, None, [])
    loaded, _, _ = jax_checkpoint.load(run, path)
    np.testing.assert_array_equal(loaded[0]["c06_w"], p["c06_w"])
    with pytest.raises(ValueError, match="architecture"):
        jax_checkpoint.load(
            replace(run, stages=(replace(run.stages[0], k_max=4),)), path
        )


def test_meridian_columns_and_global_field_and_derivatives():
    run = _case()
    p = jax_train._initial_stage(run, 0)
    s, b, g = run.stages[0], run.physics.zPunc, run.geometry
    rng = np.random.default_rng(79)
    effective = basis.effective_coefficients(p, run.physics)
    delta = {key: rng.normal(size=c.shape) for key, c in effective.items()}
    p = basis.add_readout(p, run.physics, delta)
    for key, coeff in basis.effective_coefficients(p, run.physics).items():
        np.testing.assert_allclose(coeff, delta[key], atol=2e-15)
    # Both punctures and the exterior chart origin, the axis, both blend annuli, far exterior.
    xyz = np.array(
        [
            [0, 0, b],
            [0, 0, -b],
            [0, 0, 0],
            [0, 0, b - 0.6],
            [0.3, 0.2, b + 0.1],
            [-1.8, 1.2, b],
            [-0.8, 2.0, -b],
            [6.0, 1.0, -0.7],
            [50.0, 75.0, 8.0],
        ]
    )
    values, jets, robin = jax_model.make_stage_functions(g, run.physics, s.scale)
    u, lap = jets(p, xyz)
    expected = _numpy_field(run, p, delta, xyz)
    np.testing.assert_allclose(u, expected, atol=2e-13)
    np.testing.assert_allclose(values(p, xyz), expected, atol=2e-13)
    step = 2.0e-4
    lap_fd = np.zeros(len(xyz))
    for d in step * np.eye(3):
        lap_fd += (
            -_numpy_field(run, p, delta, xyz + 2 * d)
            + 16 * _numpy_field(run, p, delta, xyz + d)
            - 30 * expected
            + 16 * _numpy_field(run, p, delta, xyz - d)
            - _numpy_field(run, p, delta, xyz - 2 * d)
        ) / (12 * step * step)
    np.testing.assert_allclose(lap, lap_fd, rtol=4e-6, atol=5e-7)
    rho = np.hypot(xyz[:, 0], xyz[:, 1])
    phi = np.arctan2(xyz[:, 1], xyz[:, 0])
    meridian = np.column_stack((rho, np.zeros_like(rho), xyz[:, 2]))
    sums = np.zeros((3, len(xyz)))
    for m in basis.modes(p):
        _, columns, boundary = basis.make_basis_functions(g, run.physics, s.scale, m)
        v, l = columns(p, meridian)
        r = boundary(p, meridian)
        for trig in (("cos", "sin") if m else ("cos",)):
            wave = np.cos(m * phi) if trig == "cos" else np.sin(m * phi)
            sums += np.stack([a @ delta[m, trig] for a in (v, l, r)]) * wave
    np.testing.assert_allclose(
        sums, np.stack([u, lap, robin(p, xyz)]), rtol=5e-13, atol=5e-12
    )
    grad = jax.grad(lambda active: jnp.sum(values(active, xyz)))(p)
    for name in ("c06_w", "c06_b", "branch_1_b"):
        assert np.isfinite(grad[name]).all() and np.linalg.norm(grad[name]) > 0
