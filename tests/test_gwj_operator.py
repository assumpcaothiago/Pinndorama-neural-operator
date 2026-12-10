"""Independent checks for the Cartesian GW150914 JAX residual and outer condition."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d_multipatch import (
    config,
    coordinates,
    jax_operator,
    multistage,
    operator,
)


@pytest.fixture
def run():
    config.enable_jax_x64()
    return config.load(
        solver_config_dir("punctures_3d_multipatch")
        / "MP01_gw150914_monopole_robin_3d.toml"
    )


def _patch_polynomials(x, y, z):
    return (1.0 + 0.23 * x + 0.1 * y * z, -0.4 + 0.13 * y * y, 0.7 + 0.21 * z)


def test_blended_field_jets_against_independent_cartesian_stencil(run):
    geometry, b = run.geometry, run.physics.zPunc

    def raw(xyz):
        weights = jax_operator.partition_weights(xyz, geometry, b)
        return jnp.dot(weights, jnp.stack(_patch_polynomials(*xyz)))

    def field(points):
        x, y, z = points.T
        pu = coordinates.partition_of_unity_meridian(np.hypot(x, y), z, geometry, b)
        w = (pu["chi_0"], pu["chi_1"], pu["chi_ext"])
        total = sum(v * f for v, f in zip(w, _patch_polynomials(x, y, z)))
        return total / np.sqrt(1.0 + x * x + y * y + z * z)

    # Both centers, poles, two off-axis overlaps, the middle of a switching
    # window, the two transition endpoints, exterior origin and far zone.
    points = np.array(
        [
            [0, 0, b],
            [0, 0, -b],
            [0, 0, b + 2.2],
            [1.5, 2.1, b + 0.3],
            [-1.2, -2.0, -b + 0.5],
            [(geometry.R1_0 + geometry.R2_0) / 2, 0, b],
            [geometry.R1_0, 0, b],
            [geometry.R2_0, 0, b],
            [0, 0, 0],
            [5, 6, -8],
        ],
        dtype=np.float64,
    )
    u, lap = jax.jit(jax.vmap(lambda pt: jax_operator.field_jets(raw, pt)))(points)
    expected = field(points)
    spacing = 0.002
    fd = np.zeros_like(expected)
    for offset in spacing * np.eye(3):
        fd += (
            -field(points + 2 * offset)
            + 16 * field(points + offset)
            - 30 * expected
            + 16 * field(points - offset)
            - field(points - 2 * offset)
        ) / (12 * spacing**2)
    assert u.dtype == jnp.float64
    np.testing.assert_allclose(u, expected, rtol=3e-14, atol=1e-14)
    np.testing.assert_allclose(lap, fd, rtol=1e-7, atol=3e-9)


def test_outer_robin_and_far_field_envelope(run):
    direction = jnp.asarray([2.0, 3.0, 6.0]) / 7
    xyz = run.geometry.AMAX * direction
    radius = run.geometry.AMAX
    env = 1.0 / np.sqrt(1 + radius**2)
    constant = lambda pt: jnp.ones((), dtype=pt.dtype)
    _, lap = jax_operator.field_jets(constant, xyz)
    np.testing.assert_allclose(lap, -3 * env**5, rtol=2e-14, atol=0)
    np.testing.assert_allclose(
        jax_operator.robin(constant, xyz), (1 + radius) * env**3, rtol=2e-14, atol=0
    )
    # With a nonconstant raw field, exercise the radial derivative term too.
    linear = lambda pt: 0.7 + 0.21 * pt[2]
    radial = 0.21 * float(xyz[2])
    exact_robin = (1 + radius) * (env * radial + env**3 * (0.7 + radial))
    np.testing.assert_allclose(jax_operator.robin(linear, xyz), exact_robin, rtol=2e-14)


def test_weighted_nonlinear_rows_and_gradient_match_trusted_operator(run):
    from pinndorama.solvers.punctures_3d_multipatch.jax_grid import build_rows

    shape = (9, 7, 12, 8, 8)
    grid = multistage.get_grid_system(*shape, run.geometry, run.physics, run.loss)
    interior, bc = build_rows(
        run.geometry,
        run.physics,
        run.loss,
        ball_n0=9,
        ball_n1=7,
        ext_n0=12,
        ext_n1=8,
        n_phi=8,
    )
    nphi = shape[-1]
    amp = 0.02
    expected_rows, expected_grad = [], []
    for pg, src in zip(grid["patches"], grid["sources"]):
        env = (1 + pg["pu"]["r_ext"] ** 2) ** -0.5
        u = np.broadcast_to(amp * env[:, None], (env.size, nphi))
        nonlinear, du, positive, _ = operator.evaluate_nonlinear_source_and_du(u, src)
        assert positive
        weight = pg["row_weight_on_rh"][:, None]
        expected_rows.append(
            (weight * (nonlinear - 3 * amp * env[:, None] ** 5)).ravel()
        )
        expected_grad.append(
            (weight * (du * env[:, None] - 3 * env[:, None] ** 5)).ravel()
        )
    env = (1 + jnp.sum(jnp.asarray(interior["xyz"]) ** 2, axis=1)) ** -0.5

    def rows(scale):
        return jax_operator.weighted_hamiltonian(
            scale * env, -3 * scale * env**5, interior
        )

    actual, grad = jax.jvp(rows, (amp,), (1.0,))
    np.testing.assert_allclose(
        actual, np.concatenate(expected_rows), rtol=1e-12, atol=1e-14
    )
    np.testing.assert_allclose(
        grad, np.concatenate(expected_grad), rtol=1e-12, atol=1e-14
    )
    expected_bc_w = np.repeat(grid["rob"]["row_weight"], nphi)
    np.testing.assert_array_equal(bc["row_weight"], expected_bc_w)
