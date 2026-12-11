"""Validate the Fourier contraction used when differentiating the complete frozen spatial network."""

import jax
import jax.numpy as jnp
import numpy as np

from pinndorama.solvers.punctures_3d import (
    config,
    pn_patch_student as patch,
    pn_recentered_newton as stage,
    pn_snapshot_charts as charts,
)


def test_contracted_trunk_and_chart_jets_match_cartesian_pointwise_replay():
    config.enable_jax_x64()
    spec = patch.Trunk(75, 3, 2, 2, 2, 4, 0.22, 8.0)
    chart_spec = charts.Spec(8, 6, 2, 16, 12, 0.1, 0.025, 1e-6)
    params = patch._template(spec)
    rng = np.random.default_rng(8104)
    weights = tuple(
        jnp.asarray(
            rng.normal(
                size=(
                    sum(np.prod(params[k].shape[:3]) for k in patch.basis._parts(params, m, "cos")),
                    1 if m == 0 else 2,
                )
            )
        )
        for m in range(3)
    )
    scales = (
        jnp.array([1.0, 1.0, 4.0]),
        jnp.array([0.4, 0.35, 0.4]),
        jnp.array([0.2, 0.13, 8.0]),
        jnp.array([5.0, -5.0, 0.0]),
        patch.Windows(1.0, 2.0, 1.0, 2.0),
        jnp.array([1.0, 1.0]),
    )
    radii, units = jnp.array([2.0, 2.0, 1000.0]), jnp.array([0.01, 0.002, 0.25])
    c = jnp.asarray(rng.normal(size=chart_spec.shape[:-1]))
    phase_angle = 0.46
    phase = jnp.array(
        [1.0, jnp.cos(phase_angle), jnp.sin(phase_angle), jnp.cos(2 * phase_angle), jnp.sin(2 * phase_angle)]
    )
    rz = jnp.array([[0.3, 5.14], [1.45, -4.69], [3.5, 2.33]])
    points = jnp.column_stack((rz[:, 0] * jnp.cos(phase_angle), rz[:, 0] * jnp.sin(phase_angle), rz[:, 1]))

    def point(xyz):
        rho = jnp.hypot(xyz[0], xyz[1])
        angle = jnp.arctan2(xyz[1], xyz[0])
        pt = jnp.array([[rho, 0.0, xyz[2]]])
        first = patch._forward_kernel(spec)(params["c06_w"], params["c06_b"], scales, weights, pt)[0]
        second = charts.physical_modes(chart_spec, pt, scales, radii, units, c)[0]
        phase = jnp.array([1.0, jnp.cos(angle), jnp.sin(angle), jnp.cos(2 * angle), jnp.sin(2 * angle)])
        return (first + second) @ phase

    fn = stage.spatial_kernel(spec, chart_spec)
    value, lap, bc = fn(rz, params["c06_w"], params["c06_b"], scales, weights, radii, units, c)
    truth = jax.vmap(point)(points)
    np.testing.assert_allclose(value @ phase, truth, rtol=5e-12, atol=2e-12)
    expected = jnp.trace(jax.vmap(jax.hessian(point))(points), axis1=1, axis2=2)
    np.testing.assert_allclose(lap @ phase, expected, rtol=3e-11, atol=4e-12)
    expected = (1 + jnp.linalg.norm(points, axis=1)) * (
        truth + jnp.sum(points * jax.vmap(jax.grad(point))(points), axis=1)
    )
    np.testing.assert_allclose(bc @ phase, expected, rtol=3e-11, atol=4e-12)
