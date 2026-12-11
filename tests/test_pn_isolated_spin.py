"""Check the normalized spin branch, its Cartesian derivatives and the standalone physics trainer."""
from dataclasses import asdict
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import checkpoint, pn_isolated_spin as spin, pn_isolated_train, pn_model


def sample_kernel():
    nodes = (1 - np.cos(np.pi * np.arange(5) / 4)) / 2
    profiles = np.array([0.51, -0.02, 0.01, 0.03, 0.012, 0.02, -0.01, 0.01])
    return spin.unpack(dict(nodes=nodes, weights=(1 + nodes[:, None] ** 2) * profiles[None, :],
                            centers=np.array([-0.5, 1.5]), slopes=np.array([2.0, 2.0]), spin_factor=np.array(1.0)))


def test_normalized_spin_branch_and_checkpoint_arrays():
    kernel = sample_kernel()
    for value in (0.0, 0.4, 0.9, -0.9):
        h = jnp.asarray(value)
        tau = spin.spin_coordinate(h)
        weights = spin.spin_weights(kernel, h)
        np.testing.assert_allclose(weights, h**2 * (1 + tau**2) * kernel.weights[0], rtol=3e-15, atol=1e-16)
        analytic = 2 * h * (1 + tau**2) + h**2 * 2 * tau * h / (spin.TAU_MAX * jnp.sqrt(1 - h**2))
        derivative = jax.jacfwd(lambda x: spin.spin_weights(kernel, x))(h)
        np.testing.assert_allclose(derivative, analytic * kernel.weights[0], rtol=1e-13, atol=1e-14)
    data = spin.pack(kernel)
    restored = spin.unpack(data)
    for name, array in restored._asdict().items():
        np.testing.assert_array_equal(array, data[name])
    with pytest.raises(ValueError, match="float64"):
        spin.unpack({**data, "slopes": data["slopes"].astype(np.float32)})
    with pytest.raises(ValueError, match="normalization"):
        spin.unpack({**data, "spin_factor": np.array(0.3)})


def test_binary_spin_grid_regular_focus_and_cartesian_laplacian():
    cfg = pn_model.load_config(solver_config_dir("punctures_3d") / "G18_wide_horizon_sampling.toml")
    kernel = sample_kernel()
    row = [10., 0.5, -0.9]
    model = spin.prepare(cfg, kernel, row)
    assert model.pack.radial_scale[1] > model.pack.radial_scale[0]
    center_z = jnp.array([5., -5.])
    def field(x):
        rho = jnp.hypot(x[0], x[1])
        dist = jnp.hypot(rho, x[2] - center_z)
        return spin.cartesian_meridian(model.pack, dist[None, :], rho[None],
                                       jnp.arctan2(x[1], x[0])[None], rings=False)
    for coords in ([0.04, 0.1, -4.9], [0.4, -0.5, 4.8], [1., 2., 0.]):
        x = jnp.array(coords)
        actual = field(x)[1][0]
        expected = jnp.trace(jax.hessian(lambda p: field(p)[0][0])(x))
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-11)
    np.testing.assert_array_equal(model.focus(), model.point(*jnp.asarray(pn_model.FOCI).T))
    assert np.all(np.isfinite(model.focus()))
    zero = spin.prepare(cfg, kernel, [7., 0., 0.])
    np.testing.assert_array_equal(zero.focus(), np.zeros(2))
    with pytest.raises(ValueError, match="background"):
        spin.prepare(cfg, kernel, row, background="unknown")
    with pytest.raises(ValueError):
        spin.prepare(cfg, kernel, [10, .91, -.9])


def test_small_equation_only_fit_reloads_and_preserves_weak_limit(tmp_path):
    path = tmp_path / "physics.toml"
    values = dict(count=3, max_degree=2, slope=2.0, center_start=-0.5, center_stop=1.5,
                  spin_nodes=4, radial_count=16, polar_count=8, outer_radius=100.0,
                  sinh_width=0.15, max_iterations=4)
    path.write_text("schema_version = 1\n" + "".join(f"{k} = {v}\n" for k, v in values.items()))
    assert asdict(pn_isolated_train.load_design(path)) == values
    output = pn_isolated_train.train(path, tmp_path / "fit")
    kernel, meta, sha = spin.load(output)
    assert sha == checkpoint.sha256(output)
    assert meta["config_sha256"] == checkpoint.sha256(path)
    assert meta["physics_nodes"][0]["bare_fraction"] == 1.0
    assert 0 < meta["physics_nodes"][-1]["bare_fraction"] < 1
    report = json.loads(output.with_name("training.json").read_text())
    assert len(report["midpoint_equation_ratios"]) == values["spin_nodes"] - 1
    assert max(report["midpoint_equation_ratios"]) < 1
    near_zero = spin.spin_weights(kernel, jnp.asarray(1e-6))
    assert near_zero[0] > 0
    np.testing.assert_allclose(near_zero / 1e-12, kernel.weights[0], rtol=1e-9, atol=1e-9)
