"""Check modal grid reconstruction of nonzero checkpoint fields against Cartesian inference."""

from dataclasses import replace

import numpy as np

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d_multipatch import (
    jax_checkpoint, jax_config, jax_model, jax_tensor_evaluate, relative_l2_twopunctures,
)


def test_modal_prefixes_and_mixed_stage_fallback(tmp_path, monkeypatch):
    run = jax_config.load(solver_config_dir("punctures_3d_multipatch") / "GWJ13_c06_frozen.toml")
    first = replace(run.stages[0], width=5, rank=2, n_core=3, n_outer=2, k_full=2, k_max=4, m_max=2)
    second = replace(first, scale=0.3, m_max=1)
    cartesian = replace(first, feature_map="two_center", m_max=0)
    run = replace(run, stages=(first, second, cartesian))
    params = []
    for index, spec in enumerate(run.stages):
        params.append(jax_model.init_stage(
            index + 7, spec.width, spec.rank, depth=spec.depth, feature_map=spec.feature_map,
            m_max=spec.m_max, n_core=spec.n_core, n_outer=spec.n_outer, k_full=spec.k_full,
            k_max=spec.k_max, omega=spec.omega, core_max=spec.core_max,
        ))
    path = tmp_path / "stages.npz"
    jax_checkpoint.save(run, params, path, None, [])
    restored, _, _ = jax_checkpoint.load(run, path)
    grid = relative_l2_twopunctures.build_c06_evaluation_grid_3d(
        20, 14, 7, z_punc=run.physics.zPunc, radius_limit=1e6
    )
    expected = [
        jax_checkpoint.predict(run, restored[:n], grid.cartesian)
        for n in (1, 2, 3)
    ]
    assert np.max(np.abs(expected[0])) > 1e-6
    assert np.max(np.abs(expected[1] - expected[0])) > 1e-6
    mixed = jax_tensor_evaluate.predict_grid(run, restored, grid)
    np.testing.assert_array_equal(mixed, expected[2])

    def unexpected_cartesian_fallback(*args):
        raise AssertionError("an all-tensor checkpoint prefix must use the modal path")

    monkeypatch.setattr(jax_checkpoint, "predict", unexpected_cartesian_fallback)
    for n in (1, 2):
        actual = jax_tensor_evaluate.predict_grid(run, restored[:n], grid, meridian_batch_size=17)
        np.testing.assert_allclose(actual, expected[n - 1], atol=2e-14, rtol=2e-12)
    monkeypatch.setattr(jax_tensor_evaluate.jax_grid, "_cartesian", unexpected_cartesian_fallback)
    rings = jax_tensor_evaluate.predict_rings(run, restored[:2], grid.rho_2d, grid.z_2d, grid.phi_1d)
    np.testing.assert_allclose(rings.ravel(), expected[1], atol=2e-14, rtol=2e-12)
