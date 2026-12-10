"""Cross-check the variable-mass source and a restarted joint physics update."""
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import config, generated_expressions, mass_ratio_train


def test_runtime_mass_background_matches_pinned_nrpy_at_new_mass_ratios():
    config.enable_jax_x64()
    run = config.load(solver_config_dir("punctures_3d") / "G08_deeponet_hidden.toml")
    x0 = jnp.array([0.002, 0.007, 0.04, 0.15, 0.65, 0.99])
    x1 = jnp.array([0.018, np.pi - 0.024, 0.1, 0.4, 1.55, 0.6])
    q = jnp.array([1.0, 1.37, 2.0])
    total = run.physics.bare_mass_0 + run.physics.bare_mass_1
    calc = mass_ratio_train.mass_backgrounds(x0, x1, q, total, run.physics.zPunc, run.geometry)
    for index, ratio in enumerate(jax.device_get(q)):
        m1 = total / (1. + ratio)
        physics = replace(run.physics, bare_mass_0=m1 * ratio, bare_mass_1=m1)
        upstream, source = generated_expressions.source_terms_jax(
            x0, x1, jnp.full_like(x1, 0.63), run.geometry, physics)
        np.testing.assert_allclose(calc[index, :, 0], upstream, rtol=5e-12)
        if index == 0:
            original_source = source
        else:
            np.testing.assert_array_equal(source, original_source)


def test_shared_sweep_checkpoint_resumes_to_the_same_field(tmp_path: Path):
    from pinndorama.solvers.punctures_3d import mass_ratio_model

    cfg = config.load(solver_config_dir("punctures_3d") / "G10_mass_ratio.toml")
    run = cfg.run
    spec = dict(run.architecture.stages[0], n_core=3, n_outer=2, m_phi_max=2, k_full=2,
                k_max=4, Nxx0=15, Nxx1=13, Nxx2=12, steps=2)
    cfg = replace(cfg, run=replace(run, architecture=replace(run.architecture, stages=(spec,)),
                                  global_operator=replace(run.global_operator, patch_counts=((8, 9, 16, 13),))))
    first = tmp_path / "uninterrupted"
    original = mass_ratio_train.train(cfg, output_dir=first)
    resumed = mass_ratio_train.train(cfg, output_dir=tmp_path / "resumed",
                                     resume_checkpoint=first / "checkpoint_stage_01_sweep_001.npz")
    outputs, restored = [mass_ratio_model.load(cfg, path)[0] for path in (original, resumed)]
    assert np.linalg.norm(outputs[0]["head"]) > 0
    for name in outputs[0]:
        np.testing.assert_array_equal(outputs[0][name], restored[0][name])
    points = jnp.array([[0.04, 0.7, 1.0], [0.12, 1.2, -0.6]])
    field = mass_ratio_model.predict(cfg, restored, 1.37, points)
    np.testing.assert_array_equal(field, mass_ratio_model.predict(cfg, outputs, 1.37, points))
    assert not np.array_equal(field, mass_ratio_model.predict(cfg, outputs, 1.94, points))
