"""Cross-check the new JAX physics columns and modal sweeps with C06."""

import numpy as np

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import config, global_fit, model, multistage


def test_c06_ring_basis_gives_native_field_laplacian_and_robin_after_permutation():
    run = config.load(solver_config_dir("punctures_3d") / "C06_multistage_3d.toml")
    config.enable_jax_x64()
    spec = dict(run.architecture.stages[0], Nxx0=15, Nxx1=13, Nxx2=12,
                n_core=3, n_outer=2, k_full=3, k_max=5, m_phi_max=3)
    train, _ = global_fit._native_grids(run, spec)
    rng = np.random.default_rng(51)
    stage = dict(spec, eps=0.15, W=rng.normal(size=model.readout_param_size(spec)),
                 theta=multistage.init_stage_trunk(spec, 503))
    reference = global_fit._base_state([stage], train)
    permutation = rng.permutation(len(train["pde"]["xx0"]))
    pde = {k: v[permutation] for k, v in train["pde"].items() if k != "src_modes"}
    scrambled = {**train, "pde": pde, "xx0_flat": pde["xx0"]}
    actual = global_fit._base_state([stage], scrambled)
    for arr, expected in zip(actual, (reference[0][permutation], reference[1][permutation],
                                      reference[2]), strict=True):
        np.testing.assert_allclose(arr, expected, rtol=5e-12, atol=4e-13)


def test_jax_c06_sweep_reproduces_historical_residual_merit():
    run = config.load(solver_config_dir("punctures_3d") / "C06_multistage_3d.toml")
    spec = dict(run.architecture.stages[0], Nxx0=15, Nxx1=13, Nxx2=12,
                n_core=3, n_outer=2, k_full=2, k_max=4, m_phi_max=2, steps=1)
    args = dict(stage_index=0, base_stages=[], stage_spec=spec, run=run)
    _, expected = multistage.fit_single_stage(**args)
    _, actual = global_fit.fit_global_stage(**args)
    assert actual["accepted_steps"] == expected["accepted_steps"] == 1
    for metric in ("norm_start", "norm_final", "mid_norm_start", "mid_norm_final"):
        np.testing.assert_allclose(actual[metric], expected[metric], rtol=1e-8)
