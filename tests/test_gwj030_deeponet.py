"""Exercise the physics-trained DeepONet factors at a single physical input."""

from dataclasses import replace
import tomllib

import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import config, global_fit, global_model, multistage
from pinndorama.solvers.punctures_3d_multipatch.jax_model import _physical_input


def _small_run(filename="G06_multistage_deeponet.toml"):
    run = config.load(solver_config_dir("punctures_3d") / filename)
    spec = dict(run.architecture.stages[0], Nxx0=15, Nxx1=13, Nxx2=12,
                n_core=3, n_outer=2, k_full=2, k_max=4, m_phi_max=2, steps=1)
    return replace(run, architecture=replace(run.architecture, stages=(spec, spec)))


def _contract(params, physics):
    mu = np.asarray(_physical_input(physics))
    hidden = np.tanh(mu @ params["input_w"] + params["input_b"])
    latent = hidden @ params["latent_w"] + params["latent_b"]
    return latent @ params["head"]


def _native_merit(stage, grid):
    state = multistage._base_state_for_grid([stage], grid)
    psi = grid["pde"]["psi_background"][:, None] + state["u_base"]
    residual = state["lin_base"] + grid["src_3d"] / psi**7
    return np.hypot(np.linalg.norm(grid["w_int_2d"][:, None] * residual),
                    np.linalg.norm(grid["w_bc_1d"][:, None] * state["bc_base"]))


@pytest.mark.parametrize("filename", ["G06_multistage_deeponet.toml", "G08_deeponet_hidden.toml"])
def test_branch_and_head_are_trained_on_equation_and_saved(tmp_path, filename):
    config.enable_jax_x64()
    run = _small_run(filename)
    spec = run.architecture.stages[0]
    theta = multistage.init_stage_trunk(spec, run.training.seed)
    initial = global_model.init_deeponet_stage(run, 0, theta, 1.0)
    assert np.count_nonzero(initial["head"]) > 0
    np.testing.assert_allclose(_contract(initial, run.physics), 0., atol=1e-13)
    grids = global_fit._native_grids(run, spec)
    record, diag = global_fit.fit_global_stage(stage_index=0, base_stages=[], stage_spec=spec,
                                                run=run, grids=grids, branch_prefit=True)
    trained = record["operator_params"]
    assert diag["branch_steps"] > 0
    assert diag["branch_norm_final"] < diag["branch_norm_start"]
    assert diag["branch_field_max_abs"] > 0.
    assert diag["branch_param_delta_l2"] > 0.
    if run.global_operator.branch_hidden_start:
        for key in ("input_w", "input_b", "latent_w", "latent_b"):
            assert np.linalg.norm(trained[key] - initial[key]) > 0., key
        mu = np.asarray(_physical_input(run.physics))
        h0 = np.tanh(mu @ initial["input_w"] + initial["input_b"])
        h1 = np.tanh(mu @ trained["input_w"] + trained["input_b"])
        assert np.linalg.norm(h1 - h0) > 0.
    assert not np.array_equal(initial["head"], trained["head"])
    np.testing.assert_array_equal(theta, trained["theta"])

    # Reconstruct the branch-only prefit with its original spatial head. This
    # catches a parameter change that has no effect on the physical field.
    prefit = dict(spec, eps=1., theta=theta,
                  W=_contract({**trained, "head": initial["head"]}, run.physics))
    final = dict(spec, eps=1., theta=theta, W=_contract(trained, run.physics))
    for grid, branch_key, final_key in zip(
        grids, ("branch_norm_final", "branch_guard_final"), ("norm_final", "mid_norm_final"),
        strict=True,
    ):
        np.testing.assert_allclose(_native_merit(prefit, grid), diag[branch_key], rtol=5e-10)
        np.testing.assert_allclose(_native_merit(final, grid), diag[final_key], rtol=5e-10)
    assert diag["norm_final"] < diag["branch_norm_final"]
    path = tmp_path / "branch.npz"
    global_model.save(run, path, [trained], [diag], None)
    loaded, _, _ = global_model.load(run, path)
    for key, value in trained.items():
        assert loaded[0][key].dtype == np.float64
        np.testing.assert_array_equal(loaded[0][key], value)
    np.testing.assert_allclose(_contract(loaded[0], run.physics), record["W"], atol=1e-11)


def test_branch_fit_is_opt_in_and_validated():
    directory = solver_config_dir("punctures_3d")
    assert not config.load(directory / "G03_global_c06_patch_lean.toml").global_operator.branch_prefit
    path = directory / "G06_multistage_deeponet.toml"
    assert config.load(path).global_operator.branch_prefit
    with path.open("rb") as stream:
        raw = tomllib.load(stream)
    with pytest.raises(ValueError, match="branch_prefit"):
        config._load_global_operator({**raw, "branch_prefit": "true"}, path)
    with pytest.raises(ValueError, match="rank"):
        config._load_global_operator({**raw, "rank": 1}, path)
    assert not config.load(path).global_operator.branch_hidden_start
    assert config.load(directory / "G08_deeponet_hidden.toml").global_operator.branch_hidden_start
    for invalid in ({"branch_prefit": False, "branch_hidden_start": True},
                    {"branch_hidden_start": "true"}, {"width": 1, "branch_hidden_start": True}):
        with pytest.raises(ValueError, match="branch_hidden_start"):
            config._load_global_operator({**raw, **invalid}, path)


def test_rejected_correction_has_zero_effective_field():
    config.enable_jax_x64()
    run = _small_run()
    spec = run.architecture.stages[1]
    # The zero prefix solves this source-free fixture exactly on both grids.
    grids = tuple({**grid, "src_3d": np.zeros_like(grid["src_3d"])}
                  for grid in global_fit._native_grids(run, spec))
    record, diag = global_fit.fit_global_stage(stage_index=1, base_stages=[],
                                                stage_spec=spec, run=run,
                                                grids=grids, branch_prefit=True)
    assert not diag["accepted"]
    assert diag["norm_start"] == diag["norm_final"] == 0.
    np.testing.assert_array_equal(record["W"], 0.)
    np.testing.assert_allclose(_contract(record["operator_params"], run.physics), 0., atol=1e-13)
