"""Verify the device-resident C06 fits against the original GWJ-031 equations."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import config, global_fit, global_jax_sweep, global_model, global_sampling
from pinndorama.solvers.punctures_3d_multipatch import config as patch_config


@pytest.mark.parametrize("shape", [(5, 8), (17, 6), (8201, 6)])
def test_blocked_qr_preserves_least_squares_objective(shape):
    """The arbitrary sign of a QR row, or a repeated singular vector, is unobservable."""
    config.enable_jax_x64()
    rng = np.random.default_rng(31)
    a = rng.normal(size=shape)
    a[:, -1] = a[:, 0] - a[:, 1]  # The modal feature dictionary may lose rank.
    rhs = rng.normal(size=(shape[0], 2))
    r, z = jax.jit(global_jax_sweep.blocked_qr)(jax.device_put(a), jax.device_put(rhs))
    assert r.dtype == z.dtype == np.float64
    r, z = np.asarray(r), np.asarray(z)
    assert r.shape == (min(shape), shape[1])
    assert z.shape == (min(shape), rhs.shape[1])
    np.testing.assert_allclose(r.T @ r, a.T @ a, rtol=5e-12, atol=5e-11)
    np.testing.assert_allclose(r.T @ z, a.T @ rhs, rtol=5e-12, atol=5e-11)


def test_fourier_update_solves_both_phases_without_host_transfers():
    config.enable_jax_x64()
    rng = np.random.default_rng(50)
    phi = (np.arange(12) + 0.5) * (2 * np.pi / 12)
    coefficients = np.array([[0.007, -0.005], [0.004, 0.009], [-0.008, 0.006]])

    def make_grid(n, angles):
        basis = tuple(rng.normal(size=(rows, 3)) for rows in (n, n, 4))
        _, linear, robin = basis
        phase = np.stack((np.cos(angles), np.sin(angles)))
        # The exact linearized solution has independently specified sine and cosine amplitudes.
        state = (np.zeros((n, len(phi))), -(linear @ coefficients) @ phase,
                 -(robin @ coefficients) @ phase)
        equation = (np.ones((n, 1)), np.zeros_like(state[0]),
                    np.full((n, 1), 1.0 / np.sqrt(n)), np.full((4, 1), 0.5))
        r, dn, norm = global_fit._residual(state, *equation)
        return basis, state, equation, phase, r, dn, norm

    bt, st, et, pt, r, dn, norm = make_grid(17, phi)
    bg, sg, eg, pg, _, _, guard_norm = make_grid(15, phi + 0.16)
    args = jax.device_put((bt, bg, st, sg, r, dn, norm, guard_norm, et, eg, pt, pg,
                          np.cos(2 * phi), 1., guard_norm, 10., True))
    with jax.transfer_guard("disallow"):
        fit = global_jax_sweep.mode_step(*args)
        jax.block_until_ready(fit)
    assert bool(fit[-1])
    np.testing.assert_allclose(fit[-2], coefficients, rtol=1e-10, atol=1e-13)
    assert float(fit[4]) < 1e-12
    assert float(fit[5]) < 1e-12
    # All of the nonzero field increments violate a zero amplitude budget.
    capped_args = (*args[:-2], jax.device_put(0.), args[-1])
    with jax.transfer_guard("disallow"):
        rejected = jax.block_until_ready(global_jax_sweep.mode_step(*capped_args))
    assert not bool(rejected[-1])
    np.testing.assert_array_equal(rejected[-2], 0.)
    for actual, original in zip(rejected[0], st, strict=True):
        np.testing.assert_array_equal(actual, original)


def _small_problem():
    cfg = solver_config_dir("punctures_3d") / "G08_deeponet_hidden.toml"
    run = config.load(cfg)
    spec = dict(run.architecture.stages[0], Nxx0=15, Nxx1=13, Nxx2=12,
                n_core=3, n_outer=2, k_full=2, k_max=4, m_phi_max=2, steps=1)
    run = replace(run, architecture=replace(run.architecture, stages=(spec, spec)),
                  collocation=replace(run.collocation, spectrum_Nxx0=15, spectrum_Nxx1=13,
                                      spectrum_Nxx2=12))
    patch = patch_config.load(cfg.parent / run.global_operator.patch_config)
    grids = tuple(global_sampling.build_global_patch_grid(run, spec, patch, (6, 7, 14, 11),
                                                          shifted=shift) for shift in (False, True))
    return run, spec, grids


@pytest.mark.parametrize("shifted", [False, True], ids=["train", "guard"])
def test_three_patch_jax_quadrature_matches_reference(shifted):
    config.enable_jax_x64()
    cfg = solver_config_dir("punctures_3d") / "G08_deeponet_hidden.toml"
    run = config.load(cfg)
    spec = dict(run.architecture.stages[0], Nxx1=13, Nxx2=12)
    patch = patch_config.load(cfg.parent / run.global_operator.patch_config)
    args = (run, spec, patch, (6, 7, 14, 11))
    reference = global_sampling.build_global_patch_grid(*args, shifted=shifted)
    result = global_sampling.build_global_patch_grid(*args, shifted=shifted, xp=jnp)
    assert result.keys() == reference.keys()
    assert result["counts"] == reference["counts"]
    assert all(count > 0 for count in reference["counts"])
    assert result["xx0_max"] == reference["xx0_max"]

    def check_array(actual, expected, label, *, device=True, atol=1e-13):
        if device:
            assert isinstance(actual, jax.Array), label
        assert actual.dtype == np.float64, label
        np.testing.assert_allclose(actual, expected, rtol=3e-11, atol=atol, err_msg=label)

    for name in ("xx0_flat", "xx1_flat", "xx2_1d", "out_xx1", "w_bc_1d"):
        check_array(result[name], reference[name], name, device=False)
    for name in ("w_int_2d", "src_3d"):
        check_array(result[name], reference[name], name)
    for group in ("pde", "rob"):
        assert result[group].keys() == reference[group].keys()
        for name, expected in reference[group].items():
            if name != "src_modes":
                check_array(result[group][name], expected, f"{group}.{name}")
    # The punctures have opposing momenta. Their far-field source cancels before
    # the Fourier projection, whose symmetry-forbidden components can also vanish.
    # Bound each harmonic's absolute discrepancy relative to its local monopole.
    modes = reference["pde"]["src_modes"]
    local_scale = np.maximum(np.abs(modes[0]), np.finfo(np.float64).tiny)
    for m, (actual, expected) in enumerate(zip(result["pde"]["src_modes"], modes, strict=True)):
        check_array(actual / local_scale, expected / local_scale, f"src_modes[{m}]", atol=5e-11)


def test_three_patch_fit_and_frozen_correction_match_reference():
    from pinndorama.solvers.punctures_3d import global_jax_fit

    config.enable_jax_x64()
    run, spec, grids = _small_problem()
    native = np.random.default_rng(23).uniform([0., 0., -np.pi], [1., np.pi, np.pi], (64, 3))
    prefix = []
    for index in range(2):
        args = dict(stage_index=index, base_stages=prefix, stage_spec=spec,
                    run=run, grids=grids, branch_prefit=True)
        reference, reference_diag = global_fit.fit_global_stage(**args)
        result, diag = global_jax_fit.fit_global_stage(**args)
        assert (diag["accepted"], diag["accepted_steps"], diag["branch_steps"]) == (
            reference_diag["accepted"], reference_diag["accepted_steps"], reference_diag["branch_steps"])
        if index == 0:
            assert diag["branch_steps"] > 0 and diag["accepted_steps"] > 0
        np.testing.assert_allclose(result["eps"], reference["eps"], rtol=2e-10)
        for key in ("norm_start", "norm_final", "mid_norm_start", "mid_norm_final",
                    "branch_norm_final", "branch_guard_final"):
            np.testing.assert_allclose(diag[key], reference_diag[key], rtol=2e-8, atol=1e-13)
        params, expected_params = result["operator_params"], reference["operator_params"]
        assert all(np.asarray(value).dtype == np.float64 for value in params.values())
        field = global_model.predict(run, [params], native)
        expected = global_model.predict(run, [expected_params], native)
        np.testing.assert_allclose(field, expected, rtol=2e-7, atol=1e-10)
        prefix.append(reference)


def test_zero_residual_rejects_correction_and_preserves_prefix():
    from pinndorama.solvers.punctures_3d import global_jax_fit

    config.enable_jax_x64()
    run, spec, grids = _small_problem()
    grids = tuple({**grid, "src_3d": np.zeros_like(grid["src_3d"])} for grid in grids)
    result, diag = global_jax_fit.fit_global_stage(stage_index=1, base_stages=[], stage_spec=spec,
                                                   run=run, grids=grids, branch_prefit=True)
    assert not diag["accepted"]
    assert diag["branch_steps"] == diag["accepted_steps"] == 0
    np.testing.assert_array_equal(result["W"], 0.)
    np.testing.assert_array_equal(global_model.effective_stages(run, [result["operator_params"]])[0]["W"], 0.)
