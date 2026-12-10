"""Verify compressing three-dimensional neural field rows to the shared meridian."""

from dataclasses import replace

import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d_multipatch import (
    jax_c06_fit as fit,
    jax_config,
    jax_fit,
    jax_flux,
    jax_grid,
    jax_train,
)


def _small_case():
    run = jax_config.load(
        solver_config_dir("punctures_3d_multipatch") / "GWJ13_c06_frozen.toml"
    )
    s = replace(
        run.stages[0],
        width=4,
        rank=2,
        n_core=2,
        n_outer=1,
        k_full=1,
        k_max=2,
        m_max=1,
        omega=8,
        gauss_moment_weight=4.0,
        readout_steps=2,
        readout_cutoff=1e-7,
    )
    run = replace(run, stages=(s,), collocation=jax_config.GridSizes(6, 5, 10, 6, 7))
    return run, jax_grid.build_grid(run, "audit")


def test_independent_modes_agree_with_dense_weighted_equation_jacobian():
    run, grid = _small_case()
    eq = fit.Equations(run, replace(run.stages[0], gauss_moment_weight=0.0), grid)
    rng = np.random.default_rng(42)
    modes = {
        m: fit.Mode(
            *[rng.normal(size=(n, 3)) for n in [len(eq.xi), len(eq.xi), len(eq.xb)]],
            np.zeros(3),
        )
        for m in (0, 1)
    }
    # An axisymmetric potential makes the angular blocks of the exact full
    # Jacobian diagonal. Include a residual with unresolved harmonics.
    field = eq.zero()
    field.robin = rng.normal(size=field.robin.shape)
    residual = rng.normal(size=field.u.shape)
    slope = np.repeat(rng.normal(size=(len(eq.xi), 1)), eq.nphi, axis=1)
    coeff, ranks = fit._direction(
        eq, modes, field, (0, residual, slope, 0, 1), 1e-10, None
    )
    cols = []
    for m, name in coeff:
        angular = eq.carriers(m)[name == "sin" and 1 or 0]
        mode = modes[m]
        strong = (
            eq.w[:, :, None]
            * angular[None, :, None]
            * (mode.lap[:, None, :] + slope[:, :, None] * mode.u[:, None, :])
        )
        boundary = eq.wb[:, :, None] * angular[None, :, None] * mode.robin[:, None, :]
        cols.append(np.vstack((strong.reshape(-1, 3), boundary.reshape(-1, 3))))
    rhs = -np.r_[(eq.w * residual).ravel(), (eq.wb * field.robin).ravel()]
    expected = np.linalg.lstsq(np.column_stack(cols), rhs, rcond=1e-10)[0]
    assert ranks == [3, 3]
    np.testing.assert_allclose(
        np.concatenate(list(coeff.values())), expected, rtol=1e-10, atol=1e-10
    )


def test_frozen_and_trainable_trunks_include_correct_full_nonlinear_rows():
    run, grid = _small_case()
    initial = jax_train._initial_stage(run, 0)
    frozen, control = fit.refine(run, 0, initial, [], grid, chunk_size=32)
    run = replace(run, stages=(replace(run.stages[0], steps=1),))
    trainable, record = fit.refine(run, 0, initial, [], grid, chunk_size=32)
    for key in ("c06_w", "c06_b"):
        np.testing.assert_array_equal(frozen[key], initial[key])
        assert np.any(np.asarray(trainable[key]) != initial[key])
    assert record["accepted_radial_updates"] == 1
    assert record["history"][0]["loss"] == pytest.approx(
        control["history"][0]["loss"], rel=1e-12
    )
    assert len(record["history"]) == len(control["history"]) == 2
    assert record["accepted_full_loss"] < record["initial_full_loss"]
    stage = [(trainable, run.stages[0].scale)]
    audited = fit.audit(run, stage, grid, chunk_size=32)
    direct = jax_fit.audit(run, stage, grid, chunk_size=32)
    for key in audited:
        assert audited[key] == pytest.approx(direct[key], rel=3e-7, abs=1e-12)
    defect = jax_flux.measure(run, [trainable])["hamiltonian_source_minus_flux"]
    assert record["accepted_full_loss"] == pytest.approx(
        direct["loss"] + run.stages[0].gauss_moment_weight * defect**2, rel=3e-7
    )


def test_guard_rejects_an_interpolating_readout_and_selects_stable_ridge(monkeypatch):
    from types import SimpleNamespace

    def make_domain(matrix, target):
        eq = object.__new__(fit.Equations)
        eq.nphi = 5
        eq.phi = np.arange(eq.nphi) * 2 * np.pi / eq.nphi
        eq.xb = np.zeros((1, 3))
        eq.w, eq.wb = np.ones((len(matrix), 1)), np.ones((1, 1))
        eq.moment = 0.0
        eq.bg = np.ones((len(matrix), eq.nphi))
        eq.scale = np.ones_like(eq.bg)
        eq.prefactor = np.broadcast_to(np.array(target)[:, None], eq.bg.shape)
        cache = {
            0: fit.Mode(np.zeros_like(matrix), matrix, np.zeros((1, 2)), np.zeros(2))
        }
        field = eq.zero()
        return fit.Domain(eq, field, cache, field, eq.quantities(field))

    nearly_parallel = np.array([[1.0, 1.0], [1.0, 1.0 + 1e-7]])
    train = make_domain(nearly_parallel, [1.0, 1.0 + 1e-5])
    guard = make_domain(np.eye(2), [0.5, 0.5])
    initial_guard = guard.state[0]
    # The exact train interpolant is grossly unstable on the guard points.
    interpolant = {
        (0, "cos"): np.linalg.solve(nearly_parallel, -train.eq.prefactor[:, 0])
    }
    interpolated_guard = fit._fields(guard.eq, guard.cache, interpolant)
    assert guard.eq.quantities(interpolated_guard)[0] > initial_guard * 1e4
    monkeypatch.setattr(fit.basis, "effective_coefficients", lambda p, physics: p)
    monkeypatch.setattr(
        fit.basis,
        "add_readout",
        lambda p, physics, delta: {k: v + delta.get(k, 0) for k, v in p.items()},
    )
    initial = {(0, "cos"): np.zeros(2)}
    _, log = fit._guarded_cycle(
        SimpleNamespace(physics=None),
        SimpleNamespace(readout_cutoff=1e-12),
        initial,
        train,
        guard,
        None,
    )
    assert log[0]["fraction"] > 0 and log[0]["relative_ridge"] > 1e-9
    assert train.state[0] < 1e-7 and guard.state[0] < initial_guard * 1e-7


def test_guard_enforces_both_loss_decreases_for_radial_and_readout_steps():
    run, _ = _small_case()
    run = replace(run, stages=(replace(run.stages[0], c06_guard=True, steps=1),))
    train = jax_grid.build_grid(run, "train")
    guard = jax_grid.build_grid(run, "guard")
    initial = jax_train._initial_stage(run, 0)
    updated, history = fit.refine(
        run, 0, initial, [], train, chunk_size=32, guard_grid=guard
    )
    assert history["accepted_guard_loss"] < history["initial_guard_loss"]
    assert history["accepted_full_loss"] < history["initial_full_loss"]
    assert history["accepted_radial_updates"] == 1
    assert np.any(np.asarray(updated["c06_w"]) != initial["c06_w"])
    t, g = history["initial_full_loss"], history["initial_guard_loss"]
    for i, cycle in enumerate(history["history"]):
        for mode in cycle["mode_updates"]:
            assert mode["train_loss"] <= t and mode["guard_loss"] <= g
            t, g = mode["train_loss"], mode["guard_loss"]
        assert cycle["guard_min_psi"] > 0
        if i == 0:
            radial = history["radial_updates"][0]
            assert radial["loss"] < t and radial["guard_loss"] < g
            t, g = radial["loss"], radial["guard_loss"]


def test_finite_profile_compares_equal_zero_head_fits_and_saves_selected_slopes():
    run, _ = _small_case()
    spec = replace(
        run.stages[0],
        steps=1,
        c06_guard=True,
        c06_profile_radial=True,
        learning_rate=0.02,
        readout_steps=2,
    )
    run = replace(run, stages=(spec,))
    grid = jax_grid.build_grid(run, "train")
    guard = jax_grid.build_grid(run, "guard")
    initial = jax_train._initial_stage(run, 0)
    saved, history = fit.refine(
        run, 0, initial, [], grid, chunk_size=32, guard_grid=guard
    )
    record = history["radial_updates"][0]
    candidates = record["candidates"]
    assert [candidate["log_dilation"] for candidate in candidates] == [0.02, -0.02]
    for candidate in candidates:
        assert len(candidate["mode_updates"]) == 2
        np.testing.assert_allclose(
            candidate["cached_losses"],
            candidate["reconstructed_losses"],
            rtol=3e-7,
            atol=1e-12,
        )
    eligible = [c for c in candidates if c["improves_both"]]
    expected = (
        min(eligible, key=lambda c: sum(c["reconstructed_losses"]))["log_dilation"]
        if eligible
        else 0.0
    )
    assert record["selected_log_dilation"] == expected
    assert history["accepted_radial_updates"] == int(bool(expected))
    np.testing.assert_allclose(
        saved["c06_w"], initial["c06_w"] * np.exp(expected), rtol=3e-15
    )
    for key in initial:
        if key == "c06_b" or key.startswith("branch_"):
            np.testing.assert_array_equal(saved[key], initial[key])
    assert history["accepted_full_loss"] < history["initial_full_loss"]


def test_profile_config_requires_one_radial_step_and_guard():
    case = solver_config_dir("punctures_3d_multipatch") / "GWJ14_c06_profile.toml"
    config = jax_config.load(case)
    assert config.stages[0].c06_profile_radial
    import tomllib

    with case.open("rb") as f:
        table = tomllib.load(f)["architecture"]["stages"][0]
    for bad in ({"steps": 0}, {"c06_guard": False}, {"zero_trunk_head": False}):
        with pytest.raises(ValueError, match="profiled dilation"):
            jax_config._stage({**table, **bad}, 0)
