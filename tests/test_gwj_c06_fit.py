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
