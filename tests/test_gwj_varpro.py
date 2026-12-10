"""Projected readout elimination and profiled LM on an actual neural correction."""

from dataclasses import replace

import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d_multipatch import (
    jax_config,
    jax_fit,
    jax_flux,
    jax_grid,
    jax_model,
    jax_readout,
    jax_varpro,
)


def test_projected_lm_matches_joint_linearized_step():
    rng = np.random.default_rng(47)
    a = rng.normal(size=(32, 5))
    a[:, 1] = a[:, 0] * 500  # rank deficiency and disparate raw scales
    b = rng.normal(size=(32, 3))
    r = rng.normal(size=32)
    q = jax_varpro._column_space(a, 1e-10)
    assert q.shape == (32, 4)
    projected = b - q @ (q.T @ b)
    residual = r - q @ (q.T @ r)
    lam = 0.7
    reduced = np.linalg.solve(
        projected.T @ projected + lam * np.eye(3), -projected.T @ residual
    )
    joint = np.block([[a, b], [np.zeros((3, 5)), np.sqrt(lam) * np.eye(3)]])
    reference = np.linalg.lstsq(joint, np.r_[-r, np.zeros(3)], rcond=1e-10)[0]
    np.testing.assert_allclose(reduced, reference[-3:], rtol=2e-12, atol=1e-12)


def test_full_grid_profiled_lm_reduces_loss_with_frozen_prefix_and_moment():
    run = jax_config.load(solver_config_dir("punctures_3d_multipatch") / "GWJ01.toml")
    first = replace(run.stages[0], width=3, rank=2, depth=1)
    second = replace(
        first,
        readout_steps=3,
        readout_cutoff=1e-10,
        lm_steps=1,
        lm_directions=2,
        lm_damping=2,
        lm_max_trials=5,
        gauss_moment_weight=10.0,
    )
    run = replace(
        run, stages=(first, second), collocation=jax_config.GridSizes(3, 4, 6, 4, 6)
    )
    grid = jax_grid.build_grid(run, "audit")
    a = jax_model.init_stage(4, 3, 2, depth=1)
    b = jax_model.init_stage(9, 3, 2, depth=1, zero_trunk_head=True)
    prefix = [(a, first.scale)]
    initial, _ = jax_readout.refine(run, 1, b, prefix, grid, steps=3, chunk_size=32)
    _, jac, r_perp, _, grad_norm = jax_varpro._reduced_system(
        run, 1, initial, prefix, grid, run.seed + 1, 32
    )
    # The first hidden direction follows the exact full projected gradient.
    assert grad_norm > 0
    assert abs(jac[:, 0] @ r_perp) == pytest.approx(grad_norm, rel=2e-8)
    assert jac[:, 1] @ r_perp == pytest.approx(0, abs=1e-10 * max(1.0, grad_norm))
    new, history = jax_varpro.refine(run, 1, b, prefix, grid, chunk_size=32)
    assert history["accepted_steps"] == 1
    trial = history["trials"][-1]
    assert trial["accepted"] and trial["inner_accepted_steps"] > 0
    assert history["accepted_full_loss"] < history["initial_profiled_loss"]
    assert np.any(np.asarray(new["trunk_0_w"]) != b["trunk_0_w"])
    for key in a:
        if key.startswith("branch_"):
            np.testing.assert_array_equal(new[key], b[key])
    strong = jax_fit.audit(run, [*prefix, (new, second.scale)], grid, chunk_size=32)
    moment = jax_flux.measure(run, [a, new])["hamiltonian_source_minus_flux"]
    assert strong["min_psi"] > 0
    assert history["accepted_full_loss"] == pytest.approx(
        strong["loss"] + second.gauss_moment_weight * moment**2, rel=2e-8
    )
