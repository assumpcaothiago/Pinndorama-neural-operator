"""Staged Adam fits and deterministic audits for the local neural pilot."""

from __future__ import annotations

import math
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import jax_model, jax_operator


def _cache_prefix(run, stages, grid, chunk_size):
    """Cache the additive field, Laplacian and Robin rows of the frozen prefix."""
    interior, boundary = grid
    value = np.zeros(len(interior["xyz"]), dtype=np.float64)
    laplacian = np.zeros_like(value)
    robin = np.zeros(len(boundary["xyz"]), dtype=np.float64)
    for params, scale in stages:
        _, evaluate_jets, evaluate_boundary = jax_model.make_stage_functions(
            run.geometry, run.physics, scale
        )
        for start in range(0, len(value), chunk_size):
            sl = slice(start, start + chunk_size)
            u, lap = evaluate_jets(params, interior["xyz"][sl])
            value[sl] += np.asarray(u)
            laplacian[sl] += np.asarray(lap)
        for start in range(0, len(robin), chunk_size):
            sl = slice(start, start + chunk_size)
            robin[sl] += np.asarray(evaluate_boundary(params, boundary["xyz"][sl]))
    return value, laplacian, robin


def audit(run, stages, grid, chunk_size: int = 512):
    """Evaluate quadrature-weighted integral norms on a fixed grid."""
    interior, boundary = grid
    u, lap, robin = _cache_prefix(run, stages, grid, chunk_size)
    rh_rows = np.asarray(jax_operator.weighted_hamiltonian(u, lap, interior))
    rb_rows = np.asarray(boundary["row_weight"]) * robin
    rh_l2 = float(np.linalg.norm(rh_rows))
    rb_l2 = float(np.linalg.norm(rb_rows))
    psi = np.asarray(interior["psi_bg_scaled"]) / np.asarray(interior["u_scale"]) + u
    return {
        "weighted_rh_l2": rh_l2,
        "weighted_robin_l2": rb_l2,
        "loss": rh_l2**2 + rb_l2**2,
        "min_psi": float(np.min(psi)),
    }


def fit_stage(
    run,
    stage_index,
    params,
    previous,
    train_grid,
    *,
    steps=None,
    seed=None,
    max_seconds=None,
):
    """Train only the active stage, evaluating the nonlinear source on the total field.

    Each batch estimates the sum of squared, already quadrature-weighted rows.
    The optional time limit is checked after synchronized updates and includes
    prefix caching and compilation. Optimizer state starts fresh for each call.
    """
    started = time.monotonic()
    stage = run.stages[stage_index]
    steps = stage.steps if steps is None else steps
    if steps < 0 or (max_seconds is not None and max_seconds <= 0):
        raise ValueError("steps must be nonnegative and max_seconds positive")
    rng = np.random.default_rng(run.seed + stage_index if seed is None else seed)
    interior, boundary = train_grid
    ni, nb = len(interior["xyz"]), len(boundary["xyz"])
    batch_i = min(run.batch_size, ni)
    batch_b = min(run.batch_size, nb)
    prefix_u, prefix_lap, prefix_rb = _cache_prefix(run, previous, train_grid, 512)
    interior = dict(interior, prefix_u=prefix_u, prefix_lap=prefix_lap)
    boundary = dict(boundary, prefix_rb=prefix_rb)
    _, evaluate_jets, evaluate_boundary = jax_model.make_stage_functions(
        run.geometry, run.physics, stage.scale
    )
    optimizer = optax.adam(stage.learning_rate)
    state = optimizer.init(params)

    def objective(active, rows_i, rows_b):
        value, lap = evaluate_jets(active, rows_i["xyz"])
        value = value + rows_i["prefix_u"]
        lap = lap + rows_i["prefix_lap"]
        rh = jax_operator.weighted_hamiltonian(value, lap, rows_i)
        robin = evaluate_boundary(active, rows_b["xyz"]) + rows_b["prefix_rb"]
        return ni * jnp.mean(jnp.square(rh)) + nb * jnp.mean(
            jnp.square(rows_b["row_weight"] * robin)
        )

    @jax.jit
    def update(active, opt_state, rows_i, rows_b):
        loss, gradient = jax.value_and_grad(objective)(active, rows_i, rows_b)
        changes, opt_state = optimizer.update(gradient, opt_state, active)
        return optax.apply_updates(active, changes), opt_state, loss

    def draw_rows(rows, count, batch):
        if count == batch:
            return rows
        idx = rng.integers(count, size=batch)
        return {k: v[idx] for k, v in rows.items()}

    first = None
    last = None
    completed = 0
    for step in range(steps):
        rows_i = draw_rows(interior, ni, batch_i)
        rows_b = draw_rows(boundary, nb, batch_b)
        params, state, loss = update(params, state, rows_i, rows_b)
        completed = step + 1
        if (
            step == 0
            or completed % 16 == 0
            or completed == steps
            or max_seconds is not None
        ):
            last = float(jax.block_until_ready(loss))
            if not math.isfinite(last):
                raise FloatingPointError(
                    f"nonfinite training loss at update {completed}"
                )
            if first is None:
                first = last
            if max_seconds is not None and time.monotonic() - started >= max_seconds:
                break

    jax.block_until_ready(params)
    return params, {
        "initial_loss": first,
        "last_batch_loss": last,
        "steps": completed,
        "elapsed_s": time.monotonic() - started,
    }
