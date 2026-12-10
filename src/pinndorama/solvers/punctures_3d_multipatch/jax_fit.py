"""Staged Adam fits, deterministic limited-memory refinement and grid audits."""

from __future__ import annotations

import math
import time

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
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


def _row_chunks(rows, weight_key, chunk_size):
    """Pad the last chunk with zero-weight copies of real quadrature rows."""
    count = len(rows[weight_key])
    size = min(chunk_size, count)
    padding = -count % size
    chunks = {}
    for name, values in rows.items():
        values = np.asarray(values)
        if padding:
            tail = np.repeat(values[:1], padding, axis=0)
            if name == weight_key:
                tail.fill(0.0)
            values = np.concatenate((values, tail))
        chunks[name] = jnp.asarray(values.reshape((-1, size) + values.shape[1:]))
    return chunks


def _lbfgs_finish(
    params,
    stage,
    chunk_size,
    interior,
    boundary,
    interior_loss,
    boundary_loss,
    deadline,
):
    """Accumulate exact float64 gradients one chunk at a time on the fixed grid."""
    from scipy.optimize import fmin_l_bfgs_b

    start = time.monotonic()
    flat, unpack = ravel_pytree(params)
    interior_chunks = _row_chunks(interior, "weight_on_rh", chunk_size)
    boundary_chunks = _row_chunks(boundary, "row_weight", chunk_size)

    def accumulate(point, objective, carry, chunks):
        value_grad = jax.value_and_grad(lambda v, rows: objective(unpack(v), rows))

        def add_chunk(total, rows):
            loss, gradient = value_grad(point, rows)
            return (total[0] + loss, total[1] + gradient), None

        return jax.lax.scan(add_chunk, carry, chunks)[0]

    @jax.jit
    def full_objective(point, rows_i, rows_b):
        initial = (jnp.zeros((), dtype=point.dtype), jnp.zeros_like(point))
        total = accumulate(point, interior_loss, initial, rows_i)
        return accumulate(point, boundary_loss, total, rows_b)

    # scipy may otherwise exceed maxfun while finishing its current line search.
    # Its callback runs after accepting a line-search step. Save that state so
    # interrupting an unfinished or invalid trial never returns the trial vector.
    evaluations = 0
    iterations = 0
    initial_loss = None
    best_loss = math.inf
    best = np.asarray(flat).copy()
    last_point = None
    last_loss = math.inf

    class LimitReached(Exception):
        pass

    def evaluate(point):
        nonlocal evaluations, initial_loss, best_loss, last_loss, last_point
        if evaluations >= stage.lbfgs_max_evals:
            raise LimitReached("evaluation budget")
        if deadline is not None and time.monotonic() >= deadline:
            raise LimitReached("wall-clock budget")
        loss, gradient = full_objective(point, interior_chunks, boundary_chunks)
        last_loss = float(loss)
        gradient = np.asarray(gradient, dtype=np.float64)
        evaluations += 1
        last_point = np.array(point, copy=True)
        if not math.isfinite(last_loss) or not np.all(np.isfinite(gradient)):
            if evaluations == 1:
                raise FloatingPointError("nonfinite L-BFGS starting loss or gradient")
            last_loss = math.inf
            return last_loss, np.zeros_like(point)
        if evaluations == 1:
            initial_loss = best_loss = last_loss
        return last_loss, gradient

    def accepted(point):
        nonlocal best, best_loss, iterations
        iterations += 1
        if last_loss < best_loss and np.array_equal(point, last_point):
            best = np.array(point, copy=True)
            best_loss = last_loss

    try:
        _, _, info = fmin_l_bfgs_b(
            evaluate,
            best.copy(),
            callback=accepted,
            m=stage.lbfgs_history,
            maxiter=stage.lbfgs_steps,
            maxfun=stage.lbfgs_max_evals,
            maxls=stage.lbfgs_line_search,
            pgtol=stage.lbfgs_gtol,
            factr=stage.lbfgs_ftol / np.finfo(np.float64).eps,
        )
        reason = str(info["task"])
    except LimitReached as exc:
        reason = str(exc)
    return unpack(jnp.asarray(best)), {
        "iterations": iterations,
        "evaluations": evaluations,
        "initial_full_loss": initial_loss,
        "accepted_full_loss": best_loss if initial_loss is not None else None,
        "stop": reason,
        "elapsed_s": time.monotonic() - start,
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
    max_seconds = stage.max_seconds if max_seconds is None else max_seconds
    deadline = None if max_seconds is None else started + max_seconds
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

    def interior_loss(active, rows_i):
        value, lap = evaluate_jets(active, rows_i["xyz"])
        value = value + rows_i["prefix_u"]
        lap = lap + rows_i["prefix_lap"]
        rh = jax_operator.weighted_hamiltonian(value, lap, rows_i)
        return jnp.sum(jnp.square(rh))

    def boundary_loss(active, rows_b):
        robin = evaluate_boundary(active, rows_b["xyz"]) + rows_b["prefix_rb"]
        return jnp.sum(jnp.square(rows_b["row_weight"] * robin))

    def objective(active, rows_i, rows_b):
        return ni / batch_i * interior_loss(
            active, rows_i
        ) + nb / batch_b * boundary_loss(active, rows_b)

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

    refinement = {}
    if stage.lbfgs_steps:
        params, refinement["lbfgs"] = _lbfgs_finish(
            params,
            stage,
            run.batch_size,
            interior,
            boundary,
            interior_loss,
            boundary_loss,
            deadline,
        )
    jax.block_until_ready(params)
    return params, {
        **refinement,
        "initial_loss": first,
        "last_batch_loss": last,
        "steps": completed,
        "elapsed_s": time.monotonic() - started,
    }
