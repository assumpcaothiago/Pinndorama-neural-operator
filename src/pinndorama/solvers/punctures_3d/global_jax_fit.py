"""Device-resident float64 fitting for the global branch–trunk Fourier model.

Geometry and seeded features enter once per grid/stage. Frozen-prefix fields,
the residual scale, the branch prefit and all modal readout updates use JAX.
"""
from functools import partial
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from . import config, global_fit, global_model, global_jax_sweep, model, multistage


def _device_grid(grid):
    """Upload the coordinates and equation coefficients needed on this grid."""
    keys = ("xx2_1d", "src_3d", "w_int_2d", "w_bc_1d")
    selected = {k: grid[k] for k in keys}
    selected["pde"] = {k: grid["pde"][k] for k in (*global_fit._PDE_KEYS, "xx0", "xx1", "psi_background")}
    selected["rob"] = {k: grid["rob"][k] for k in (*global_fit._ROBIN_KEYS, "xx0", "xx1")}
    return jax.device_put(selected)


@partial(jax.jit, static_argnames=("k_max",))
def _feature_cache(theta, xx0, xx1, k_max):
    n = len(theta) // 2
    radial = model._radial_even_basis_and_jets(xx0, theta[:n], theta[n:], xp=jnp)
    k = jnp.arange(k_max + 1, dtype=jnp.float64)[:, None]
    polar = jnp.cos(k * xx1)
    return radial, (polar, -k * jnp.sin(k * xx1), -k * k * polar)


def _caches(grid, theta, spec):
    return tuple(_feature_cache(theta, grid[part]["xx0"], grid[part]["xx1"], spec["k_max"])
                 for part in ("pde", "rob"))


def _indices(layout, selected=None):
    ki, ri = global_fit._feature_indices(*layout[1:])
    if selected is not None:
        ki, ri = ki[selected], ri[selected]
    return jax.device_put((ki, ri))


def _basis(grid, cache, indices, m):
    ki, ri = indices
    radial, polar = cache[0]
    pde = {k: grid["pde"][k] for k in global_fit._PDE_KEYS}
    field, lap = global_fit._basis_block(radial, polar, ki, ri, pde, m=m, boundary=False)
    radial, polar = cache[1]
    rob = {k: grid["rob"][k] for k in global_fit._ROBIN_KEYS}
    (robin,) = global_fit._basis_block(radial, polar, ki, ri, rob, m=m, boundary=True)
    return field, lap, robin


@partial(jax.jit, static_argnames=("m",))
def _phase(phi, m):
    if m == 0:
        return jnp.ones((1, len(phi)), dtype=phi.dtype)
    return jnp.stack((jnp.cos(m * phi), jnp.sin(m * phi)))


@jax.jit
def _add_prefix_mode(state, basis, weights, phase):
    return tuple(a + (b @ weights) @ phase for a, b in zip(state, basis, strict=True))


def _base_state(stages, grid):
    phi = grid["xx2_1d"]
    state = tuple(jnp.zeros((len(grid[part]["xx0"]), len(phi)), dtype=jnp.float64)
                  for part in ("pde", "pde", "rob"))
    for stage in stages:
        cache = _caches(grid, stage["theta"], stage)
        scaled = stage["eps"] * jnp.asarray(stage["W"])
        for layout, slices in global_fit._mode_groups(stage):
            weights = jnp.column_stack([scaled[sl] for sl in slices])
            m = layout[0]
            basis = _basis(grid, cache, _indices(layout), m)
            state = _add_prefix_mode(state, basis, weights, _phase(phi, m))
    return state


def _stage_scale(stages, run):
    if not stages:
        return jnp.asarray(1., dtype=jnp.float64)
    col = run.collocation
    axes = [multistage._cell_centers_1d(getattr(col, f"xx{i}_min"), getattr(col, f"xx{i}_max"),
                                       getattr(col, f"spectrum_Nxx{i}")) for i in range(3)]
    grid = _device_grid(multistage._precompute_3d_grid_system(
        *axes, xx0_max=col.xx0_max, geometry=run.geometry, physics=run.physics, loss_cfg=run.loss, xp=jnp))
    state = _base_state(stages, grid)
    eq = global_fit._equation_inputs(grid)
    residual, _, _ = global_fit._residual(state, *eq)
    norm = jnp.linalg.norm(eq[2] * residual)
    return jnp.where(jnp.all(eq[0] + state[0] > 0) & jnp.isfinite(norm), jnp.maximum(norm, 1e-16), 1.)


def _branch_signal_step(basis, state, residual, derivative, eq, eps):
    field, linear, robin = basis
    wi = eq[2]
    wb = eq[3] * jnp.sqrt(residual.shape[1])
    jac = (linear[:, None, :] + derivative[:, :, None] * field[:, None, :]) * (eps * wi[:, :, None])
    jac = jnp.vstack((jac.reshape(-1, field.shape[1]), eps * wb * robin))
    rhs = jnp.concatenate(((wi * residual).ravel(), (wb[:, 0] * jnp.mean(state[2], axis=1))))
    scale = jnp.linalg.norm(jac, axis=0)
    scale = jnp.maximum(scale, jnp.maximum(1e-10 * jnp.max(scale), 1e-30))
    # Orthogonally compress the tall matrix and rhs before the rank-revealing
    # small solve. Do not form normal equations for these correlated features.
    augmented = jnp.column_stack((jac / scale, -rhs))
    reduced = jnp.linalg.qr(augmented, mode="r")
    return jnp.linalg.lstsq(reduced[:, :-1], reduced[:, -1], rcond=1e-10)[0] / scale


def _branch_tangent(branch, mu, signal_step):
    count = len(signal_step)
    jac = {k: a[1:count + 1].reshape(count, -1)
           for k, a in global_model._branch_jacobian(branch, mu).items()}
    dual = jnp.linalg.solve(sum(a @ a.T for a in jac.values()), signal_step)
    return {k: (dual @ a).reshape(branch[k].shape) for k, a in jac.items()}


@jax.jit
def _fit_branch(initial, mu, basis, guard_basis, state, guard_state, train_eq, guard_eq, eps, max_field):
    _, _, norm_start = global_fit._residual(state, *train_eq)
    _, _, guard_start = global_fit._residual(guard_state, *guard_eq)
    count = basis[0].shape[1]

    def iteration(_, carry):
        branch, signal, state, guard_state, norm, guard_norm, accepted, active = carry
        r, dn, _ = global_fit._residual(state, *train_eq)
        step = _branch_signal_step(basis, state, r, dn, train_eq, eps)
        delta = _branch_tangent(branch, mu, step)
        size = jnp.sqrt(sum(jnp.sum(v**2) for v in delta.values()))
        trust = jnp.minimum(1., 1. / jnp.where(size > 0., size, 1.))

        def backtrack(i, chosen):
            previous, already_accepted = chosen

            def evaluate(_):
                alpha = trust * 0.5**i
                trial = {k: v + alpha * delta[k] for k, v in branch.items()}
                latent = global_model._latent(trial, mu)[1:count + 1]
                dw = eps * (latent - signal)
                amplitude = jnp.max(jnp.abs(basis[0] @ (eps * latent)))
                next_state = tuple(a + (b @ dw)[:, None] for a, b in zip(state, basis, strict=True))
                next_guard = tuple(a + (b @ dw)[:, None] for a, b in zip(guard_state, guard_basis, strict=True))
                nt = global_fit._residual(next_state, *train_eq)[2]
                ng = global_fit._residual(next_guard, *guard_eq)[2]
                accept = (amplitude <= max_field) & (nt < norm) & (ng < guard_norm)
                candidate = (trial, latent, next_state, next_guard, nt, ng)
                return jax.lax.cond(accept, lambda: candidate, lambda: previous), accept

            return jax.lax.cond(active & jnp.isfinite(size) & (size > 0.) & ~already_accepted,
                                evaluate, lambda _: chosen, operand=None)

        previous = (branch, signal, state, guard_state, norm, guard_norm)
        result, improved = jax.lax.fori_loop(0, 4, backtrack, (previous, jnp.asarray(False)))
        return (*result, accepted + improved, improved)

    start = (initial, jnp.zeros(count), state, guard_state, norm_start, guard_start,
             jnp.asarray(0, dtype=jnp.int32), jnp.asarray(True))
    branch, signal, state, guard_state, norm, guard_norm, accepted, _ = jax.lax.fori_loop(0, 2, iteration, start)
    diagnostics = {"branch_norm_start": norm_start, "branch_norm_final": norm,
                   "branch_guard_start": guard_start, "branch_guard_final": guard_norm,
                   "branch_steps": accepted,
                   "branch_param_delta_l2": jnp.sqrt(sum(jnp.sum((branch[k] - v)**2) for k, v in initial.items())),
                   "branch_field_max_abs": jnp.max(jnp.abs(basis[0] @ (eps * signal))),
                   "initial_head_nonzeros": count}
    return branch, state, guard_state, diagnostics


def fit_global_stage(*, stage_index, base_stages, stage_spec, run, grids=None, branch_prefit=False):
    """Fit one staged Fourier readout, preserving the shifted-grid acceptance rule."""
    config.enable_jax_x64()
    if (stage_spec["arch"] != "azimuthal_fourier_rf_tanh" or not stage_spec["freeze_trunk"]
            or stage_spec["optimizer"] != "varpro" or not run.training.anti_alias_guard):
        raise ValueError("global JAX fit requires guarded frozen Fourier VarPro stages")
    start = perf_counter()
    if grids is None:
        grids = global_fit._native_grids(run, stage_spec, xp=jnp)
    train, guard = map(_device_grid, grids)
    eps = _stage_scale(base_stages, run)
    theta = multistage.init_stage_trunk(stage_spec, run.training.seed + 1009 * stage_index)
    cache, guard_cache = (_caches(g, theta, stage_spec) for g in (train, guard))
    train_eq, guard_eq = map(global_fit._equation_inputs, (train, guard))
    state, guard_state = (_base_state(base_stages, g) for g in (train, guard))
    _, _, initial = global_fit._residual(state, *train_eq)
    _, _, initial_guard = global_fit._residual(guard_state, *guard_eq)

    groups = global_fit._mode_groups(stage_spec)
    branch_diag = {}
    weights = jnp.zeros(model.readout_param_size(stage_spec), dtype=jnp.float64)
    if branch_prefit:
        # Preserve the legacy seeded feature/branch sequence. Stage scaling
        # stays on device throughout fitting.
        initial_params = global_model.init_deeponet_stage(run, stage_index, theta, 1.)
        selected = np.flatnonzero(initial_params["head"].any(axis=0))
        initial_params = {**jax.device_put(initial_params), "eps": eps}
        indices = _indices(groups[0][0], selected)
        mu = global_model._physical_input(run.physics)
        branch, state, guard_state, branch_diag = _fit_branch(
            {k: initial_params[k] for k in ("input_w", "input_b", "latent_w", "latent_b")},
            mu, _basis(train, cache, indices, 0), _basis(guard, guard_cache, indices, 0),
            state, guard_state, train_eq, guard_eq, eps, stage_spec["max_stage_amplitude"])
        latent = global_model._latent(branch, mu)
        direction = latent / (latent @ latent)
        weights = latent @ initial_params["head"]
    seed_weights = weights

    phi, guard_phi = train["xx2_1d"], guard["xx2_1d"]
    modes = []
    for layout, slices in groups:
        m = layout[0]
        harmonic = jnp.cos(2 * m * phi) if m and 2 * m < len(phi) // 2 else jnp.zeros_like(phi)
        modes.append((m, slices, _indices(layout), _phase(phi, m), _phase(guard_phi, m), harmonic))

    r, dn, norm = global_fit._residual(state, *train_eq)
    guard_norm = global_fit._residual(guard_state, *guard_eq)[2]
    active = jnp.asarray(True)
    accepted = jnp.asarray(0, dtype=jnp.int32)
    time_limit = run.global_operator.max_fit_seconds if run.global_operator else None
    stop_reason = "freeze_trunk_varpro"
    for _ in range(stage_spec["steps"]):
        improved = jnp.asarray(False)
        for m, slices, indices, phase, guard_phase, harmonic in modes:
            basis = _basis(train, cache, indices, m)
            guard_basis = _basis(guard, guard_cache, indices, m)
            (state, guard_state, r, dn, norm, guard_norm, increment, changed) = global_jax_sweep.mode_step(
                basis, guard_basis, state, guard_state, r, dn, norm, guard_norm, train_eq, guard_eq,
                phase, guard_phase, harmonic, eps, initial_guard, stage_spec["max_stage_amplitude"],
                stage_index > 0, active)
            for j, sl in enumerate(slices):
                weights = weights.at[sl].add(increment[:, j])
            improved = improved | changed
        accepted = accepted + improved
        active = improved & (norm > 1e-15)
        if time_limit is not None:
            # Wall-clock controls deliberately synchronize only after a complete
            # sweep. The regular fixed-step solve stays resident until reporting.
            if not bool(jax.device_get(active)):
                break
            if perf_counter() - start >= time_limit:
                stop_reason = "completed_sweep_at_time_limit"
                break

    stage_accepted = (stage_index == 0) | (guard_norm < initial_guard)
    final_weights = jnp.where(stage_accepted, weights, 0.)
    record = {**stage_spec, "eps": eps, "theta": theta, "W": final_weights}
    if branch_prefit:
        head = initial_params["head"] + jnp.outer(direction, weights - seed_weights)
        fitted = {**initial_params, **branch, "head": head}
        record["operator_params"] = jax.tree.map(lambda a, b: jnp.where(stage_accepted, a, b), fitted, initial_params)
    summary = {**branch_diag, "eps": eps, "norm_start": initial, "norm_final": jnp.where(stage_accepted, norm, initial),
               "mid_norm_start": initial_guard, "mid_norm_final": jnp.where(stage_accepted, guard_norm, initial_guard),
               "accepted": stage_accepted, "accepted_steps": accepted}
    # Stage diagnostics form the explicit host boundary for the public checkpoint.
    summary = {key: np.asarray(value).item() for key, value in jax.device_get(summary).items()}
    if not np.isfinite(summary["norm_start"] + summary["mid_norm_start"]):
        raise FloatingPointError("nonfinite starting residual or nonpositive conformal factor")
    summary = {**stage_spec, **summary, "stage_index": stage_index, "n_readout": len(weights), "n_trunk": len(theta),
               "train_points": train["src_3d"].size, "guard_points": guard["src_3d"].size,
               "stop_reason": stop_reason if summary["accepted"] else "zeroed_no_mid_gain",
               "elapsed_seconds": perf_counter() - start}
    return record, summary
