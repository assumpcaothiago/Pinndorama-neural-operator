"""C06 frozen-feature variable projection for a fixed physical branch input.

The readout fit uses native SinhSymTP field and differential-operator columns
at arbitrary meridian rings. JAX constructs these columns and scores the full
nonlinear equation after each modal correction. The rank-revealing
factorization uses the original float64 LAPACK blocked QR and reduced SVD.
"""

from __future__ import annotations

from functools import partial
import math
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from . import config, global_model, model, multistage, operator


def _native_grids(run, spec, *, xp=np):
    col = run.collocation
    limits = [(col.xx0_min, col.xx0_max), (col.xx1_min, col.xx1_max),
              (col.xx2_min, col.xx2_max)]
    centers = [multistage._cell_centers_1d(*bounds, spec[f"Nxx{i}"])
               for i, bounds in enumerate(limits)]
    shifted = [multistage._midpoint_1d(centers[i], *limits[i]) for i in range(2)]
    shifted.append(multistage._midpoint_periodic_1d(centers[2], *limits[2]))
    return tuple(multistage._precompute_3d_grid_system(
        *axes, xx0_max=col.xx0_max, geometry=run.geometry, physics=run.physics,
        loss_cfg=run.loss, xp=xp) for axes in (centers, shifted))


def _feature_indices(k_full, k_max, n_all, n_core):
    counts = [n_all] * (k_full + 1) + [n_core] * (k_max - k_full)
    return (np.repeat(np.arange(k_max + 1), counts),
            np.concatenate([np.arange(n) for n in counts]))


_PDE_KEYS = ("k00", "k0", "k11", "k1", "k_f", "eta", "eta_d0", "eta_d00",
             "sin1", "cos1", "c22_reg", "inv_s")
_ROBIN_KEYS = ("rob_c0", "rob_c1", "rob_cf", "eta", "eta_d0", "sin1", "cos1")


@partial(jax.jit, static_argnames=("m", "boundary"))
def _basis_block(rad, polar, ki, ri, ops, *, m, boundary):
    c, dc, ddc = polar
    r, dr, ddr = rad
    f = c[ki] * r[ri]
    f0 = c[ki] * dr[ri]
    f1 = dc[ki] * r[ri]
    if boundary:
        robin = operator.apply_azimuthal_mode_outer_robin(m, f, f0, f1, ops, xp=jnp)
        return (robin.T,)
    f_mode, lin = operator.apply_azimuthal_mode_operator(
        m, f, f0, c[ki] * ddr[ri], f1, ddc[ki] * r[ri], ops, xp=jnp)
    return (f_mode * ops["inv_s"]).T, lin.T


def _feature_cache(grid, theta, spec, *, boundary):
    ops = grid["rob"] if boundary else grid["pde"]
    n = spec["n_core"] + spec["n_outer"]
    radial = model._radial_even_basis_and_jets(ops["xx0"], theta[:n], theta[n:])
    k = np.arange(spec["k_max"] + 1)[:, None]
    angles = k * ops["xx1"]
    cos = np.cos(angles)
    polar = (cos, -k * np.sin(angles), -k * k * cos)
    return radial, polar


def _basis(grid, caches, layout, selected_columns=None):
    m, k_full, k_max, n_all, n_core = layout
    ki, ri = _feature_indices(k_full, k_max, n_all, n_core)
    if selected_columns is not None:
        ki, ri = ki[selected_columns], ri[selected_columns]
    columns = []
    for boundary, (rad, polar) in enumerate(caches):
        ops = grid["rob"] if boundary else grid["pde"]
        keys = _ROBIN_KEYS if boundary else _PDE_KEYS
        rows = len(ops["xx0"])
        arrays = [np.empty((rows, len(ki)), dtype=np.float64)
                  for _ in range(1 if boundary else 2)]
        # Limit live JAX temporaries to one tile even on late C06 stages.
        for start in range(0, rows, 1024):
            sl = slice(start, min(rows, start + 1024))
            block = _basis_block(tuple(a[:, sl] for a in rad),
                                 tuple(a[:, sl] for a in polar), ki, ri,
                                 {key: ops[key][sl] for key in keys},
                                 m=m, boundary=bool(boundary))
            for target, values in zip(arrays, block, strict=True):
                target[sl] = values
        columns.extend(arrays)
    return columns


def _mode_groups(spec):
    groups = {}
    for m, trig, kf, km, na, nc, begin, end in model.stage_channel_slices(spec):
        key = (m, kf, km, na, nc)
        groups.setdefault(key, []).append(slice(begin, end))
    return sorted(groups.items(), key=lambda group: (group[0][0] % 2, group[0][0]))


def _trig(phi, m):
    if m == 0:
        return np.ones((1, len(phi)), dtype=np.float64)
    return np.stack((np.cos(m * phi), np.sin(m * phi)))


def _caches(grid, theta, spec):
    return tuple(_feature_cache(grid, theta, spec, boundary=b) for b in (False, True))


def _base_state(stages, grid):
    if "xx0_1d" in grid and "xx0_flat" not in grid:
        base = multistage._base_state_for_grid(stages, grid)
        return tuple(base[k] for k in ("u_base", "lin_base", "bc_base"))
    phi = grid["xx2_1d"]
    state = [np.zeros((len(grid[key]["xx0"]), len(phi))) for key in ("pde", "pde", "rob")]
    for stage in stages:
        cache = _caches(grid, stage["theta"], stage)
        for layout, slices in _mode_groups(stage):
            weights = np.column_stack([stage["eps"] * stage["W"][sl] for sl in slices])
            trig = _trig(phi, layout[0])
            for target, basis in zip(state, _basis(grid, cache, layout), strict=True):
                target += (basis @ weights) @ trig
    return tuple(state)


@jax.jit
def _residual(state, background, source, wi, wb):
    u, lin, bc = state
    value, derivative = operator.nonlinear_source_and_du(u, background, source)
    r = lin + value
    norm = jnp.sqrt(jnp.sum(jnp.square(wi * r)) + jnp.sum(jnp.square(wb * bc)))
    valid = jnp.all(background + u > 0)
    return r, derivative, jnp.where(valid & jnp.isfinite(norm), norm, jnp.inf)


@jax.jit
def _trial_norm(state, delta, phase, alpha, background, source, wi, wb):
    u, lin, bc = (a + alpha * (b @ phase) for a, b in zip(state, delta, strict=True))
    return _residual((u, lin, bc), background, source, wi, wb)[2]


def _equation_inputs(grid):
    return tuple(jnp.asarray(a) for a in (grid["pde"]["psi_background"][:, None],
                 grid["src_3d"], grid["w_int_2d"][:, None], grid["w_bc_1d"][:, None]))


def _ridge_steps(basis, r, bc, derivative, m, grid, eps, norm):
    field, lap, robin = basis
    phi = grid["xx2_1d"]
    nphi = len(phi)
    trig = _trig(phi, m)
    wi = grid["w_int_2d"] * math.sqrt(nphi if m == 0 else nphi / 2)
    wb = grid["w_bc_1d"] * math.sqrt(nphi if m == 0 else nphi / 2)
    projection = trig.T * ((1 if m == 0 else 2) / nphi)
    rhs = np.vstack((wi[:, None] * (r @ projection), wb[:, None] * (bc @ projection)))
    needed = np.linalg.norm(rhs, axis=0) > 1e-15 * max(norm, 1e-30)
    if not needed.any():
        return None

    dn = np.mean(derivative, axis=1)
    if m and 2 * m < nphi // 2:
        dn += (derivative @ np.cos(2 * m * phi)) / nphi
    jac = np.empty((len(wi) + len(wb), lap.shape[1]))
    np.multiply(dn[:, None], field, out=jac[:len(wi)])
    jac[:len(wi)] += lap
    jac[:len(wi)] *= (eps * wi)[:, None]
    jac[len(wi):] = (eps * wb)[:, None] * robin
    norms = np.linalg.norm(jac, axis=0)
    scale = np.maximum(norms, max(1e-10 * norms.max(), 1e-15))
    jac /= scale
    reduced, projected = multistage._blocked_qr_r_and_qtr(jac, list(rhs[:, needed].T))
    del jac
    left, s, vt = np.linalg.svd(reduced, full_matrices=False)
    ut_rhs = left.T @ np.column_stack(projected)
    # Fit all strengths against the same Householder/SVD factors. Channel
    # interleaving lets the basis be applied to all candidates in one GEMM.
    steps = np.zeros((len(scale), len(multistage._RIDGE_LADDER), len(needed)))
    for i, ridge in enumerate(multistage._RIDGE_LADDER):
        lam = max(ridge * s[0], 1e-30)
        filt = -s / (s * s + lam * lam)
        steps[:, i, needed] = (vt.T @ (filt[:, None] * ut_rhs)) / scale[:, None]
    return steps


def _deltas(bases, steps, eps):
    shape = steps.shape
    weights = (eps * steps).reshape(shape[0], -1)
    return tuple((basis @ weights).reshape(basis.shape[0], *shape[1:]) for basis in bases)


def _branch_signal_step(basis, state, residual, derivative, grid, eps):
    """Gauss–Newton step for the active monopole signals using all azimuths."""
    field, linear, robin = basis
    wi = grid["w_int_2d"][:, None]
    wb = grid["w_bc_1d"] * math.sqrt(residual.shape[1])
    jac = (linear[:, None, :] + derivative[:, :, None] * field[:, None, :])
    jac *= (eps * wi)[:, :, None]
    # Monopole boundary columns are identical at each azimuth. Their sufficient
    # statistics are the angular mean and total weight.
    jac = np.vstack((jac.reshape(-1, field.shape[1]), (eps * wb)[:, None] * robin))
    rhs = np.concatenate(((wi * residual).ravel(), wb * state[2].mean(axis=1)))
    scale = np.linalg.norm(jac, axis=0)
    scale = np.maximum(scale, max(1e-10 * scale.max(), 1e-30))
    return np.linalg.lstsq(jac / scale, -rhs, rcond=1e-10)[0] / scale


def _fit_branch(params, run, spec, train, guard, cache, guard_cache,
                state, guard_state, train_eq, guard_eq):
    """Train the network branch before releasing the rank-by-feature trunk head."""
    mu = global_model._physical_input(run.physics)
    cols = np.flatnonzero(params["head"].any(axis=0))
    count = len(cols)
    layout = _mode_groups(spec)[0][0]
    basis, guard_basis = (_basis(g, c, layout, cols)
                          for g, c in ((train, cache), (guard, guard_cache)))
    eps = float(params["eps"])
    initial = params
    signal = np.zeros(count)
    r, dn, norm = _residual(state, *train_eq)
    norm, guard_norm = float(norm), float(_residual(guard_state, *guard_eq)[2])
    norm_start, guard_start = norm, guard_norm
    accepted = 0
    for _ in range(2):
        step = _branch_signal_step(basis, state, np.asarray(r), np.asarray(dn), train, eps)
        delta = global_model.branch_tangent(params, mu, step)
        step_norm = math.sqrt(sum(float(np.sum(v**2)) for v in delta.values()))
        if not math.isfinite(step_norm) or step_norm == 0.:
            break
        trust = min(1., 1. / step_norm)
        for fraction in (1., .5, .25, .125):
            trial = {**params, **{k: params[k] + trust * fraction * v for k, v in delta.items()}}
            latent = np.asarray(global_model._latent(trial, mu))[1:count + 1]
            dw = eps * (latent - signal)
            if np.max(np.abs(basis[0] @ (eps * latent))) > spec["max_stage_amplitude"]:
                continue
            next_state = tuple(a + (b @ dw)[:, None] for a, b in zip(state, basis, strict=True))
            r_next, dn_next, nt = _residual(next_state, *train_eq)
            if not float(nt) < norm:
                continue
            next_guard = tuple(a + (b @ dw)[:, None] for a, b in zip(guard_state, guard_basis, strict=True))
            ng = float(_residual(next_guard, *guard_eq)[2])
            if ng < guard_norm:
                params, signal, state, guard_state = trial, latent, next_state, next_guard
                r, dn, norm, guard_norm = r_next, dn_next, float(nt), ng
                accepted += 1
                break
        else:
            break
    delta_norm = math.sqrt(sum(float(np.sum((params[k] - initial[k])**2))
                               for k in ("input_w", "input_b", "latent_w", "latent_b")))
    diag = {"branch_norm_start": norm_start, "branch_norm_final": norm,
            "branch_guard_start": guard_start, "branch_guard_final": guard_norm,
            "branch_steps": accepted, "branch_param_delta_l2": delta_norm,
            "branch_field_max_abs": float(np.max(np.abs(basis[0] @ (eps * signal)))),
            "initial_head_nonzeros": count}
    return params, state, guard_state, diag


def fit_global_stage(*, stage_index, base_stages, stage_spec, run, grids=None, branch_prefit=False):
    """Fit the effective readout of a fixed-input branch on train and guard rings."""
    config.enable_jax_x64()
    if (stage_spec["arch"] != "azimuthal_fourier_rf_tanh"
            or not stage_spec["freeze_trunk"] or stage_spec["optimizer"] != "varpro"):
        raise ValueError("global Fourier operator requires frozen C06 VarPro stages")
    if not run.training.anti_alias_guard:
        raise ValueError("global Fourier operator requires C06's midpoint guard")
    start = perf_counter()
    train, guard = _native_grids(run, stage_spec) if grids is None else grids
    eps = multistage._stage_residual_scale(base_stages, run)
    theta = multistage.init_stage_trunk(stage_spec, run.training.seed + 1009 * stage_index)
    weights = np.zeros(model.readout_param_size(stage_spec))
    cache, guard_cache = (_caches(g, theta, stage_spec) for g in (train, guard))
    train_eq, guard_eq = map(_equation_inputs, (train, guard))
    state, guard_state = (_base_state(base_stages, g) for g in (train, guard))

    r, dn, initial = _residual(state, *train_eq)
    _, _, initial_guard = _residual(guard_state, *guard_eq)
    norm, guard_norm = float(initial), float(initial_guard)
    if not math.isfinite(norm + guard_norm):
        raise FloatingPointError("nonfinite starting residual or nonpositive conformal factor")
    branch_diag = {}
    if branch_prefit:
        initial_params = global_model.init_deeponet_stage(run, stage_index, theta, eps)
        params, state, guard_state, branch_diag = _fit_branch(
            initial_params, run, stage_spec, train, guard, cache, guard_cache,
            state, guard_state, train_eq, guard_eq)
        params = {**params, "head": params["head"].copy()}
        latent = np.asarray(global_model._latent(params, global_model._physical_input(run.physics)))
        readout_direction = latent / (latent @ latent)
        weights = latent @ params["head"]
        r, dn, current = _residual(state, *train_eq)
        norm, guard_norm = float(current), branch_diag["branch_guard_final"]
    accepted = 0
    time_limit = run.global_operator.max_fit_seconds if run.global_operator else None
    stop_reason = "freeze_trunk_varpro"
    for _ in range(stage_spec["steps"]):
        if time_limit is not None and accepted and perf_counter() - start >= time_limit:
            stop_reason = "completed_sweep_at_time_limit"
            break
        improved = False
        for layout, slices in _mode_groups(stage_spec):
            m = layout[0]
            train_basis = _basis(train, cache, layout)
            steps = _ridge_steps(train_basis, np.asarray(r), state[2],
                                 np.asarray(dn), m, train, eps, norm)
            if steps is None:
                del train_basis
                continue
            deltas = _deltas(train_basis, steps, eps)
            del train_basis
            guard_deltas = _deltas(_basis(guard, guard_cache, layout), steps, eps)
            phase, guard_phase = (_trig(g["xx2_1d"], m) for g in (train, guard))
            best = None
            best_score = math.hypot(norm, guard_norm)
            for i in range(steps.shape[1]):
                delta = tuple(a[:, i, :] for a in deltas)
                max_field = np.max(np.abs(delta[0] @ phase))
                if not math.isfinite(max_field):
                    continue
                guard_delta = tuple(a[:, i, :] for a in guard_deltas)
                for alpha in (1., .5, .25):
                    if alpha * max_field > stage_spec["max_stage_amplitude"]:
                        continue
                    nt = float(_trial_norm(state, delta, phase, alpha, *train_eq))
                    if not nt < norm:
                        continue
                    ng = float(_trial_norm(guard_state, guard_delta, guard_phase, alpha, *guard_eq))
                    if stage_index and ng > max(1.05 * float(initial_guard), 3 * max(nt, 1e-15)):
                        continue
                    score = math.hypot(nt, ng)
                    if score < best_score:
                        best_score = score
                        best = (i, alpha)
                        break
            if best is None:
                continue
            i, alpha = best
            for j, sl in enumerate(slices):
                change = alpha * steps[:, i, j]
                weights[sl] += change
                if branch_prefit:
                    # At one fixed physical input this minimum-norm update of
                    # the trainable head implements the fitted modal field step.
                    params["head"][:, sl] += np.outer(readout_direction, change)
            state = tuple(a + alpha * (v[:, i, :] @ phase) for a, v in zip(state, deltas, strict=True))
            guard_state = tuple(a + alpha * (v[:, i, :] @ guard_phase) for a, v in zip(guard_state, guard_deltas, strict=True))
            r, dn, new_norm = _residual(state, *train_eq)
            _, _, new_guard = _residual(guard_state, *guard_eq)
            norm, guard_norm = float(new_norm), float(new_guard)
            improved = True
        if not improved:
            break
        accepted += 1
        if norm <= 1e-15:
            break
    stage_accepted = stage_index == 0 or guard_norm < float(initial_guard)
    if not stage_accepted:
        weights.fill(0.)
        norm, guard_norm = float(initial), float(initial_guard)

    record = {**stage_spec, "eps": eps, "theta": theta, "W": weights}
    if branch_prefit:
        record["operator_params"] = params if stage_accepted else initial_params
    summary = {**stage_spec, "eps": eps, "stage_index": stage_index,
               "n_readout": len(weights), "n_trunk": len(theta),
               "norm_start": float(initial), "norm_final": norm,
               "mid_norm_start": float(initial_guard), "mid_norm_final": guard_norm,
               "accepted": stage_accepted, "accepted_steps": accepted,
               "train_points": train["src_3d"].size, "guard_points": guard["src_3d"].size,
               "stop_reason": stop_reason if stage_accepted else "zeroed_no_mid_gain",
               "elapsed_seconds": perf_counter() - start, **branch_diag}
    return record, summary
