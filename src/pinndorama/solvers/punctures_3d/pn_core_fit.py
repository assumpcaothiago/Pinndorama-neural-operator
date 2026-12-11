"""Fit a single aligned PN core bank using the coupled Hamiltonian and Robin equations."""
from time import perf_counter

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from ..punctures_3d_multipatch import config as patch_config
from . import config, global_jax_sweep, global_sampling, pn_core, pn_inputs, pn_model


def _equation(spec, run, patch, counts, stage, case, shifted, frozen_prefix=None):
    grid = global_sampling.build_global_patch_grid(run, stage, patch, counts, shifted=shifted, xp=jnp)
    green, value, lap, robin = pn_core._grid_columns(
        spec, case.inputs[0], case.inputs[1], run.geometry, grid["pde"]["xx0"], grid["pde"]["xx1"],
        grid["rob"]["xx0"], grid["rob"]["xx1"])
    equation = dict(green=green, source=grid["src_3d"], wi=grid["w_int_2d"], wb=grid["w_bc_1d"],
                    value=value, lap=lap, robin=robin, phase=pn_core._phase(spec, grid["xx2_1d"]))
    if frozen_prefix is not None:
        equation["base_field"], equation["base_lap"], equation["base_robin"] = frozen_prefix.grid_state(grid)
        equation["base_focus"] = frozen_prefix.focus()
    return equation


def _expand(columns, weights, phase):
    return pn_core._apply(columns, weights, phase, True)


def _values(weights, equation, foci, targets, separation):
    focus = foci @ weights + equation.get("base_focus", 0.)
    masses = pn_model.bare_masses(targets, focus, separation)
    phase = equation["phase"]
    field = _expand(equation["value"], weights, phase) + equation.get("base_field", 0.)
    psi = 1 + (equation["green"] @ masses)[:, None] + field
    force = equation["source"] * psi**-7
    residual = _expand(equation["lap"], weights, phase) + equation.get("base_lap", 0.) + force
    boundary = _expand(equation["robin"], weights, phase) + equation.get("base_robin", 0.)
    square = (jnp.sum((residual*equation["wi"][:,None])**2)
              + jnp.sum((boundary*equation["wb"][:,None])**2))
    valid = jnp.all(psi > 0) & jnp.all(1 + focus > 0) & jnp.isfinite(square)
    return jnp.where(valid, jnp.sqrt(square), jnp.inf), residual, -7*force/psi, boundary


def _projected_system(weights, eq, foci, targets, separation):
    """Exact full-φ Gauss–Newton projected onto the field and source tangent directions per ring."""
    _, residual, derivative, boundary = _values(weights, eq, foci, targets, separation)
    focus = foci @ weights + eq.get("base_focus", 0.)
    mass_derivative = jax.jacfwd(pn_model.bare_masses, 1)(targets, focus, separation)
    tangent = eq["value"].at[:, 0].add(eq["green"] @ (mass_derivative @ foci))
    scale = jnp.maximum(jnp.max(jnp.abs(derivative), axis=1), jnp.finfo(derivative.dtype).tiny)
    d = derivative / scale[:, None]
    phase = eq["phase"]
    trig = jnp.broadcast_to(phase, (*d.shape, phase.shape[1]))
    modes = jnp.concatenate((trig, d[:, :, None]*trig), axis=2)
    q, r = jnp.linalg.qr(modes, mode="reduced")
    columns = jnp.concatenate((eq["lap"], scale[:, None, None]*tangent), axis=1)
    jac = eq["wi"][:, None, None] * (r @ columns)
    rhs = eq["wi"][:, None] * jnp.einsum("bpk,bp->bk", q, residual)
    qb, rb = jnp.linalg.qr(phase, mode="reduced")
    bc_jac = eq["wb"][:, None, None] * (rb @ eq["robin"])
    bc_rhs = eq["wb"][:, None] * (boundary @ qb)
    return (jnp.concatenate((jac.reshape(-1, weights.size), bc_jac.reshape(-1, weights.size))),
            jnp.concatenate((rhs.ravel(), bc_rhs.ravel())))


@jax.jit
def _directions(weights, eq, foci, targets, separation):
    jac, rhs = _projected_system(weights, eq, foci, targets, separation)
    scales = jnp.maximum(jnp.linalg.norm(jac, axis=0), 1e-15)
    if eq["phase"].shape[1] > 2:
        # Bound work memory for the 116-column bank without materializing the tall Q.
        r, projected = global_jax_sweep.blocked_qr(jac/scales, rhs[:, None])
        projected = projected[:, 0]
    else:
        q, r = jnp.linalg.qr(jac/scales, mode="reduced")
        projected = q.T @ rhs
    left, singular, vt = jnp.linalg.svd(r, full_matrices=False)
    damping = jnp.array([1e-9, 1e-6, 1e-4, 1e-2, .1])*singular[0]
    projections = left.T @ projected
    filtered = (singular*projections)[:,None] / (singular[:,None]**2 + damping**2)
    return -((vt.T @ filtered) / scales[:,None]).T


@jax.jit
def _select(weights, directions, train, guard, foci, targets, separation, nt, ng):
    def ridge(i, best):
        def attempt(state):
            fraction, won, *_ = state
            return (fraction >= .03125) & ~won

        def backtrack(state):
            fraction = state[0]
            w = weights + fraction*directions[i]
            t = _values(w, train, foci, targets, separation)[0]
            g = _values(w, guard, foci, targets, separation)[0]
            eligible = (t < nt) & (g < ng) & (jnp.hypot(t,g) < jnp.hypot(best[1], best[2]))
            return fraction/2, eligible, w, t, g

        _, won, w, t, g = lax.while_loop(attempt, backtrack, (1., False, weights, nt, ng))
        return lax.cond(won, lambda: (w,t,g), lambda: best)

    return lax.fori_loop(0, directions.shape[0], ridge, (weights,nt,ng))


def fit(spec, cfg, case, *, frozen_prefix=None):
    """Fit a zero-initialized core or additive core correction at one aligned PN input.

    A frozen prefix supplies the physical field, regularized Laplacian, scaled
    Robin operator and two focal values. Bare masses always use the total field.
    """
    start = perf_counter()
    config.enable_jax_x64()
    if any(case.inputs[i] != 0. for i in (2, 3, 5, 6)):
        raise ValueError("solver-y core quadrupoles require aligned spins")
    if not 1 <= spec.grid_stage <= len(cfg.run.architecture.stages):
        raise ValueError("core grid_stage is outside the spatial configuration")
    geometries = cfg.run.global_operator
    patch = patch_config.load(cfg.run.source_path.parent / geometries.patch_config)
    run, patch = pn_inputs.case_configs(cfg.run, patch, case)
    patch = pn_core.sampling_patch(spec, patch, case)
    index = spec.grid_stage - 1
    stage, counts = run.architecture.stages[index], geometries.patch_counts[index]
    train, guard = (_equation(spec, run, patch, counts, stage, case, s, frozen_prefix)
                    for s in (False, True))
    q, separation = case.inputs[:2]
    foci = pn_core._focus_basis(spec, q, separation)
    targets = pn_model.target_masses(q)
    weights = jnp.zeros(spec.size, dtype=jnp.float64)
    nt, ng = (float(_values(weights, eq, foci, targets, separation)[0]) for eq in (train,guard))
    history = [(nt,ng)]
    for _ in range(spec.max_iterations):
        directions = _directions(weights, train, foci, targets, separation)
        w, new_nt, new_ng = _select(weights, directions, train, guard, foci, targets, separation, nt, ng)
        t, g = float(new_nt), float(new_ng)
        if not (np.isfinite(t) and np.isfinite(g)):
            raise FloatingPointError("nonfinite core training or guard objective")
        if t >= nt or g >= ng:
            break
        old_norm = np.hypot(nt,ng)
        weights, nt, ng = w, t, g
        history.append((nt,ng))
        if (old_norm - np.hypot(nt,ng)) <= 1e-12*old_norm:
            break
    focus = foci @ weights + train.get("base_focus", 0.)
    masses = pn_model.bare_masses(targets, focus, separation)
    return weights, dict(accepted_steps=len(history)-1, norm_start=history[0][0],
                         mid_norm_start=history[0][1], norm_final=nt, mid_norm_final=ng,
                         bare_masses=np.asarray(masses).tolist(), focus_u=np.asarray(focus).tolist(),
                         grid_counts=list(counts), history=history, elapsed_seconds=perf_counter()-start)
