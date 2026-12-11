"""JAX Fourier readout fit at one physical node of the target-ADM operator.

Only the monopole has a nonzero value at a focus. Its variable-projection
Jacobian includes the rank-two change of the singular background induced by
the two bare masses. All candidate steps are scored using the exact nonlinear
Hamiltonian equation and Robin boundary on both three-patch grids.
"""

from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from . import config, coordinates, global_fit, global_jax_fit, global_jax_sweep
from . import global_sampling, model, multistage, pn_model


@jax.jit
def _focus_basis(theta, indices, half_separation):
    """Monopole values at the positive and negative z foci, including the field transform."""
    n = theta.size // 2
    radial = model._radial_even_basis(jnp.zeros(1), theta[:n], theta[n:], xp=jnp)[:, 0]
    k, i = indices
    north = radial[i] / jnp.hypot(1., half_separation)
    return jnp.stack((north, jnp.where(k % 2 == 0, north, -north)))


def _focus_values(stages, half_separation):
    focus = jnp.zeros(2, dtype=jnp.float64)
    for stage in stages:
        layout, slices = global_fit._mode_groups(stage)[0]
        basis = _focus_basis(stage["theta"], global_jax_fit._indices(layout), half_separation)
        focus = focus + basis @ (stage["eps"] * stage["W"][slices[0]])
    return focus


def _grid(run, patch, counts, spec, shifted):
    raw = global_sampling.build_global_patch_grid(run, spec, patch, counts, shifted=shifted, xp=jnp)
    return global_jax_fit._device_grid(raw)


def _coupled_equation(grid, run, targets):
    _, source, wi, wb = global_fit._equation_inputs(grid)
    theta = grid["pde"]["xx1"]
    a = coordinates.aa_from_xx0(grid["pde"]["xx0"], run.geometry, xp=jnp)
    b = run.physics.zPunc
    # R_i = sqrt(a² + b²) ∓ b cos(theta), rationalized at each focus.
    base = a**2 / (jnp.hypot(a, b) + b)
    radii = jnp.stack((base + 2*b*jnp.sin(theta / 2)**2,
                       base + 2*b*jnp.cos(theta / 2)**2), axis=1)
    return 0.5 / radii, source, wi, wb, targets, 2*b


@jax.jit
def _equation_at_focus(eq, focus):
    greens, source, wi, wb, targets, separation = eq
    masses = pn_model.bare_masses(targets, focus, separation)
    return (1 + greens @ masses)[:, None], source, wi, wb


@jax.jit
def _monopole_residual(state, greens, source, wi, wb, targets, separation):
    focus = state[3][:, 0]
    eq = _equation_at_focus((greens, source, wi, wb, targets, separation), focus)
    residual, derivative, norm = global_fit._residual(state[:3], *eq)
    return residual, derivative, jnp.where(jnp.all(1 + focus > 0), norm, jnp.inf)


@jax.jit
def _monopole_tangent(field_basis, focus_basis, greens, targets, focus, separation):
    dm_du = jax.jacfwd(pn_model.bare_masses, argnums=1)(targets, focus, separation)
    return field_basis + greens @ (dm_du @ focus_basis)


def _monopole_step(basis, guard_basis, focus_basis, focus, states, equations, args):
    extended = [(*st, jnp.broadcast_to(focus[:, None], (2, st[0].shape[1]))) for st in states]
    greens, _, _, _, targets, separation = equations[0]
    tangent = _monopole_tangent(basis[0], focus_basis, greens, targets, focus, separation)
    residual_args, phase_args = args
    result = global_jax_sweep.mode_step(
        (*basis, focus_basis), (*guard_basis, focus_basis), *extended, *residual_args,
        *equations, *phase_args, residual_fn=_monopole_residual, source_field_tangent=tangent,
    )
    train, guard, *update = result
    return train[3][:, 0], (train[:3], guard[:3], *update)


def _setup(run, patch, counts, index, targets, shifts):
    config.enable_jax_x64()
    if run.geometry.bScale != run.physics.zPunc or run.physics.zPunc <= 0:
        raise ValueError("target-mass fitting requires the punctures at the two SinhSymTP foci")
    targets_host = np.asarray(targets, dtype=np.float64)
    if targets_host.shape != (2,) or not np.all(np.isfinite(targets_host) & (targets_host > 0)):
        raise ValueError("two positive finite target ADM masses are required")
    spec = run.architecture.stages[index]
    if (spec["arch"] != "azimuthal_fourier_rf_tanh" or not spec["freeze_trunk"]
            or spec["optimizer"] != "varpro" or not run.training.anti_alias_guard):
        raise ValueError("target-mass training requires guarded frozen Fourier VarPro stages")
    grids = tuple(_grid(run, patch, counts, spec, shifted) for shifted in shifts)
    equations = tuple(_coupled_equation(grid, run, jax.device_put(targets_host)) for grid in grids)
    return spec, grids, equations


def _core_state(core_prefix, grids):
    if core_prefix is None:
        return None
    return core_prefix.focus(), tuple(core_prefix.grid_state(grid) for grid in grids)


def _staged_state(grids, equations, stages, b, core_state=None):
    focus = _focus_values(stages, b)
    states = tuple(global_jax_fit._base_state(stages, grid) for grid in grids)
    if core_state is not None:
        core_focus, core_grids = core_state
        focus = core_focus + focus
        states = tuple(tuple(a + b for a, b in zip(core, spatial, strict=True))
                       for core, spatial in zip(core_grids, states, strict=True))
    fixed = tuple(_equation_at_focus(eq, focus) for eq in equations)
    residuals = tuple(global_fit._residual(st, *eq) for st, eq in zip(states, fixed, strict=True))
    return focus, states, fixed, residuals


def physics_audit(*, run, patch, counts, stage_index, stages, targets, shifted=True, core_prefix=None):
    """Rebuild the field on a new collocation grid and evaluate its target-conditioned equation."""
    _, grids, eqs = _setup(run, patch, counts, stage_index, targets, (shifted,))
    focus, states, fixed, residuals = _staged_state(
        grids, eqs, stages, run.physics.zPunc, _core_state(core_prefix, grids))
    r, _, norm = residuals[0]
    background, _, wi, wb = fixed[0]
    u, _, robin = states[0]
    masses = pn_model.bare_masses(eqs[0][4], focus, eqs[0][5])
    values = jax.device_get((norm, jnp.linalg.norm(wi*r), jnp.linalg.norm(wb*robin),
                             jnp.min(background + u), focus, masses))
    return dict(norm=float(values[0]), interior_norm=float(values[1]), robin_norm=float(values[2]),
                min_psi=float(values[3]), focus_u=values[4].tolist(), bare_masses=values[5].tolist())


def fit_stage(*, run, patch, counts, stage_index, base_stages, targets, core_prefix=None):
    """Fit one shared-trunk stage at one parameter node, starting from its frozen prefix."""
    start = perf_counter()
    if len(base_stages) != stage_index:
        raise ValueError("frozen prefix must contain exactly stage_index stages")
    spec, grids, equations = _setup(run, patch, counts, stage_index, targets, (False, True))
    b = run.physics.zPunc
    core_state = _core_state(core_prefix, grids)
    focus, states, fixed, residuals = _staged_state(grids, equations, base_stages, b, core_state)
    initial_focus = focus
    state, guard = states
    r, dn, norm = residuals[0]
    guard_norm = residuals[1][2]
    initial, initial_guard = norm, guard_norm
    is_correction = bool(stage_index) or core_prefix is not None
    eps = jnp.maximum(jnp.linalg.norm(fixed[0][2] * r), 1e-16) if is_correction else jnp.asarray(1.)
    theta = jax.device_put(multistage.init_stage_trunk(spec, run.training.seed + 1009 * stage_index))
    caches = tuple(global_jax_fit._caches(g, theta, spec) for g in grids)
    modes = []
    for layout, slices in global_fit._mode_groups(spec):
        m = layout[0]
        phi = grids[0]["xx2_1d"]
        phases = tuple(global_jax_fit._phase(g["xx2_1d"], m) for g in grids)
        harmonic = jnp.cos(2*m*phi) if m and 2*m < phi.size // 2 else jnp.zeros_like(phi)
        modes.append((m, slices, global_jax_fit._indices(layout), *phases, harmonic))
    weights = jnp.zeros(model.readout_param_size(spec), dtype=jnp.float64)
    steps = jnp.asarray(0, dtype=jnp.int32)
    active = jnp.asarray(True)
    for _ in range(spec["steps"]):
        improved = jnp.asarray(False)
        for m, slices, indices, phase, guard_phase, harmonic in modes:
            bases = tuple(global_jax_fit._basis(g, c, indices, m) for g, c in zip(grids, caches, strict=True))
            residual_args = (r, dn, norm, guard_norm)
            phase_args = (phase, guard_phase, harmonic, eps, initial_guard, spec["max_stage_amplitude"],
                          is_correction, active)
            if m == 0:
                focus, update = _monopole_step(*bases, _focus_basis(theta, indices, b), focus,
                                               (state, guard), equations, (residual_args, phase_args))
                fixed = tuple(_equation_at_focus(eq, focus) for eq in equations)
            else:
                update = global_jax_sweep.mode_step(*bases, state, guard, *residual_args, *fixed, *phase_args)
            state, guard, r, dn, norm, guard_norm, increment, changed = update
            for i, section in enumerate(slices):
                weights = weights.at[section].add(increment[:, i])
            improved = improved | changed
        steps = steps + improved
        active = improved & (norm > 1e-15)

    record = {**spec, "theta": theta, "eps": eps, "W": weights}
    # The final objective is reconstructed from the exact coefficients returned to the trainer.
    candidate_focus, _, _, checked = _staged_state(grids, equations, [*base_stages, record], b, core_state)
    final, final_guard = (residual[2] for residual in checked)
    accepted = (final < initial) & (final_guard < initial_guard) & jnp.all(1 + candidate_focus > 0)
    focus = jnp.where(accepted, candidate_focus, initial_focus)
    record["W"] = jnp.where(accepted, weights, 0.)
    values = jax.device_get((initial, initial_guard, jnp.where(accepted, final, initial),
                             jnp.where(accepted, final_guard, initial_guard), eps, steps, accepted,
                             focus, pn_model.bare_masses(equations[0][4], focus, 2*b)))
    if not np.isfinite(values[:5]).all():
        raise FloatingPointError("nonfinite target-mass Hamiltonian or Robin residual")
    diagnostics = dict(stage_index=stage_index, norm_start=float(values[0]), mid_norm_start=float(values[1]),
                       norm_final=float(values[2]), mid_norm_final=float(values[3]), eps=float(values[4]),
                       accepted_steps=int(values[5]), accepted=bool(values[6]), focus_u=values[7].tolist(),
                       bare_masses=values[8].tolist(), train_points=grids[0]["src_3d"].size,
                       guard_points=grids[1]["src_3d"].size, elapsed_seconds=perf_counter()-start)
    return record, diagnostics
