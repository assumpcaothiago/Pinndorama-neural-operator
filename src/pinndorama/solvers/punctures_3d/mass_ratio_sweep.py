"""Joint Fourier-mode variable projection across a fixed-separation mass family."""

import jax
from jax import lax
import jax.numpy as jnp

from . import global_fit, global_jax_sweep, multistage


# Only the Brill–Lindquist background depends on the bare masses. Each case
# shares the grid, geometric differential operator, Bowen–York source and BC.
batch_residual = jax.jit(jax.vmap(global_fit._residual, in_axes=(0, 0, None, None, None)))


@jax.jit
def branch_coordinates(design):
    """Orthonormal coordinates in the column space of the branch at training q."""
    left, singular, vt = jnp.linalg.svd(design, full_matrices=False)
    # Training checks rank before using the head lift. Columns of left have
    # norm one, so choosing the usual C06 spatial ridge introduces no extra
    # regularization merely because one branch coordinate has a smaller norm.
    return left, vt.T / singular[None, :], singular


@jax.jit
def modal_increment(basis, case_weights, phase):
    """Apply one spatial basis to (case, feature, cos/sin) coefficients."""
    return tuple(jnp.einsum("nf,bfc->bnc", a, case_weights) @ phase for a in basis)


def _advance(state, delta, alpha):
    return tuple(a + alpha * b for a, b in zip(state, delta, strict=True))


def _ridge_proposals(basis, residual, derivative, bc, wi, wb, phase, second_harmonic,
                     branch_left, eps):
    channels, nphi = phase.shape
    wi = wi * (nphi / channels)**0.5
    wb = wb * (nphi / channels)**0.5
    phase_projection = phase.T * (channels / nphi)
    per_case = jnp.concatenate((wi * (residual @ phase_projection),
                                wb * (bc @ phase_projection)), axis=1)
    # In whitened branch coordinates the joint least-squares subproblem for
    # the common Jacobian factors into one spatial QR and rank*channels RHS.
    # Components orthogonal to the branch span cannot change the head.
    rhs = jnp.einsum("bk,bnc->nkc", branch_left, per_case)
    steps = global_jax_sweep._ridge_steps(
        basis, jnp.mean(derivative, axis=0), second_harmonic, wi, wb,
        rhs.reshape(rhs.shape[0], -1), eps)
    return steps.reshape(steps.shape[0], steps.shape[1], branch_left.shape[1], channels)


def _all_meridian_deltas(basis, steps, eps):
    weights = (eps * steps).reshape(steps.shape[0], -1)
    return tuple((a @ weights).reshape(a.shape[0], *steps.shape[1:]) for a in basis)


def _ring_deltas(meridian, ridge, branch_left, phase):
    return tuple(jnp.einsum("bk,nkc->bnc", branch_left, a[:, ridge]) @ phase for a in meridian)


def _objective(norm):
    return jnp.mean(jnp.square(norm))


@jax.jit
def mode_step(basis, guard_basis, state, guard_state, train_eq, guard_eq, phase,
              guard_phase, harmonic, branch_left, head_lift, eps, max_field,
              initial_guard, enforce_guard):
    """Fit a shared modal head and select it by the exact nonlinear batch loss.

    The step uses the case-mean source derivative as a Jacobian approximation.
    Every trial evaluates the full case-specific Hamiltonian and Robin residual
    on both grids. All ratios use the same ridge and line-search fraction.
    """
    residual, derivative, norms = batch_residual(state, *train_eq)
    guard_norms = batch_residual(guard_state, *guard_eq)[2]
    train_loss = _objective(norms)
    score = train_loss + _objective(guard_norms)
    steps = _ridge_proposals(basis, residual, derivative, state[2], train_eq[2],
                             train_eq[3], phase, harmonic, branch_left, eps)
    deltas = _all_meridian_deltas(basis, steps, eps)
    guard_deltas = _all_meridian_deltas(guard_basis, steps, eps)

    def visit_ridge(i, best):
        best_score, best_ridge, best_alpha = best
        delta = _ring_deltas(deltas, i, branch_left, phase)
        guard_delta = _ring_deltas(guard_deltas, i, branch_left, guard_phase)
        amplitude = jnp.max(jnp.abs(delta[0]))

        def try_fraction(fraction_state):
            alpha, _, _ = fraction_state
            trial = _advance(state, delta, alpha)
            nt = batch_residual(trial, *train_eq)[2]
            loss = _objective(nt)
            eligible = (alpha * amplitude <= max_field) & (loss < train_loss)

            def check_guard():
                ng = batch_residual(_advance(guard_state, guard_delta, alpha), *guard_eq)[2]
                cap = jnp.maximum(1.05 * initial_guard, 3.0 * jnp.maximum(nt, 1e-15))
                return jnp.where(enforce_guard & jnp.any(ng > cap), jnp.inf, loss + _objective(ng))

            merit = lax.cond(eligible, check_guard, lambda: jnp.inf)
            return alpha / 2, merit < best_score, merit

        def continue_search(fraction_state):
            alpha, found, _ = fraction_state
            return (alpha >= 0.25) & ~found & jnp.isfinite(amplitude)

        next_alpha, found, merit = lax.while_loop(continue_search, try_fraction, (1., False, best_score))
        return (jnp.where(found, merit, best_score), jnp.where(found, i, best_ridge),
                jnp.where(found, 2 * next_alpha, best_alpha))

    _, ridge, alpha = lax.fori_loop(0, len(multistage._RIDGE_LADDER), visit_ridge, (score, -1, 0.))
    def accepted():
        delta = _ring_deltas(deltas, ridge, branch_left, phase)
        guard_delta = _ring_deltas(guard_deltas, ridge, branch_left, guard_phase)
        # Lift the fitted orthonormal branch coordinates into the saved tanh head.
        increment = alpha * jnp.einsum("jk,fkc->jfc", head_lift, steps[:, ridge])
        return _advance(state, delta, alpha), _advance(guard_state, guard_delta, alpha), increment

    def unchanged():
        return state, guard_state, jnp.zeros((head_lift.shape[0], basis[0].shape[1], phase.shape[0]),
                                             dtype=phase.dtype)

    result = lax.cond(ridge >= 0, accepted, unchanged)
    return *result, ridge >= 0
