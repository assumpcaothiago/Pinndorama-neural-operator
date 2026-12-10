"""Device-resident float64 modal readout update for the global C06 operator."""
from __future__ import annotations

from functools import partial

import jax
from jax import lax
import jax.numpy as jnp

from . import global_fit, multistage


def _r_factor(matrix):
    """Extract the triangular factor directly from packed Householder vectors."""
    packed_transpose, _ = jnp.linalg.qr(matrix, mode="raw")
    return jnp.triu(packed_transpose.mT[:min(matrix.shape)])


@jax.jit
def blocked_qr(matrix, rhs):
    """Reduce a weighted Jacobian and multiple right-hand sides on device."""
    nrows, ncols = matrix.shape
    if nrows < ncols:
        left, singular, vt = jnp.linalg.svd(matrix, full_matrices=False)
        return singular[:, None] * vt, left.T @ rhs

    augmented = jnp.concatenate((matrix, rhs), axis=1)
    chunk = max(2 * augmented.shape[1], 4096)
    if nrows > 2 * chunk:
        nblocks, tail = divmod(nrows, chunk)
        blocks = augmented[:nblocks * chunk].reshape(nblocks, chunk, augmented.shape[1])
        factors = lax.map(_r_factor, blocks).reshape(-1, augmented.shape[1])
        if tail:
            factors = jnp.concatenate((factors, _r_factor(augmented[-tail:])), axis=0)
        reduced = _r_factor(factors)
    else:
        reduced = _r_factor(augmented)
    return reduced[:ncols, :ncols], reduced[:ncols, ncols:]


def _ridge_steps(basis, derivative, second_harmonic, wi, wb, rhs, eps):
    field, lap, robin = basis
    nphi = derivative.shape[1]
    dsource = jnp.mean(derivative, axis=1) + (derivative @ second_harmonic) / nphi
    jac = jnp.concatenate(((eps * wi) * (lap + field * dsource[:, None]),
                           (eps * wb) * robin))
    column_norms = jnp.linalg.norm(jac, axis=0)
    scale = jnp.maximum(column_norms, jnp.maximum(1.e-10 * column_norms.max(), 1.e-15))
    reduced, projected = blocked_qr(jac / scale, rhs)
    left, singular, vt = jnp.linalg.svd(reduced, full_matrices=False)
    ut_rhs = left.T @ projected
    damping = jnp.maximum(jnp.asarray(multistage._RIDGE_LADDER) * singular[0], 1.e-30)
    filters = -singular[:, None] / (singular[:, None]**2 + damping**2)
    weighted_rhs = filters[:, :, None] * ut_rhs[:, None, :]
    steps = (vt.T @ weighted_rhs.reshape(singular.size, -1)) / scale[:, None]
    return steps.reshape(jac.shape[1], damping.size, rhs.shape[1])


def _deltas(basis, steps, eps):
    weights = (eps * steps).reshape(steps.shape[0], -1)
    return tuple((a @ weights).reshape(a.shape[0], *steps.shape[1:]) for a in basis)


def _ring_delta(deltas, index, phase):
    return tuple(a[:, index, :] @ phase for a in deltas)


def _advance(state, delta, alpha):
    return tuple(a + alpha * b for a, b in zip(state, delta, strict=True))


def _select_step(deltas, guard_deltas, state, guard_state, train_eq, guard_eq,
                 phase, guard_phase, norm, guard_norm, initial_guard, max_amplitude,
                 enforce_guard, residual_fn):
    """Keep the first improving fraction of each ridge in the original ladder order."""
    def ridge(i, best):
        score, best_i, best_alpha = best
        delta = _ring_delta(deltas, i, phase)
        guard_delta = _ring_delta(guard_deltas, i, guard_phase)
        amplitude = jnp.max(jnp.abs(delta[0]))

        def next_fraction(candidate):
            alpha, accepted, _ = candidate
            return (alpha >= 0.25) & ~accepted & jnp.isfinite(amplitude)

        def try_fraction(candidate):
            alpha, _, _ = candidate
            nt = residual_fn(_advance(state, delta, alpha), *train_eq)[2]
            eligible = (alpha * amplitude <= max_amplitude) & (nt < norm)

            def guard_merit():
                ng = residual_fn(_advance(guard_state, guard_delta, alpha), *guard_eq)[2]
                limit = jnp.maximum(1.05 * initial_guard, 3 * jnp.maximum(nt, 1.e-15))
                return jnp.where(enforce_guard & (ng > limit), jnp.inf, jnp.hypot(nt, ng))

            merit = lax.cond(eligible, guard_merit, lambda: jnp.inf)
            return alpha / 2, merit < score, merit

        next_alpha, accepted, merit = lax.while_loop(
            next_fraction, try_fraction, (1., False, score))
        return (jnp.where(accepted, merit, score), jnp.where(accepted, i, best_i),
                jnp.where(accepted, 2 * next_alpha, best_alpha))

    _, selected, alpha = lax.fori_loop(0, len(multistage._RIDGE_LADDER), ridge,
                                       (jnp.hypot(norm, guard_norm), -1, 0.))
    return selected, alpha


@partial(jax.jit, static_argnames=("residual_fn",))
def mode_step(basis, guard_basis, state, guard_state, r, dn, norm, guard_norm,
              train_eq, guard_eq, phase, guard_phase, second_harmonic, eps,
              initial_guard, max_amplitude, enforce_guard, active=True, *,
              residual_fn=global_fit._residual, source_field_tangent=None):
    """Fit one real Fourier block and return its signed coefficient increment.

    The phase arrays are channels by azimuth. The derivative projection uses a
    zero second harmonic for the monopole or when suppressed by the C06 cutoff.
    The coefficient increment excludes the multiplicative stage scale eps.
    For target ADM masses the monopole supplies a fourth array of focus values,
    the derivative of the total conformal factor, and its coupled residual.
    """
    nchan, nphi = phase.shape
    wi = train_eq[2] * (nphi / nchan)**0.5
    wb = train_eq[3] * (nphi / nchan)**0.5
    projection = phase.T * (nchan / nphi)
    rhs = jnp.concatenate((wi * (r @ projection), wb * (state[2] @ projection)))
    needed = jnp.linalg.norm(rhs, axis=0) > 1.e-15 * jnp.maximum(norm, 1.e-30)

    def unchanged():
        zero = jnp.zeros((basis[0].shape[1], nchan), dtype=r.dtype)
        return state, guard_state, r, dn, norm, guard_norm, zero, False

    def fit():
        # A zero RHS column retains its static shape and has exactly zero step.
        field_tangent = basis[0] if source_field_tangent is None else source_field_tangent
        steps = _ridge_steps((field_tangent, basis[1], basis[2]), dn, second_harmonic, wi, wb,
                             jnp.where(needed, rhs, 0.), eps)
        deltas = _deltas(basis, steps, eps)
        guard_deltas = _deltas(guard_basis, steps, eps)
        i, alpha = _select_step(deltas, guard_deltas, state, guard_state, train_eq,
                                guard_eq, phase, guard_phase, norm, guard_norm,
                                initial_guard, max_amplitude, enforce_guard, residual_fn)

        def accept():
            updated = _advance(state, _ring_delta(deltas, i, phase), alpha)
            updated_guard = _advance(guard_state, _ring_delta(guard_deltas, i, guard_phase), alpha)
            residual, derivative, nt = residual_fn(updated, *train_eq)
            ng = residual_fn(updated_guard, *guard_eq)[2]
            return updated, updated_guard, residual, derivative, nt, ng, alpha * steps[:, i, :], True

        return lax.cond(i >= 0, accept, unchanged)

    return lax.cond(active & jnp.any(needed), fit, unchanged)
