"""Fit C06 radial-tanh neural trunks on the three blended spherical charts.

All equation rows use the full three-dimensional field. The readout search
direction uses the azimuthal mean of the nonlinear source derivative to
decouple Fourier orders. The full nonlinear loss accepts or rejects the
simultaneous update. The optional hidden update differentiates that same
loss with respect to all radial weights and biases, with the readout fixed.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy import linalg

from . import jax_c06_basis as basis
from . import jax_fit, jax_model, jax_moment, jax_readout


@dataclass
class Field:
    u: np.ndarray
    lap: np.ndarray
    robin: np.ndarray
    flux: float

    def plus(self, other, fraction=1.0):
        return Field(
            self.u + fraction * other.u,
            self.lap + fraction * other.lap,
            self.robin + fraction * other.robin,
            self.flux + fraction * other.flux,
        )


@dataclass
class Mode:
    u: np.ndarray
    lap: np.ndarray
    robin: np.ndarray
    flux: np.ndarray


def _rings(x, nphi):
    rings = np.asarray(x).reshape(-1, nphi, 3)
    rho = np.linalg.norm(rings[:, 0, :2], axis=1)
    return np.column_stack((rho, np.zeros_like(rho), rings[:, 0, 2]))


class Equations:
    def __init__(self, run, spec, grid):
        interior, boundary = grid
        nphi = run.collocation.n_phi
        self.xi = _rings(interior["xyz"], nphi)
        self.xb = _rings(boundary["xyz"], nphi)
        self.nphi = nphi
        first = interior["xyz"][:nphi]
        self.phi = np.arctan2(first[:, 1], first[:, 0])
        self.w = interior["weight_on_rh"].reshape(-1, nphi)[:, :1]
        self.wb = boundary["row_weight"].reshape(-1, nphi)[:, :1]
        self.bg, self.scale, self.prefactor = (
            interior[key].reshape(-1, nphi)
            for key in ("psi_bg_scaled", "u_scale", "source_prefactor")
        )
        self.moment = spec.gauss_moment_weight
        self.radius = run.geometry.AMAX
        self.volume = self.angle = None
        if self.moment:
            volume, angle = jax_moment.physical_quadrature(run, grid)
            self.volume = volume.reshape(-1, nphi)
            self.angle = angle.reshape(-1, nphi)

    def carriers(self, m):
        angle = m * self.phi
        return np.stack((np.cos(angle), np.sin(angle)) if m else (np.ones_like(angle),))

    def zero(self):
        return Field(
            np.zeros_like(self.bg),
            np.zeros_like(self.bg),
            np.zeros((len(self.xb), self.nphi)),
            0.0,
        )

    def quantities(self, field):
        psi = self.bg + self.scale * field.u
        if not np.all(np.isfinite(psi)) or np.any(psi <= 0):
            return None
        source = self.prefactor / psi**7
        slope = -7 * source * self.scale / psi
        residual = field.lap + source
        defect = (
            float(np.sum(self.volume * source) + field.flux) if self.moment else 0.0
        )
        loss = float(
            np.sum((self.w * residual) ** 2)
            + np.sum((self.wb * field.robin) ** 2)
            + self.moment * defect**2
        )
        if not np.isfinite(loss):
            return None
        return loss, residual, slope, defect, float(np.min(psi / self.scale))


def _chunks(x, n, deadline):
    for i in range(0, len(x), n):
        jax_readout.check_deadline(deadline)
        block = x[i : i + n]
        size = len(block)
        if size < n:
            block = np.pad(block, ((0, n - size), (0, 0)), mode="edge")
        yield block, size, slice(i, i + size)


def _build(run, spec, params, eq, chunk, deadline):
    cache = {}
    for m in basis.modes(params):
        values, jets, robin = basis.make_basis_functions(
            run.geometry, run.physics, spec.scale, m
        )
        u = lap = b = flux = None
        for x, n, sl in _chunks(eq.xi, chunk, deadline):
            v, l = jets(params, x)
            if u is None:
                shape = (len(eq.xi), v.shape[1])
                u, lap = np.empty(shape), np.empty(shape)
            u[sl], lap[sl] = np.asarray(v)[:n], np.asarray(l)[:n]
        for x, n, sl in _chunks(eq.xb, chunk, deadline):
            r = np.asarray(robin(params, x))[:n]
            if b is None:
                b = np.empty((len(eq.xb), r.shape[1]))
                flux = np.zeros(r.shape[1])
            b[sl] = r
            if m == 0 and eq.moment:
                v = np.asarray(values(params, x))[:n]
                # R^2 u_r = R [Robin/(1+R) - u] on the outer sphere.
                flux += eq.angle[sl].sum(axis=1) @ (
                    eq.radius * (r / (1 + eq.radius) - v)
                )
        cache[m] = Mode(u, lap, b, flux)
    return cache


def _coeffs(coefficients, m):
    return np.column_stack(
        [coefficients[m, name] for name in (("cos", "sin") if m else ("cos",))]
    )


def _fields(eq, cache, coefficients):
    field = eq.zero()
    for m, mode in cache.items():
        coeff = _coeffs(coefficients, m)
        trig = eq.carriers(m)
        field.u += (mode.u @ coeff) @ trig
        field.lap += (mode.lap @ coeff) @ trig
        field.robin += (mode.robin @ coeff) @ trig
        if not m and eq.moment:
            field.flux = float(mode.flux @ coeff[:, 0])
    return field


def _contracted_field(run, scale, params, eq, chunk, deadline):
    """Evaluate saved heads without constructing any full meridian column matrices."""
    field = eq.zero()
    coefficients = basis.effective_coefficients(params, run.physics)
    for m in basis.modes(params):
        trig, coeff = eq.carriers(m), _coeffs(coefficients, m)
        for surface, points in ((False, eq.xi), (True, eq.xb)):
            evaluate, _ = _radial_functions(
                run.geometry, run.physics, scale, m, surface
            )
            for x, n, sl in _chunks(points, chunk, deadline):
                one, two = evaluate(params["c06_w"], params["c06_b"], params, x, coeff)
                if surface:
                    field.robin[sl] += np.asarray(one)[:n] @ trig
                    if not m and eq.moment:
                        field.flux += float(
                            eq.angle[sl].sum(axis=1) @ np.asarray(two)[:n, 0]
                        )
                else:
                    field.u[sl] += np.asarray(one)[:n] @ trig
                    field.lap[sl] += np.asarray(two)[:n] @ trig
    return field


def _frozen(run, previous, grid, eq, chunk, deadline):
    total = eq.zero()
    for params, scale in previous:
        if "c06_w" in params:
            total = total.plus(
                _contracted_field(run, scale, params, eq, chunk, deadline)
            )
        else:
            u, lap, robin = jax_fit._cache_prefix(run, [(params, scale)], grid, chunk)
            total.u += u.reshape(total.u.shape)
            total.lap += lap.reshape(total.lap.shape)
            total.robin += robin.reshape(total.robin.shape)
            if eq.moment:
                values, _, _ = jax_model.make_stage_functions(
                    run.geometry, run.physics, scale
                )
                flux = jax_moment.outward_flux(values, eq.radius)(
                    params, grid[1]["xyz"]
                )
                total.flux += float(eq.angle.ravel() @ np.asarray(flux))
    return total


def audit(run, stages_and_scales, grid, *, chunk_size=64):
    """Evaluate the same held-out strong/Robin norms as jax_fit.audit using exact mode sums."""
    eq = Equations(run, run.stages[0], grid)
    field = _frozen(run, stages_and_scales, grid, eq, chunk_size, None)
    state = eq.quantities(field)
    if state is None:
        raise FloatingPointError("invalid field in C06 audit")
    rh = float(np.linalg.norm(eq.w * state[1]))
    rb = float(np.linalg.norm(eq.wb * field.robin))
    return {
        "weighted_rh_l2": rh,
        "weighted_robin_l2": rb,
        "loss": rh**2 + rb**2,
        "min_psi": state[4],
    }


def _direction(eq, cache, field, state, cutoff, deadline):
    _, residual, slope, defect, _ = state
    mean_slope = np.mean(slope, axis=1, keepdims=True)
    increment, ranks = {}, []
    for m, mode in cache.items():
        jax_readout.check_deadline(deadline)
        trig = eq.carriers(m)
        norm = np.linalg.norm(trig[0])
        a = [norm * eq.w * (mode.lap + mean_slope * mode.u), norm * eq.wb * mode.robin]
        rhs = [
            -(eq.w * residual) @ trig.T / norm,
            -(eq.wb * field.robin) @ trig.T / norm,
        ]
        if m == 0 and eq.moment:
            weight = np.sqrt(eq.moment)
            row = (eq.volume * slope).sum(axis=1) @ mode.u + mode.flux
            a.append(weight * row[None, :])
            rhs.append(np.array([[-weight * defect]]))
        matrix = np.vstack(a)
        del a
        col_norm = np.linalg.norm(matrix, axis=0)
        # Match the historical multipatch QR's negligible-support threshold.
        negligible = col_norm <= max(1e-30 * np.max(col_norm), 1e-300)
        matrix[:, negligible] = 0.0
        col_norm[negligible] = 1.0
        matrix /= col_norm
        # SVD of meridian rows only. Multiple quadratures use the same
        # equilibrated factorization, including true minimum-norm solutions.
        solution, _, rank, _ = linalg.lstsq(
            matrix,
            np.vstack(rhs),
            cond=cutoff,
            check_finite=False,
            lapack_driver="gelsd",
            overwrite_a=True,
        )
        solution /= col_norm[:, None]
        for i, name in enumerate(("cos", "sin") if m else ("cos",)):
            increment[m, name] = solution[:, i]
        ranks.append(int(rank))
    return increment, ranks


@lru_cache(maxsize=64)
def _radial_functions(geometry, physics, scale, m, surface):
    values, jets, robin = basis.make_basis_functions(geometry, physics, scale, m)

    def contracted(w, b, params, x, coeff):
        params = {**params, "c06_w": w, "c06_b": b}
        if surface:
            r = robin(params, x) @ coeff
            v = values(params, x) @ coeff
            return r, geometry.AMAX * (r / (1 + geometry.AMAX) - v)
        u, lap = jets(params, x)
        return u @ coeff, lap @ coeff

    def weighted(w, b, params, x, coeff, cot1, cot2):
        value1, value2 = contracted(w, b, params, x, coeff)
        return jnp.sum(cot1 * value1 + cot2 * value2)

    return jax.jit(contracted), jax.jit(jax.grad(weighted, argnums=(0, 1)))


def _hidden(run, spec, params, eq, frozen, field, state, chunk, deadline):
    """Compute full radial gradient by contracting meridian field VJPs with the true rows."""
    _, residual, slope, defect, _ = state
    cot_lap = eq.w**2 * residual
    cot_u = cot_lap * slope
    if eq.moment:
        cot_u += eq.moment * defect * eq.volume * slope
    cot_rb = eq.wb**2 * field.robin
    w, b = (np.asarray(params[k]) for k in ("c06_w", "c06_b"))
    dw, db = np.zeros_like(w), np.zeros_like(b)
    coefficients = basis.effective_coefficients(params, run.physics)
    for m in basis.modes(params):
        trig, coeff = eq.carriers(m), _coeffs(coefficients, m)
        for surface, points in ((False, eq.xi), (True, eq.xb)):
            _, adjoint = _radial_functions(
                run.geometry, run.physics, spec.scale, m, surface
            )
            if surface:
                c1 = cot_rb @ trig.T
                c2 = (
                    eq.moment * defect * (eq.angle @ trig.T)
                    if eq.moment and not m
                    else np.zeros_like(c1)
                )
            else:
                c1, c2 = cot_u @ trig.T, cot_lap @ trig.T
            for x, n, sl in _chunks(points, chunk, deadline):
                pad = ((0, chunk - n), (0, 0))
                gw, gb = adjoint(
                    w, b, params, x, coeff, np.pad(c1[sl], pad), np.pad(c2[sl], pad)
                )
                dw += np.asarray(gw)
                db += np.asarray(gb)

    # Normalize a diagonal metric so learning_rate bounds the largest relative
    # displacement. This remains a strict descent direction for a nonzero gradient.
    sw, sb = 1 + np.abs(w), 1 + np.abs(b)
    normalizer = max(np.max(np.abs(sw * dw)), np.max(np.abs(sb * db)))
    info = {
        "gradient_l2": float(np.hypot(np.linalg.norm(dw), np.linalg.norm(db))),
        "fraction": 0.0,
        "relative_update_linf": 0.0,
    }
    if normalizer == 0 or not np.isfinite(normalizer):
        return params, info
    dw *= -spec.learning_rate * sw**2 / normalizer
    db *= -spec.learning_rate * sb**2 / normalizer
    for backtrack in range(24):
        fraction = 0.5**backtrack
        new_w, new_b = w + fraction * dw, b + fraction * db
        candidate = {**params, "c06_w": jnp.asarray(new_w), "c06_b": jnp.asarray(new_b)}
        trial = _contracted_field(run, spec.scale, candidate, eq, chunk, deadline)
        new_state = eq.quantities(frozen.plus(trial))
        if new_state is not None and new_state[0] < state[0]:
            info.update(
                fraction=fraction,
                relative_update_linf=spec.learning_rate * fraction,
                loss=new_state[0],
            )
            return candidate, info
    return params, info


def refine(run, index, active, previous, grid, *, chunk_size=64, deadline=None):
    """Fit the active C06 neural stage, alternating readouts and optional radial updates."""
    spec = run.stages[index]
    if not 0 <= spec.steps < spec.readout_steps:
        raise ValueError("C06 requires fewer radial steps than readout cycles")
    start = time.monotonic()
    if deadline is None and spec.max_seconds is not None:
        deadline = start + spec.max_seconds
    eq = Equations(run, spec, grid)
    frozen = _frozen(run, previous, grid, eq, chunk_size, deadline)
    cache = _build(run, spec, active, eq, chunk_size, deadline)
    field = frozen.plus(
        _fields(eq, cache, basis.effective_coefficients(active, run.physics))
    )
    state = eq.quantities(field)
    if state is None:
        raise FloatingPointError("invalid initial C06 neural field")
    loss0 = state[0]
    # Both arms get the same number of readout solves, and every hidden step
    # has readout fits both before and after it.
    hidden_at = set(np.linspace(0, spec.readout_steps - 2, spec.steps, dtype=int))
    history = []
    hidden_steps = []
    stop = "cycle limit"
    try:
        for cycle in range(spec.readout_steps):
            delta, ranks = _direction(
                eq, cache, field, state, spec.readout_cutoff, deadline
            )
            change = _fields(eq, cache, delta)
            fraction = 0.0
            for backtrack in range(20):
                step = 0.5**backtrack
                candidate_state = eq.quantities(field.plus(change, step))
                if candidate_state is None or candidate_state[0] >= state[0]:
                    continue
                params = basis.add_readout(
                    active, run.physics, {k: step * v for k, v in delta.items()}
                )
                actual = frozen.plus(
                    _fields(
                        eq, cache, basis.effective_coefficients(params, run.physics)
                    )
                )
                actual_state = eq.quantities(actual)
                if actual_state is not None and actual_state[0] < state[0]:
                    active, field, state, fraction = params, actual, actual_state, step
                    break
            history.append(
                {
                    "loss": state[0],
                    "fraction": fraction,
                    "mode_ranks": ranks,
                    "gauss_defect": state[3],
                    "min_psi": state[4],
                }
            )
            if cycle in hidden_at:
                params, update = _hidden(
                    run, spec, active, eq, frozen, field, state, chunk_size, deadline
                )
                if update["fraction"]:
                    candidate_cache = _build(
                        run, spec, params, eq, chunk_size, deadline
                    )
                    actual = frozen.plus(
                        _fields(
                            eq,
                            candidate_cache,
                            basis.effective_coefficients(params, run.physics),
                        )
                    )
                    actual_state = eq.quantities(actual)
                    if actual_state is not None and actual_state[0] < state[0]:
                        active, cache, field, state = (
                            params,
                            candidate_cache,
                            actual,
                            actual_state,
                        )
                    else:
                        update.update(
                            fraction=0.0, relative_update_linf=0.0, loss=state[0]
                        )
                hidden_steps.append(update)
    except TimeoutError:
        stop = "wall budget"
    return active, {
        "initial_full_loss": loss0,
        "accepted_full_loss": state[0],
        "min_psi": state[4],
        "gauss_moment_weight": eq.moment,
        "history": history,
        "radial_updates": hidden_steps,
        "accepted_steps": sum(bool(h["fraction"]) for h in history),
        "accepted_radial_updates": sum(bool(h["fraction"]) for h in hidden_steps),
        "elapsed_s": time.monotonic() - start,
        "stop": stop,
    }
