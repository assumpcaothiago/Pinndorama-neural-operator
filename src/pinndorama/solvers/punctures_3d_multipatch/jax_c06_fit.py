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


def _contracted_field(run, scale, params, eq, chunk, deadline, tangent=None):
    """Evaluate saved heads without constructing any full meridian column matrices."""
    field = eq.zero()
    coefficients = basis.effective_coefficients(params, run.physics)
    for m in basis.modes(params):
        trig, coeff = eq.carriers(m), _coeffs(coefficients, m)
        for surface, points in ((False, eq.xi), (True, eq.xb)):
            evaluate, _ = _radial_functions(
                run.geometry, run.physics, scale, m, surface
            )
            if tangent is not None:
                evaluate = _radial_tangent(run.geometry, run.physics, scale, m, surface)
            for x, n, sl in _chunks(points, chunk, deadline):
                args = (params["c06_w"], params["c06_b"], params, x, coeff)
                one, two = (
                    evaluate(*args) if tangent is None else evaluate(*args, *tangent)
                )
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


def _system(eq, mode, m, field, state):
    _, residual, slope, defect, _ = state
    mean_slope = np.mean(slope, axis=1, keepdims=True)
    trig = eq.carriers(m)
    norm = np.linalg.norm(trig[0])
    a = [norm * eq.w * (mode.lap + mean_slope * mode.u), norm * eq.wb * mode.robin]
    rhs = [-(eq.w * residual) @ trig.T / norm, -(eq.wb * field.robin) @ trig.T / norm]
    if m == 0 and eq.moment:
        weight = np.sqrt(eq.moment)
        row = (eq.volume * slope).sum(axis=1) @ mode.u + mode.flux
        a.append(weight * row[None, :])
        rhs.append(np.array([[-weight * defect]]))
    return np.vstack(a), np.vstack(rhs)


def _direction(eq, cache, field, state, cutoff, deadline):
    increment, ranks = {}, []
    for m, mode in cache.items():
        jax_readout.check_deadline(deadline)
        matrix, rhs = _system(eq, mode, m, field, state)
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
            rhs,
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


# Relative ridge ladder used by the archived native C06 trainer.
_RIDGES = (1e-13, 1e-12, 1e-11, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2)


def _filtered_steps(matrix, rhs, cutoff):
    """Factor a column-equilibrated projected Jacobian once for all relative ridge values."""
    ncol = matrix.shape[1]
    norms = np.linalg.norm(matrix, axis=0)
    scale = np.maximum(norms, max(1e-10 * np.max(norms), 1e-15))
    matrix /= scale
    r = np.linalg.qr(np.column_stack((matrix, rhs)), mode="r")
    nrows = min(r.shape[0], ncol)
    u, singular, vt = linalg.svd(
        r[:nrows, :ncol], full_matrices=False, check_finite=False, lapack_driver="gesdd"
    )
    projected = u.T @ r[:nrows, ncol:]
    keep = singular > max(cutoff * singular[0], 1e-30)
    vectors = vt[keep].T
    sigma = singular[keep]
    projected = projected[keep]
    solutions = []
    for ridge in _RIDGES:
        filt = sigma / (sigma**2 + max(ridge * singular[0], 1e-30) ** 2)
        solutions.append((vectors @ (filt[:, None] * projected)) / scale[:, None])
    return solutions, int(np.sum(keep))


@dataclass
class Domain:
    eq: Equations
    frozen: Field
    cache: dict
    field: Field
    state: tuple


def _domain(run, index, params, previous, grid, chunk, deadline):
    spec = run.stages[index]
    eq = Equations(run, spec, grid)
    frozen = _frozen(run, previous, grid, eq, chunk, deadline)
    cache = _build(run, spec, params, eq, chunk, deadline)
    field = frozen.plus(
        _fields(eq, cache, basis.effective_coefficients(params, run.physics))
    )
    state = eq.quantities(field)
    if state is None:
        raise FloatingPointError("invalid initial C06 neural field")
    return Domain(eq, frozen, cache, field, state)


def _candidate_changes(domain, m, solutions):
    """Contract all ridge candidates together so the large mode basis is read only once."""
    mode, trig = domain.cache[m], domain.eq.carriers(m)
    coefs = np.column_stack(solutions)
    shape = (-1, len(solutions), len(trig))
    u, lap = (matrix @ coefs for matrix in (mode.u, mode.lap))
    rb = mode.robin @ coefs
    flux = (mode.flux @ coefs).reshape(len(solutions), len(trig))[:, 0]
    for i in range(len(solutions)):
        yield Field(
            u.reshape(shape)[:, i] @ trig,
            lap.reshape(shape)[:, i] @ trig,
            rb.reshape(shape)[:, i] @ trig,
            float(flux[i]),
        )


def _guarded_cycle(run, spec, params, train, guard, deadline):
    """Sequential modal readouts, fitting rows on train and selecting on both quadratures."""
    domains = (train, guard)
    records = []
    for m, mode in train.cache.items():
        if deadline is not None and time.monotonic() >= deadline:
            break
        matrix, rhs = _system(train.eq, mode, m, train.field, train.state)
        solutions, rank = _filtered_steps(matrix, rhs, spec.readout_cutoff)
        del matrix
        best = None
        score = train.state[0] + guard.state[0]
        changes = [_candidate_changes(d, m, solutions) for d in domains]
        for i, (dt, dg) in enumerate(zip(*changes, strict=True)):
            if deadline is not None and time.monotonic() >= deadline:
                break
            for step in (1.0, 0.5, 0.25, 0.125, 0.0625):
                st = train.eq.quantities(train.field.plus(dt, step))
                if st is None or st[0] >= train.state[0]:
                    continue
                sg = guard.eq.quantities(guard.field.plus(dg, step))
                if sg is None or sg[0] >= guard.state[0]:
                    continue
                if st[0] + sg[0] < score:
                    score, best = st[0] + sg[0], (i, step)
        row = {"m": m, "rank": rank, "fraction": 0.0, "relative_ridge": None}
        if best:
            i, step = best
            names = ("cos", "sin") if m else ("cos",)
            delta = {
                (m, name): step * solutions[i][:, j] for j, name in enumerate(names)
            }
            candidate = basis.add_readout(params, run.physics, delta)
            coeff = basis.effective_coefficients(candidate, run.physics)
            fields = [d.frozen.plus(_fields(d.eq, d.cache, coeff)) for d in domains]
            states = [d.eq.quantities(f) for d, f in zip(domains, fields, strict=True)]
            if all(
                s is not None and s[0] < d.state[0]
                for s, d in zip(states, domains, strict=True)
            ):
                params = candidate
                for d, f, s in zip(domains, fields, states, strict=True):
                    d.field, d.state = f, s
                row.update(fraction=step, relative_ridge=_RIDGES[i])
        row.update(train_loss=train.state[0], guard_loss=guard.state[0])
        records.append(row)
    return params, records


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


@lru_cache(maxsize=64)
def _radial_tangent(geometry, physics, scale, m, surface):
    evaluate, _ = _radial_functions(geometry, physics, scale, m, surface)

    @jax.jit
    def tangent(w, b, params, x, coeff, dw, db):
        return jax.jvp(lambda a, z: evaluate(a, z, params, x, coeff), (w, b), (dw, db))[
            1
        ]

    return tangent


def _linear_step(d, tangent):
    """One-dimensional Gauss–Newton step for the actual rows along a radial tangent."""
    _, residual, slope, defect, _ = d.state
    eq = d.eq
    ri, dr = eq.w * residual, eq.w * (tangent.lap + slope * tangent.u)
    rb, db = eq.wb * d.field.robin, eq.wb * tangent.robin
    linear = np.sum(ri * dr) + np.sum(rb * db)
    curvature = np.sum(dr * dr) + np.sum(db * db)
    if eq.moment:
        dm = np.sum(eq.volume * slope * tangent.u) + tangent.flux
        linear += eq.moment * defect * dm
        curvature += eq.moment * dm**2
    return float(-linear / curvature) if curvature > 0 else 0.0


def _radial_gradient(run, spec, params, eq, field, state, chunk, deadline):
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

    return dw, db


def _hidden(run, spec, params, train, guard, chunk, deadline):
    domains = (train, guard) if guard else (train,)
    w, b = (np.asarray(params[k]) for k in ("c06_w", "c06_b"))
    dw, db = np.zeros_like(w), np.zeros_like(b)
    sw, sb = 1 + np.abs(w), 1 + np.abs(b)
    gradient_norms = []
    for d in domains:
        a, z = _radial_gradient(
            run, spec, params, d.eq, d.field, d.state, chunk, deadline
        )
        n = float(np.hypot(np.linalg.norm(sw * a), np.linalg.norm(sb * z)))
        gradient_norms.append(n)
        if guard and n > 0:
            # The bisector of two normalized gradients descends both objectives
            # unless their gradients are exactly opposed.
            a, z = a / n, z / n
        dw += a
        db += z
    # Normalize a diagonal metric so learning_rate bounds the largest relative
    # displacement. This remains a strict descent direction for a nonzero gradient.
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
    fraction0 = 1.0
    if guard:
        bounds = []
        for d in domains:
            tangent = _contracted_field(
                run, spec.scale, params, d.eq, chunk, deadline, tangent=(dw, db)
            )
            bounds.append(_linear_step(d, tangent))
        info.update(scaled_gradient_norms=gradient_norms, linear_step_bounds=bounds)
        fraction0 = min([1.0, *bounds])
        if fraction0 <= 0 or not np.isfinite(fraction0):
            return params, info
    for backtrack in range(24):
        fraction = fraction0 * 0.5**backtrack
        new_w, new_b = w + fraction * dw, b + fraction * db
        candidate = {**params, "c06_w": jnp.asarray(new_w), "c06_b": jnp.asarray(new_b)}
        accepted_states = []
        for d in domains:
            trial = _contracted_field(run, spec.scale, candidate, d.eq, chunk, deadline)
            new_state = d.eq.quantities(d.frozen.plus(trial))
            if new_state is None or new_state[0] >= d.state[0]:
                break
            accepted_states.append(new_state)
        if len(accepted_states) == len(domains):
            info.update(
                fraction=fraction,
                relative_update_linf=spec.learning_rate * fraction,
                loss=accepted_states[0][0],
            )
            if guard:
                info["guard_loss"] = accepted_states[1][0]
            return candidate, info
    return params, info


def _profile_radial(run, spec, start, active, train, guard, chunk, deadline):
    """Compare a frozen trunk to two finite dilations after one equal-cost readout sweep.

    Each proposal starts with exactly the same zero head as the undilated
    control. A common log scale acts on the radial coordinate of all tanh
    neurons. This changes their centers and widths in each native chart.
    """
    domains = (train, guard)
    optimum = active
    selected = None
    reports = []

    def checked(params, domain):
        # Independently contract saved leaves, including radial jets, in JAX;
        # reconstruct fields from scratch instead of subtracting large heads.
        delta = _contracted_field(run, spec.scale, params, domain.eq, chunk, deadline)
        return domain.eq.quantities(domain.frozen.plus(delta))

    reference = [checked(active, d) for d in domains]
    if any(state is None for state in reference):
        raise FloatingPointError("nonpositive recomputed control in C06 radial profile")
    baseline = [state[0] for state in reference]
    cached_baseline = [d.state[0] for d in domains]
    best = sum(baseline)
    for domain in domains:
        # Store two grids' designs at most, independent of the number of trials.
        domain.cache = {}
    for sign in (1.0, -1.0):
        stretch = np.exp(sign * spec.learning_rate)
        proposal = {**start, "c06_w": start["c06_w"] * stretch}
        trials = []
        for d in domains:
            cache = _build(run, spec, proposal, d.eq, chunk, deadline)
            trials.append(
                Domain(d.eq, d.frozen, cache, d.frozen, d.eq.quantities(d.frozen))
            )
        del cache
        candidate, modes = _guarded_cycle(run, spec, proposal, *trials, deadline)
        jax_readout.check_deadline(deadline)
        states = [checked(candidate, d) for d in trials]
        info = {
            "log_dilation": float(sign * spec.learning_rate),
            "scale_ratio": float(stretch),
            "mode_updates": modes,
            "reconstructed_losses": None,
            "improves_both": False,
            "cached_losses": [d.state[0] for d in trials],
        }
        if all(s is not None for s in states):
            metrics = [s[0] for s in states]
            improves = all(
                value < old and cached < cached_old
                for value, old, cached, cached_old in zip(
                    metrics,
                    baseline,
                    info["cached_losses"],
                    cached_baseline,
                    strict=True,
                )
            )
            info.update(reconstructed_losses=metrics, improves_both=improves)
            if improves and sum(metrics) < best:
                optimum, selected, best = candidate, len(reports), sum(metrics)
        reports.append(info)
        del trials
    rebuilt = []
    coeff = basis.effective_coefficients(optimum, run.physics)
    for d in domains:
        cache = _build(run, spec, optimum, d.eq, chunk, deadline)
        field = d.frozen.plus(_fields(d.eq, cache, coeff))
        state = d.eq.quantities(field)
        if state is None:
            raise FloatingPointError("invalid reconstructed finite-profile C06 field")
        rebuilt.append((cache, field, state))
    for d, result in zip(domains, rebuilt, strict=True):
        d.cache, d.field, d.state = result
    if selected is None:
        shift = 0.0
    else:
        shift = reports[selected]["scale_ratio"] - 1.0
    report = {
        "method": "profiled_log_radial_dilation",
        "control_reconstructed_losses": baseline,
        "fraction": float(selected is not None),
        "relative_update_linf": abs(shift),
        "selected_log_dilation": (
            reports[selected]["log_dilation"] if selected is not None else 0.0
        ),
        "loss": train.state[0],
        "guard_loss": guard.state[0],
        "candidates": reports,
    }
    return optimum, report


def _unguarded_cycle(run, spec, active, d, deadline):
    delta, ranks = _direction(
        d.eq, d.cache, d.field, d.state, spec.readout_cutoff, deadline
    )
    change = _fields(d.eq, d.cache, delta)
    for backtrack in range(20):
        step = 0.5**backtrack
        predicted = d.eq.quantities(d.field.plus(change, step))
        if predicted is None or predicted[0] >= d.state[0]:
            continue
        candidate = basis.add_readout(
            active, run.physics, {k: step * v for k, v in delta.items()}
        )
        actual = d.frozen.plus(
            _fields(d.eq, d.cache, basis.effective_coefficients(candidate, run.physics))
        )
        state = d.eq.quantities(actual)
        if state is not None and state[0] < d.state[0]:
            d.field, d.state = actual, state
            return candidate, {"fraction": step, "mode_ranks": ranks}
    return active, {"fraction": 0.0, "mode_ranks": ranks}


def refine(
    run, index, active, previous, grid, *, chunk_size=64, deadline=None, guard_grid=None
):
    """Fit the active C06 neural stage, alternating readouts and optional radial updates."""
    spec = run.stages[index]
    if not 0 <= spec.steps < spec.readout_steps:
        raise ValueError("C06 requires fewer radial steps than readout cycles")
    if spec.c06_guard != (guard_grid is not None):
        raise ValueError("c06_guard requires a separate guard_grid only when enabled")
    start = time.monotonic()
    if deadline is None and spec.max_seconds is not None:
        deadline = start + spec.max_seconds
    train = _domain(run, index, active, previous, grid, chunk_size, deadline)
    guard = (
        _domain(run, index, active, previous, guard_grid, chunk_size, deadline)
        if spec.c06_guard
        else None
    )
    initial = active
    if spec.c06_profile_radial and any(
        np.any(np.asarray(value))
        for key, value in initial.items()
        if key.startswith("c06_m")
    ):
        raise ValueError(
            "finite C06 radial profiling requires the same initial zero head for all trials"
        )
    initial_loss = train.state[0]
    initial_guard = guard.state[0] if guard else None
    hidden_at = set(np.linspace(0, spec.readout_steps - 2, spec.steps, dtype=int))
    history = []
    hidden_steps = []
    stop = "cycle limit"
    try:
        for cycle in range(spec.readout_steps):
            if guard:
                active, modes = _guarded_cycle(
                    run, spec, active, train, guard, deadline
                )
                row = {
                    "mode_updates": modes,
                    "mode_ranks": [u["rank"] for u in modes],
                    "fraction": max((u["fraction"] for u in modes), default=0.0),
                    "guard_loss": guard.state[0],
                    "guard_min_psi": guard.state[4],
                }
            else:
                active, row = _unguarded_cycle(run, spec, active, train, deadline)
            row.update(
                loss=train.state[0], gauss_defect=train.state[3], min_psi=train.state[4]
            )
            history.append(row)
            jax_readout.check_deadline(deadline)
            if cycle not in hidden_at:
                continue
            if spec.c06_profile_radial:
                active, update = _profile_radial(
                    run, spec, initial, active, train, guard, chunk_size, deadline
                )
                hidden_steps.append(update)
                continue
            params, update = _hidden(
                run, spec, active, train, guard, chunk_size, deadline
            )
            if update["fraction"]:
                domains = (train, guard) if guard else (train,)
                coeff = basis.effective_coefficients(params, run.physics)
                rebuilt = []
                for d in domains:
                    cache = _build(run, spec, params, d.eq, chunk_size, deadline)
                    field = d.frozen.plus(_fields(d.eq, cache, coeff))
                    state = d.eq.quantities(field)
                    if state is None or state[0] >= d.state[0]:
                        break
                    rebuilt.append((cache, field, state))
                if len(rebuilt) == len(domains):
                    active = params
                    for d, result in zip(domains, rebuilt, strict=True):
                        d.cache, d.field, d.state = result
                else:
                    update.update(
                        fraction=0.0, relative_update_linf=0.0, loss=train.state[0]
                    )
                    if guard:
                        update["guard_loss"] = guard.state[0]
            hidden_steps.append(update)
    except TimeoutError:
        stop = "wall budget"
    return active, {
        "initial_full_loss": initial_loss,
        "accepted_full_loss": train.state[0],
        "initial_guard_loss": initial_guard,
        "accepted_guard_loss": guard.state[0] if guard else None,
        "min_psi": train.state[4],
        "gauss_moment_weight": train.eq.moment,
        "history": history,
        "radial_updates": hidden_steps,
        "accepted_steps": sum(bool(h["fraction"]) for h in history),
        "accepted_radial_updates": sum(bool(h["fraction"]) for h in hidden_steps),
        "elapsed_s": time.monotonic() - start,
        "stop": stop,
    }
