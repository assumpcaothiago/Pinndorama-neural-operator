"""Equation-only Gauss–Newton updates in one stage's trained readout subspace."""

from __future__ import annotations

import math
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import jax_fit, jax_model, jax_moment, multistage


def _readout_update(run, index, active):
    """Map scalar coefficients of the last hidden units back to ordinary trunk leaves.

    For a fixed branch c and final trunk weight W the effective coefficient
    of hidden unit h is W[h] @ c / sqrt(rank). Move W[h] along c so that
    each scalar update realizes exactly one desired effective coefficient.
    """
    spec = run.stages[index]
    c = np.asarray(jax_model._branch(active, jax_model._physical_input(run.physics)))
    maximum = np.max(np.abs(c), axis=1)
    if not np.all(np.isfinite(maximum)):
        raise FloatingPointError("nonfinite branch output")
    enabled = np.flatnonzero(maximum > 0.0)
    if not enabled.size:
        raise ValueError(
            "readout refinement requires a nonzero branch on at least one patch"
        )
    normalized = c[enabled] / maximum[enabled, None]
    direction = (
        math.sqrt(spec.rank)
        * normalized
        / (maximum[enabled, None] * np.sum(normalized**2, axis=1, keepdims=True))
    )
    direction = jnp.asarray(direction)
    enabled_jax = jnp.asarray(enabled)
    w_key, b_key = f"trunk_{spec.depth}_w", f"trunk_{spec.depth}_b"
    # Each Fourier carrier has one bias, and each hidden unit is already
    # modulated by its assigned carrier. The scalar architecture has one bias.
    modal = active[b_key].ndim == 3
    bias_count = active[b_key].shape[1] if modal else 1

    def apply(params, delta):
        matrix = delta.reshape(len(enabled), spec.width + bias_count)
        dw = matrix[:, : spec.width, None] * direction[:, None, :]
        db = matrix[:, spec.width :, None] * direction[:, None, :]
        return {
            **params,
            w_key: jnp.asarray(params[w_key]).at[enabled_jax].add(dw),
            b_key: jnp.asarray(params[b_key])
            .at[enabled_jax]
            .add(db if modal else db[:, 0, :]),
        }

    return apply, len(enabled) * (spec.width + bias_count)


def check_deadline(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("stage wall-clock budget exhausted")


def _columns(fn, apply, active, xyz, size, chunk_size, deadline=None):
    """Differentiate the existing batched stage evaluator one spatial chunk at a time."""
    zero = jnp.zeros(size, dtype=jnp.float64)

    @jax.jit
    def block(params, points):
        return jax.jacfwd(lambda d: fn(apply(params, d), points))(zero)

    matrices = None
    for start in range(0, len(xyz), chunk_size):
        check_deadline(deadline)
        points = xyz[start : start + chunk_size]
        n = len(points)
        if n < chunk_size:
            points = np.pad(points, ((0, chunk_size - n), (0, 0)), mode="edge")
        columns = block(active, points)
        if not isinstance(columns, tuple):
            columns = (columns,)
        if matrices is None:
            matrices = [np.empty((len(xyz), size), dtype=np.float64) for _ in columns]
        for matrix, column in zip(matrices, columns, strict=True):
            matrix[start : start + n] = np.asarray(column)[:n]
    return matrices


def refine(
    run,
    index,
    active,
    previous,
    grid,
    *,
    steps,
    chunk_size=64,
    svd_rel_cutoff=1e-10,
    max_backtracks=12,
    deadline=None,
):
    """Refit the effective readout of a nonzero branch against the full training grid.

    previous contains frozen (params, stage_scale) pairs. The trained branch
    and hidden layers remain frozen. No reference field is used. Each accepted
    trial is verified from its actual updated network leaves.
    """
    if steps < 1 or chunk_size < 1 or max_backtracks < 0 or not 0 < svd_rel_cutoff < 1:
        raise ValueError("invalid readout refinement settings")
    started = time.monotonic()
    check_deadline(deadline)
    interior, boundary = grid
    spec = run.stages[index]
    apply, size = _readout_update(run, index, active)
    values, jets, robin = jax_model.make_stage_functions(
        run.geometry, run.physics, spec.scale
    )
    du, dlap = _columns(jets, apply, active, interior["xyz"], size, chunk_size, deadline)
    (db,) = _columns(robin, apply, active, boundary["xyz"], size, chunk_size, deadline)
    prefix = jax_fit._cache_prefix(run, previous, grid, chunk_size)
    bg, scale, prefactor = (
        interior[k] for k in ("psi_bg_scaled", "u_scale", "source_prefactor")
    )
    w, wb = interior["weight_on_rh"], boundary["row_weight"]

    moment_weight = spec.gauss_moment_weight
    if moment_weight:
        volume, solid_angle = jax_moment.physical_quadrature(run, grid)
        flux_fn = jax_moment.outward_flux(values, run.geometry.AMAX)
        prefix_flux = 0.0
        for frozen, frozen_scale in previous:
            frozen_values, _, _ = jax_model.make_stage_functions(
                run.geometry, run.physics, frozen_scale
            )
            frozen_flux = jax_moment.outward_flux(frozen_values, run.geometry.AMAX)
            prefix_flux += float(
                solid_angle @ np.asarray(frozen_flux(frozen, boundary["xyz"]))
            )
        (surface_columns,) = _columns(
            flux_fn, apply, active, boundary["xyz"], size, chunk_size, deadline
        )
        flux_jac = solid_angle @ surface_columns
        del surface_columns

    def network_fields(candidate):
        current = jax_fit._cache_prefix(
            run, [(candidate, spec.scale)], grid, chunk_size
        )
        combined = tuple(a + b for a, b in zip(current, prefix, strict=True))
        if moment_weight:
            flux = float(solid_angle @ np.asarray(flux_fn(candidate, boundary["xyz"])))
            combined += (prefix_flux + flux,)
        return combined

    def residual(fields):
        u, lap, rb = fields[:3]
        scaled_psi = bg + scale * u
        minimum = float(np.min(scaled_psi / scale))
        if not math.isfinite(minimum) or minimum <= 0:
            return None, math.inf, minimum
        source = prefactor / scaled_psi**7
        interior_r = w * (lap + source)
        boundary_r = wb * rb
        loss = float(interior_r @ interior_r + boundary_r @ boundary_r)
        moment = None
        if moment_weight:
            moment = float(jax_moment.gauss_defect(volume, source, fields[3]))
            loss += moment_weight * moment**2
        return (interior_r, boundary_r, moment), loss, minimum

    fields = network_fields(active)
    rows, loss, min_psi = residual(fields)
    if not math.isfinite(loss):
        raise FloatingPointError("invalid initial field in readout refinement")
    initial_loss = loss
    initial_moment = rows[2]
    history = []
    accepted = 0
    for _ in range(steps):
        check_deadline(deadline)
        scaled_psi = bg + scale * fields[0]
        dsource = -7 * prefactor * scale / scaled_psi**8

        def chunks():
            for start in range(0, len(w), chunk_size):
                sl = slice(start, start + chunk_size)
                jac = w[sl, None] * (dlap[sl] + dsource[sl, None] * du[sl])
                yield jac, -rows[0][sl]
            for start in range(0, len(wb), chunk_size):
                sl = slice(start, start + chunk_size)
                yield wb[sl, None] * db[sl], -rows[1][sl]
            if moment_weight:
                derivative = jax_moment.gauss_defect(volume * dsource, du, flux_jac)
                sqrt_weight = math.sqrt(moment_weight)
                yield sqrt_weight * derivative[None, :], np.array(
                    [-sqrt_weight * rows[2]]
                )

        factors = multistage.streamed_qr_svd_factor(chunks, size)
        singular = factors[1]
        delta = multistage.solve_from_svd(*factors, svd_rel_cutoff=svd_rel_cutoff)
        rank = int(np.sum(singular > max(1e-30, svd_rel_cutoff * singular[0])))
        increment = (du @ delta, dlap @ delta, db @ delta)
        if moment_weight:
            increment += (float(flux_jac @ delta),)
        accepted_fraction = 0.0
        for backtrack in range(max_backtracks + 1):
            check_deadline(deadline)
            fraction = 0.5**backtrack
            trial = tuple(
                a + fraction * b for a, b in zip(fields, increment, strict=True)
            )
            if residual(trial)[1] >= loss:
                continue
            candidate = apply(active, jnp.asarray(fraction * delta))
            actual = network_fields(candidate)
            new_rows, new_loss, new_min = residual(actual)
            if new_loss < loss:
                active, fields, rows, loss, min_psi = (
                    candidate,
                    actual,
                    new_rows,
                    new_loss,
                    new_min,
                )
                accepted_fraction = fraction
                accepted += 1
                break
        history.append(
            {
                "rank": rank,
                "fraction": accepted_fraction,
                "loss": loss,
                "gauss_moment": rows[2],
            }
        )
        if not accepted_fraction:
            break
    return active, {
        "initial_full_loss": initial_loss,
        "accepted_full_loss": loss,
        "accepted_steps": accepted,
        "effective_columns": size,
        "min_psi": min_psi,
        "gauss_moment_weight": moment_weight,
        "initial_gauss_moment": initial_moment,
        "accepted_gauss_moment": rows[2],
        "svd_rel_cutoff": svd_rel_cutoff,
        "elapsed_s": time.monotonic() - started,
        "history": history,
    }
