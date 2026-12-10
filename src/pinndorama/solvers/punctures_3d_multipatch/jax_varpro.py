"""Readout-profiled Levenberg–Marquardt for hidden weights of one neural stage.

The T008 toy optimizer first fits the readout and then uses joint, scaled LM.
Here each outer trial refits the readout. The projected Gauss–Newton model
eliminates readout increments from the full residual Jacobian and restricts
the hidden step to a reproducible low-dimensional trunk subspace.
"""

import math
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import jax_fit, jax_model, jax_moment, jax_readout


def _hidden_update(active, keys, requested, gradient, seed):
    sizes = [np.size(active[key]) for key in keys]
    n = sum(sizes)
    count = min(n, requested)
    if count == n:
        directions = np.eye(n)
    else:
        directions = np.random.default_rng(seed).normal(size=(n, count))
        gradient_norm = np.linalg.norm(gradient)
        if gradient_norm > 0:
            directions[:, 0] = -gradient / gradient_norm
        directions, _ = np.linalg.qr(directions)
    offsets = np.cumsum([0, *sizes])
    blocks = [jnp.asarray(directions[a:b]) for a, b in zip(offsets[:-1], offsets[1:])]

    def apply(params, delta):
        updated = dict(params)
        for key, block in zip(keys, blocks, strict=True):
            updated[key] = params[key] + (block @ delta).reshape(params[key].shape)
        return updated

    return apply, count


def _column_space(jac, cutoff):
    """Basis of the numerically identifiable readout columns in residual space."""
    norms = np.linalg.norm(jac, axis=0)
    equilibrated = jac / np.where(norms > 0, norms, 1.0)
    u, singular, _ = np.linalg.svd(equilibrated, full_matrices=False)
    return u[:, singular > max(1e-30, cutoff * singular[0])]


def _adjoint(fn, params, keys, xyz, cotangents, chunk, deadline):
    """Apply a field-jet VJP to hidden leaves without storing their full Jacobian."""
    hidden = {k: params[k] for k in keys}

    @jax.jit
    def block(h, other, x, cot):
        def fields(leaves):
            return fn({**other, **leaves}, x)

        _, back = jax.vjp(fields, h)
        return back(cot)[0]

    adj = np.zeros(sum(np.size(hidden[k]) for k in keys))
    for i in range(0, len(xyz), chunk):
        jax_readout.check_deadline(deadline)
        sl = slice(i, i + chunk)
        cot = jax.tree.map(lambda a: a[sl], cotangents)
        parts = block(hidden, params, xyz[sl], cot)
        adj += np.concatenate([np.ravel(parts[k]) for k in keys])
    return adj


def _reduced_system(run, index, active, previous, grid, seed, chunk, deadline=None):
    """Linearize all nonlinear weighted rows; eliminate their readout tangent space."""
    spec = run.stages[index]
    interior, boundary = grid
    values, jets, robin = jax_model.make_stage_functions(
        run.geometry, run.physics, spec.scale
    )
    all_stages = [*previous, (active, spec.scale)]
    u, lap, boundary_values = jax_fit._cache_prefix(run, all_stages, grid, chunk)
    bg, scale, prefactor = (
        interior[k] for k in ("psi_bg_scaled", "u_scale", "source_prefactor")
    )
    psi = bg + scale * u
    if np.any(psi <= 0) or not np.all(np.isfinite(psi)):
        raise FloatingPointError("nonpositive conformal factor in projected LM")
    source = prefactor / psi**7
    dsource = -7.0 * source * scale / psi
    wi, wb = interior["weight_on_rh"], boundary["row_weight"]
    xi, xb = interior["xyz"], boundary["xyz"]
    rhs = [wi * (lap + source), wb * boundary_values]
    moment = spec.gauss_moment_weight
    if moment:
        volume, angle = jax_moment.physical_quadrature(run, grid)
        signed_flux = 0.0
        for stage, stage_scale in all_stages:
            get_values, _, _ = jax_model.make_stage_functions(
                run.geometry, run.physics, stage_scale
            )
            get_flux = jax_moment.outward_flux(get_values, run.geometry.AMAX)
            signed_flux += float(angle @ np.asarray(get_flux(stage, xb)))
        flux_fn = jax_moment.outward_flux(values, run.geometry.AMAX)
        root_w = math.sqrt(moment)
        rhs.append(
            np.array([root_w * jax_moment.gauss_defect(volume, source, signed_flux)])
        )
    r = np.concatenate(rhs)

    def columns(move, n_cols):
        du, dlap = jax_readout._columns(jets, move, active, xi, n_cols, chunk, deadline)
        (db,) = jax_readout._columns(robin, move, active, xb, n_cols, chunk, deadline)
        jac = [wi[:, None] * (dlap + dsource[:, None] * du), wb[:, None] * db]
        if moment:
            (df,) = jax_readout._columns(
                flux_fn, move, active, xb, n_cols, chunk, deadline
            )
            jac.append(
                root_w
                * jax_moment.gauss_defect(volume * dsource, du, angle @ df)[None, :]
            )
        return np.vstack(jac)

    readout, n_linear = jax_readout._readout_update(run, index, active)
    q = _column_space(columns(readout, n_linear), spec.readout_cutoff)
    r_perp = r - q @ (q.T @ r)
    # Select the full hidden steepest-descent direction of the reduced GN
    # model before restricting the search to a lower-dimensional subspace.
    lap_cot = wi * r_perp[: len(wi)]
    value_cot = dsource * lap_cot
    if moment:
        value_cot = value_cot + root_w * r_perp[-1] * volume * dsource
    keys = [
        f"trunk_{layer}_{leaf}" for layer in range(spec.depth) for leaf in ("w", "b")
    ]
    gradient = _adjoint(jets, active, keys, xi, (value_cot, lap_cot), chunk, deadline)
    gradient += _adjoint(
        robin,
        active,
        keys,
        xb,
        wb * r_perp[len(wi) : len(wi) + len(wb)],
        chunk,
        deadline,
    )
    if moment:
        gradient += _adjoint(
            flux_fn, active, keys, xb, root_w * r_perp[-1] * angle, chunk, deadline
        )
    move, count = _hidden_update(active, keys, spec.lm_directions, gradient, seed)
    jac = columns(move, count)
    projected = jac - q @ (q.T @ jac)
    return move, projected, r_perp, q.shape[1], float(np.linalg.norm(gradient))


def refine(run, index, active, previous, grid, *, deadline=None, chunk_size=64):
    """Return ordinary trained network leaves and accepted/trial full-grid diagnostics."""
    started = time.monotonic()
    spec = run.stages[index]
    seed = run.seed + index
    damping = spec.lm_damping

    def profile(candidate):
        return jax_readout.refine(
            run,
            index,
            candidate,
            previous,
            grid,
            steps=spec.readout_steps,
            chunk_size=chunk_size,
            svd_rel_cutoff=spec.readout_cutoff,
            deadline=deadline,
        )

    def expired():
        return deadline is not None and time.monotonic() >= deadline

    try:
        active, readout = profile(active)
    except TimeoutError:
        return active, {
            "stop": "wall budget during initial readout",
            "accepted_steps": 0,
            "elapsed_s": time.monotonic() - started,
        }
    loss = readout["accepted_full_loss"]
    initial_profiled = loss
    trials = []
    accepted = 0
    stop = "iteration limit"
    for outer in range(spec.lm_steps):
        if expired():
            stop = "wall budget"
            break
        try:
            hidden, projected, residual, rank, gradient_norm = _reduced_system(
                run, index, active, previous, grid, seed + outer, chunk_size, deadline
            )
        except TimeoutError:
            stop = "wall budget"
            break
        count = projected.shape[1]
        norms = np.maximum(np.linalg.norm(projected, axis=0), 1e-12)
        design = projected / norms
        gram = design.T @ design
        gradient = design.T @ residual
        success = False
        for _ in range(spec.lm_max_trials):
            if expired():
                stop = "wall budget"
                break
            scaled = np.linalg.solve(gram + damping * np.eye(count), -gradient)
            predicted = float(-2.0 * gradient @ scaled - scaled @ gram @ scaled)
            candidate = hidden(active, jnp.asarray(scaled / norms))
            try:
                candidate, inner = profile(candidate)
            except TimeoutError:
                stop = "wall budget"
                break
            except FloatingPointError:
                inner = None
            new_loss = inner["accepted_full_loss"] if inner else math.inf
            gain = (loss - new_loss) / max(predicted, 1e-30)
            success = math.isfinite(new_loss) and new_loss < loss and predicted > 0
            trials.append(
                {
                    "outer": outer + 1,
                    "damping": damping,
                    "readout_rank": rank,
                    "hidden_directions": count,
                    "hidden_gradient_norm": gradient_norm,
                    "predicted_reduction": predicted,
                    "loss": new_loss if math.isfinite(new_loss) else None,
                    "gain": gain if math.isfinite(gain) else None,
                    "inner_accepted_steps": inner["accepted_steps"] if inner else 0,
                    "accepted": success,
                }
            )
            if success:
                active, loss = candidate, new_loss
                accepted += 1
                if gain > 0.75:
                    damping = max(1e-14, damping / 3)
                elif gain < 0.25:
                    damping = min(1e12, damping * 2)
                break
            damping = min(1e12, damping * 4)
        if not success:
            if stop != "wall budget":
                stop = "no descending trial"
            break
    return active, {
        "initial_full_loss": readout["initial_full_loss"],
        "initial_profiled_loss": initial_profiled,
        "accepted_full_loss": loss,
        "initial_readout": readout,
        "accepted_steps": accepted,
        "trials": trials,
        "hidden_direction_seed": seed,
        "requested_hidden_directions": spec.lm_directions,
        "stop": stop,
        "elapsed_s": time.monotonic() - started,
    }
