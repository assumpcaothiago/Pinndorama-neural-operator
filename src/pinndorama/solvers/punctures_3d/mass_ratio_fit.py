"""Physics-only staged fitting of one shared mass-ratio branch–trunk readout."""

from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from . import config, global_fit, global_jax_fit, mass_ratio_model, mass_ratio_sweep, model, multistage


def _layout(spec, grid):
    phi = grid["xx2_1d"]
    for layout, slices in global_fit._mode_groups(spec):
        m = layout[0]
        yield m, slices, global_jax_fit._indices(layout), global_jax_fit._phase(phi, m)


def _add_stage(state, grid, spec, stage, branch, cache):
    effective = stage["eps"] * (branch @ stage["head"])
    for m, slices, indices, phase in _layout(spec, grid):
        weights = jnp.stack([effective[:, sl] for sl in slices], axis=-1)
        basis = global_jax_fit._basis(grid, cache, indices, m)
        inc = mass_ratio_sweep.modal_increment(basis, weights, phase)
        state = tuple(a + b for a, b in zip(state, inc, strict=True))
    return state


def _prefix_state(cfg, grid, prefix, branch):
    ncases, nphi = branch.shape[0], grid["xx2_1d"].size
    state = tuple(jnp.zeros((ncases, len(grid[key]["xx0"]), nphi), dtype=jnp.float64)
                  for key in ("pde", "pde", "rob"))
    for spec, stage in zip(cfg.run.architecture.stages[:len(prefix)], prefix, strict=True):
        cache = global_jax_fit._caches(grid, stage["theta"], spec)
        state = _add_stage(state, grid, spec, stage, branch, cache)
    return state


def _equations(grid, background, ncases):
    _, source, wi, wb = global_fit._equation_inputs(grid)
    background = jnp.asarray(background, dtype=jnp.float64)
    if background.shape != (ncases, source.shape[0], 1):
        raise ValueError("expected one axisymmetric background per ratio and meridian row")
    return background, source, wi, wb


def _norms(states, equations):
    return tuple(mass_ratio_sweep.batch_residual(state, *eq)[2]
                 for state, eq in zip(states, equations, strict=True))


def fit_stage(*, cfg, stage_index, grids, backgrounds, ratios, prefix, initial=None,
              completed_sweeps=0, on_sweep=None):
    """Fit a single additive Fourier stage at all supplied mass ratios.

    The callback on_sweep(stage, completed_sweeps, diagnostics) receives the
    complete state of the deterministic full-batch optimizer. Each next sweep
    rebuilds the field from stored coefficients, including after a restart.
    """
    config.enable_jax_x64()
    spec = cfg.run.architecture.stages[stage_index]
    if len(prefix) != stage_index or not 0 <= completed_sweeps <= spec["steps"]:
        raise ValueError("inconsistent frozen prefix or completed sweep count")
    if (completed_sweeps > 0) != (initial is not None):
        raise ValueError("a partial-stage checkpoint and completed sweep count must be supplied together")
    if (spec["arch"] != "azimuthal_fourier_rf_tanh" or not spec["freeze_trunk"]
            or spec["optimizer"] != "varpro" or not cfg.run.training.anti_alias_guard):
        raise ValueError("the mass-ratio trainer requires guarded frozen Fourier VarPro stages")
    started = perf_counter()
    q = jnp.asarray(ratios, dtype=jnp.float64)
    if q.ndim != 1 or q.size < cfg.rank:
        raise ValueError("a full-rank joint batch requires at least one training ratio per branch direction")
    branch = mass_ratio_model.branch_values(cfg, q)
    left, head_lift, singular = mass_ratio_sweep.branch_coordinates(branch)
    singular = np.asarray(jax.device_get(singular))
    if not np.isfinite(singular).all() or singular[-1] <= 1e-12 * singular[0]:
        raise ValueError("mass-ratio branch design at training points is rank deficient")

    train, guard = tuple(global_jax_fit._device_grid(g) for g in grids)
    grid_pair = train, guard
    equations = tuple(_equations(g, bg, q.size) for g, bg in zip(grid_pair, backgrounds, strict=True))
    frozen = tuple(_prefix_state(cfg, g, prefix, branch) for g in grid_pair)
    initial_norms = _norms(frozen, equations)
    if not all(np.isfinite(x).all() for x in jax.device_get(initial_norms)):
        raise FloatingPointError("initial mass-ratio residual is nonfinite")

    if initial is None:
        theta = multistage.init_stage_trunk(spec, cfg.run.training.seed + 1009 * stage_index)
        eps = jnp.array(1., dtype=jnp.float64)
        if prefix:
            r = mass_ratio_sweep.batch_residual(frozen[0], *equations[0])[0]
            squared = jnp.sum(jnp.square(equations[0][2] * r), axis=(1, 2))
            eps = jnp.maximum(jnp.sqrt(jnp.mean(squared)), 1e-16)
        stage = {"theta": jax.device_put(theta), "eps": eps,
                 "head": jnp.zeros((cfg.rank, model.readout_param_size(spec)), dtype=jnp.float64)}
    else:
        stage = jax.device_put(initial)
    caches = tuple(global_jax_fit._caches(g, stage["theta"], spec) for g in grid_pair)
    phi = train["xx2_1d"]
    modes = []
    for m, slices, indices, phase in _layout(spec, train):
        harmonic = jnp.cos(2 * m * phi) if m and 2 * m < len(phi) // 2 else jnp.zeros_like(phi)
        modes.append((m, slices, indices, phase, global_jax_fit._phase(guard["xx2_1d"], m), harmonic))

    initial_train, initial_guard = (np.asarray(x).tolist() for x in jax.device_get(initial_norms))
    diagnostics = {"stage_index": stage_index, "case_count": int(q.size), "n_readout": stage["head"].size,
                   "initial_train_norm": initial_train, "initial_guard_norm": initial_guard,
                   "branch_condition_number": float(singular[0] / singular[-1]), "sweeps": []}

    def current_states():
        return tuple(_add_stage(base, grid, spec, stage, branch, cache)
                     for base, grid, cache in zip(frozen, grid_pair, caches, strict=True))

    states = current_states() if initial is not None else frozen
    for sweep in range(completed_sweeps, spec["steps"]):
        tick = perf_counter()
        accepted = jnp.asarray(0, dtype=jnp.int32)
        head = stage["head"]
        for m, slices, indices, phase, guard_phase, harmonic in modes:
            basis, guard_basis = (global_jax_fit._basis(g, c, indices, m)
                                  for g, c in zip(grid_pair, caches, strict=True))
            train_state, guard_state, increment, changed = mass_ratio_sweep.mode_step(
                basis, guard_basis, *states, *equations, phase, guard_phase, harmonic,
                left, head_lift, stage["eps"], spec["max_stage_amplitude"], initial_norms[1],
                stage_index > 0)
            states = train_state, guard_state
            for channel, section in enumerate(slices):
                head = head.at[:, section].add(increment[:, :, channel])
            accepted = accepted + changed
        stage = {**stage, "head": head}
        # Rebuild from saved coefficients using the same arithmetic order at
        # ordinary and resumed sweep boundaries.
        states = current_states()
        norm, guard_norm = _norms(states, equations)
        norm, guard_norm, accepted = jax.device_get((norm, guard_norm, accepted))
        diagnostics["sweeps"].append({"completed_sweeps": sweep + 1, "accepted_modes": int(accepted),
                                      "train_norm": norm.tolist(), "guard_norm": guard_norm.tolist(),
                                      "sweep_wall_s": perf_counter() - tick})
        if on_sweep is not None:
            on_sweep(stage, sweep + 1, diagnostics)
    norm, guard_norm = (np.asarray(a) for a in jax.device_get(_norms(states, equations)))
    if not np.isfinite(norm).all() or not np.isfinite(guard_norm).all():
        raise FloatingPointError("nonfinite reconstructed shared field")
    improved = np.linalg.norm(norm) < np.linalg.norm(initial_train) and (
        np.linalg.norm(guard_norm) < np.linalg.norm(initial_guard))
    if not improved:
        stage = {**stage, "head": jnp.zeros_like(stage["head"])}
        norm, guard_norm = np.asarray(initial_train), np.asarray(initial_guard)
    diagnostics.update(accepted=bool(improved), train_norm=norm.tolist(), guard_norm=guard_norm.tolist(),
                       elapsed_seconds=perf_counter() - started, eps=float(jax.device_get(stage["eps"])))
    return stage, diagnostics
