"""Projection checks and resumable node proposals for a fixed-separation PN family."""

import hashlib
import io
import json

import jax
import jax.numpy as jnp
import numpy as np

from . import checkpoint, coordinates, global_fit, global_jax_fit, model, pn_fit, pn_model


FRACTIONS = np.array([0., 1., .5, .25, .125, .0625], dtype=np.float64)
PARTIAL_FORMAT = "wide_pn_node_proposals_v1"


def _leave_one_case_out(design, fields, fitted):
    """PRESS on common physical probes. The reference for each row is its local physics fit."""
    q, _ = np.linalg.qr(design, mode="reduced")
    leverage = np.sum(q*q, axis=1)
    denominator = 1. - leverage
    valid = denominator > 1.e-10
    errors = np.full(len(design), np.nan)
    errors[valid] = np.linalg.norm((fields[valid] - fitted[valid]) / denominator[valid, None], axis=1)
    norms = np.linalg.norm(fields, axis=1)

    def summarize(panel):
        selected = valid & panel
        norm = np.linalg.norm(norms[selected])
        return {"cases": int(np.count_nonzero(selected)),
                "relative_l2": float(np.linalg.norm(errors[selected])/norm) if norm > 0 else None}

    anchor = np.arange(len(design)) < 27
    return {"all": summarize(np.ones_like(valid)), "anchors": summarize(anchor), "interior": summarize(~anchor),
            "max_leverage": float(leverage.max()), "excluded_rank_sensitive": int((~valid).sum())}


def relative_total_projection_rows(cfg, index, stages, records, design, inputs):
    """Weight a Fourier proposal by the inverse norm of its proposed total field.

    The geometry depends on the case for the core. Fourier trunks share the
    separation and coordinates. Apply the same case weights to both sides of
    the parameter least-squares fit, after absorbing each local residual scale.
    """
    core, *fourier = stages
    if len(fourier) != index:
        raise ValueError("relative projection needs the full frozen Fourier prefix")
    core_weights = core["eps"] * (design @ core["head"])
    total = np.array(pn_model.core_field_probes(cfg, inputs, core_weights))
    for i, stage in enumerate(fourier):
        weights = stage["eps"] * (design @ stage["head"])
        total += pn_model.fourier_field_probes(cfg, i, stage["theta"], weights)
    update = np.stack([r["eps"] * r["W"] for r in records])
    total += pn_model.fourier_field_probes(cfg, index, records[0]["theta"], update)
    norms = np.linalg.norm(total, axis=1)
    if not np.isfinite(norms).all():
        raise ValueError("nonfinite proposed total field in relative Fourier projection")
    positive = norms[norms > 0.]
    scales = (np.median(positive) / np.maximum(norms, positive.min())
              if positive.size else np.ones_like(norms))
    scaled = [{**r, "eps": r["eps"] * scale} for r, scale in zip(records, scales, strict=True)]
    return scaled, design * scales[:, None], scales


def projection_check(cfg, index, packed, records, design):
    """Check coefficient-space projection against independent physical field fits on common points."""
    spec, geo = cfg.run.architecture.stages[index], pn_model.geometry_for_input(cfg, cfg.center)
    rng = np.random.default_rng(15517)
    probes = np.vstack((pn_model.FOCI, rng.uniform([0., 0., -np.pi], [1., np.pi, np.pi], (61, 3))))
    x0, x1, phi = jnp.asarray(probes).T
    envelope = 1/jnp.hypot(1., coordinates.spherical_radius_from_xx(x0, x1, geo, xp=jnp))

    def evaluate(weights):
        return envelope * model.eval_stage_contracted(x0, x1, phi, weights, packed["theta"], spec, geo, xp=jnp)

    # The two expressions commute because geometry and trunk are common to all training binaries.
    evaluate_rows = jax.jit(jax.vmap(evaluate))
    raw = np.stack([r["eps"] * r["W"] for r in records])
    nodal_fields = np.asarray(evaluate_rows(raw))
    field_head, _, rank, s = np.linalg.lstsq(design, nodal_fields, rcond=None)
    actual = np.asarray(evaluate_rows(design @ packed["head"]))
    expected = design @ field_head
    difference = np.max(np.abs(actual - expected))
    scale = np.max(np.abs(expected))
    if rank != cfg.rank or not np.isfinite(difference) or difference > 1e-10 + 1e-7 * scale:
        raise ValueError(f"readout and common-grid physical projections disagree by {difference}")
    return dict(condition_number=float(s[0]/s[-1]), rank=int(rank), points=len(probes),
                leave_one_case_out_probe_update=_leave_one_case_out(design, nodal_fields, expected),
                max_abs_difference=float(difference), max_abs_projected_field=float(scale),
                max_abs_local_field_discrepancy=float(np.max(np.abs(actual - nodal_fields))))


@jax.jit
def _trial_grid(base, delta, focus, focus_delta, eq):
    def score(alpha):
        local_focus = focus + alpha*focus_delta
        background, source, wi, wb = pn_fit._equation_at_focus(eq, local_focus)
        state = tuple(value + alpha*update for value, update in zip(base, delta, strict=True))
        _, _, norm = global_fit._residual(state, background, source, wi, wb)
        psi_min = jnp.min(background + state[0])
        return jnp.stack((norm, psi_min))
    return jax.lax.map(score, jnp.asarray(FRACTIONS))


def guard(cfg, index, stages, candidate, design, cases, grids, *, core_stage=False):
    """Evaluate the projected update on *all* physical cases, on both nonlinear three-patch grids."""
    metrics = []
    grid_index = cfg.core.grid_stage - 1 if core_stage else index
    counts = cfg.run.global_operator.patch_counts[grid_index]
    offset = int(cfg.core is not None)
    for row, case, (run, patch) in zip(design, cases, grids, strict=True):
        _, grid_pair, equations = pn_fit._setup(run, patch, counts, grid_index, case.targets, (False, True))
        if core_stage:
            core = pn_model.effective_core(cfg, candidate, case.inputs)
            extra, deltas = pn_fit._core_state(core, grid_pair)
            focus = jnp.zeros_like(extra)
            bases = [tuple(jnp.zeros_like(a) for a in delta) for delta in deltas]
        else:
            prefix = pn_model._effective(run.architecture.stages[:index], stages[offset:], row)
            addition = pn_model._effective([run.architecture.stages[index]], [candidate], row)
            focus = pn_fit._focus_values(prefix, run.physics.zPunc)
            bases = [global_jax_fit._base_state(prefix, grid) for grid in grid_pair]
            if offset:
                core = pn_model.effective_core(cfg, stages[0], case.inputs)
                focus = focus + core.focus()
                bases = [tuple(a + b for a, b in zip(base, core.grid_state(grid), strict=True))
                         for base, grid in zip(bases, grid_pair, strict=True)]
            extra = pn_fit._focus_values(addition, run.physics.zPunc)
            deltas = [global_jax_fit._base_state(addition, grid) for grid in grid_pair]
        trial = [_trial_grid(base, delta, focus, extra, eq)
                 for base, delta, eq in zip(bases, deltas, equations, strict=True)]
        metrics.append(np.asarray(jax.device_get(trial)))
    return select_fraction(candidate, np.array(metrics), protect_anchors=core_stage)


def select_fraction(candidate, values, *, protect_anchors):
    """Choose one shared scale from actual nonlinear train/shifted norms and minimum ψ per case."""
    norms, minimum = values[..., 0], values[..., 1]
    if not np.isfinite(norms[:, :, 0]).all() or np.any(minimum[:, :, 0] <= 0):
        raise FloatingPointError("frozen prefix fails nonlinear train/guard check")
    good = np.all(np.isfinite(values), axis=(0, 1, 3))
    good &= np.min(minimum, axis=(0, 1)) > 0
    # Each binary contributes equally after division by its own initial combined norm.
    relative = norms / np.maximum(norms[:, :, :1], 1e-30)
    rms = np.sqrt(np.mean(relative**2, axis=0))
    if protect_anchors:
        # Protect the 27 tensor anchors, including the weak-field nonspinning binary.
        good &= np.all(relative[:27] <= 1., axis=(0, 1))
    eligible = np.where(good & np.all(rms < 1., axis=0))[0]
    chosen = int(eligible[np.argmin(rms[0, eligible])]) if len(eligible) else 0
    candidate = {**candidate, "eps": np.array(FRACTIONS[chosen])}
    diagnostics = dict(fraction=float(FRACTIONS[chosen]), normalized_rms=rms[:, chosen].tolist(),
                       relative_worst=relative[:, :, chosen].max(axis=0).tolist(),
                       min_psi=float(np.min(minimum[:, :, chosen])), case_count=len(values),
                       start_norms=norms[:, :, 0].tolist(), end_norms=norms[:, :, chosen].tolist())
    return candidate, diagnostics


def identity(cfg, table_sha):
    base = cfg.run.source_path
    opts = cfg.run.global_operator
    result = {"cfg": checkpoint.sha256(cfg.path), "base": checkpoint.sha256(base),
            "science": checkpoint.sha256(base.parent/opts.science_config),
            "patch": checkpoint.sha256(base.parent/opts.patch_config), "pn_table": table_sha}
    if cfg.core_path:
        result["core"] = checkpoint.sha256(cfg.core_path)
    return result


def save_partial(path, index, records, diagnostics, parent_bytes, run_identity, elapsed):
    """Keep the frozen checkpoint and all completed per-case proposals in one atomic restart file."""
    metadata = {"format": PARTIAL_FORMAT, "identity": run_identity, "stage_index": index,
                "elapsed_seconds": elapsed, "nodes": diagnostics,
                "parent_sha256": hashlib.sha256(parent_bytes).hexdigest() if parent_bytes else None}
    arrays = {"metadata_json": np.frombuffer(checkpoint._json_bytes(metadata), np.uint8),
              "parent_npz": np.frombuffer(parent_bytes, np.uint8),
              "theta": records[0]["theta"],
              "readouts": np.stack([v["eps"] * v["W"] for v in records])}
    return checkpoint._atomic_write_npz(path, arrays)


def resume_partial(cfg, path, run_identity):
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(archive["metadata_json"].tobytes())
        if meta.get("format") != PARTIAL_FORMAT:
            return None
        if (set(archive.files) != {"metadata_json", "parent_npz", "theta", "readouts"}
                or archive["metadata_json"].dtype != np.uint8 or archive["metadata_json"].ndim != 1
                or cfg.wide is None or meta["identity"] != run_identity):
            raise ValueError("incompatible partial wide training checkpoint")
        index = meta["stage_index"]
        if type(index) is not int or not 0 <= index < len(cfg.run.architecture.stages):
            raise ValueError("partial stage index is outside the configured architecture")
        spec = cfg.run.architecture.stages[index]
        nodes = meta["nodes"]
        if not isinstance(nodes, list) or not 0 < len(nodes) <= len(pn_model.training_inputs(cfg)):
            raise ValueError("partial spatial proposals exceed training design")
        theta = pn_model._float_array(archive["theta"], (model.trunk_param_size(spec),), "theta")
        rows = pn_model._float_array(archive["readouts"], (len(nodes), model.readout_param_size(spec)), "readouts")
        records = [{"theta": theta, "eps": np.array(1.), "W": w} for w in rows]
        parent_data = archive["parent_npz"]
        if parent_data.dtype != np.uint8 or parent_data.ndim != 1:
            raise ValueError("invalid embedded parent checkpoint")
        parent_bytes = parent_data.tobytes()
    prefix_count = index + int(cfg.core is not None)
    if prefix_count == 0:
        if parent_bytes or meta["parent_sha256"] is not None:
            raise ValueError("stage one partial cannot have a previous checkpoint")
        stages, history, parent = [], [], None
    else:
        stages, previous, parent = pn_model.load(cfg, io.BytesIO(parent_bytes), for_resume=True)
        if parent != meta["parent_sha256"] or len(stages) != prefix_count:
            raise ValueError("partial training checkpoint does not match its frozen parent")
        history = previous["history"]
    return stages, history, parent, parent_bytes, records, nodes, float(meta["elapsed_seconds"])
