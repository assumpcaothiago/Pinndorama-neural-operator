"""Fit a learned parameter branch and its frozen-feature Fourier correction heads."""

import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
from pathlib import Path
from time import perf_counter
import tomllib

import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular
import numpy as np
from scipy.optimize import minimize

from ..punctures_3d_multipatch import config as patch_config
from . import checkpoint, config, coordinates, model, pn_inputs, pn_model, pn_wide, pn_wide_fit

FORMAT = pn_model.LEARNED_STAGE_FORMAT
BRANCH = "total_degree_legendre_and_learned_affine_tanh_v1"


@dataclass(frozen=True)
class Settings:
    base_degree: int
    hidden_width: int
    seed: int
    minimum_slope: float
    maximum_slope: float
    ridge: float
    max_iterations: int
    function_tolerance: float
    gradient_tolerance: float
    max_line_search: int

    @property
    def rank(self):
        return len(pn_wide.powers(self.base_degree)) + self.hidden_width


def settings(raw):
    config._exact_keys(raw, section="trainable parameter branch", required=set(Settings.__annotations__))
    for key in ("base_degree", "hidden_width", "max_iterations", "max_line_search"):
        config._positive_int(raw[key], key)
    if type(raw["seed"]) is not int or raw["seed"] < 0:
        raise ValueError("branch seed must be a nonnegative integer")
    for key in ("minimum_slope", "maximum_slope", "ridge", "function_tolerance", "gradient_tolerance"):
        config._positive(raw[key], key)
    spec = Settings(**raw)
    if spec.minimum_slope > spec.maximum_slope:
        raise ValueError("initial hidden slopes must be ordered")
    return spec


def load_settings(path):
    with Path(path).open("rb") as stream:
        raw = tomllib.load(stream)
    if raw.pop("schema_version", None) != 1:
        raise ValueError("expected a schema-1 parameter branch design")
    return settings(raw)


def _inputs(cfg, rows):
    bounds = cfg.wide.bounds
    bounds[0] = np.log(bounds[0])
    compact = jnp.asarray(rows)[..., jnp.asarray(pn_wide.ACTIVE)]
    transformed = compact.at[..., 0].set(jnp.log(compact[..., 0]))
    return 2 * (transformed - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0]) - 1


@jax.jit
def _basis(x, fixed, hidden):
    return jnp.concatenate((fixed, jnp.tanh(x @ hidden[:, :3].T + hidden[:, 3])), axis=-1)


def branch_values(cfg, stage, rows):
    """Evaluate the saved hidden-unit affine maps and the fixed Legendre functions."""
    base = replace(cfg.wide, degree=stage["base_degree"])
    rows = jnp.asarray(rows, dtype=jnp.float64)
    fixed = pn_wide.branch_values(base, rows)
    return _basis(_inputs(cfg, rows), fixed, stage["hidden"])


def initial_hidden(spec):
    rng = np.random.Generator(np.random.PCG64(spec.seed))
    directions = rng.normal(size=(spec.hidden_width, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    directions *= rng.uniform(spec.minimum_slope, spec.maximum_slope, (spec.hidden_width, 1))
    centers = rng.uniform(-1.0, 1.0, (spec.hidden_width, 3))
    return np.column_stack((directions, -np.sum(directions * centers, axis=1)))


@jax.jit
def _readout(basis, values, scale, ridge):
    a = scale[:, None] * basis
    b = scale[:, None] * values
    penalty = ridge * jnp.sqrt(a.shape[0]) * jnp.eye(a.shape[1])
    q, r = jnp.linalg.qr(jnp.vstack((a, penalty)), mode="reduced")
    return solve_triangular(r, q[: len(a)].T @ b)


def _objective(hidden, x, fixed, fields, scales, ridge):
    a = _basis(x, fixed, hidden.reshape((-1, 4)))
    # At the exact regularized linear minimizer its coefficient gradient is zero.
    c = jax.lax.stop_gradient(_readout(a, fields, scales, ridge))
    error = (a @ c - fields) * scales[:, None]
    return (jnp.sum(error**2) + ridge**2 * len(a) * jnp.sum(c**2)) / jnp.sum(
        (fields * scales[:, None]) ** 2
    )


_value_gradient = jax.jit(jax.value_and_grad(_objective))


def fit_hidden(cfg, spec, rows, fields, readouts):
    """Optimize hidden features using physical-field probes, then regress all spatial columns."""
    config.enable_jax_x64()
    fields = np.asarray(fields, dtype=np.float64)
    readouts = np.asarray(readouts, dtype=np.float64)
    if (
        len(rows) < spec.rank
        or fields.ndim != 2
        or readouts.ndim != 2
        or len(rows) != len(fields)
        or len(rows) != len(readouts)
        or not np.isfinite(fields).all()
        or not np.isfinite(readouts).all()
    ):
        raise ValueError("require finite field and readout rows for an overdetermined branch")
    norm = np.linalg.norm(fields, axis=1)
    if np.any(norm <= 0):
        raise ValueError("stage-one relative field fitting requires nonzero physics proposals")
    scales = jnp.asarray(np.median(norm) / norm)
    x = _inputs(cfg, rows)
    fixed = pn_wide.branch_values(replace(cfg.wide, degree=spec.base_degree), rows)
    args = (x, fixed, jnp.asarray(fields), scales, spec.ridge)

    def objective(h):
        val, grad = _value_gradient(h, *args)
        return float(val), np.asarray(grad)

    hidden = initial_hidden(spec).ravel()
    initial = objective(hidden)[0]
    optimum = minimize(
        objective,
        hidden,
        jac=True,
        method="L-BFGS-B",
        options={
            "maxiter": spec.max_iterations,
            "ftol": spec.function_tolerance,
            "gtol": spec.gradient_tolerance,
            "maxls": spec.max_line_search,
        },
    )
    if not np.isfinite(optimum.fun) or optimum.fun > initial:
        raise FloatingPointError("hidden feature optimization produced a worse or nonfinite fit")
    hidden = np.asarray(optimum.x).reshape(spec.hidden_width, 4)
    a = _basis(x, fixed, hidden)
    head = np.asarray(_readout(a, jnp.asarray(readouts), scales, spec.ridge))
    info = dict(
        initial_regularized_loss=initial,
        final_regularized_loss=float(optimum.fun),
        iterations=int(optimum.nit),
        optimizer_converged=bool(optimum.success),
        optimizer_message=str(optimum.message),
    )
    return hidden, head, info


def _proposals(cfg, source_checkpoint, proposals, rows):
    parent, meta, sha = pn_model.load(cfg, source_checkpoint, for_resume=True)
    if len(parent) != 1 or cfg.core is not None or cfg.wide is None or "hidden" in parent[0]:
        raise ValueError("requires a fixed-branch wide-family Fourier stage-one checkpoint")
    identity = pn_wide_fit.identity(cfg, meta["source_provenance"]["pn_table_sha256"])
    data = pn_wide_fit.resume_partial(cfg, proposals, identity)
    if data is None:
        raise ValueError("requires a complete stage-one proposal archive")
    old, _, _, _, records, nodes, _ = data
    if (
        old
        or nodes != meta["history"][0]["nodes"]
        or len(records) != cfg.wide.design_count + 27
        or not np.array_equal(records[0]["theta"], parent[0]["theta"])
    ):
        raise ValueError("physics proposals do not match this completed spatial stage")
    weights = np.stack([r["W"] for r in records])
    design = np.asarray(pn_model.branch_values(cfg, rows))
    head = pn_wide.project(cfg.wide, weights, design=design)
    # Bind the numerical columns to the original authenticated fit in addition
    # to matching its per-case diagnostics. Allow CPU/GPU least-squares roundoff.
    tolerance = 1e-10 * np.maximum(1.0, np.linalg.norm(parent[0]["head"], axis=0))
    if np.any(np.linalg.norm(head - parent[0]["head"], axis=0) > tolerance):
        raise ValueError("archived readouts do not reconstruct the source parameter head")
    return parent[0]["theta"], weights, meta, sha


def _field_probes(cfg, index, theta, weights):
    geo = pn_model.geometry_for_input(cfg, cfg.center)
    x0, x1, phi = jnp.asarray(pn_model.projection_probes()).T
    env = 1 / jnp.hypot(1.0, coordinates.spherical_radius_from_xx(x0, x1, geo, xp=jnp))
    spatial = cfg.run.architecture.stages[index]

    def physical(w):
        return env * model.eval_stage_contracted(x0, x1, phi, w, theta, spatial, geo, xp=jnp)

    return np.asarray(jax.jit(jax.vmap(physical))(weights))


def project_correction(cfg, stages, records, design, ridge):
    """Fit accepted local corrections in the frozen branch, relative to each total field."""
    index = len(stages)
    spec = cfg.run.architecture.stages[index]
    readout_size = model.readout_param_size(spec)
    trunk_shape = (model.trunk_param_size(spec),)
    theta = pn_model._float_array(records[0]["theta"], trunk_shape, "theta")
    weights = []
    for row in records:
        if not np.array_equal(pn_model._float_array(row["theta"], trunk_shape, "theta"), theta):
            raise ValueError("every learned-branch correction must share a spatial trunk")
        eps = pn_model._float_array(row["eps"], (), "eps")
        weights.append(eps * pn_model._float_array(row["W"], (readout_size,), "W"))
    weights = np.stack(weights)
    updates = _field_probes(cfg, index, theta, weights)
    total = updates.copy()
    for i, stage in enumerate(stages):
        total += _field_probes(cfg, i, stage["theta"], stage["eps"] * (design @ stage["head"]))
    norms = np.linalg.norm(total, axis=1)
    nonzero = norms[norms > 0]
    scales = np.median(nonzero) / np.maximum(norms, nonzero.min()) if nonzero.size else np.ones_like(norms)
    head = np.asarray(_readout(design, weights, scales, ridge))
    # Regress physical field values independently of the coefficient-space fit.
    projected = design @ np.asarray(_readout(design, updates, scales, ridge))
    actual = _field_probes(cfg, index, theta, design @ head)
    discrepancy = np.max(np.abs(actual - projected))
    scale = np.max(np.abs(projected))
    if not np.isfinite(discrepancy) or discrepancy > 1e-10 + 1e-7 * scale:
        raise ValueError(f"learned-head and direct physical-probe projections disagree by {discrepancy}")
    residual = (actual - updates) * scales[:, None]
    weighted_total = np.linalg.norm(total * scales[:, None])
    report = dict(weighting="inverse_proposed_total_field_probe_norm", ridge=ridge,
                  probes=total.shape[1], smallest_weight=float(scales.min()),
                  largest_weight=float(scales.max()), max_abs_projection_disagreement=float(discrepancy),
                  relative_total_field_error=float(np.linalg.norm(residual)/weighted_total) if weighted_total else 0.)
    return {"theta": theta, "head": head, "eps": np.array(1.),
            "hidden": stages[0]["hidden"], "base_degree": stages[0]["base_degree"]}, report


def train(cfg, design_path, source_checkpoint, proposals, output):
    start = perf_counter()
    if Path(output).resolve() in {
        Path(p).resolve() for p in (design_path, source_checkpoint, proposals, cfg.path, cfg.table_path)
    }:
        raise ValueError("output must have its own checkpoint path")
    spec = load_settings(design_path)
    cases = pn_model.load_training_table(cfg)[0]
    rows = np.array([case.inputs for case in cases])
    theta, weights, meta, sha = _proposals(cfg, source_checkpoint, proposals, rows)
    fields = _field_probes(cfg, 0, theta, weights)
    hidden, head, fit = fit_hidden(cfg, spec, rows, fields, weights)
    candidate = {
        "theta": theta,
        "hidden": hidden,
        "head": head,
        "eps": np.array(1.0),
        "base_degree": spec.base_degree,
    }
    design = np.asarray(branch_values(cfg, candidate, rows))
    base_patch = patch_config.load(cfg.run.source_path.parent / cfg.run.global_operator.patch_config)
    grids = [pn_inputs.case_configs(cfg.run, base_patch, case) for case in cases]
    accepted, guard = pn_wide_fit.guard(cfg, 0, [], candidate, design, cases, grids)
    history = {
        "stage": 1,
        "training_count": len(cases),
        "field_probe_count": fields.shape[1],
        "fit": fit,
        "shared_guard": guard,
        "seconds": perf_counter() - start,
    }
    metadata = {
        **meta,
        "family": {**pn_model._family(cfg), "branch": BRANCH},
        "format": FORMAT,
        "parent_checkpoint_sha256": sha,
        "proposal_sha256": checkpoint.sha256(proposals),
        "parameter_design_sha256": checkpoint.sha256(design_path),
        "parameter_settings": asdict(spec),
        "history": [history],
    }
    arrays = {key: accepted[key] for key in ("theta", "hidden", "head", "eps")}
    arrays["metadata_json"] = np.frombuffer(checkpoint._json_bytes(metadata), np.uint8)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    digest = checkpoint._atomic_write_npz(output, arrays)
    return digest, history


def _stage_digest(stage):
    digest = hashlib.sha256()
    for key in ("theta", "head", "eps", "hidden"):
        if key in stage:
            value = np.asarray(stage[key], dtype="<f8")
            digest.update(checkpoint._json_bytes({"key": key, "shape": value.shape}))
            digest.update(value.tobytes(order="C"))
    return digest.hexdigest()


def save_corrections(path, stages, history, parent_sha, previous):
    """Store a single frozen parameter map and each independent spatial readout."""
    if len(stages) < 2 or len(stages) != len(history):
        raise ValueError("a corrected checkpoint requires its entire frozen history")
    signatures = [_stage_digest(stage) for stage in stages]
    old = previous.get("stage_array_sha256", [])
    if signatures[:len(old)] != old:
        raise ValueError("a learned-branch correction changed frozen stage arrays")
    arrays = {"hidden": stages[0]["hidden"]}
    for i, stage in enumerate(stages):
        for key in ("theta", "head", "eps"):
            arrays[f"s{i}_{key}"] = stage[key]
    meta = {**previous, "schema_version": 2, "stage_count": len(stages),
            "history": history, "parent_checkpoint_sha256": parent_sha,
            "first_learned_checkpoint_sha256": previous.get("first_learned_checkpoint_sha256", parent_sha),
            "stage_array_sha256": signatures, "correction_policy": "frozen_hidden_relative_total_field_v1"}
    arrays["metadata_json"] = np.frombuffer(checkpoint._json_bytes(meta), np.uint8)
    return checkpoint._atomic_write_npz(path, arrays), meta


def load_arrays(cfg, meta, archive, *, for_resume):
    """Authenticate a standalone learned branch, including its spatial and parameter layouts."""
    from . import pn_residual_audit

    if cfg.wide is None or cfg.core is not None:
        raise ValueError("incompatible learned parameter family")
    version = meta.get("schema_version")
    count = meta.get("stage_count")
    if (version not in (1, 2) or type(count) is not int or not 1 <= count <= cfg.stage_count
            or (version == 1 and count != 1) or (version == 2 and count < 2)
            or meta.get("family") != {**pn_model._family(cfg), "branch": BRANCH}
            or not isinstance(meta.get("history"), list) or len(meta["history"]) != count):
        raise ValueError("incompatible learned parameter stage metadata or arrays")
    pn_residual_audit.verified_config_hashes(cfg, meta)
    current = pn_model._scientific_settings(cfg)
    if any(
        meta.get(k) != current[k]
        for k in ("dtype", "geometry", "template_physics", "ansatz", "architecture")
    ):
        raise ValueError("learned parameter stage differs from its configured spatial architecture")
    pn_model._check_provenance(cfg, meta.get("source_provenance"))
    if for_resume and checkpoint.sha256(cfg.table_path) != meta["source_provenance"]["pn_table_sha256"]:
        raise ValueError("learned parameter training table digest mismatch")
    for key in ("parent_checkpoint_sha256", "proposal_sha256", "parameter_design_sha256"):
        if not pn_model._digest(meta.get(key), 64):
            raise ValueError("missing learned parameter branch provenance")
    spec = settings(meta["parameter_settings"])
    prefixes = [""] if version == 1 else [f"s{i}_" for i in range(count)]
    keys = {prefix + key for prefix in prefixes for key in ("theta", "head", "eps")}
    if set(archive.files) != keys | {"metadata_json", "hidden"}:
        raise ValueError("incompatible learned parameter stage arrays")
    hidden = pn_model._float_array(archive["hidden"], (spec.hidden_width, 4), "hidden")
    stages = []
    for i, spatial in enumerate(cfg.run.architecture.stages[:count]):
        prefix = "" if version == 1 else f"s{i}_"
        shapes = dict(theta=(model.trunk_param_size(spatial),),
                      head=(spec.rank, model.readout_param_size(spatial)), eps=())
        stage = {key: pn_model._float_array(archive[prefix+key], shape, key) for key, shape in shapes.items()}
        stage.update(hidden=hidden, base_degree=spec.base_degree)
        stages.append(stage)
    if version == 2 and (meta.get("correction_policy") != "frozen_hidden_relative_total_field_v1"
                         or not pn_model._digest(meta.get("first_learned_checkpoint_sha256"), 64)
                         or meta.get("stage_array_sha256") != [_stage_digest(stage) for stage in stages]
                         or any(not pn_model._digest(row.get("proposal_sha256"), 64) for row in meta["history"][1:])):
        raise ValueError("incompatible learned correction hashes or policy")
    return stages


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "parameter-design", "spatial-checkpoint", "proposals", "output-dir"):
        parser.add_argument("--" + key, required=True, type=Path)
    a = parser.parse_args(argv)
    sha, history = train(
        pn_model.load_config(a.config), a.parameter_design, a.spatial_checkpoint,
        a.proposals, a.output_dir / "checkpoint_final.npz"
    )
    print(f"sha256={sha} fraction={history['shared_guard']['fraction']} seconds={history['seconds']:.2f}")


if __name__ == "__main__":
    main()
