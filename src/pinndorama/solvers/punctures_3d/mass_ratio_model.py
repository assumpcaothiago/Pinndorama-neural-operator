"""Shared branch–trunk model for a fixed-total-bare-mass binary family.

The scalar branch uses fixed tanh units in normalized mass asymmetry. Each
stage learns a common matrix of branch-by-spatial readouts from the equation.
The seeded radial trunk, angular basis and hidden branch features stay frozen.
"""
from dataclasses import dataclass, replace
from functools import lru_cache
import json
from pathlib import Path
import tomllib

import jax
import jax.numpy as jnp
import numpy as np

from . import checkpoint, config, coordinates, model


@dataclass(frozen=True)
class MassRatioConfig:
    path: Path
    run: config.RunConfig
    name: str
    q_min: float
    q_max: float
    train_ratios: tuple[float, ...]
    rank: int
    branch_slope: float
    branch_evaluation: str = "dense_transform"


def load_config(path):
    path = Path(path).expanduser().resolve()
    with path.open("rb") as f:
        raw = tomllib.load(f)
    config._exact_keys(raw, section="mass-ratio operator", required={
        "schema_version", "base_config", "name", "q_min", "q_max", "train_ratios", "rank", "branch_slope"},
        optional={"branch_evaluation"})
    if raw["schema_version"] != 5 or not isinstance(raw["name"], str) or not raw["name"].strip():
        raise ValueError("expected a named schema-5 mass-ratio configuration")
    base = path.parent / raw["base_config"]
    with base.open("rb") as f:
        if tomllib.load(f).get("schema_version") != config.GLOBAL_OPERATOR_SCHEMA_VERSION:
            raise ValueError("base_config must identify a schema-4 three-patch C06 operator")
    run = config.load(base)
    if run.global_operator.sampling != "three_patch":
        raise ValueError("mass-ratio training requires three-patch sampling")
    lo = config._positive(raw["q_min"], "q_min")
    hi = config._positive(raw["q_max"], "q_max")
    rank = config._positive_int(raw["rank"], "rank")
    slope = config._positive(raw["branch_slope"], "branch_slope")
    ratios = tuple(float(q) for q in raw["train_ratios"])
    if not 1 <= lo < hi or any(not lo <= q <= hi for q in ratios):
        raise ValueError("training ratios must be inside the ordered bare-mass-ratio interval")
    if len(set(ratios)) != len(ratios) or not 2 <= rank < len(ratios):
        raise ValueError("the fixed training batch needs more distinct ratios than branch rank")
    evaluation = raw.get("branch_evaluation", "dense_transform")
    if evaluation == "dense_transform":
        _branch_transform(rank, slope)
    elif evaluation == "rational_cardinal":
        _cardinal_constants(rank, slope)
    else:
        raise ValueError("branch_evaluation must be dense_transform or rational_cardinal")
    return MassRatioConfig(path, run, raw["name"], lo, hi, ratios, rank, slope, evaluation)


def physics_for_ratio(cfg, q):
    """Change only the two bare masses, with q = mass_0 / mass_1."""
    q = float(q)
    if not cfg.q_min <= q <= cfg.q_max:
        raise ValueError(f"bare-mass ratio must be in [{cfg.q_min}, {cfg.q_max}]")
    physics = cfg.run.physics
    mass1 = (physics.bare_mass_0 + physics.bare_mass_1) / (1.0 + q)
    return replace(physics, bare_mass_0=q * mass1, bare_mass_1=mass1)


def _asymmetry(q):
    return (q - 1.0) / (q + 1.0)


@lru_cache(maxsize=16)
def _branch_transform(rank, slope):
    # Fixed change of coordinates in the neural hidden layer. Cardinal
    # values at Lobatto nodes avoid ill-scaled fits on broad tanh columns.
    nodes = -np.cos(np.pi * np.arange(rank) / (rank - 1))
    centers = -np.cos(np.pi * (np.arange(rank - 1) + 0.5) / (rank - 1))
    values = np.column_stack((np.ones(rank), np.tanh(slope * (nodes[:, None] - centers))))
    transform = np.linalg.solve(values, np.eye(rank))
    if not np.allclose(values @ transform, np.eye(rank), atol=1e-8, rtol=0):
        raise ValueError("tanh branch units are numerically dependent at the configured rank and slope")
    return centers, transform


@jax.jit
def _branch_values(q, q_min, q_max, slope, centers, transform):
    low, high = _asymmetry(q_min), _asymmetry(q_max)
    x = 2.0 * (_asymmetry(q) - low) / (high - low) - 1.0
    units = jnp.tanh(slope * (x[..., None] - centers))
    raw = jnp.concatenate((jnp.ones_like(x)[..., None], units), axis=-1)
    valid = (q >= q_min) & (q <= q_max)
    return jnp.where(valid[..., None], raw @ transform, jnp.nan)


@lru_cache(maxsize=16)
def _cardinal_constants(rank, slope):
    """Parameters of the same tanh span in barycentric-node coordinates."""
    anchors = -np.cos(np.pi * np.arange(rank) / (rank - 1))
    centers = -np.cos(np.pi * (np.arange(rank - 1) + 0.5) / (rank - 1))
    nodes = np.tanh(slope * anchors)
    shifts = np.tanh(slope * centers)
    others = np.stack([np.delete(nodes, i) for i in range(rank)])
    differences = nodes[:, None] - others
    weight = np.prod(1.0 - nodes[:, None] * shifts, axis=-1)
    if np.any(differences == 0) or np.any(weight == 0) or np.any(np.abs(shifts) >= 1):
        raise ValueError("configured slope coalesces rational cardinal nodes or poles in float64")
    return others, differences, shifts, weight


@jax.jit
def _cardinal_values(q, q_min, q_max, slope, others, differences, shifts, weight):
    # With z=tanh(s*x), tanh(s*(x-center))=(z-shift)/(1-z*shift).
    # All hidden units share D(z)=prod(1-z*shift) as a denominator.
    # Cardinal function i equals its polynomial Lagrange basis in z times
    # D(z_i)/D(z), without cancellation between ill-scaled hidden units.
    low, high = _asymmetry(q_min), _asymmetry(q_max)
    x = 2.0 * (_asymmetry(q) - low) / (high - low) - 1.0
    z = jnp.tanh(slope * x)
    lagrange = jnp.prod((z[..., None, None] - others) / differences, axis=-1)
    denominator = jnp.prod(1.0 - z[..., None] * shifts, axis=-1, keepdims=True)
    valid = (q >= q_min) & (q <= q_max)
    return jnp.where(valid[..., None], lagrange * weight / denominator, jnp.nan)


def branch_values(cfg, q):
    """Evaluate scalar or batched runtime ratios. Out-of-domain entries return NaN."""
    q = jnp.asarray(q, dtype=config.jax_dtype())
    if cfg.branch_evaluation == "rational_cardinal":
        return _cardinal_values(q, cfg.q_min, cfg.q_max, cfg.branch_slope,
                                *_cardinal_constants(cfg.rank, cfg.branch_slope))
    return _branch_values(q, cfg.q_min, cfg.q_max, cfg.branch_slope,
                          *_branch_transform(cfg.rank, cfg.branch_slope))


def _effective(specs, stages, branch):
    return [{**spec, "W": branch @ stage["head"], "theta": stage["theta"], "eps": stage["eps"]}
            for spec, stage in zip(specs, stages, strict=True)]


def effective_stages(cfg, stages, q):
    """Contract the shared readouts for one ratio, keeping the arrays on device."""
    return _effective(cfg.run.architecture.stages[:len(stages)], stages, branch_values(cfg, q))


@lru_cache(maxsize=32)
def _kernel(geometry, signature, rings):
    specs = [dict(items) for items in signature]

    @jax.jit
    def forward(stages, branch, x0, x1, phi):
        params = {"kind": "multistage", "stages": _effective(specs, stages, branch)}
        if rings:
            return model._multistage_meridian(params, x0, x1, phi, geometry, xp=jnp)
        raw = jnp.zeros_like(x0)
        for stage in params["stages"]:
            raw += model.eval_stage_contracted(x0, x1, phi, stage["eps"] * stage["W"],
                                               stage["theta"], stage, geometry, xp=jnp)
        radius = coordinates.spherical_radius_from_xx(x0, x1, geometry, xp=jnp)
        return raw / jnp.sqrt(1.0 + radius**2)

    return forward


def _predict(cfg, stages, q, x0, x1, phi, rings):
    if isinstance(q, (int, float, np.number)) and not cfg.q_min <= q <= cfg.q_max:
        raise ValueError(f"bare-mass ratio must be in [{cfg.q_min}, {cfg.q_max}]")
    signature = tuple(tuple(sorted(s.items())) for s in cfg.run.architecture.stages[:len(stages)])
    branch = branch_values(cfg, q)
    if branch.ndim != 1:
        raise ValueError("forward evaluation requires one mass ratio")
    arrays = [jnp.asarray(x, dtype=jnp.float64) for x in (x0, x1, phi)]
    return _kernel(cfg.run.geometry, signature, rings)(stages, branch, *arrays)


def predict(cfg, stages, q, points):
    """Forward-only field at native (xx0, theta, phi) points for a scalar q."""
    points = jnp.asarray(points, dtype=config.jax_dtype())
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    return _predict(cfg, stages, q, points[:, 0], points[:, 1], points[:, 2], False)


def predict_rings(cfg, stages, q, xx0, xx1, phi):
    """Forward-only field at all supplied azimuths on each native meridian."""
    return _predict(cfg, stages, q, xx0, xx1, phi, True)


def _family(cfg):
    implementation = ("constant_tanh_normalized_mass_asymmetry_rational_cardinal_v1"
                      if cfg.branch_evaluation == "rational_cardinal"
                      else "constant_tanh_normalized_mass_asymmetry_cardinal_v1")
    return {"q_definition": "bare_mass_0/bare_mass_1", "q_min": cfg.q_min, "q_max": cfg.q_max,
            "total_bare_mass": cfg.run.physics.bare_mass_0 + cfg.run.physics.bare_mass_1,
            "branch": implementation, "rank": cfg.rank,
            "branch_slope": cfg.branch_slope, "train_ratios": list(cfg.train_ratios)}


def _hashes(cfg):
    base = cfg.run.source_path
    settings = cfg.run.global_operator
    return {k: checkpoint.sha256(p) for k, p in (
        ("config_sha256", cfg.path), ("base_config_sha256", base),
        ("science_config_sha256", base.parent / settings.science_config),
        ("patch_config_sha256", base.parent / settings.patch_config))}


def _shapes(cfg, i):
    spec = cfg.run.architecture.stages[i]
    return {"head": (cfg.rank, model.readout_param_size(spec)),
            "theta": (model.trunk_param_size(spec),), "eps": ()}


def _check_progress(cfg, count, completed, sweep, history):
    if not all(type(i) is int for i in (count, completed, sweep)):
        raise ValueError("stage and sweep indices must be integers")
    if not 0 <= completed <= count <= len(cfg.run.architecture.stages) or not count:
        raise ValueError("invalid mass-ratio stage count")
    if not isinstance(history, list) or len(history) != completed:
        raise ValueError("mass-ratio history must contain the completed stage diagnostics")
    if completed == count and sweep == 0:
        return
    if count == completed + 1 and 0 < sweep <= cfg.run.architecture.stages[completed]["steps"]:
        return
    raise ValueError("inconsistent mass-ratio stage and sweep progress")


def _parameter(array, shape, key):
    value = np.asarray(array)
    if value.dtype != np.float64 or value.shape != shape or not np.all(np.isfinite(value)):
        raise ValueError(f"invalid float64 mass-ratio parameter {key}")
    return value


def save(cfg, path, stages, history, parent, *, completed_stages=None, sweep=0):
    """Save a full stage or the active full-batch VarPro state at a sweep boundary."""
    count = len(stages)
    completed = count if completed_stages is None else completed_stages
    _check_progress(cfg, count, completed, sweep, history)
    meta = {**cfg.run.metadata_sections(), **_hashes(cfg), "family": _family(cfg),
            "format": "mass_ratio_deeponet", "schema_version": 1, "stage_count": count,
            "completed_stages": completed, "sweep": sweep, "history": history,
            "parent_checkpoint_sha256": parent}
    arrays = {"metadata_json": np.frombuffer(checkpoint._json_bytes(meta), dtype=np.uint8)}
    for i, stage in enumerate(jax.device_get(stages)):
        shapes = _shapes(cfg, i)
        if set(stage) != set(shapes):
            raise ValueError("unexpected fields in mass-ratio stage")
        for key, shape in shapes.items():
            arrays[f"stage_{i}_{key}"] = _parameter(stage[key], shape, key)
    dst = Path(path)
    dst.parent.mkdir(exist_ok=True, parents=True)
    return checkpoint._atomic_write_npz(dst, arrays)


def load(cfg, path, *, for_resume=False):
    """Read and validate all weights; exact restarts also require the original batch/grid."""
    config.enable_jax_x64()
    with np.load(path, allow_pickle=False) as archive:
        raw = archive["metadata_json"]
        if raw.ndim != 1 or raw.dtype != np.uint8:
            raise ValueError("invalid mass-ratio checkpoint metadata")
        meta = json.loads(raw.tobytes())
        if meta.get("format") != "mass_ratio_deeponet" or meta.get("schema_version") != 1:
            raise ValueError("incompatible mass-ratio checkpoint")
        current = json.loads(checkpoint._json_bytes(cfg.run.metadata_sections()))
        immutable = ("dtype", "geometry", "physics", "ansatz")
        if meta.get("family") != _family(cfg) or any(meta.get(k) != current[k] for k in immutable):
            raise ValueError("incompatible mass-ratio physics, geometry, ansatz or branch")
        count, completed, sweep = (meta[k] for k in ("stage_count", "completed_stages", "sweep"))
        _check_progress(cfg, count, completed, sweep, meta["history"])
        if for_resume and completed < count:
            if (any(meta.get(k) != v for k, v in _hashes(cfg).items())
                    or any(meta.get(k) != v for k, v in current.items())):
                raise ValueError("incompatible mass-ratio restart configuration for active sweep")
        stages, expected = [], {"metadata_json"}
        for i in range(count):
            if not checkpoint._stage_immutable_match(meta["architecture"]["stages"][i], cfg.run.architecture.stages[i]):
                raise ValueError("incompatible spatial mass-ratio architecture")
            stage = {}
            for key, shape in _shapes(cfg, i).items():
                name = f"stage_{i}_{key}"
                expected.add(name)
                if name not in archive:
                    raise ValueError(f"missing mass-ratio parameter {name}")
                stage[key] = _parameter(archive[name], shape, key)
            stages.append(stage)
        if set(archive.files) != expected:
            raise ValueError("unexpected mass-ratio checkpoint arrays")
    return stages, meta, checkpoint.sha256(path)
