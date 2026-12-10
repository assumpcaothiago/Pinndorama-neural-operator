"""Fixed-case branch-conditioned JAX field with the original global C06 trunk."""
from functools import lru_cache
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ..punctures_3d_multipatch.jax_model import _physical_input
from . import checkpoint, config, coordinates, model


def _latent(params, mu):
    hidden = jnp.tanh(mu @ params["input_w"] + params["input_b"])
    return hidden @ params["latent_w"] + params["latent_b"]


def condition_readout(run, index, fitted):
    """Lift the identifiable fixed-input coefficient vector into a rank-R readout."""
    config.enable_jax_x64()
    settings = run.global_operator
    rng = np.random.default_rng(run.training.seed + index)
    width, rank = settings.width, settings.rank
    params = {
        "input_w": rng.normal(size=(15, width)) / np.sqrt(15),
        "input_b": rng.uniform(-0.1, 0.1, width),
        "latent_w": rng.normal(size=(width, rank)) / np.sqrt(width),
        "latent_b": rng.uniform(-0.1, 0.1, rank),
        "theta": np.asarray(fitted["theta"]),
        "eps": np.asarray(fitted["eps"], dtype=np.float64),
    }
    latent = np.asarray(_latent(params, _physical_input(run.physics)))
    norm2 = float(latent @ latent)
    if not np.isfinite(norm2) or norm2 <= np.finfo(float).tiny:
        raise ValueError("physical branch has no finite readout direction")
    params["head"] = np.outer(latent / norm2, fitted["W"])
    return params


def _effective(spec, params, mu):
    return {**spec, "W": _latent(params, mu) @ params["head"],
            "eps": params["eps"], "theta": params["theta"]}


def effective_stages(run, stages):
    """Contract saved heads on this binary for fitting a new, frozen-prefix stage."""
    config.enable_jax_x64()
    mu = _physical_input(run.physics)
    result = []
    for spec, params in zip(run.architecture.stages, stages):
        record = _effective(spec, params, mu)
        result.append({**record, "W": np.asarray(record["W"]), "eps": float(record["eps"])})
    return result


@lru_cache(maxsize=32)
def _kernel(geometry, descriptors, rings):
    specs = [dict(items) for items in descriptors]

    @jax.jit
    def evaluate(stages, mu, x0, x1, phi):
        effective = [_effective(spec, p, mu) for spec, p in zip(specs, stages)]
        if rings:
            return model._multistage_meridian({"stages": effective}, x0, x1, phi, geometry, xp=jnp)
        raw = jnp.zeros_like(x0)
        for stage in effective:
            raw += model.eval_stage_contracted(x0, x1, phi, stage["eps"] * stage["W"],
                                               stage["theta"], stage, geometry, xp=jnp)
        radius = coordinates.spherical_radius_from_xx(x0, x1, geometry, xp=jnp)
        return raw / jnp.sqrt(1.0 + radius**2)

    return evaluate


def _predict(run, stages, x0, x1, phi, rings):
    config.enable_jax_x64()
    signature = tuple(tuple(sorted(spec.items())) for spec in run.architecture.stages[:len(stages)])
    return _kernel(run.geometry, signature, rings)(stages, _physical_input(run.physics),
            jnp.asarray(x0, dtype=jnp.float64), jnp.asarray(x1, dtype=jnp.float64),
            jnp.asarray(phi, dtype=jnp.float64))


def predict(run, stages, points):
    """Forward-only regular field at scattered native (xx0, xx1, phi) points."""
    points = jnp.asarray(points, dtype=config.jax_dtype())
    return _predict(run, stages, points[:, 0], points[:, 1], points[:, 2], False)


def predict_rings(run, stages, xx0, xx1, phi):
    """Evaluate every azimuth on each supplied meridian."""
    return _predict(run, stages, xx0, xx1, phi, True)


def _shapes(run, spec):
    w, r = run.global_operator.width, run.global_operator.rank
    return {"input_w": (15, w), "input_b": (w,), "latent_w": (w, r), "latent_b": (r,),
            "head": (r, model.readout_param_size(spec)), "theta": (model.trunk_param_size(spec),),
            "eps": ()}


def _validate(value, shape, key):
    value = np.asarray(value)
    if value.dtype != np.float64 or value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"invalid float64 operator parameter {key}")
    return value


def save(run, path, stages, history, parent):
    meta = {
        **run.metadata_sections(), "format": "global_c06_branch_trunk_v1", "schema_version": 1,
        "stage_count": len(stages), "history": history, "parent_checkpoint_sha256": parent,
        "config_sha256": checkpoint.sha256(run.source_path),
        "science_config_sha256": checkpoint.sha256(run.source_path.parent / run.global_operator.science_config),
    }
    if run.global_operator.patch_config:
        meta["patch_config_sha256"] = checkpoint.sha256(run.source_path.parent / run.global_operator.patch_config)
    arrays = {"metadata_json": np.frombuffer(checkpoint._json_bytes(meta), dtype=np.uint8)}
    for i, (params, spec) in enumerate(zip(stages, run.architecture.stages)):
        for key, shape in _shapes(run, spec).items():
            arrays[f"stage_{i}_{key}"] = _validate(params[key], shape, key)
    return checkpoint._atomic_write_npz(Path(path), arrays)


def load(run, path):
    config.enable_jax_x64()
    with np.load(path, allow_pickle=False) as data:
        raw = data["metadata_json"]
        if raw.ndim != 1 or raw.dtype != np.uint8:
            raise ValueError("invalid operator metadata")
        meta = json.loads(raw.tobytes())
        if meta.get("schema_version") != 1 or meta.get("format") != "global_c06_branch_trunk_v1":
            raise ValueError("incompatible global operator checkpoint")
        current = run.metadata_sections()
        for key in ("dtype", "physics", "geometry", "ansatz"):
            if meta.get(key) != current[key]:
                raise ValueError(f"incompatible operator {key}")
        if any(meta["global_operator"][k] != current["global_operator"][k] for k in ("width", "rank")):
            raise ValueError("incompatible branch shape")
        count = meta["stage_count"]
        if not 1 <= count <= len(run.architecture.stages):
            raise ValueError("incompatible global stage count")
        stages = []
        keys = {"metadata_json"}
        for i, spec in enumerate(run.architecture.stages[:count]):
            if not checkpoint._stage_immutable_match(meta["architecture"]["stages"][i], spec):
                raise ValueError(f"incompatible trunk at stage {i + 1}")
            params = {}
            for key, shape in _shapes(run, spec).items():
                name = f"stage_{i}_{key}"
                if name not in data:
                    raise ValueError(f"missing operator parameter {name}")
                keys.add(name)
                params[key] = _validate(data[name], shape, name)
            stages.append(params)
        if keys != set(data.files):
            raise ValueError("unexpected operator parameters")
    return stages, meta, checkpoint.sha256(path)
