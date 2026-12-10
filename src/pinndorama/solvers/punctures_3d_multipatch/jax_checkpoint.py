"""Versioned float64 branch/trunk weights for the spherical JAX cascade."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import checkpoint, jax_model

FORMAT = "multipatch_jax_branch_trunk_v1"


def _contract(run, stage_count):
    return {
        "format": FORMAT,
        "dtype": "float64",
        "physics": run.physics.to_dict(),
        "geometry": run.geometry.to_dict(),
        "ansatz": run.ansatz.to_dict(),
        "outer_robin_mode": run.loss.outer_robin_mode,
        "features": (
            "regular_cartesian_reciprocal_v1"
            if all(s.feature_map == "local" for s in run.stages[:stage_count])
            else "per_stage_feature_map_v1"
        ),
    }


def _c06_dimensions(spec):
    if spec.feature_map != "c06_tensor":
        return {}
    return {k: getattr(spec, k) for k in ("n_core", "n_outer", "k_full", "k_max")}


def _shape_contract(spec):
    contract = {
        name: getattr(spec, name)
        for name in ("width", "depth", "rank", "scale", "feature_map", "m_max")
    }
    contract.update(_c06_dimensions(spec))
    return contract


def save(run, stages, path, parent, history):
    path = Path(path)
    meta = {
        "schema_version": 1,
        "contract": _contract(run, len(stages)),
        "stage_specs": [_shape_contract(s) for s in run.stages[: len(stages)]],
        "config": run.to_dict(),
        "source_config_sha256": checkpoint.sha256(run.source_path),
        "parent_checkpoint_sha256": parent,
        "stage": f"stage_{len(stages):02d}",
        "step": len(stages),
        "history": history,
    }
    arrays = {}
    for index, params in enumerate(stages):
        for key, value in params.items():
            value = np.asarray(value)
            if value.dtype != np.float64 or not np.isfinite(value).all():
                raise ValueError(f"invalid float64 neural parameter {key}")
            arrays[f"stage_{index}_{key}"] = value
    arrays["metadata_json"] = np.frombuffer(
        checkpoint._json_bytes(meta), dtype=np.uint8
    )
    return checkpoint._atomic_write_npz(path, arrays)


def load(run, path):
    stages = []
    with np.load(path, allow_pickle=False) as data:
        raw = data["metadata_json"]
        if raw.dtype != np.uint8 or raw.ndim != 1:
            raise ValueError("invalid metadata encoding")
        meta = json.loads(raw.tobytes().decode())
        specs = meta.get("stage_specs", [])
        if meta.get("schema_version") != 1 or meta.get("contract") != _contract(
            run, len(specs)
        ):
            raise ValueError("incompatible JAX model or physical configuration")
        if not specs or len(specs) > len(run.stages):
            raise ValueError("incompatible stage count")
        keys = {"metadata_json"}
        for index, (spec, stored) in enumerate(zip(run.stages, specs)):
            # Checkpoints predating per-stage features always used four local inputs.
            if _shape_contract(spec) != {"feature_map": "local", "m_max": 0, **stored}:
                raise ValueError(f"incompatible architecture at stage {index + 1}")
            params = {}
            template = jax_model.init_stage(
                0,
                spec.width,
                spec.rank,
                depth=spec.depth,
                feature_map=spec.feature_map,
                m_max=spec.m_max,
                **_c06_dimensions(spec),
            )
            for key, expected in template.items():
                disk_key = f"stage_{index}_{key}"
                keys.add(disk_key)
                value = data[disk_key]
                if (
                    value.dtype != np.float64
                    or value.shape != expected.shape
                    or not np.isfinite(value).all()
                ):
                    raise ValueError(f"invalid parameter {disk_key}")
                params[key] = value
            stages.append(params)
        if keys != set(data.files):
            raise ValueError("unexpected checkpoint arrays")
    return stages, meta, checkpoint.sha256(path)


def predict(run, stages, xyz, batch_size=4096):
    """Evaluate frozen stage weights, using bounded CPU batches."""
    output = np.zeros(len(xyz), dtype=np.float64)
    for params, spec in zip(stages, run.stages):
        values, _, _ = jax_model.make_stage_functions(
            run.geometry, run.physics, spec.scale
        )
        for start in range(0, len(xyz), batch_size):
            sl = slice(start, start + batch_size)
            output[sl] += np.asarray(values(params, xyz[sl]))
    return output
