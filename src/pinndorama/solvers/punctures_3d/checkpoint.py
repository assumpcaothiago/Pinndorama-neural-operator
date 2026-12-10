"""Portable, atomic, non-pickle checkpoints for publication runs."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np

from . import config, model

CHECKPOINT_SCHEMA_VERSION = 1
MULTISTAGE_CHECKPOINT_SCHEMA_VERSION = 2

IMMUTABLE_METADATA_FIELDS = (
    "dtype",
    "architecture",
    "geometry",
    "physics",
    "ansatz",
)
COMMON_IMMUTABLE_FIELDS = (
    "dtype",
    "geometry",
    "physics",
    "ansatz",
)


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_metadata(
    run: config.RunConfig,
    *,
    stage: str,
    step: int,
    parent_sha256: str | None,
    metrics: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Build schema-version-1 checkpoint metadata."""

    metadata = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "name": run.name,
        **run.metadata_sections(),
        "stage": str(stage),
        "step": int(step),
        "parent_checkpoint_sha256": parent_sha256,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    if metrics is not None:
        metadata["metrics"] = {key: float(value) for key, value in metrics.items()}
    return metadata


def _json_bytes(metadata: Mapping[str, Any]) -> bytes:
    return json.dumps(
        metadata,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _validate_leaves(leaves: Sequence[np.ndarray], metadata: Mapping[str, Any]) -> None:
    architecture = metadata.get("architecture")
    layers = architecture.get("layers") if isinstance(architecture, Mapping) else None
    if not isinstance(layers, (list, tuple)) or len(layers) < 2:
        raise ValueError("checkpoint metadata must define architecture.layers")
    layer_sizes = tuple(int(value) for value in layers)
    if len(leaves) != 2 * (len(layer_sizes) - 1):
        raise ValueError("checkpoint leaf count does not match architecture.layers")
    for index, (in_dim, out_dim) in enumerate(zip(layer_sizes[:-1], layer_sizes[1:])):
        weights = np.asarray(leaves[2 * index])
        bias = np.asarray(leaves[2 * index + 1])
        if weights.dtype != np.float64 or bias.dtype != np.float64:
            raise ValueError("all checkpoint leaves must have dtype float64")
        if weights.shape != (out_dim, in_dim) or bias.shape != (out_dim,):
            raise ValueError(
                f"layer {index} has shapes {weights.shape}/{bias.shape}; "
                f"expected {(out_dim, in_dim)}/{(out_dim,)}"
            )
        if not np.all(np.isfinite(weights)) or not np.all(np.isfinite(bias)):
            raise ValueError("checkpoint parameter leaves must be finite")


def save(
    path: str | Path,
    parameter_leaves: Sequence[Any],
    metadata: Mapping[str, Any],
) -> str:
    """Atomically write ``leaf_000...`` and uint8 ``metadata_json`` to NPZ."""

    destination = Path(path).expanduser().resolve()
    if destination.suffix != ".npz":
        raise ValueError("checkpoint path must end in .npz")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if metadata.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(f"metadata schema_version must be {CHECKPOINT_SCHEMA_VERSION}")
    leaves = [np.asarray(leaf) for leaf in parameter_leaves]
    _validate_leaves(leaves, metadata)
    arrays: dict[str, np.ndarray] = {}
    for index, array in enumerate(leaves):
        if array.dtype != np.float64:
            raise ValueError(
                f"leaf_{index:03d} has dtype {array.dtype}; checkpoints require float64"
            )
        arrays[f"leaf_{index:03d}"] = array
    arrays["metadata_json"] = np.frombuffer(_json_bytes(metadata), dtype=np.uint8)

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    try:
        with os.fdopen(descriptor, "w+b") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, destination)
        try:
            directory_fd = os.open(destination.parent, os.O_RDONLY)
        except OSError:
            directory_fd = None
        if directory_fd is not None:
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    return sha256(destination)


def load(path: str | Path) -> tuple[list[np.ndarray], dict[str, Any], str]:
    """Load and structurally validate a schema-version-1 checkpoint."""

    source = Path(path).expanduser().resolve()
    with np.load(source, allow_pickle=False) as archive:
        if "metadata_json" not in archive.files:
            raise ValueError(f"{source} is missing metadata_json")
        metadata_array = np.asarray(archive["metadata_json"])
        if metadata_array.dtype != np.uint8 or metadata_array.ndim != 1:
            raise ValueError("metadata_json must be a one-dimensional uint8 array")
        try:
            metadata = json.loads(metadata_array.tobytes().decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"invalid checkpoint metadata_json: {error}") from error
        leaf_names = sorted(name for name in archive.files if name.startswith("leaf_"))
        expected_names = [f"leaf_{index:03d}" for index in range(len(leaf_names))]
        if leaf_names != expected_names:
            raise ValueError(
                "checkpoint leaves must be contiguous leaf_000, leaf_001, ..."
            )
        unexpected = sorted(set(archive.files) - set(leaf_names) - {"metadata_json"})
        if unexpected:
            raise ValueError(
                f"checkpoint contains unsupported arrays: {', '.join(unexpected)}"
            )
        leaves = [np.asarray(archive[name]) for name in leaf_names]

    if not isinstance(metadata, dict):
        raise ValueError("checkpoint metadata_json must decode to an object")
    if metadata.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            f"checkpoint schema_version must be {CHECKPOINT_SCHEMA_VERSION}"
        )
    required = {
        "dtype",
        "architecture",
        "geometry",
        "physics",
        "ansatz",
        "collocation",
        "training",
        "stage",
        "step",
    }
    missing = sorted(required - set(metadata))
    if missing:
        raise ValueError(f"checkpoint metadata is missing: {', '.join(missing)}")
    _validate_leaves(leaves, metadata)
    return leaves, metadata, sha256(source)


def _serialize_stage_descriptor(item: Mapping[str, Any]) -> dict[str, Any]:
    arch = str(item["arch"])
    if arch == "azimuthal_fourier_rf_tanh":
        return {
            "arch": arch,
            "n_core": int(item["n_core"]),
            "n_outer": int(item["n_outer"]),
            "m_phi_max": int(item["m_phi_max"]),
            "k_full": int(item["k_full"]),
            "k_max": int(item["k_max"]),
            "omega": float(item["omega"]),
            "core_max": float(item["core_max"]),
            "radial_basis": str(item.get("radial_basis", "overlap")),
            "eps": float(item["eps"]),
            "Nxx0": int(item["Nxx0"]),
            "Nxx1": int(item["Nxx1"]),
            "Nxx2": int(item["Nxx2"]),
        }
    if arch == "rf_tanh_3d":
        return {
            **{key: item[key] for key in config.FEATURE_PLACEMENT_KEYS if key in item},
            "arch": arch,
            "width": int(item["width"]),
            "omega": float(item["omega"]),
            "omega_ang": float(item["omega_ang"]),
            "m_phi_max": int(item["m_phi_max"]),
            "core_max": float(item["core_max"]),
            "eps": float(item["eps"]),
            "Nxx0": int(item["Nxx0"]),
            "Nxx1": int(item["Nxx1"]),
            "Nxx2": int(item["Nxx2"]),
        }
    raise ValueError(f"unsupported 3D multistage arch: {arch!r}")


def _stage_immutable_match(
    loaded_stage: Mapping[str, Any], cfg_stage: Mapping[str, Any]
) -> bool:
    arch = str(loaded_stage.get("arch"))
    if arch != str(cfg_stage.get("arch")):
        return False
    if arch == "azimuthal_fourier_rf_tanh":
        int_keys = ("n_core", "n_outer", "m_phi_max", "k_full", "k_max")
        float_keys = ("omega", "core_max")
        if str(loaded_stage.get("radial_basis", "overlap")) != str(
            cfg_stage.get("radial_basis", "overlap")
        ):
            return False
    elif arch == "rf_tanh_3d":
        int_keys = ("width", "m_phi_max")
        float_keys = ("omega", "omega_ang", "core_max")
        if any(loaded_stage.get(key) != cfg_stage.get(key) for key in config.FEATURE_PLACEMENT_KEYS):
            return False
    else:
        return False
    for key in int_keys:
        if int(loaded_stage.get(key, -1)) != int(cfg_stage[key]):
            return False
    for key in float_keys:
        if not math.isclose(
            float(loaded_stage.get(key, -1.0)),
            float(cfg_stage[key]),
            rel_tol=1.0e-12,
            abs_tol=0.0,
        ):
            return False
    return True


def _validate_multistage_leaves(
    leaves: Sequence[np.ndarray], accepted_stages: Any
) -> None:
    if not isinstance(accepted_stages, list):
        raise ValueError("checkpoint metadata must define architecture.accepted_stages")
    expected_count = 2 * len(accepted_stages)
    if len(leaves) != expected_count:
        raise ValueError(
            f"checkpoint has {len(leaves)} leaves; expected {expected_count}"
        )
    for index, meta_stage in enumerate(accepted_stages):
        if not isinstance(meta_stage, Mapping):
            raise ValueError(f"accepted_stages[{index}] must be a mapping")
        eps = float(meta_stage["eps"])
        omega = float(meta_stage["omega"])
        core_max = float(meta_stage["core_max"])
        expected_w = model.readout_param_size(meta_stage)
        expected_theta = model.trunk_param_size(meta_stage)
        if (
            not math.isfinite(eps)
            or eps <= 0.0
            or not math.isfinite(omega)
            or omega <= 0.0
            or not math.isfinite(core_max)
            or not 0.0 < core_max <= 1.0
        ):
            raise ValueError(f"invalid eps/omega/core_max at stage {index}")
        if str(meta_stage["arch"]) == "azimuthal_fourier_rf_tanh":
            rb = str(meta_stage.get("radial_basis", "overlap"))
            if rb not in config.RADIAL_BASIS_MODES:
                raise ValueError(f"invalid radial_basis at stage {index}")
        weights = np.asarray(leaves[2 * index])
        theta = np.asarray(leaves[2 * index + 1])
        if weights.dtype != np.float64 or theta.dtype != np.float64:
            raise ValueError("all checkpoint leaves must have dtype float64")
        if not np.all(np.isfinite(weights)) or not np.all(np.isfinite(theta)):
            raise ValueError("checkpoint parameter leaves must be finite")
        if weights.shape != (expected_w,) or theta.shape != (expected_theta,):
            raise ValueError(
                f"stage {index} has shapes {weights.shape}/{theta.shape}; "
                f"expected {(expected_w,)}/{(expected_theta,)}"
            )


def build_multistage_metadata(
    run: config.RunConfig,
    *,
    stage: str,
    step: int,
    parent_sha256: str | None,
    accepted_stages: Sequence[Mapping[str, Any]],
    diagnostics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build schema-version-2 checkpoint metadata for a 3D multi-stage run."""

    if not run.is_multistage:
        raise ValueError("build_multistage_metadata requires a multistage RunConfig")
    metadata = {
        "schema_version": MULTISTAGE_CHECKPOINT_SCHEMA_VERSION,
        "name": run.name,
        "config_sha256": sha256(run.source_path),
        **run.metadata_sections(),
        "stage": str(stage),
        "step": int(step),
        "parent_checkpoint_sha256": parent_sha256,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    metadata["architecture"]["accepted_stages"] = [
        _serialize_stage_descriptor(item) for item in accepted_stages
    ]
    if diagnostics is not None:
        metadata["diagnostics"] = deepcopy(dict(diagnostics))
    return metadata


def _atomic_write_npz(destination: Path, arrays: Mapping[str, np.ndarray]) -> str:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    try:
        with os.fdopen(descriptor, "w+b") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, destination)
        try:
            directory_fd = os.open(destination.parent, os.O_RDONLY)
        except OSError:
            directory_fd = None
        if directory_fd is not None:
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    return sha256(destination)


def save_multistage(
    path: str | Path,
    params: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> str:
    """Atomically save schema-version-2 float64 multistage 3D checkpoint."""

    destination = Path(path).expanduser().resolve()
    if destination.suffix != ".npz":
        raise ValueError("checkpoint path must end in .npz")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if metadata.get("schema_version") != MULTISTAGE_CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            f"metadata schema_version must be {MULTISTAGE_CHECKPOINT_SCHEMA_VERSION}"
        )
    if not model.is_multistage_params(params):
        raise ValueError("save_multistage requires multistage params")
    stages = params.get("stages")
    accepted_stages = metadata.get("architecture", {}).get("accepted_stages")
    if not isinstance(stages, (list, tuple)) or not isinstance(accepted_stages, list):
        raise ValueError("multistage checkpoint requires stages and accepted_stages")
    if len(stages) != len(accepted_stages):
        raise ValueError(
            f"params has {len(stages)} stages; metadata declares {len(accepted_stages)}"
        )
    leaves: list[np.ndarray] = []
    for idx, (stage_entry, meta_stage) in enumerate(zip(stages, accepted_stages)):
        if not _stage_immutable_match(stage_entry, meta_stage):
            raise ValueError(f"stage {idx} descriptor mismatch with metadata")
        leaves.append(np.asarray(stage_entry["W"]))
        leaves.append(np.asarray(stage_entry["theta"]))
    _validate_multistage_leaves(leaves, accepted_stages)

    arrays: dict[str, np.ndarray] = {
        f"leaf_{index:03d}": array for index, array in enumerate(leaves)
    }
    arrays["metadata_json"] = np.frombuffer(_json_bytes(metadata), dtype=np.uint8)
    return _atomic_write_npz(destination, arrays)


def load_multistage(path: str | Path) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Load and structurally validate a schema-version-2 multistage 3D checkpoint."""

    source = Path(path).expanduser().resolve()
    with np.load(source, allow_pickle=False) as archive:
        if "metadata_json" not in archive.files:
            raise ValueError(f"{source} is missing metadata_json")
        metadata_array = np.asarray(archive["metadata_json"])
        if metadata_array.dtype != np.uint8 or metadata_array.ndim != 1:
            raise ValueError("metadata_json must be a one-dimensional uint8 array")
        try:
            metadata = json.loads(metadata_array.tobytes().decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"invalid checkpoint metadata_json: {error}") from error
        leaf_names = sorted(name for name in archive.files if name.startswith("leaf_"))
        expected_names = [f"leaf_{index:03d}" for index in range(len(leaf_names))]
        if leaf_names != expected_names:
            raise ValueError(
                "checkpoint leaves must be contiguous leaf_000, leaf_001, ..."
            )
        unexpected = sorted(set(archive.files) - set(leaf_names) - {"metadata_json"})
        if unexpected:
            raise ValueError(
                f"checkpoint contains unsupported arrays: {', '.join(unexpected)}"
            )
        leaves = [np.array(archive[name], copy=True) for name in leaf_names]

    if not isinstance(metadata, dict):
        raise ValueError("checkpoint metadata_json must decode to an object")
    if metadata.get("schema_version") != MULTISTAGE_CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            f"checkpoint schema_version must be {MULTISTAGE_CHECKPOINT_SCHEMA_VERSION}"
        )
    architecture = metadata.get("architecture")
    if not isinstance(architecture, Mapping):
        raise ValueError("checkpoint metadata is missing architecture")
    accepted_stages = architecture.get("accepted_stages")
    _validate_multistage_leaves(leaves, accepted_stages)
    stages = []
    for index, meta_stage in enumerate(accepted_stages):
        entry = _serialize_stage_descriptor(meta_stage)
        entry["W"] = leaves[2 * index]
        entry["theta"] = leaves[2 * index + 1]
        stages.append(entry)
    return {"kind": "multistage", "stages": stages}, metadata, sha256(source)


def load_for_run(
    run: config.RunConfig, path: str | Path
) -> tuple[Any, dict[str, Any], str]:
    """Load and validate either a v1 MLP or v2 multistage checkpoint for ``run``."""

    if run.global_operator is not None:
        from . import global_model

        stages, metadata, digest = global_model.load(run, path)
        return {"kind": "multistage", "stages": global_model.effective_stages(run, stages)}, metadata, digest
    if run.is_multistage:
        params, metadata, digest = load_multistage(path)
        validate_resume(run, metadata)
        return params, metadata, digest
    leaves, metadata, digest = load(path)
    validate_resume(run, metadata)
    assert isinstance(run.architecture, config.Architecture)
    params = model.params_from_leaves(leaves, run.architecture.layers)
    return params, metadata, digest


def _normalized(value: Any) -> Any:
    """Normalize tuples and mapping order through canonical JSON."""

    return json.loads(json.dumps(value, sort_keys=True))


def _physics_scientific_identity(physics_dict: Mapping[str, Any]) -> dict[str, Any]:
    excluded = {
        "theta_axis_regularity_weight",
        "phi_periodicity_weight",
        "outer_robin_weight",
        "outer_robin_scale",
    }
    return {key: value for key, value in physics_dict.items() if key not in excluded}


def validate_resume(run: config.RunConfig, metadata: Mapping[str, Any]) -> None:
    """Reject changes to the scientific/model identity of a continuation run."""

    expected = run.metadata_sections()
    if not run.is_multistage:
        if metadata.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
            raise ValueError(
                "single-stage 3D config cannot load a multistage checkpoint"
            )
        mismatches = []
        for field in IMMUTABLE_METADATA_FIELDS:
            if _normalized(metadata.get(field)) != _normalized(expected[field]):
                mismatches.append(field)
        if mismatches:
            raise ValueError(
                "resume checkpoint is incompatible in immutable fields: "
                + ", ".join(mismatches)
            )
        return

    if metadata.get("schema_version") != MULTISTAGE_CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            f"multistage 3D config requires a schema_version "
            f"{MULTISTAGE_CHECKPOINT_SCHEMA_VERSION} checkpoint"
        )
    mismatches = []
    for field in ("dtype", "geometry", "ansatz"):
        if _normalized(metadata.get(field)) != _normalized(expected[field]):
            mismatches.append(field)
    loaded_phys = metadata.get("physics")
    if not isinstance(loaded_phys, Mapping) or _normalized(
        _physics_scientific_identity(loaded_phys)
    ) != _normalized(_physics_scientific_identity(expected["physics"])):
        mismatches.append("physics")
    if mismatches:
        raise ValueError(
            "resume checkpoint is incompatible in immutable fields: "
            + ", ".join(mismatches)
        )
    loaded_arch = metadata.get("architecture")
    expected_arch = expected["architecture"]
    if (
        not isinstance(loaded_arch, Mapping)
        or loaded_arch.get("kind") != "multistage"
        or loaded_arch.get("activation") != expected_arch["activation"]
    ):
        raise ValueError(
            "resume checkpoint is incompatible in immutable fields: architecture"
        )
    loaded_stages = loaded_arch.get("accepted_stages")
    config_stages = expected_arch["stages"]
    if not isinstance(loaded_stages, list) or len(loaded_stages) > len(config_stages):
        raise ValueError(
            "checkpoint stage count exceeds the supplied multistage configuration"
        )
    for index, (loaded_stage, cfg_stage) in enumerate(zip(loaded_stages, config_stages)):
        if not isinstance(loaded_stage, Mapping) or not _stage_immutable_match(
            loaded_stage, cfg_stage
        ):
            raise ValueError(
                f"checkpoint stage {index} does not match the supplied multistage configuration"
            )
