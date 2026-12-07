"""Portable, atomic NPZ checkpoints for dense and multi-stage 2D models."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np

from . import config, model

SCHEMA_VERSION = 1
MULTISTAGE_SCHEMA_VERSION = 2
IMMUTABLE_FIELDS = ("dtype", "architecture", "geometry", "physics", "ansatz")
COMMON_IMMUTABLE_FIELDS = ("dtype", "geometry", "physics", "ansatz")


class CheckpointError(ValueError):
    """Raised for malformed or incompatible checkpoints."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _serialize_stage_descriptor(item: Mapping[str, Any]) -> dict[str, Any]:
    arch = str(item["arch"])
    if arch == "tapered_cosine_rf_tanh":
        descriptor = {
            "arch": arch,
            "n_core": int(item["n_core"]),
            "n_outer": int(item["n_outer"]),
            "m_full": int(item["m_full"]),
            "m_max": int(item["m_max"]),
            "omega": float(item["omega"]),
            "core_max": float(item["core_max"]),
            "eps": float(item["eps"]),
            "Nxx0": int(item["Nxx0"]),
            "Nxx1": int(item["Nxx1"]),
        }
        radial_basis = str(item.get("radial_basis", "legacy"))
        if radial_basis != "legacy":
            descriptor["radial_basis"] = radial_basis
        return descriptor
    if arch == "rf_tanh_2d":
        return {
            "arch": arch,
            "width": int(item["width"]),
            "omega": float(item["omega"]),
            "omega_ang": float(item["omega_ang"]),
            "core_max": float(item["core_max"]),
            "eps": float(item["eps"]),
            "Nxx0": int(item["Nxx0"]),
            "Nxx1": int(item["Nxx1"]),
        }
    raise CheckpointError(f"unsupported multistage arch: {arch!r}")


def build_metadata(
    solver_config: config.SolverConfig,
    *,
    stage: str,
    step: int,
    parent_checkpoint_sha256: str | None = None,
    diagnostics: Mapping[str, Any] | None = None,
    accepted_stages: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Construct versioned checkpoint metadata from the effective config."""

    schema_version = (
        MULTISTAGE_SCHEMA_VERSION if solver_config.is_multistage else SCHEMA_VERSION
    )
    metadata = {
        "schema_version": schema_version,
        "config_name": solver_config.name,
        "config_sha256": sha256_file(solver_config.path),
        **config.immutable_metadata(solver_config),
        "loss": deepcopy(solver_config.loss),
        "collocation": deepcopy(solver_config.collocation),
        "training": deepcopy(solver_config.training),
        "stage": str(stage),
        "step": int(step),
        "parent_checkpoint_sha256": parent_checkpoint_sha256,
    }
    if solver_config.is_multistage:
        stored_stages: list[dict[str, Any]] = []
        if accepted_stages is not None:
            stored_stages = [
                _serialize_stage_descriptor(item) for item in accepted_stages
            ]
        metadata["architecture"]["accepted_stages"] = stored_stages
    if diagnostics is not None:
        metadata["diagnostics"] = deepcopy(dict(diagnostics))
    return metadata


def _parameter_arrays(params: Any) -> list[np.ndarray]:
    """Return Equinox-order dense arrays in deterministic weight/bias order."""

    arrays: list[np.ndarray] = []
    if not isinstance(params, (list, tuple)):
        raise CheckpointError("parameters must be a sequence of dense layers")
    for index, layer in enumerate(params):
        if not isinstance(layer, Mapping) or set(layer) != {"W", "b"}:
            raise CheckpointError(f"layer {index} must contain exactly W and b")
        weight = np.asarray(layer["W"])
        bias = np.asarray(layer["b"])
        if weight.dtype != np.float64 or bias.dtype != np.float64:
            raise CheckpointError("all checkpoint arrays must have dtype float64")
        if not np.all(np.isfinite(weight)) or not np.all(np.isfinite(bias)):
            raise CheckpointError("checkpoint arrays must contain only finite values")
        if weight.ndim != 2 or bias.ndim != 1 or weight.shape[0] != bias.shape[0]:
            raise CheckpointError(f"invalid dense layer shapes at layer {index}")
        arrays.extend((weight, bias))
    return arrays


def _validate_array_shapes(arrays: list[np.ndarray], layers: list[int]) -> None:
    if len(layers) < 2 or any(
        isinstance(value, bool) or not isinstance(value, int) or value <= 0
        for value in layers
    ):
        raise CheckpointError("architecture.layers must contain positive integers")
    expected_count = 2 * (len(layers) - 1)
    if len(arrays) != expected_count:
        raise CheckpointError(
            f"checkpoint has {len(arrays)} leaves; expected {expected_count}"
        )
    for layer_index, (in_size, out_size) in enumerate(zip(layers[:-1], layers[1:])):
        weight = arrays[2 * layer_index]
        bias = arrays[2 * layer_index + 1]
        if weight.dtype != np.float64 or bias.dtype != np.float64:
            raise CheckpointError("checkpoint leaves must have dtype float64")
        if not np.all(np.isfinite(weight)) or not np.all(np.isfinite(bias)):
            raise CheckpointError("checkpoint leaves must contain only finite values")
        # Match Equinox ``Linear`` storage: (out_features, in_features).
        if weight.shape != (out_size, in_size) or bias.shape != (out_size,):
            raise CheckpointError(
                f"layer {layer_index} has shapes {weight.shape}/{bias.shape}; "
                f"expected {(out_size, in_size)}/{(out_size,)}"
            )


def _stage_immutable_match(
    loaded_stage: Mapping[str, Any], cfg_stage: Mapping[str, Any]
) -> bool:
    arch = str(loaded_stage.get("arch"))
    if arch != str(cfg_stage.get("arch")):
        return False
    if arch == "tapered_cosine_rf_tanh":
        int_keys = ("n_core", "n_outer", "m_full", "m_max")
        float_keys = ("omega", "core_max")
        if str(loaded_stage.get("radial_basis", "legacy")) != str(
            cfg_stage.get("radial_basis", "legacy")
        ):
            return False
    elif arch == "rf_tanh_2d":
        int_keys = ("width",)
        float_keys = ("omega", "omega_ang", "core_max")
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


def _validate_multistage_array_shapes(
    arrays: list[np.ndarray], accepted_stages: Any
) -> None:
    if not isinstance(accepted_stages, list):
        raise CheckpointError("metadata must define architecture.accepted_stages")
    expected_count = 2 * len(accepted_stages)
    if len(arrays) != expected_count:
        raise CheckpointError(
            f"checkpoint has {len(arrays)} leaves; expected {expected_count}"
        )
    for index, meta_stage in enumerate(accepted_stages):
        if not isinstance(meta_stage, Mapping):
            raise CheckpointError(f"accepted_stages[{index}] must be a mapping")
        try:
            eps = float(meta_stage["eps"])
            omega = float(meta_stage["omega"])
            core_max = float(meta_stage["core_max"])
            expected_w = model.readout_param_size(meta_stage)
            expected_theta = model.trunk_param_size(meta_stage)
        except (KeyError, TypeError, ValueError) as error:
            raise CheckpointError(
                f"invalid multistage metadata at stage {index}: {error}"
            ) from error
        if (
            not math.isfinite(eps)
            or eps <= 0.0
            or not math.isfinite(omega)
            or omega <= 0.0
            or not math.isfinite(core_max)
            or not 0.0 < core_max <= 1.0
        ):
            raise CheckpointError(f"invalid eps/omega/core_max at stage {index}")
        if str(meta_stage["arch"]) == "tapered_cosine_rf_tanh":
            radial_basis = str(meta_stage.get("radial_basis", "legacy"))
            if radial_basis not in config.RADIAL_BASIS_MODES:
                raise CheckpointError(f"invalid radial_basis at stage {index}")
        if str(meta_stage["arch"]) == "rf_tanh_2d":
            omega_ang = float(meta_stage.get("omega_ang", -1.0))
            if not math.isfinite(omega_ang) or omega_ang <= 0.0:
                raise CheckpointError(f"invalid omega_ang at stage {index}")

        weights = arrays[2 * index]
        theta = arrays[2 * index + 1]
        if weights.dtype != np.float64 or theta.dtype != np.float64:
            raise CheckpointError("checkpoint leaves must have dtype float64")
        if not np.all(np.isfinite(weights)) or not np.all(np.isfinite(theta)):
            raise CheckpointError("checkpoint leaves must contain only finite values")
        if weights.shape != (expected_w,) or theta.shape != (expected_theta,):
            raise CheckpointError(
                f"stage {index} has shapes {weights.shape}/{theta.shape}; "
                f"expected {(expected_w,)}/{(expected_theta,)}"
            )


def _multistage_parameter_arrays(
    params: Any, accepted_stages: Any
) -> list[np.ndarray]:
    if not model.is_multistage_params(params):
        raise CheckpointError("multistage checkpoint requires multistage params")
    stages = params.get("stages")
    if not isinstance(stages, (list, tuple)) or not isinstance(accepted_stages, list):
        raise CheckpointError("multistage checkpoint requires a list of stages")
    if len(stages) != len(accepted_stages):
        raise CheckpointError(
            f"params has {len(stages)} stages; metadata declares {len(accepted_stages)}"
        )
    arrays: list[np.ndarray] = []
    for index, (stage, meta_stage) in enumerate(zip(stages, accepted_stages)):
        if not isinstance(stage, Mapping) or not isinstance(meta_stage, Mapping):
            raise CheckpointError(f"stage {index} must be a mapping")
        if not _stage_immutable_match(stage, meta_stage):
            raise CheckpointError(f"stage {index} descriptor mismatch with metadata")
        weights = np.asarray(stage["W"])
        theta = np.asarray(stage["theta"])
        arrays.extend((weights, theta))
    _validate_multistage_array_shapes(arrays, accepted_stages)
    return arrays


def save_checkpoint(
    path: str | Path,
    params: Any,
    metadata: Mapping[str, Any],
) -> Path:
    """Atomically save model parameters and UTF-8 JSON metadata to ``.npz``."""

    destination = Path(path)
    if destination.suffix != ".npz":
        raise CheckpointError("checkpoint paths must end in .npz")
    destination.parent.mkdir(parents=True, exist_ok=True)
    metadata_dict = deepcopy(dict(metadata))
    schema_version = metadata_dict.get("schema_version")
    if schema_version == SCHEMA_VERSION:
        arrays = _parameter_arrays(params)
        layers = metadata_dict.get("architecture", {}).get("layers")
        if not isinstance(layers, list):
            raise CheckpointError("metadata must define architecture.layers")
        _validate_array_shapes(arrays, layers)
    elif schema_version == MULTISTAGE_SCHEMA_VERSION:
        accepted_stages = metadata_dict.get("architecture", {}).get("accepted_stages")
        arrays = _multistage_parameter_arrays(params, accepted_stages)
    else:
        raise CheckpointError(
            f"metadata schema_version must be {SCHEMA_VERSION} or {MULTISTAGE_SCHEMA_VERSION}"
        )

    payload: dict[str, np.ndarray] = {
        f"leaf_{index:03d}": array for index, array in enumerate(arrays)
    }
    encoded_metadata = json.dumps(
        metadata_dict,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    payload["metadata_json"] = np.frombuffer(encoded_metadata, dtype=np.uint8)

    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as temporary:
            temporary_name = temporary.name
            np.savez(temporary, **payload)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_name, destination)
    finally:
        if temporary_name is not None and os.path.exists(temporary_name):
            os.unlink(temporary_name)
    return destination


def load_checkpoint(
    path: str | Path,
) -> tuple[Any, dict[str, Any]]:
    """Load and structurally validate a publication checkpoint."""

    checkpoint_path = Path(path)
    if checkpoint_path.suffix != ".npz":
        raise CheckpointError("only publication .npz checkpoints are supported")
    try:
        with np.load(checkpoint_path, allow_pickle=False) as archive:
            names = set(archive.files)
            if "metadata_json" not in names:
                raise CheckpointError("checkpoint is missing metadata_json")
            metadata_array = archive["metadata_json"]
            if metadata_array.dtype != np.uint8 or metadata_array.ndim != 1:
                raise CheckpointError(
                    "metadata_json must be a one-dimensional uint8 array"
                )
            try:
                metadata = json.loads(metadata_array.tobytes().decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise CheckpointError(f"invalid metadata_json: {error}") from error
            leaf_names = sorted(name for name in names if name.startswith("leaf_"))
            expected_names = [f"leaf_{index:03d}" for index in range(len(leaf_names))]
            if leaf_names != expected_names or names != set(leaf_names) | {
                "metadata_json"
            }:
                raise CheckpointError(
                    "checkpoint leaf names are not contiguous or are unknown"
                )
            arrays = [np.array(archive[name], copy=True) for name in leaf_names]
    except (OSError, ValueError) as error:
        if isinstance(error, CheckpointError):
            raise
        raise CheckpointError(f"could not load {checkpoint_path}: {error}") from error

    if not isinstance(metadata, dict):
        raise CheckpointError("checkpoint metadata must be a JSON object")
    schema_version = metadata.get("schema_version")
    architecture = metadata.get("architecture")
    if not isinstance(architecture, dict):
        raise CheckpointError("checkpoint metadata is missing architecture")

    if schema_version == SCHEMA_VERSION:
        layers = architecture.get("layers")
        if not isinstance(layers, list):
            raise CheckpointError("checkpoint metadata is missing architecture.layers")
        _validate_array_shapes(arrays, layers)
        params: Any = [
            {"W": arrays[index], "b": arrays[index + 1]}
            for index in range(0, len(arrays), 2)
        ]
        return params, metadata

    if schema_version == MULTISTAGE_SCHEMA_VERSION:
        accepted_stages = architecture.get("accepted_stages")
        _validate_multistage_array_shapes(arrays, accepted_stages)
        stages = []
        for index, meta_stage in enumerate(accepted_stages):
            stage_entry = _serialize_stage_descriptor(meta_stage)
            stage_entry["W"] = arrays[2 * index]
            stage_entry["theta"] = arrays[2 * index + 1]
            stages.append(stage_entry)
        return {"kind": "multistage", "stages": stages}, metadata

    raise CheckpointError(
        f"checkpoint schema_version must be {SCHEMA_VERSION} or {MULTISTAGE_SCHEMA_VERSION}"
    )


def validate_resume(
    metadata: Mapping[str, Any], solver_config: config.SolverConfig
) -> None:
    """Reject changes to immutable numerical/model state on continuation."""

    expected = config.immutable_metadata(solver_config)
    if not solver_config.is_multistage:
        if metadata.get("schema_version") != SCHEMA_VERSION:
            raise CheckpointError(
                "single-stage config cannot load a multistage checkpoint"
            )
        mismatches = [
            field for field in IMMUTABLE_FIELDS if metadata.get(field) != expected[field]
        ]
        if mismatches:
            raise CheckpointError(
                "checkpoint is incompatible with the supplied config; immutable fields differ: "
                + ", ".join(mismatches)
            )
        return

    if metadata.get("schema_version") != MULTISTAGE_SCHEMA_VERSION:
        raise CheckpointError(
            "multistage config requires a schema_version 2 multistage checkpoint"
        )
    mismatches = [
        field
        for field in COMMON_IMMUTABLE_FIELDS
        if metadata.get(field) != expected[field]
    ]
    if mismatches:
        raise CheckpointError(
            "checkpoint is incompatible with the supplied config; immutable fields differ: "
            + ", ".join(mismatches)
        )
    loaded_arch = metadata.get("architecture")
    expected_arch = expected["architecture"]
    if (
        not isinstance(loaded_arch, Mapping)
        or loaded_arch.get("kind") != "multistage"
        or loaded_arch.get("activation") != expected_arch["activation"]
    ):
        raise CheckpointError(
            "checkpoint is incompatible with the supplied config; immutable fields differ: architecture"
        )
    loaded_stages = loaded_arch.get("accepted_stages")
    config_stages = expected_arch["stages"]
    if not isinstance(loaded_stages, list) or len(loaded_stages) > len(config_stages):
        raise CheckpointError(
            "checkpoint stage count exceeds the supplied multistage configuration"
        )
    for index, (loaded_stage, cfg_stage) in enumerate(
        zip(loaded_stages, config_stages)
    ):
        if not isinstance(loaded_stage, Mapping) or not _stage_immutable_match(
            loaded_stage, cfg_stage
        ):
            raise CheckpointError(
                f"checkpoint stage {index} does not match the supplied multistage configuration"
            )
