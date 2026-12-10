"""Atomic float64 checkpoints, physical coefficient export, and resume checks."""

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

_STAGE_IMMUTABLE_KEYS = (
    "arch",
    "ball_n_rad",
    "ball_l_max",
    "ext_n_rad_inner",
    "ext_n_rad_outer",
    "ext_l_full",
    "ext_l_max",
    "m_phi_max",
    "cusp_enrichment",
    "cusp_kind",
    "cusp_l_max",
    "cusp_n_max",
    "cusp_n_rad",
    "ext_tail_feature",
    "ext_mp_n_rad",
    "ext_mp_l_max",
)


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_bytes(metadata: Mapping[str, Any]) -> bytes:
    return json.dumps(
        metadata,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _normalized(value: Any) -> Any:
    return json.loads(json.dumps(value, sort_keys=True))


def _serialize_stage_descriptor(stage: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "arch": str(stage["arch"]),
        "optimizer": str(stage.get("optimizer", "varpro")),
        "ball_n_rad": int(stage["ball_n_rad"]),
        "ball_l_max": int(stage["ball_l_max"]),
        "ext_n_rad_inner": int(stage["ext_n_rad_inner"]),
        "ext_n_rad_outer": int(stage["ext_n_rad_outer"]),
        "ext_l_full": int(stage["ext_l_full"]),
        "ext_l_max": int(stage["ext_l_max"]),
        "m_phi_max": int(stage["m_phi_max"]),
        "cusp_enrichment": bool(stage["cusp_enrichment"]),
        "cusp_kind": str(stage.get("cusp_kind", "polynomial")),
        "cusp_l_max": int(stage["cusp_l_max"]),
        "cusp_n_max": int(stage["cusp_n_max"]),
        "cusp_n_rad": int(stage.get("cusp_n_rad", 0)),
        "ext_tail_feature": bool(stage["ext_tail_feature"]),
        "ext_mp_n_rad": int(stage.get("ext_mp_n_rad", 0)),
        "ext_mp_l_max": int(stage.get("ext_mp_l_max", 0)),
        "ball_Nxx0": int(stage["ball_Nxx0"]),
        "ball_Nxx1": int(stage["ball_Nxx1"]),
        "ext_Nxx0": int(stage["ext_Nxx0"]),
        "ext_Nxx1": int(stage["ext_Nxx1"]),
        "Nxx2": int(stage["Nxx2"]),
        "v_cycles": int(stage.get("v_cycles", 1)),
        "even_polish_sweeps": int(stage.get("even_polish_sweeps", 0)),
        "max_stage_amplitude": float(stage.get("max_stage_amplitude", 10.0)),
        "svd_rel_cutoff": float(stage.get("svd_rel_cutoff", 1.0e-14)),
    }


def _stage_basis_match(
    loaded_stage: Mapping[str, Any], cfg_stage: Mapping[str, Any]
) -> bool:
    for key in _STAGE_IMMUTABLE_KEYS:
        if loaded_stage.get(key) != cfg_stage.get(key):
            return False
    return True


def _validate_stage_leaves(
    leaves: Sequence[np.ndarray], accepted_stages: Any
) -> None:
    if not isinstance(accepted_stages, list):
        raise ValueError("checkpoint metadata must define architecture.accepted_stages")
    if len(leaves) != len(accepted_stages):
        raise ValueError(
            f"checkpoint has {len(leaves)} stage leaves; expected {len(accepted_stages)}"
        )
    for index, meta_stage in enumerate(accepted_stages):
        if not isinstance(meta_stage, Mapping):
            raise ValueError(f"accepted_stages[{index}] must be a mapping")
        expected_w = model.stage_param_size(meta_stage)
        arr = np.asarray(leaves[index])
        if arr.dtype != np.float64:
            raise ValueError(
                f"leaf_{index:03d} has dtype {arr.dtype}; checkpoints require float64"
            )
        if arr.shape != (expected_w,):
            raise ValueError(
                f"stage {index} leaf shape {arr.shape} != expected {(expected_w,)}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"stage {index} leaf contains non-finite values")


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


def build_metadata(
    run: config.RunConfig,
    *,
    stage: str,
    step: int,
    parent_sha256: str | None,
    accepted_stages: Sequence[Mapping[str, Any]],
    diagnostics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build schema-version-1 checkpoint metadata for ``punctures_3d_multipatch``."""

    cfg_dict = run.to_dict()
    cfg_dict["architecture"]["accepted_stages"] = [
        _serialize_stage_descriptor(item) for item in accepted_stages
    ]
    metadata: dict[str, Any] = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "solver": "punctures_3d_multipatch",
        "coeff_layout_version": model.COEFF_LAYOUT_VERSION,
        "harmonic_convention": model.HARMONIC_CONVENTION,
        "units": "code_units_raw_bowen_york",
        "config_sha256": sha256(run.source_path) if run.source_path is not None else "",
        **cfg_dict,
        "stage": str(stage),
        "step": int(step),
        "parent_checkpoint_sha256": parent_sha256,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    if diagnostics is not None:
        metadata["diagnostics"] = deepcopy(dict(diagnostics))
    return metadata


def save(
    path: str | Path,
    params: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> str:
    """Atomically write un-equilibrated physical float64 stage arrays and ``metadata_json``."""

    destination = Path(path).expanduser().resolve()
    if destination.suffix != ".npz":
        raise ValueError("checkpoint path must end in .npz")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if metadata.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(f"metadata schema_version must be {CHECKPOINT_SCHEMA_VERSION}")
    if params.get("kind") != "multipatch" or not isinstance(params.get("stages"), (list, tuple)):
        raise ValueError("save requires multipatch params dict with 'stages'")

    stages = params["stages"]
    accepted_stages = metadata.get("architecture", {}).get("accepted_stages")
    if not isinstance(accepted_stages, list) or len(stages) != len(accepted_stages):
        raise ValueError("params stage count does not match metadata accepted_stages")

    leaves: list[np.ndarray] = []
    for index, (st_entry, meta_stage) in enumerate(zip(stages, accepted_stages)):
        if not _stage_basis_match(st_entry["spec"], meta_stage):
            raise ValueError(f"stage {index} spec mismatch with metadata")
        leaves.append(np.asarray(st_entry["W"], dtype=np.float64))
    _validate_stage_leaves(leaves, accepted_stages)

    arrays: dict[str, np.ndarray] = {
        f"leaf_{index:03d}": arr for index, arr in enumerate(leaves)
    }
    arrays["metadata_json"] = np.frombuffer(_json_bytes(metadata), dtype=np.uint8)
    return _atomic_write_npz(destination, arrays)


def load(path: str | Path) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Load and structurally validate a ``punctures_3d_multipatch`` checkpoint."""

    source = Path(path).expanduser().resolve()
    with np.load(source, allow_pickle=False) as archive:
        if "metadata_json" not in archive.files:
            raise ValueError(f"{source} is missing metadata_json")
        meta_arr = np.asarray(archive["metadata_json"])
        if meta_arr.dtype != np.uint8 or meta_arr.ndim != 1:
            raise ValueError("metadata_json must be a 1D uint8 array")
        try:
            metadata = json.loads(meta_arr.tobytes().decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid checkpoint metadata_json: {exc}") from exc

        leaf_names = sorted(name for name in archive.files if name.startswith("leaf_"))
        expected_names = [f"leaf_{index:03d}" for index in range(len(leaf_names))]
        if leaf_names != expected_names:
            raise ValueError("checkpoint leaves must be contiguous leaf_000, leaf_001, ...")
        unexpected = sorted(set(archive.files) - set(leaf_names) - {"metadata_json"})
        if unexpected:
            raise ValueError(f"checkpoint contains unsupported arrays: {', '.join(unexpected)}")
        leaves = [np.array(archive[name], copy=True) for name in leaf_names]

    if not isinstance(metadata, dict):
        raise ValueError("checkpoint metadata_json must decode to a JSON object")
    if metadata.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(f"checkpoint schema_version must be {CHECKPOINT_SCHEMA_VERSION}")
    if metadata.get("solver") != "punctures_3d_multipatch":
        raise ValueError(
            f"checkpoint solver {metadata.get('solver')!r} != 'punctures_3d_multipatch'"
        )
    accepted_stages = metadata.get("architecture", {}).get("accepted_stages")
    _validate_stage_leaves(leaves, accepted_stages)

    stages = [
        {"spec": _serialize_stage_descriptor(meta_stage), "W": leaves[idx]}
        for idx, meta_stage in enumerate(accepted_stages)
    ]
    return {"kind": "multipatch", "stages": stages}, metadata, sha256(source)


def validate_resume(run: config.RunConfig, metadata: Mapping[str, Any]) -> None:
    """Reject changes to immutable scientific/model/boundary identity on resume."""

    expected = run.to_dict()
    mismatches: list[str] = []
    for field in ("dtype", "geometry", "physics", "ansatz"):
        if _normalized(metadata.get(field)) != _normalized(expected[field]):
            mismatches.append(field)

    loaded_loss = metadata.get("loss")
    if not isinstance(loaded_loss, Mapping) or (
        loaded_loss.get("interior_residual") != expected["loss"]["interior_residual"]
        or loaded_loss.get("outer_robin_mode") != expected["loss"]["outer_robin_mode"]
    ):
        mismatches.append("loss.outer_robin_mode")

    if metadata.get("harmonic_convention") != model.HARMONIC_CONVENTION:
        mismatches.append("harmonic_convention")

    if mismatches:
        raise ValueError(
            "resume checkpoint is incompatible in immutable fields: "
            + ", ".join(mismatches)
        )

    loaded_arch = metadata.get("architecture")
    if not isinstance(loaded_arch, Mapping) or loaded_arch.get("kind") != "multistage":
        raise ValueError("resume checkpoint is incompatible in immutable fields: architecture")
    loaded_stages = loaded_arch.get("accepted_stages")
    cfg_stages = expected["architecture"]["stages"]
    if not isinstance(loaded_stages, list) or len(loaded_stages) > len(cfg_stages):
        raise ValueError(
            "checkpoint stage count exceeds the supplied multistage configuration"
        )
    for index, (loaded_stage, cfg_stage) in enumerate(zip(loaded_stages, cfg_stages)):
        if not isinstance(loaded_stage, Mapping) or not _stage_basis_match(
            loaded_stage, cfg_stage
        ):
            raise ValueError(
                f"checkpoint stage {index} basis specification differs from configuration"
            )


def load_for_run(
    run: config.RunConfig, path: str | Path
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Load and validate a ``punctures_3d_multipatch`` checkpoint against ``run``."""

    params, metadata, digest = load(path)
    validate_resume(run, metadata)
    return params, metadata, digest


def export_physical_coefficients(
    params: Mapping[str, Any], run: config.RunConfig
) -> dict[str, Any]:
    """Export versioned, un-equilibrated physical basis coefficients for operator pipelines."""

    stages_out: list[dict[str, Any]] = []
    for stage_idx, stage in enumerate(params["stages"]):
        spec = _serialize_stage_descriptor(stage["spec"])
        w_vec = np.asarray(stage["W"], dtype=np.float64)
        channels: list[dict[str, Any]] = []
        for m, trig, start, stop in model.stage_channel_slices(spec):
            w_ch = w_vec[start:stop]
            blocks = model.mode_patch_descriptors(spec, m)
            block_entries: list[dict[str, Any]] = []
            for blk in blocks:
                entry = {
                    "patch": blk["patch"],
                    "l": int(blk["l"]),
                    "kind": blk["kind"],
                    "start": int(blk["start"]),
                    "stop": int(blk["stop"]),
                    "coeffs": w_ch[blk["start"] : blk["stop"]].copy(),
                }
                if "n_rad" in blk:
                    entry["n_rad"] = int(blk["n_rad"])
                if "powers" in blk:
                    entry["powers"] = tuple(int(p) for p in blk["powers"])
                block_entries.append(entry)
            channels.append(
                {
                    "m": int(m),
                    "trig": str(trig),
                    "start": int(start),
                    "stop": int(stop),
                    "blocks": block_entries,
                }
            )
        stages_out.append(
            {
                "stage_index": stage_idx,
                "spec": spec,
                "channels": channels,
            }
        )
    return {
        "coeff_layout_version": model.COEFF_LAYOUT_VERSION,
        "harmonic_convention": model.HARMONIC_CONVENTION,
        "units": "code_units_raw_bowen_york",
        "geometry": run.geometry.to_dict(),
        "physics": run.physics.to_dict(),
        "stages": stages_out,
    }


def reconstruct_params_from_export(exported: Mapping[str, Any]) -> dict[str, Any]:
    """Reconstruct ``params`` strictly from an exported physical-coefficient dictionary."""

    if exported.get("coeff_layout_version") != model.COEFF_LAYOUT_VERSION:
        raise ValueError("unsupported coeff_layout_version")
    if exported.get("harmonic_convention") != model.HARMONIC_CONVENTION:
        raise ValueError("unsupported harmonic_convention")
    stages: list[dict[str, Any]] = []
    for st in exported["stages"]:
        spec = _serialize_stage_descriptor(st["spec"])
        w_vec = np.zeros(model.stage_param_size(spec), dtype=np.float64)
        for ch in st["channels"]:
            ch_start = int(ch["start"])
            for blk in ch["blocks"]:
                b0 = ch_start + int(blk["start"])
                b1 = ch_start + int(blk["stop"])
                w_vec[b0:b1] = np.asarray(blk["coeffs"], dtype=np.float64)
        stages.append({"spec": spec, "W": w_vec})
    return {"kind": "multipatch", "stages": stages}
