"""TOML configuration schema and strict validation for ``punctures_3d_multipatch``."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path
import tomllib
from typing import Any, Mapping

SCHEMA_VERSION = 1
SUPPORTED_COORDINATE_SYSTEM = "MultiPatchSinhSpherical"
SUPPORTED_PHYSICS_MODEL = "bowen_york_two_punctures_z_axis"
SUPPORTED_RESIDUAL = "divergence_form_regularized_j_times_r_h"
SUPPORTED_ANSATZ = "smooth_inverse_radius"
SUPPORTED_SAMPLING = "cell_centered"
SUPPORTED_OUTER_ROBIN_MODES = ("monopole_first_order", "multipole_consistent")
SUPPORTED_STAGE_ARCHS = ("multipatch_legendre_ylm",)
SUPPORTED_STAGE_OPTIMIZERS = ("varpro",)
SUPPORTED_CUSP_KINDS = ("polynomial", "spectral")
RETIRED_TRANSVERSE_SEPARATION_NAME = "x" + "Punc"


def enable_jax_x64() -> None:
    """Enable float64 precision in JAX before array creation."""

    import jax

    jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class Geometry:
    """Explicit all-spherical 3-patch geometry (``zPunc`` lives in ``Physics``)."""

    coordinate_system: str
    AMAX: float
    sinhw_ext: float
    R0_ext: float
    r_in_0: float
    R1_0: float
    R2_0: float
    sinhw_0: float
    R0_0: float
    r_in_1: float
    R1_1: float
    R2_1: float
    sinhw_1: float
    R0_1: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "coordinate_system": self.coordinate_system,
            "AMAX": self.AMAX,
            "sinhw_ext": self.sinhw_ext,
            "R0_ext": self.R0_ext,
            "r_in_0": self.r_in_0,
            "R1_0": self.R1_0,
            "R2_0": self.R2_0,
            "sinhw_0": self.sinhw_0,
            "R0_0": self.R0_0,
            "r_in_1": self.r_in_1,
            "R1_1": self.R1_1,
            "R2_1": self.R2_1,
            "sinhw_1": self.sinhw_1,
            "R0_1": self.R0_1,
        }


@dataclass(frozen=True)
class Physics:
    """Pinned z-axis Bowen--York two-puncture parameters (single source for ``zPunc``)."""

    model: str
    residual: str
    bare_mass_0: float
    bare_mass_1: float
    zPunc: float
    P0_x: float
    P0_y: float
    P0_z: float
    P1_x: float
    P1_y: float
    P1_z: float
    S0_x: float
    S0_y: float
    S0_z: float
    S1_x: float
    S1_y: float
    S1_z: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "residual": self.residual,
            **source_parameter_dict(self),
        }


@dataclass(frozen=True)
class Ansatz:
    output_transform: str

    def to_dict(self) -> dict[str, Any]:
        return {"output_transform": self.output_transform}


@dataclass(frozen=True)
class LossConfig:
    interior_residual: str
    outer_robin_mode: str
    outer_robin_weight: float
    q_transition_r_start: float
    q_transition_r_end: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "interior_residual": self.interior_residual,
            "outer_robin_mode": self.outer_robin_mode,
            "outer_robin_weight": self.outer_robin_weight,
            "q_transition_r_start": self.q_transition_r_start,
            "q_transition_r_end": self.q_transition_r_end,
        }


@dataclass(frozen=True)
class StageSpec:
    """Configuration for one additive 3-patch multi-stage refinement."""

    arch: str
    optimizer: str
    ball_n_rad: int
    ball_l_max: int
    ext_n_rad_inner: int
    ext_n_rad_outer: int
    ext_l_full: int
    ext_l_max: int
    m_phi_max: int
    cusp_enrichment: bool
    cusp_kind: str
    cusp_l_max: int
    cusp_n_max: int
    cusp_n_rad: int
    ext_tail_feature: bool
    ext_mp_n_rad: int
    ext_mp_l_max: int
    ball_Nxx0: int
    ball_Nxx1: int
    ext_Nxx0: int
    ext_Nxx1: int
    Nxx2: int
    v_cycles: int
    even_polish_sweeps: int
    max_stage_amplitude: float
    svd_rel_cutoff: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "arch": self.arch,
            "optimizer": self.optimizer,
            "ball_n_rad": self.ball_n_rad,
            "ball_l_max": self.ball_l_max,
            "ext_n_rad_inner": self.ext_n_rad_inner,
            "ext_n_rad_outer": self.ext_n_rad_outer,
            "ext_l_full": self.ext_l_full,
            "ext_l_max": self.ext_l_max,
            "m_phi_max": self.m_phi_max,
            "cusp_enrichment": self.cusp_enrichment,
            "cusp_kind": self.cusp_kind,
            "cusp_l_max": self.cusp_l_max,
            "cusp_n_max": self.cusp_n_max,
            "cusp_n_rad": self.cusp_n_rad,
            "ext_tail_feature": self.ext_tail_feature,
            "ext_mp_n_rad": self.ext_mp_n_rad,
            "ext_mp_l_max": self.ext_mp_l_max,
            "ball_Nxx0": self.ball_Nxx0,
            "ball_Nxx1": self.ball_Nxx1,
            "ext_Nxx0": self.ext_Nxx0,
            "ext_Nxx1": self.ext_Nxx1,
            "Nxx2": self.Nxx2,
            "v_cycles": self.v_cycles,
            "even_polish_sweeps": self.even_polish_sweeps,
            "max_stage_amplitude": self.max_stage_amplitude,
            "svd_rel_cutoff": self.svd_rel_cutoff,
        }


@dataclass(frozen=True)
class Architecture:
    kind: str
    stages: tuple[StageSpec, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "stages": [stage.to_dict() for stage in self.stages],
        }


@dataclass(frozen=True)
class Collocation:
    sampling: str
    Nxx0: int
    Nxx1: int
    Nxx2: int
    audit_ball_Nxx0: int
    audit_ball_Nxx1: int
    audit_ext_Nxx0: int
    audit_ext_Nxx1: int
    audit_Nxx2: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "sampling": self.sampling,
            "Nxx0": self.Nxx0,
            "Nxx1": self.Nxx1,
            "Nxx2": self.Nxx2,
            "audit_ball_Nxx0": self.audit_ball_Nxx0,
            "audit_ball_Nxx1": self.audit_ball_Nxx1,
            "audit_ext_Nxx0": self.audit_ext_Nxx0,
            "audit_ext_Nxx1": self.audit_ext_Nxx1,
            "audit_Nxx2": self.audit_Nxx2,
        }


@dataclass(frozen=True)
class Training:
    seed: int
    anti_alias_guard: bool
    save_stage_checkpoints: bool
    qr_chunk_rows: int
    ssbroyden_rtol: float
    ssbroyden_atol: float
    log_every: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "anti_alias_guard": self.anti_alias_guard,
            "save_stage_checkpoints": self.save_stage_checkpoints,
            "qr_chunk_rows": self.qr_chunk_rows,
            "ssbroyden_rtol": self.ssbroyden_rtol,
            "ssbroyden_atol": self.ssbroyden_atol,
            "log_every": self.log_every,
        }


@dataclass(frozen=True)
class RunConfig:
    """Validated complete configuration for ``punctures_3d_multipatch``."""

    schema_version: int
    name: str
    dtype: str
    geometry: Geometry
    physics: Physics
    ansatz: Ansatz
    loss: LossConfig
    architecture: Architecture
    collocation: Collocation
    training: Training
    source_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "dtype": self.dtype,
            "geometry": self.geometry.to_dict(),
            "physics": self.physics.to_dict(),
            "ansatz": self.ansatz.to_dict(),
            "loss": self.loss.to_dict(),
            "architecture": self.architecture.to_dict(),
            "collocation": self.collocation.to_dict(),
            "training": self.training.to_dict(),
        }


def source_parameter_dict(physics: Physics) -> dict[str, float]:
    """Return the 15 canonical raw Bowen--York physical parameters."""

    return {
        "bare_mass_0": float(physics.bare_mass_0),
        "bare_mass_1": float(physics.bare_mass_1),
        "zPunc": float(physics.zPunc),
        "P0_x": float(physics.P0_x),
        "P0_y": float(physics.P0_y),
        "P0_z": float(physics.P0_z),
        "P1_x": float(physics.P1_x),
        "P1_y": float(physics.P1_y),
        "P1_z": float(physics.P1_z),
        "S0_x": float(physics.S0_x),
        "S0_y": float(physics.S0_y),
        "S0_z": float(physics.S0_z),
        "S1_x": float(physics.S1_x),
        "S1_y": float(physics.S1_y),
        "S1_z": float(physics.S1_z),
    }


def _require_mapping(doc: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    val = doc.get(key)
    if not isinstance(val, Mapping):
        raise ValueError(f"TOML requires a [{key}] table")
    return val


def _require_float(table: Mapping[str, Any], key: str, section: str) -> float:
    if key not in table:
        raise ValueError(f"{section}.{key} is required")
    val = table[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{section}.{key} must be numeric")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{section}.{key} must be finite")
    return fval


def _require_int(table: Mapping[str, Any], key: str, section: str) -> int:
    if key not in table:
        raise ValueError(f"{section}.{key} is required")
    val = table[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{section}.{key} must be an integer")
    return int(val)


def _require_bool(table: Mapping[str, Any], key: str, section: str) -> bool:
    if key not in table:
        raise ValueError(f"{section}.{key} is required")
    val = table[key]
    if not isinstance(val, bool):
        raise ValueError(f"{section}.{key} must be a boolean")
    return bool(val)


def _check_keys(
    table: Mapping[str, Any],
    section: str,
    required: set[str],
    optional: set[str] | None = None,
) -> None:
    allowed = required | (optional or set())
    missing = required - set(table)
    unknown = set(table) - allowed
    if missing or unknown:
        raise ValueError(
            f"[{section}] keys mismatch: missing={sorted(missing)}, "
            f"unknown={sorted(unknown)}"
        )


def _parse_stage(raw: Mapping[str, Any], index: int) -> StageSpec:
    sec = f"architecture.stages[{index}]"
    required = {
        "arch",
        "optimizer",
        "ball_n_rad",
        "ball_l_max",
        "ext_n_rad_inner",
        "ext_n_rad_outer",
        "ext_l_full",
        "ext_l_max",
        "m_phi_max",
        "cusp_enrichment",
        "ball_Nxx0",
        "ball_Nxx1",
        "ext_Nxx0",
        "ext_Nxx1",
        "Nxx2",
        "v_cycles",
    }
    optional = {
        "cusp_kind",
        "cusp_l_max",
        "cusp_n_max",
        "cusp_n_rad",
        "ext_tail_feature",
        "ext_mp_n_rad",
        "ext_mp_l_max",
        "even_polish_sweeps",
        "max_stage_amplitude",
        "svd_rel_cutoff",
    }
    _check_keys(raw, sec, required, optional)

    arch = str(raw["arch"])
    if arch not in SUPPORTED_STAGE_ARCHS:
        raise ValueError(f"{sec}.arch must be one of {SUPPORTED_STAGE_ARCHS}")
    optimizer = str(raw["optimizer"])
    if optimizer not in SUPPORTED_STAGE_OPTIMIZERS:
        raise ValueError(f"{sec}.optimizer must be one of {SUPPORTED_STAGE_OPTIMIZERS}")

    ball_n_rad = _require_int(raw, "ball_n_rad", sec)
    ball_l_max = _require_int(raw, "ball_l_max", sec)
    ext_n_rad_inner = _require_int(raw, "ext_n_rad_inner", sec)
    ext_n_rad_outer = _require_int(raw, "ext_n_rad_outer", sec)
    ext_l_full = _require_int(raw, "ext_l_full", sec)
    ext_l_max = _require_int(raw, "ext_l_max", sec)
    m_phi_max = _require_int(raw, "m_phi_max", sec)
    cusp_enrichment = _require_bool(raw, "cusp_enrichment", sec)
    cusp_kind = str(raw["cusp_kind"]) if "cusp_kind" in raw else "spectral"
    if cusp_kind not in SUPPORTED_CUSP_KINDS:
        raise ValueError(f"{sec}.cusp_kind must be one of {SUPPORTED_CUSP_KINDS}")
    cusp_l_max = (
        _require_int(raw, "cusp_l_max", sec) if "cusp_l_max" in raw else 4
    )
    cusp_n_max = (
        _require_int(raw, "cusp_n_max", sec) if "cusp_n_max" in raw else 5
    )
    cusp_n_rad = (
        _require_int(raw, "cusp_n_rad", sec) if "cusp_n_rad" in raw else 8
    )
    ext_tail_feature = (
        _require_bool(raw, "ext_tail_feature", sec)
        if "ext_tail_feature" in raw
        else True
    )
    ext_mp_n_rad = (
        _require_int(raw, "ext_mp_n_rad", sec) if "ext_mp_n_rad" in raw else 0
    )
    ext_mp_l_max = (
        _require_int(raw, "ext_mp_l_max", sec) if "ext_mp_l_max" in raw else 0
    )
    ball_Nxx0 = _require_int(raw, "ball_Nxx0", sec)
    ball_Nxx1 = _require_int(raw, "ball_Nxx1", sec)
    ext_Nxx0 = _require_int(raw, "ext_Nxx0", sec)
    ext_Nxx1 = _require_int(raw, "ext_Nxx1", sec)
    Nxx2 = _require_int(raw, "Nxx2", sec)
    v_cycles = _require_int(raw, "v_cycles", sec)
    even_polish_sweeps = (
        _require_int(raw, "even_polish_sweeps", sec)
        if "even_polish_sweeps" in raw
        else 0
    )
    max_stage_amplitude = (
        _require_float(raw, "max_stage_amplitude", sec)
        if "max_stage_amplitude" in raw
        else 10.0
    )
    svd_rel_cutoff = (
        _require_float(raw, "svd_rel_cutoff", sec)
        if "svd_rel_cutoff" in raw
        else 1.0e-14
    )

    if ball_n_rad < 1 or ext_n_rad_inner < 1 or ext_n_rad_outer < 1:
        raise ValueError(f"{sec}: radial counts must be >= 1")
    if ext_n_rad_outer > ext_n_rad_inner:
        raise ValueError(
            f"{sec}: ext_n_rad_outer ({ext_n_rad_outer}) must be <= ext_n_rad_inner ({ext_n_rad_inner})"
        )
    if ball_l_max < 0 or ext_l_full < 0 or ext_l_max < ext_l_full:
        raise ValueError(f"{sec}: require 0 <= ext_l_full <= ext_l_max and ball_l_max >= 0")
    if m_phi_max < 0 or m_phi_max > min(ball_l_max, ext_l_max):
        raise ValueError(
            f"{sec}: require 0 <= m_phi_max <= min(ball_l_max, ext_l_max)"
        )
    if cusp_enrichment:
        if cusp_l_max < 0 or cusp_l_max > ball_l_max:
            raise ValueError(f"{sec}: cusp_l_max must satisfy 0 <= cusp_l_max <= ball_l_max")
        if cusp_kind == "polynomial" and cusp_n_max < 3:
            raise ValueError(f"{sec}: cusp_n_max must be >= 3 for polynomial cusp_enrichment")
        if cusp_kind == "spectral" and cusp_n_rad < 1:
            raise ValueError(f"{sec}: cusp_n_rad must be >= 1 for spectral cusp_enrichment")
    if ext_mp_n_rad < 0 or ext_mp_l_max < 0:
        raise ValueError(f"{sec}: ext_mp_n_rad and ext_mp_l_max must be >= 0")
    if min(ball_Nxx0, ball_Nxx1, ext_Nxx0, ext_Nxx1, Nxx2) < 4:
        raise ValueError(f"{sec}: collocation counts must be >= 4")
    if Nxx2 <= 2 * m_phi_max:
        raise ValueError(
            f"{sec}: Nxx2 ({Nxx2}) must strictly exceed 2 * m_phi_max ({2 * m_phi_max})"
        )
    if v_cycles < 1 or even_polish_sweeps < 0:
        raise ValueError(f"{sec}: require v_cycles >= 1 and even_polish_sweeps >= 0")
    if max_stage_amplitude <= 0.0 or not (0.0 <= svd_rel_cutoff < 1.0):
        raise ValueError(f"{sec}: invalid max_stage_amplitude or svd_rel_cutoff")

    return StageSpec(
        arch=arch,
        optimizer=optimizer,
        ball_n_rad=ball_n_rad,
        ball_l_max=ball_l_max,
        ext_n_rad_inner=ext_n_rad_inner,
        ext_n_rad_outer=ext_n_rad_outer,
        ext_l_full=ext_l_full,
        ext_l_max=ext_l_max,
        m_phi_max=m_phi_max,
        cusp_enrichment=cusp_enrichment,
        cusp_kind=cusp_kind,
        cusp_l_max=cusp_l_max,
        cusp_n_max=cusp_n_max,
        cusp_n_rad=cusp_n_rad,
        ext_tail_feature=ext_tail_feature,
        ext_mp_n_rad=ext_mp_n_rad,
        ext_mp_l_max=ext_mp_l_max,
        ball_Nxx0=ball_Nxx0,
        ball_Nxx1=ball_Nxx1,
        ext_Nxx0=ext_Nxx0,
        ext_Nxx1=ext_Nxx1,
        Nxx2=Nxx2,
        v_cycles=v_cycles,
        even_polish_sweeps=even_polish_sweeps,
        max_stage_amplitude=max_stage_amplitude,
        svd_rel_cutoff=svd_rel_cutoff,
    )


def load(path: str | Path) -> RunConfig:
    """Load and strictly validate a ``punctures_3d_multipatch`` TOML configuration."""

    config_path = Path(path).expanduser().resolve()
    raw_text = config_path.read_text(encoding="utf-8")
    if RETIRED_TRANSVERSE_SEPARATION_NAME in raw_text:
        raise ValueError(
            "retired transverse puncture-separation parameter is not supported"
        )
    doc = tomllib.loads(raw_text)

    if doc.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"punctures_3d_multipatch requires schema_version={SCHEMA_VERSION}, "
            f"got {doc.get('schema_version')!r}"
        )
    name = str(doc.get("name", config_path.stem))
    dtype = str(doc.get("dtype", ""))
    if dtype != "float64":
        raise ValueError("punctures_3d_multipatch requires dtype='float64'")

    phys_t = _require_mapping(doc, "physics")
    _check_keys(
        phys_t,
        "physics",
        {
            "model",
            "residual",
            "bare_mass_0",
            "bare_mass_1",
            "zPunc",
            "P0_x",
            "P0_y",
            "P0_z",
            "P1_x",
            "P1_y",
            "P1_z",
            "S0_x",
            "S0_y",
            "S0_z",
            "S1_x",
            "S1_y",
            "S1_z",
        },
    )
    if phys_t["model"] != SUPPORTED_PHYSICS_MODEL:
        raise ValueError(f"physics.model must be {SUPPORTED_PHYSICS_MODEL!r}")
    if phys_t["residual"] != SUPPORTED_RESIDUAL:
        raise ValueError(f"physics.residual must be {SUPPORTED_RESIDUAL!r}")
    physics = Physics(
        model=str(phys_t["model"]),
        residual=str(phys_t["residual"]),
        bare_mass_0=_require_float(phys_t, "bare_mass_0", "physics"),
        bare_mass_1=_require_float(phys_t, "bare_mass_1", "physics"),
        zPunc=_require_float(phys_t, "zPunc", "physics"),
        P0_x=_require_float(phys_t, "P0_x", "physics"),
        P0_y=_require_float(phys_t, "P0_y", "physics"),
        P0_z=_require_float(phys_t, "P0_z", "physics"),
        P1_x=_require_float(phys_t, "P1_x", "physics"),
        P1_y=_require_float(phys_t, "P1_y", "physics"),
        P1_z=_require_float(phys_t, "P1_z", "physics"),
        S0_x=_require_float(phys_t, "S0_x", "physics"),
        S0_y=_require_float(phys_t, "S0_y", "physics"),
        S0_z=_require_float(phys_t, "S0_z", "physics"),
        S1_x=_require_float(phys_t, "S1_x", "physics"),
        S1_y=_require_float(phys_t, "S1_y", "physics"),
        S1_z=_require_float(phys_t, "S1_z", "physics"),
    )
    if physics.bare_mass_0 < 0.0 or physics.bare_mass_1 < 0.0:
        raise ValueError("bare masses must be non-negative")
    if not (physics.zPunc > 0.0):
        raise ValueError("physics.zPunc must be strictly positive")

    geom_t = _require_mapping(doc, "geometry")
    if "zPunc" in geom_t:
        raise ValueError("zPunc must be specified only in [physics] as single source of truth")
    _check_keys(
        geom_t,
        "geometry",
        {
            "coordinate_system",
            "AMAX",
            "sinhw_ext",
            "R0_ext",
            "R1_0",
            "R2_0",
            "sinhw_0",
            "R0_0",
            "R1_1",
            "R2_1",
            "sinhw_1",
            "R0_1",
        },
        {"r_in_0", "r_in_1"},
    )
    if geom_t["coordinate_system"] != SUPPORTED_COORDINATE_SYSTEM:
        raise ValueError(
            f"geometry.coordinate_system must be {SUPPORTED_COORDINATE_SYSTEM!r}"
        )
    r_in_0 = _require_float(geom_t, "r_in_0", "geometry") if "r_in_0" in geom_t else 0.0
    r_in_1 = _require_float(geom_t, "r_in_1", "geometry") if "r_in_1" in geom_t else 0.0
    if r_in_0 != 0.0 or r_in_1 != 0.0:
        raise ValueError("v1 punctures_3d_multipatch requires r_in_0 == 0.0 and r_in_1 == 0.0")
    geometry = Geometry(
        coordinate_system=str(geom_t["coordinate_system"]),
        AMAX=_require_float(geom_t, "AMAX", "geometry"),
        sinhw_ext=_require_float(geom_t, "sinhw_ext", "geometry"),
        R0_ext=_require_float(geom_t, "R0_ext", "geometry"),
        r_in_0=r_in_0,
        R1_0=_require_float(geom_t, "R1_0", "geometry"),
        R2_0=_require_float(geom_t, "R2_0", "geometry"),
        sinhw_0=_require_float(geom_t, "sinhw_0", "geometry"),
        R0_0=_require_float(geom_t, "R0_0", "geometry"),
        r_in_1=r_in_1,
        R1_1=_require_float(geom_t, "R1_1", "geometry"),
        R2_1=_require_float(geom_t, "R2_1", "geometry"),
        sinhw_1=_require_float(geom_t, "sinhw_1", "geometry"),
        R0_1=_require_float(geom_t, "R0_1", "geometry"),
    )
    if not (
        geometry.AMAX > 0.0
        and geometry.sinhw_ext > 0.0
        and geometry.R0_ext > 0.0
        and geometry.sinhw_0 > 0.0
        and geometry.R0_0 > 0.0
        and geometry.sinhw_1 > 0.0
        and geometry.R0_1 > 0.0
    ):
        raise ValueError("all geometry widths, R0 scales, and AMAX must be positive")
    if not (0.0 < geometry.R1_0 < geometry.R2_0 and 0.0 < geometry.R1_1 < geometry.R2_1):
        raise ValueError("require 0 < R1_alpha < R2_alpha for both balls")
    if not (geometry.R2_0 + geometry.R2_1 < 2.0 * physics.zPunc):
        raise ValueError(
            f"ball supports must be disjoint: R2_0+R2_1={geometry.R2_0 + geometry.R2_1} "
            f"must be < 2*zPunc={2.0 * physics.zPunc}"
        )
    outer_ball_reach = physics.zPunc + max(geometry.R2_0, geometry.R2_1)
    if not (outer_ball_reach < geometry.AMAX):
        raise ValueError(
            f"require zPunc + max(R2_0, R2_1) ({outer_ball_reach}) < AMAX ({geometry.AMAX})"
        )

    ans_t = _require_mapping(doc, "ansatz")
    _check_keys(ans_t, "ansatz", {"output_transform"})
    if ans_t["output_transform"] != SUPPORTED_ANSATZ:
        raise ValueError(f"ansatz.output_transform must be {SUPPORTED_ANSATZ!r}")
    ansatz = Ansatz(output_transform=str(ans_t["output_transform"]))

    loss_t = _require_mapping(doc, "loss")
    _check_keys(
        loss_t,
        "loss",
        {
            "interior_residual",
            "outer_robin_mode",
            "outer_robin_weight",
            "q_transition_r_start",
            "q_transition_r_end",
        },
    )
    if loss_t["interior_residual"] != SUPPORTED_RESIDUAL:
        raise ValueError(f"loss.interior_residual must be {SUPPORTED_RESIDUAL!r}")
    outer_robin_mode = str(loss_t["outer_robin_mode"])
    if outer_robin_mode not in SUPPORTED_OUTER_ROBIN_MODES:
        raise ValueError(
            f"loss.outer_robin_mode must be one of {SUPPORTED_OUTER_ROBIN_MODES}"
        )
    outer_robin_weight = _require_float(loss_t, "outer_robin_weight", "loss")
    q_start = _require_float(loss_t, "q_transition_r_start", "loss")
    q_end = _require_float(loss_t, "q_transition_r_end", "loss")
    if not (outer_robin_weight > 0.0):
        raise ValueError("loss.outer_robin_weight must be positive")
    if not (outer_ball_reach <= q_start < q_end < geometry.AMAX):
        raise ValueError(
            f"require zPunc + max(R2_0, R2_1) ({outer_ball_reach}) <= "
            f"q_transition_r_start ({q_start}) < q_transition_r_end ({q_end}) < AMAX ({geometry.AMAX})"
        )
    loss = LossConfig(
        interior_residual=str(loss_t["interior_residual"]),
        outer_robin_mode=outer_robin_mode,
        outer_robin_weight=outer_robin_weight,
        q_transition_r_start=q_start,
        q_transition_r_end=q_end,
    )

    arch_t = _require_mapping(doc, "architecture")
    _check_keys(arch_t, "architecture", {"kind", "stages"})
    if arch_t["kind"] != "multistage":
        raise ValueError("architecture.kind must be 'multistage'")
    raw_stages = arch_t["stages"]
    if not isinstance(raw_stages, list) or len(raw_stages) == 0:
        raise ValueError("architecture.stages must be a non-empty array of stage tables")
    stages = tuple(_parse_stage(s, idx) for idx, s in enumerate(raw_stages))
    architecture = Architecture(kind="multistage", stages=stages)

    col_t = _require_mapping(doc, "collocation")
    _check_keys(
        col_t,
        "collocation",
        {
            "sampling",
            "Nxx0",
            "Nxx1",
            "Nxx2",
            "audit_ball_Nxx0",
            "audit_ball_Nxx1",
            "audit_ext_Nxx0",
            "audit_ext_Nxx1",
            "audit_Nxx2",
        },
    )
    if col_t["sampling"] != SUPPORTED_SAMPLING:
        raise ValueError(f"collocation.sampling must be {SUPPORTED_SAMPLING!r}")
    collocation = Collocation(
        sampling=str(col_t["sampling"]),
        Nxx0=_require_int(col_t, "Nxx0", "collocation"),
        Nxx1=_require_int(col_t, "Nxx1", "collocation"),
        Nxx2=_require_int(col_t, "Nxx2", "collocation"),
        audit_ball_Nxx0=_require_int(col_t, "audit_ball_Nxx0", "collocation"),
        audit_ball_Nxx1=_require_int(col_t, "audit_ball_Nxx1", "collocation"),
        audit_ext_Nxx0=_require_int(col_t, "audit_ext_Nxx0", "collocation"),
        audit_ext_Nxx1=_require_int(col_t, "audit_ext_Nxx1", "collocation"),
        audit_Nxx2=_require_int(col_t, "audit_Nxx2", "collocation"),
    )
    if min(
        collocation.Nxx0,
        collocation.Nxx1,
        collocation.Nxx2,
        collocation.audit_ball_Nxx0,
        collocation.audit_ball_Nxx1,
        collocation.audit_ext_Nxx0,
        collocation.audit_ext_Nxx1,
        collocation.audit_Nxx2,
    ) < 4:
        raise ValueError("collocation counts must be >= 4")
    max_m = max(stage.m_phi_max for stage in stages)
    if collocation.Nxx2 <= 2 * max_m or collocation.audit_Nxx2 <= 2 * max_m:
        raise ValueError(
            f"collocation.Nxx2 ({collocation.Nxx2}) and audit_Nxx2 ({collocation.audit_Nxx2}) "
            f"must strictly exceed 2*max_m ({2 * max_m})"
        )

    tr_t = _require_mapping(doc, "training")
    _check_keys(
        tr_t,
        "training",
        {"seed", "anti_alias_guard", "save_stage_checkpoints"},
        {"qr_chunk_rows", "ssbroyden_rtol", "ssbroyden_atol", "log_every"},
    )
    training = Training(
        seed=_require_int(tr_t, "seed", "training"),
        anti_alias_guard=_require_bool(tr_t, "anti_alias_guard", "training"),
        save_stage_checkpoints=_require_bool(tr_t, "save_stage_checkpoints", "training"),
        qr_chunk_rows=(
            _require_int(tr_t, "qr_chunk_rows", "training")
            if "qr_chunk_rows" in tr_t
            else 4096
        ),
        ssbroyden_rtol=(
            _require_float(tr_t, "ssbroyden_rtol", "training")
            if "ssbroyden_rtol" in tr_t
            else 1.0e-12
        ),
        ssbroyden_atol=(
            _require_float(tr_t, "ssbroyden_atol", "training")
            if "ssbroyden_atol" in tr_t
            else 1.0e-12
        ),
        log_every=(
            _require_int(tr_t, "log_every", "training")
            if "log_every" in tr_t
            else 1
        ),
    )
    if training.qr_chunk_rows < 64:
        raise ValueError("training.qr_chunk_rows must be >= 64")

    return RunConfig(
        schema_version=SCHEMA_VERSION,
        name=name,
        dtype=dtype,
        geometry=geometry,
        physics=physics,
        ansatz=ansatz,
        loss=loss,
        architecture=architecture,
        collocation=collocation,
        training=training,
        source_path=config_path,
    )


def with_overrides(
    run: RunConfig,
    *,
    Nxx0: int | None = None,
    Nxx1: int | None = None,
    Nxx2: int | None = None,
    seed: int | None = None,
    adam_steps: int | None = None,
    ssbroyden_steps: int | None = None,
) -> RunConfig:
    """Apply supported CLI overrides with proportional patch-resolution rounding."""

    del adam_steps, ssbroyden_steps  # accepted by standard CLI; unused by VarPro stages

    col = run.collocation
    scale0 = float(Nxx0) / float(col.Nxx0) if Nxx0 is not None else 1.0
    scale1 = float(Nxx1) / float(col.Nxx1) if Nxx1 is not None else 1.0
    scale2 = float(Nxx2) / float(col.Nxx2) if Nxx2 is not None else 1.0

    if scale0 <= 0.0 or scale1 <= 0.0 or scale2 <= 0.0:
        raise ValueError("CLI resolution overrides must be positive")

    new_stages: list[StageSpec] = []
    for st in run.architecture.stages:
        b0 = max(2 * st.ball_n_rad + 2, int(round(st.ball_Nxx0 * scale0))) if Nxx0 is not None else st.ball_Nxx0
        e0 = max(2 * st.ext_n_rad_inner + 2, int(round(st.ext_Nxx0 * scale0))) if Nxx0 is not None else st.ext_Nxx0
        b1 = max(st.ball_l_max + 4, int(round(st.ball_Nxx1 * scale1))) if Nxx1 is not None else st.ball_Nxx1
        e1 = max(st.ext_l_max + 4, int(round(st.ext_Nxx1 * scale1))) if Nxx1 is not None else st.ext_Nxx1
        if Nxx2 is not None:
            raw_n2 = max(2 * st.m_phi_max + 4, int(round(st.Nxx2 * scale2)))
            n2 = raw_n2 + (raw_n2 % 2)
        else:
            n2 = st.Nxx2
        new_stages.append(
            replace(
                st,
                ball_Nxx0=b0,
                ball_Nxx1=b1,
                ext_Nxx0=e0,
                ext_Nxx1=e1,
                Nxx2=n2,
            )
        )

    new_col = replace(
        col,
        Nxx0=int(Nxx0) if Nxx0 is not None else col.Nxx0,
        Nxx1=int(Nxx1) if Nxx1 is not None else col.Nxx1,
        Nxx2=int(Nxx2) if Nxx2 is not None else col.Nxx2,
    )
    if new_col.Nxx2 <= 2 * max(st.m_phi_max for st in new_stages):
        raise ValueError("overridden Nxx2 must strictly exceed 2 * max_m_phi_max")
    new_training = replace(run.training, seed=int(seed)) if seed is not None else run.training
    return replace(
        run,
        architecture=Architecture(kind=run.architecture.kind, stages=tuple(new_stages)),
        collocation=new_col,
        training=new_training,
    )


def load_for_backend(path: str | Path):
    """Select the solver from the explicit TOML architecture."""
    with Path(path).expanduser().open("rb") as handle:
        kind = tomllib.load(handle).get("architecture", {}).get("kind")
    if kind == "multipatch_branch_trunk":
        from . import jax_config

        return jax_config.load(path)
    return load(path)
