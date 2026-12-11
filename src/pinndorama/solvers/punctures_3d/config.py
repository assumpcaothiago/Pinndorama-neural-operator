"""Validated TOML configuration for the publication 3D SinhSymTP solver."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import math
import tomllib
from typing import TYPE_CHECKING, Any, Mapping

if TYPE_CHECKING:
    from .mass_ratio_model import MassRatioConfig
    from .pn_model import PNConfig

SCHEMA_VERSION = 2
MULTISTAGE_SCHEMA_VERSION = 3
GLOBAL_OPERATOR_SCHEMA_VERSION = 4
MASS_RATIO_SCHEMA_VERSION = 5
PN_SCHEMA_VERSION = 6
WIDE_PN_SCHEMA_VERSION = 7
CORE_PN_SCHEMA_VERSION = 8
SUPPORTED_SCHEMA_VERSIONS = {SCHEMA_VERSION, MULTISTAGE_SCHEMA_VERSION, GLOBAL_OPERATOR_SCHEMA_VERSION,
                             MASS_RATIO_SCHEMA_VERSION, PN_SCHEMA_VERSION, WIDE_PN_SCHEMA_VERSION,
                             CORE_PN_SCHEMA_VERSION}
DTYPE = "float64"
ACTIVATION = "tanh"
INITIALIZATION = "he"
OUTPUT_TRANSFORM = "smooth_inverse_radius"
PHYSICS_MODEL = "bowen_york_two_punctures_z_axis"
RESIDUAL_FORM = "divergence_form_regularized_j_times_r_h"
XX0_SAMPLING_MODES = ("uniform", "two-zone")
MULTISTAGE_STAGE_ARCHS = {"azimuthal_fourier_rf_tanh", "rf_tanh_3d"}
RF_STAGE_POLICY_KEYS = (
    "feature_placement", "placement_radius", "placement_uniform_fraction",
    "placement_pilot_refinement", "signed_pilot_weight",
)
MULTISTAGE_OPTIMIZERS = {"varpro", "varpro_lm", "ssbroyden"}
RESIDUAL_WEIGHTINGS = {
    "cylindrical_axis_balanced",
    "sqrt_axis_balanced",
    "axis_balanced",
    "unweighted",
}
RADIAL_BASIS_MODES = {"overlap", "legacy"}


@dataclass(frozen=True)
class Geometry:
    AMAX: float
    bScale: float
    SINHWAA: float


@dataclass(frozen=True)
class Physics:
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
    theta_axis_regularity_weight: float
    phi_periodicity_weight: float
    outer_robin_weight: float
    outer_robin_scale: str


@dataclass(frozen=True)
class Architecture:
    layers: tuple[int, ...]
    activation: str
    initialization: str


@dataclass(frozen=True)
class Ansatz:
    output_transform: str


@dataclass(frozen=True)
class Collocation:
    Nxx0: int
    Nxx1: int
    Nxx2: int
    xx0_sampling: str
    xx0_cut: float | None
    Nxx0_inner: int | None
    xx0_min: float
    xx0_max: float
    xx1_min: float
    xx1_max: float
    xx2_min: float
    xx2_max: float
    boundary_xx0_min: float
    boundary_xx1_epsilon: float
    xx1_axis_delta_min: float
    xx1_axis_delta_max: float


@dataclass(frozen=True)
class Training:
    seed: int
    adam_steps: int
    learning_rate: float
    min_learning_rate: float
    gradient_clip_value: float
    ssbroyden_steps: int
    ssbroyden_rtol: float
    ssbroyden_atol: float
    log_every: int
    checkpoint_every: int


@dataclass(frozen=True)
class MultistageArchitecture:
    kind: str
    activation: str
    stages: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class MultistageLoss:
    interior_residual: str
    residual_weighting: str
    interior_weight: float
    theta_axis_regularity_weight: float
    phi_periodicity_weight: float
    outer_robin_weight: float
    outer_robin_scale: str


@dataclass(frozen=True)
class MultistageCollocation:
    sampling: str
    Nxx0: int
    Nxx1: int
    Nxx2: int
    spectrum_Nxx0: int
    spectrum_Nxx1: int
    spectrum_Nxx2: int
    xx0_min: float
    xx0_max: float
    xx1_min: float
    xx1_max: float
    xx2_min: float
    xx2_max: float
    boundary_xx0_min: float
    boundary_xx1_epsilon: float
    xx1_axis_delta_min: float
    xx1_axis_delta_max: float


@dataclass(frozen=True)
class MultistageTraining:
    seed: int
    anti_alias_guard: bool
    lm_init_damping: float
    ssbroyden_rtol: float
    ssbroyden_atol: float
    log_every: int
    save_stage_checkpoints: bool
    save_sweep_checkpoints: bool = False


@dataclass(frozen=True)
class Continuation:
    require_resume: bool


@dataclass(frozen=True)
class GlobalOperator:
    science_config: str
    width: int
    rank: int
    sampling: str
    patch_config: str | None
    patch_counts: tuple[tuple[int, ...], ...]
    max_fit_seconds: float | None = None
    branch_prefit: bool = False
    branch_hidden_start: bool = False


@dataclass(frozen=True)
class RunConfig:
    schema_version: int
    name: str
    dtype: str
    geometry: Geometry
    physics: Physics
    architecture: Architecture | MultistageArchitecture
    ansatz: Ansatz
    collocation: Collocation | MultistageCollocation
    training: Training | MultistageTraining
    continuation: Continuation
    source_path: Path
    loss: MultistageLoss | None = None
    global_operator: GlobalOperator | None = None

    @property
    def is_multistage(self) -> bool:
        return self.schema_version in (MULTISTAGE_SCHEMA_VERSION, GLOBAL_OPERATOR_SCHEMA_VERSION)

    def metadata_sections(self) -> dict[str, Any]:
        """Return the immutable/scientific configuration in JSON-ready form."""

        if self.is_multistage:
            assert isinstance(self.architecture, MultistageArchitecture)
            assert self.loss is not None
            training = asdict(self.training)
            if not training["save_sweep_checkpoints"]:
                del training["save_sweep_checkpoints"]
            return {
                **({"global_operator": asdict(self.global_operator)} if self.global_operator else {}),
                "dtype": self.dtype,
                "architecture": {
                    "kind": self.architecture.kind,
                    "activation": self.architecture.activation,
                    "stages": [deepcopy(stage) for stage in self.architecture.stages],
                },
                "geometry": asdict(self.geometry),
                "physics": asdict(self.physics),
                "ansatz": asdict(self.ansatz),
                "loss": asdict(self.loss),
                "collocation": asdict(self.collocation),
                "training": training,
            }

        return {
            "dtype": self.dtype,
            "architecture": asdict(self.architecture),
            "geometry": asdict(self.geometry),
            "physics": asdict(self.physics),
            "ansatz": asdict(self.ansatz),
            "collocation": asdict(self.collocation),
            "training": asdict(self.training),
        }


def enable_jax_x64() -> None:
    """Enable the only supported numerical precision before arrays are created."""

    from jax import config as jax_config

    jax_config.update("jax_enable_x64", True)


def jax_dtype():
    enable_jax_x64()
    import jax.numpy as jnp

    return jnp.float64


def _table(raw: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = raw.get(name)
    if not isinstance(value, Mapping):
        raise ValueError(f"TOML section [{name}] is required")
    return value


def _exact_keys(
    table: Mapping[str, Any],
    *,
    section: str,
    required: set[str],
    optional: set[str] | None = None,
) -> None:
    if optional is None:
        optional = set()
    missing = sorted(required - set(table))
    unknown = sorted(set(table) - required - optional)
    if missing:
        raise ValueError(f"[{section}] is missing required keys: {', '.join(missing)}")
    if unknown:
        raise ValueError(f"[{section}] has unsupported keys: {', '.join(unknown)}")


def _positive(value: Any, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")
    return result


def _nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or int(value) != value or int(value) < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return int(value)


def _positive_int(value: Any, name: str) -> int:
    result = _nonnegative_int(value, name)
    if result == 0:
        raise ValueError(f"{name} must be positive")
    return result


def _boolean(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _validate_multistage_stage(
    raw_stage: Any,
    index: int,
    *,
    allow_small_nxx2: bool = False,
) -> dict[str, Any]:
    prefix = f"architecture.stages[{index}]"
    if not isinstance(raw_stage, Mapping):
        raise ValueError(f"[{prefix}] must be a TOML table")
    stage = dict(raw_stage)
    arch = stage.get("arch")
    if arch not in MULTISTAGE_STAGE_ARCHS:
        choices = ", ".join(sorted(MULTISTAGE_STAGE_ARCHS))
        raise ValueError(f"{prefix}.arch must be one of: {choices}")

    if arch == "azimuthal_fourier_rf_tanh":
        required = {
            "arch",
            "n_core",
            "n_outer",
            "m_phi_max",
            "k_full",
            "k_max",
            "omega",
            "core_max",
            "Nxx0",
            "Nxx1",
            "Nxx2",
            "optimizer",
            "steps",
            "freeze_trunk",
            "max_stage_amplitude",
        }
        _exact_keys(
            stage, section=prefix, required=required, optional={"radial_basis"}
        )
        stage["n_core"] = _positive_int(stage["n_core"], f"{prefix}.n_core")
        stage["n_outer"] = _nonnegative_int(stage["n_outer"], f"{prefix}.n_outer")
        stage["m_phi_max"] = _nonnegative_int(stage["m_phi_max"], f"{prefix}.m_phi_max")
        stage["k_full"] = _nonnegative_int(stage["k_full"], f"{prefix}.k_full")
        stage["k_max"] = _nonnegative_int(stage["k_max"], f"{prefix}.k_max")
        if stage["k_full"] > stage["k_max"]:
            raise ValueError(f"{prefix}.k_full cannot exceed {prefix}.k_max")
        stage["omega"] = _positive(stage["omega"], f"{prefix}.omega")
        radial_basis = stage.get("radial_basis", "overlap")
        if not isinstance(radial_basis, str) or radial_basis not in RADIAL_BASIS_MODES:
            choices = ", ".join(sorted(RADIAL_BASIS_MODES))
            raise ValueError(f"{prefix}.radial_basis must be one of: {choices}")
        stage["radial_basis"] = radial_basis
    else:
        required = {
            "arch",
            "width",
            "omega",
            "omega_ang",
            "m_phi_max",
            "core_max",
            "Nxx0",
            "Nxx1",
            "Nxx2",
            "optimizer",
            "steps",
            "freeze_trunk",
            "max_stage_amplitude",
        }
        _exact_keys(stage, section=prefix, required=required, optional=set(RF_STAGE_POLICY_KEYS))
        stage["width"] = _positive_int(stage["width"], f"{prefix}.width")
        stage["omega"] = _positive(stage["omega"], f"{prefix}.omega")
        stage["omega_ang"] = _positive(stage["omega_ang"], f"{prefix}.omega_ang")
        stage["m_phi_max"] = _nonnegative_int(stage["m_phi_max"], f"{prefix}.m_phi_max")
        if "feature_placement" in stage:
            if stage["feature_placement"] not in ("uniform", "defect"):
                raise ValueError(f"{prefix}.feature_placement must be uniform or defect")
            if stage["m_phi_max"] != 0 or stage["freeze_trunk"] is not True:
                raise ValueError(f"{prefix}.feature_placement requires a frozen axisymmetric stage")
            stage["placement_radius"] = _positive(stage.get("placement_radius", 15.0), f"{prefix}.placement_radius")
            fraction = _positive(stage.get("placement_uniform_fraction", 0.25), f"{prefix}.placement_uniform_fraction")
            if fraction > 1.0:
                raise ValueError(f"{prefix}.placement_uniform_fraction must be at most one")
            stage["placement_uniform_fraction"] = fraction
        elif "placement_radius" in stage or "placement_uniform_fraction" in stage:
            raise ValueError(f"{prefix} placement settings require feature_placement")
        if "placement_pilot_refinement" in stage:
            if stage.get("feature_placement") != "defect":
                raise ValueError(f"{prefix}.placement_pilot_refinement requires defect placement")
            factor = _positive_int(stage.pop("placement_pilot_refinement"), f"{prefix}.placement_pilot_refinement")
            # A factor of one retains the original saved stage descriptor.
            if factor > 1:
                stage["placement_pilot_refinement"] = factor
        if "signed_pilot_weight" in stage:
            if stage.get("feature_placement") != "defect" or stage["steps"] != 1:
                raise ValueError(f"{prefix}.signed_pilot_weight requires defect placement and a single readout update")
            weight = stage["signed_pilot_weight"]
            if isinstance(weight, bool) or not isinstance(weight, (float, int)):
                raise ValueError(f"{prefix}.signed_pilot_weight must be a positive finite number")
            stage["signed_pilot_weight"] = _positive(weight, f"{prefix}.signed_pilot_weight")

    core_max = _positive(stage["core_max"], f"{prefix}.core_max")
    if core_max > 1.0:
        raise ValueError(f"{prefix}.core_max must lie in (0.0, 1.0]")
    stage["core_max"] = core_max

    stage["Nxx0"] = _positive_int(stage["Nxx0"], f"{prefix}.Nxx0")
    stage["Nxx1"] = _positive_int(stage["Nxx1"], f"{prefix}.Nxx1")
    stage["Nxx2"] = _positive_int(stage["Nxx2"], f"{prefix}.Nxx2")
    if stage["Nxx0"] < 2 or stage["Nxx1"] < 2 or stage["Nxx2"] < 2:
        raise ValueError(f"{prefix} grid sizes Nxx0/Nxx1/Nxx2 must be >= 2")
    min_nxx2 = max(4, 2 * int(stage["m_phi_max"]) + 2)
    if (not allow_small_nxx2) and arch == "azimuthal_fourier_rf_tanh" and stage["Nxx2"] < min_nxx2:
        raise ValueError(
            f"{prefix}.Nxx2 must be >= {min_nxx2} for m_phi_max={stage['m_phi_max']}"
        )

    stage["steps"] = _nonnegative_int(stage["steps"], f"{prefix}.steps")
    stage["freeze_trunk"] = _boolean(stage["freeze_trunk"], f"{prefix}.freeze_trunk")
    stage["max_stage_amplitude"] = _positive(
        stage["max_stage_amplitude"], f"{prefix}.max_stage_amplitude"
    )

    optimizer = stage["optimizer"]
    if optimizer not in MULTISTAGE_OPTIMIZERS:
        choices = ", ".join(sorted(MULTISTAGE_OPTIMIZERS))
        raise ValueError(f"{prefix}.optimizer must be one of: {choices}")
    if stage["freeze_trunk"] and optimizer != "varpro":
        raise ValueError(
            f"{prefix} has freeze_trunk=true and requires optimizer='varpro'"
        )
    if (not stage["freeze_trunk"]) and optimizer not in {"varpro_lm", "ssbroyden"}:
        raise ValueError(
            f"{prefix} has freeze_trunk=false and requires optimizer 'varpro_lm' or 'ssbroyden'"
        )
    return stage


def _load_multistage(raw: Mapping[str, Any], source_path: Path) -> RunConfig:
    top_required = {
        "schema_version",
        "name",
        "dtype",
        "geometry",
        "physics",
        "architecture",
        "ansatz",
        "loss",
        "collocation",
        "training",
    }
    _exact_keys(
        raw,
        section="top level",
        required=top_required,
        optional={"continuation"},
    )
    if raw["dtype"] != DTYPE:
        raise ValueError(f"dtype must be {DTYPE!r}")
    if not isinstance(raw["name"], str) or not raw["name"].strip():
        raise ValueError("name must be a non-empty string")

    geometry_raw = _table(raw, "geometry")
    _exact_keys(
        geometry_raw,
        section="geometry",
        required={"AMAX", "bScale", "SINHWAA"},
        optional={"coordinate_system"},
    )
    if (
        "coordinate_system" in geometry_raw
        and geometry_raw["coordinate_system"] != "SinhSymTP"
    ):
        raise ValueError("geometry.coordinate_system must be 'SinhSymTP'")
    geometry = Geometry(
        AMAX=_positive(geometry_raw["AMAX"], "geometry.AMAX"),
        bScale=_positive(geometry_raw["bScale"], "geometry.bScale"),
        SINHWAA=_positive(geometry_raw["SINHWAA"], "geometry.SINHWAA"),
    )

    loss_raw = _table(raw, "loss")
    _exact_keys(
        loss_raw,
        section="loss",
        required={
            "interior_residual",
            "residual_weighting",
            "interior_weight",
            "theta_axis_regularity_weight",
            "phi_periodicity_weight",
            "outer_robin_weight",
            "outer_robin_scale",
        },
    )
    if loss_raw["interior_residual"] != RESIDUAL_FORM:
        raise ValueError(f"loss.interior_residual must be {RESIDUAL_FORM!r}")
    if loss_raw["residual_weighting"] not in RESIDUAL_WEIGHTINGS:
        choices = ", ".join(sorted(RESIDUAL_WEIGHTINGS))
        raise ValueError(f"loss.residual_weighting must be one of: {choices}")
    if loss_raw["outer_robin_scale"] != "one_plus_r":
        raise ValueError("loss.outer_robin_scale must be 'one_plus_r'")
    loss = MultistageLoss(
        interior_residual=str(loss_raw["interior_residual"]),
        residual_weighting=str(loss_raw["residual_weighting"]),
        interior_weight=_positive(loss_raw["interior_weight"], "loss.interior_weight"),
        theta_axis_regularity_weight=_positive(
            loss_raw["theta_axis_regularity_weight"],
            "loss.theta_axis_regularity_weight",
        ),
        phi_periodicity_weight=_positive(
            loss_raw["phi_periodicity_weight"], "loss.phi_periodicity_weight"
        ),
        outer_robin_weight=_positive(
            loss_raw["outer_robin_weight"], "loss.outer_robin_weight"
        ),
        outer_robin_scale=str(loss_raw["outer_robin_scale"]),
    )

    physics_keys = {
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
    }
    physics_raw = _table(raw, "physics")
    _exact_keys(physics_raw, section="physics", required=physics_keys)
    if physics_raw["model"] != PHYSICS_MODEL:
        raise ValueError(f"physics.model must be {PHYSICS_MODEL!r}")
    if physics_raw["residual"] != RESIDUAL_FORM:
        raise ValueError(f"physics.residual must be {RESIDUAL_FORM!r}")
    numeric_physics = {
        key: float(physics_raw[key])
        for key in physics_keys
        if key not in {"model", "residual"}
    }
    if not all(math.isfinite(value) for value in numeric_physics.values()):
        raise ValueError("all numeric [physics] values must be finite")
    for key in ("bare_mass_0", "bare_mass_1", "zPunc"):
        if numeric_physics[key] <= 0.0:
            raise ValueError(f"physics.{key} must be positive")
    physics = Physics(
        model=str(physics_raw["model"]),
        residual=str(physics_raw["residual"]),
        theta_axis_regularity_weight=loss.theta_axis_regularity_weight,
        phi_periodicity_weight=loss.phi_periodicity_weight,
        outer_robin_weight=loss.outer_robin_weight,
        outer_robin_scale=loss.outer_robin_scale,
        **numeric_physics,
    )

    architecture_raw = _table(raw, "architecture")
    _exact_keys(
        architecture_raw,
        section="architecture",
        required={"kind", "activation", "stages"},
    )
    if architecture_raw["kind"] != "multistage":
        raise ValueError("architecture.kind must be 'multistage'")
    if architecture_raw["activation"] != ACTIVATION:
        raise ValueError(f"architecture.activation must be {ACTIVATION!r}")
    raw_stages = architecture_raw["stages"]
    if not isinstance(raw_stages, list) or not raw_stages:
        raise ValueError("architecture.stages must be a non-empty list of tables")
    stages = tuple(
        _validate_multistage_stage(stage, idx) for idx, stage in enumerate(raw_stages)
    )
    architecture = MultistageArchitecture(
        kind="multistage",
        activation=ACTIVATION,
        stages=stages,
    )

    ansatz_raw = _table(raw, "ansatz")
    _exact_keys(ansatz_raw, section="ansatz", required={"output_transform"})
    if ansatz_raw["output_transform"] != OUTPUT_TRANSFORM:
        raise ValueError(f"ansatz.output_transform must be {OUTPUT_TRANSFORM!r}")
    ansatz = Ansatz(output_transform=str(ansatz_raw["output_transform"]))

    collocation_raw = _table(raw, "collocation")
    collocation_required = {
        "sampling",
        "Nxx0",
        "Nxx1",
        "Nxx2",
        "spectrum_Nxx0",
        "spectrum_Nxx1",
        "spectrum_Nxx2",
        "xx0_min",
        "xx0_max",
        "xx1_min",
        "xx1_max",
        "xx2_min",
        "xx2_max",
        "boundary_xx0_min",
        "boundary_xx1_epsilon",
        "xx1_axis_delta_min",
        "xx1_axis_delta_max",
    }
    _exact_keys(collocation_raw, section="collocation", required=collocation_required)
    if collocation_raw["sampling"] != "cell_centered":
        raise ValueError("collocation.sampling must be 'cell_centered'")
    Nxx0 = _positive_int(collocation_raw["Nxx0"], "collocation.Nxx0")
    Nxx1 = _positive_int(collocation_raw["Nxx1"], "collocation.Nxx1")
    Nxx2 = _positive_int(collocation_raw["Nxx2"], "collocation.Nxx2")
    if Nxx0 < 2 or Nxx1 < 2 or Nxx2 < 2:
        raise ValueError("collocation Nxx0/Nxx1/Nxx2 must be >= 2")
    spec_n0 = _positive_int(collocation_raw["spectrum_Nxx0"], "collocation.spectrum_Nxx0")
    spec_n1 = _positive_int(collocation_raw["spectrum_Nxx1"], "collocation.spectrum_Nxx1")
    spec_n2 = _positive_int(collocation_raw["spectrum_Nxx2"], "collocation.spectrum_Nxx2")
    if min(spec_n0, spec_n1, spec_n2) < 4:
        raise ValueError("collocation spectrum_Nxx0/Nxx1/Nxx2 must be >= 4")
    xx0_min = float(collocation_raw["xx0_min"])
    xx0_max = float(collocation_raw["xx0_max"])
    if not 0.0 <= xx0_min < xx0_max <= 1.0:
        raise ValueError("collocation xx0 bounds must satisfy 0 <= min < max <= 1")
    xx1_min = float(collocation_raw["xx1_min"])
    xx1_max = float(collocation_raw["xx1_max"])
    xx2_min = float(collocation_raw["xx2_min"])
    xx2_max = float(collocation_raw["xx2_max"])
    if not 0.0 <= xx1_min < xx1_max <= math.pi:
        raise ValueError("collocation xx1 bounds must lie in [0, pi]")
    if not -math.pi <= xx2_min < xx2_max <= math.pi:
        raise ValueError("collocation xx2 bounds must lie in [-pi, pi]")
    boundary_xx0_min = float(collocation_raw["boundary_xx0_min"])
    boundary_xx1_epsilon = _positive(
        collocation_raw["boundary_xx1_epsilon"], "collocation.boundary_xx1_epsilon"
    )
    delta_min = _positive(
        collocation_raw["xx1_axis_delta_min"], "collocation.xx1_axis_delta_min"
    )
    delta_max = _positive(
        collocation_raw["xx1_axis_delta_max"], "collocation.xx1_axis_delta_max"
    )
    if not xx0_min < boundary_xx0_min <= xx0_max:
        raise ValueError("collocation.boundary_xx0_min must lie inside the xx0 domain")
    if not 0.0 < boundary_xx1_epsilon < 0.5 * math.pi:
        raise ValueError("collocation.boundary_xx1_epsilon must lie in (0, pi/2)")
    if not 0.0 < delta_min < delta_max < 0.5 * math.pi:
        raise ValueError("xx1-axis deltas must satisfy 0 < min < max < pi/2")
    collocation = MultistageCollocation(
        sampling="cell_centered",
        Nxx0=Nxx0,
        Nxx1=Nxx1,
        Nxx2=Nxx2,
        spectrum_Nxx0=spec_n0,
        spectrum_Nxx1=spec_n1,
        spectrum_Nxx2=spec_n2,
        xx0_min=xx0_min,
        xx0_max=xx0_max,
        xx1_min=xx1_min,
        xx1_max=xx1_max,
        xx2_min=xx2_min,
        xx2_max=xx2_max,
        boundary_xx0_min=boundary_xx0_min,
        boundary_xx1_epsilon=boundary_xx1_epsilon,
        xx1_axis_delta_min=delta_min,
        xx1_axis_delta_max=delta_max,
    )

    training_raw = _table(raw, "training")
    _exact_keys(
        training_raw,
        section="training",
        required={
            "seed",
            "anti_alias_guard",
            "lm_init_damping",
            "ssbroyden_rtol",
            "ssbroyden_atol",
            "log_every",
            "save_stage_checkpoints",
        },
        optional={"save_sweep_checkpoints"},
    )
    training = MultistageTraining(
        seed=_nonnegative_int(training_raw["seed"], "training.seed"),
        anti_alias_guard=_boolean(
            training_raw["anti_alias_guard"], "training.anti_alias_guard"
        ),
        lm_init_damping=_positive(
            training_raw["lm_init_damping"], "training.lm_init_damping"
        ),
        ssbroyden_rtol=_positive(
            training_raw["ssbroyden_rtol"], "training.ssbroyden_rtol"
        ),
        ssbroyden_atol=_positive(
            training_raw["ssbroyden_atol"], "training.ssbroyden_atol"
        ),
        log_every=_positive_int(training_raw["log_every"], "training.log_every"),
        save_stage_checkpoints=_boolean(
            training_raw["save_stage_checkpoints"],
            "training.save_stage_checkpoints",
        ),
        save_sweep_checkpoints=_boolean(
            training_raw.get("save_sweep_checkpoints", False),
            "training.save_sweep_checkpoints",
        ),
    )

    if "continuation" in raw:
        continuation_raw = _table(raw, "continuation")
        _exact_keys(
            continuation_raw, section="continuation", required={"require_resume"}
        )
        require_resume = _boolean(
            continuation_raw["require_resume"], "continuation.require_resume"
        )
    else:
        require_resume = False

    return RunConfig(
        schema_version=MULTISTAGE_SCHEMA_VERSION,
        name=str(raw["name"]),
        dtype=DTYPE,
        geometry=geometry,
        physics=physics,
        architecture=architecture,
        ansatz=ansatz,
        collocation=collocation,
        training=training,
        continuation=Continuation(require_resume=require_resume),
        source_path=source_path,
        loss=loss,
    )


def _load_global_operator(raw, path):
    """Import the selected unmodified C06 stages and declare the sampling arm."""
    _exact_keys(raw, section="global operator", required={
        "schema_version", "name", "science_config", "stage_count", "width", "rank", "sampling"
    }, optional={"patch_config", "patch_counts", "readout_steps", "max_fit_seconds",
                 "branch_prefit", "branch_hidden_start"})
    if not isinstance(raw["name"], str) or not raw["name"].strip():
        raise ValueError("name must be a non-empty string")
    science_path = path.parent / raw["science_config"]
    with science_path.open("rb") as stream:
        science = tomllib.load(stream)
    if science.get("schema_version") != MULTISTAGE_SCHEMA_VERSION:
        raise ValueError("science_config must identify a 3D multistage TOML")
    base = _load_multistage(science, science_path)
    count = _positive_int(raw["stage_count"], "stage_count")
    stages = base.architecture.stages[:count]
    if len(stages) != count or any(s["arch"] != "azimuthal_fourier_rf_tanh"
                                   or not s["freeze_trunk"] for s in stages):
        raise ValueError("global operator requires frozen azimuthal Fourier stages")
    if "readout_steps" in raw:
        steps = _positive_int(raw["readout_steps"], "readout_steps")
        stages = tuple({**s, "steps": steps} for s in stages)
    sampling = raw["sampling"]
    counts = ()
    if sampling == "three_patch":
        rows = raw.get("patch_counts", [])
        if not raw.get("patch_config") or len(rows) != count or any(len(row) != 4 for row in rows):
            raise ValueError("three-patch sampling needs patch_config and four counts per stage")
        counts = tuple(tuple(_positive_int(v, "patch_counts") for v in row) for row in rows)
        if min(min(row) for row in counts) < 2:
            raise ValueError("each patch resolution must be at least two")
    elif sampling != "native" or "patch_counts" in raw or "patch_config" in raw:
        raise ValueError("invalid global operator sampling or patch settings")
    branch_prefit = _boolean(raw.get("branch_prefit", False), "branch_prefit")
    branch_hidden_start = _boolean(raw.get("branch_hidden_start", False), "branch_hidden_start")
    if branch_hidden_start and not branch_prefit:
        raise ValueError("branch_hidden_start requires branch_prefit")
    width = _positive_int(raw["width"], "width")
    if branch_hidden_start and width < 2:
        raise ValueError("branch_hidden_start requires a width of at least two")
    rank = _positive_int(raw["rank"], "rank")
    if branch_prefit and rank < 2:
        raise ValueError("branch_prefit requires a rank of at least two")
    settings = GlobalOperator(
        raw["science_config"], width, rank, sampling,
        raw.get("patch_config"), counts,
        _positive(raw["max_fit_seconds"], "max_fit_seconds") if "max_fit_seconds" in raw else None,
        branch_prefit=branch_prefit,
        branch_hidden_start=branch_hidden_start,
    )
    return replace(base, name=raw["name"], source_path=path, schema_version=GLOBAL_OPERATOR_SCHEMA_VERSION,
                   architecture=replace(base.architecture, stages=stages), global_operator=settings)


def load(path: str | Path) -> RunConfig | MassRatioConfig | PNConfig:
    """Load and strictly validate a publication run configuration."""

    source_path = Path(path).expanduser().resolve()
    with source_path.open("rb") as stream:
        raw = tomllib.load(stream)

    raw_version = raw.get("schema_version")
    if isinstance(raw_version, bool) or raw_version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(
            f"schema_version must be one of {sorted(SUPPORTED_SCHEMA_VERSIONS)}"
        )
    if int(raw_version) == MASS_RATIO_SCHEMA_VERSION:
        from .mass_ratio_model import load_config
        return load_config(source_path)
    if int(raw_version) in (PN_SCHEMA_VERSION, WIDE_PN_SCHEMA_VERSION, CORE_PN_SCHEMA_VERSION):
        from .pn_model import load_config
        return load_config(source_path)
    if int(raw_version) == GLOBAL_OPERATOR_SCHEMA_VERSION:
        return _load_global_operator(raw, source_path)
    if int(raw_version) == MULTISTAGE_SCHEMA_VERSION:
        return _load_multistage(raw, source_path)

    top_required = {
        "schema_version",
        "name",
        "dtype",
        "geometry",
        "physics",
        "architecture",
        "ansatz",
        "collocation",
        "training",
        "continuation",
    }
    _exact_keys(raw, section="top level", required=top_required)
    if raw["dtype"] != DTYPE:
        raise ValueError(f"dtype must be {DTYPE!r}")

    geometry_raw = _table(raw, "geometry")
    _exact_keys(
        geometry_raw, section="geometry", required={"AMAX", "bScale", "SINHWAA"}
    )
    geometry = Geometry(
        AMAX=_positive(geometry_raw["AMAX"], "geometry.AMAX"),
        bScale=_positive(geometry_raw["bScale"], "geometry.bScale"),
        SINHWAA=_positive(geometry_raw["SINHWAA"], "geometry.SINHWAA"),
    )

    physics_keys = {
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
        "theta_axis_regularity_weight",
        "phi_periodicity_weight",
        "outer_robin_weight",
        "outer_robin_scale",
    }
    physics_raw = _table(raw, "physics")
    _exact_keys(physics_raw, section="physics", required=physics_keys)
    if physics_raw["model"] != PHYSICS_MODEL:
        raise ValueError(f"physics.model must be {PHYSICS_MODEL!r}")
    if physics_raw["residual"] != RESIDUAL_FORM:
        raise ValueError(f"physics.residual must be {RESIDUAL_FORM!r}")
    if physics_raw["outer_robin_scale"] != "one_plus_r":
        raise ValueError("physics.outer_robin_scale must be 'one_plus_r'")
    numeric_physics = {
        key: float(physics_raw[key])
        for key in physics_keys
        if key not in {"model", "residual", "outer_robin_scale"}
    }
    if not all(math.isfinite(value) for value in numeric_physics.values()):
        raise ValueError("all numeric [physics] values must be finite")
    for key in (
        "bare_mass_0",
        "bare_mass_1",
        "zPunc",
        "theta_axis_regularity_weight",
        "phi_periodicity_weight",
        "outer_robin_weight",
    ):
        if numeric_physics[key] <= 0.0:
            raise ValueError(f"physics.{key} must be positive")
    physics = Physics(
        model=str(physics_raw["model"]),
        residual=str(physics_raw["residual"]),
        outer_robin_scale=str(physics_raw["outer_robin_scale"]),
        **numeric_physics,
    )

    architecture_raw = _table(raw, "architecture")
    _exact_keys(
        architecture_raw,
        section="architecture",
        required={"layers", "activation", "initialization"},
    )
    layers = tuple(int(value) for value in architecture_raw["layers"])
    if (
        len(layers) < 3
        or layers[0] != 3
        or layers[-1] != 1
        or any(value <= 0 for value in layers)
    ):
        raise ValueError(
            "architecture.layers must be [3, hidden..., 1] with positive widths"
        )
    if architecture_raw["activation"] != ACTIVATION:
        raise ValueError(f"architecture.activation must be {ACTIVATION!r}")
    if architecture_raw["initialization"] != INITIALIZATION:
        raise ValueError(f"architecture.initialization must be {INITIALIZATION!r}")
    architecture = Architecture(
        layers=layers,
        activation=str(architecture_raw["activation"]),
        initialization=str(architecture_raw["initialization"]),
    )

    ansatz_raw = _table(raw, "ansatz")
    _exact_keys(ansatz_raw, section="ansatz", required={"output_transform"})
    if ansatz_raw["output_transform"] != OUTPUT_TRANSFORM:
        raise ValueError(f"ansatz.output_transform must be {OUTPUT_TRANSFORM!r}")
    ansatz = Ansatz(output_transform=str(ansatz_raw["output_transform"]))

    collocation_raw = _table(raw, "collocation")
    collocation_required = {
        "Nxx0",
        "Nxx1",
        "Nxx2",
        "xx0_sampling",
        "xx0_min",
        "xx0_max",
        "xx1_min",
        "xx1_max",
        "xx2_min",
        "xx2_max",
        "boundary_xx0_min",
        "boundary_xx1_epsilon",
        "xx1_axis_delta_min",
        "xx1_axis_delta_max",
    }
    _exact_keys(
        collocation_raw,
        section="collocation",
        required=collocation_required,
        optional={"xx0_cut", "Nxx0_inner"},
    )
    sampling = str(collocation_raw["xx0_sampling"])
    if sampling not in XX0_SAMPLING_MODES:
        raise ValueError(
            f"collocation.xx0_sampling must be one of {XX0_SAMPLING_MODES}"
        )
    Nxx0 = _positive_int(collocation_raw["Nxx0"], "collocation.Nxx0")
    xx0_cut = (
        None if "xx0_cut" not in collocation_raw else float(collocation_raw["xx0_cut"])
    )
    Nxx0_inner = (
        None
        if "Nxx0_inner" not in collocation_raw
        else _positive_int(
            collocation_raw["Nxx0_inner"],
            "collocation.Nxx0_inner",
        )
    )
    xx0_min = float(collocation_raw["xx0_min"])
    xx0_max = float(collocation_raw["xx0_max"])
    if not 0.0 <= xx0_min < xx0_max <= 1.0:
        raise ValueError("collocation xx0 bounds must satisfy 0 <= min < max <= 1")
    if sampling == "uniform":
        if xx0_cut is not None or Nxx0_inner is not None:
            raise ValueError("uniform sampling must not set xx0_cut or Nxx0_inner")
    else:
        if xx0_cut is None or not xx0_min < xx0_cut < xx0_max:
            raise ValueError("two-zone sampling requires xx0_min < xx0_cut < xx0_max")
        if Nxx0_inner is None or not 0 < Nxx0_inner < Nxx0:
            raise ValueError("two-zone sampling requires 0 < Nxx0_inner < Nxx0")
    xx1_min = float(collocation_raw["xx1_min"])
    xx1_max = float(collocation_raw["xx1_max"])
    xx2_min = float(collocation_raw["xx2_min"])
    xx2_max = float(collocation_raw["xx2_max"])
    if not 0.0 <= xx1_min < xx1_max <= math.pi:
        raise ValueError("collocation xx1 bounds must lie in [0, pi]")
    if not -math.pi <= xx2_min < xx2_max <= math.pi:
        raise ValueError("collocation xx2 bounds must lie in [-pi, pi]")
    boundary_xx0_min = float(collocation_raw["boundary_xx0_min"])
    boundary_xx1_epsilon = _positive(
        collocation_raw["boundary_xx1_epsilon"],
        "collocation.boundary_xx1_epsilon",
    )
    delta_min = _positive(
        collocation_raw["xx1_axis_delta_min"],
        "collocation.xx1_axis_delta_min",
    )
    delta_max = _positive(
        collocation_raw["xx1_axis_delta_max"],
        "collocation.xx1_axis_delta_max",
    )
    if not xx0_min < boundary_xx0_min <= xx0_max:
        raise ValueError("collocation.boundary_xx0_min must lie inside the xx0 domain")
    if not 0.0 < boundary_xx1_epsilon < 0.5 * math.pi:
        raise ValueError("collocation.boundary_xx1_epsilon must lie in (0, pi/2)")
    if not 0.0 < delta_min < delta_max < 0.5 * math.pi:
        raise ValueError("xx1-axis deltas must satisfy 0 < min < max < pi/2")
    collocation = Collocation(
        Nxx0=Nxx0,
        Nxx1=_positive_int(collocation_raw["Nxx1"], "collocation.Nxx1"),
        Nxx2=_positive_int(collocation_raw["Nxx2"], "collocation.Nxx2"),
        xx0_sampling=sampling,
        xx0_cut=xx0_cut,
        Nxx0_inner=Nxx0_inner,
        xx0_min=xx0_min,
        xx0_max=xx0_max,
        xx1_min=xx1_min,
        xx1_max=xx1_max,
        xx2_min=xx2_min,
        xx2_max=xx2_max,
        boundary_xx0_min=boundary_xx0_min,
        boundary_xx1_epsilon=boundary_xx1_epsilon,
        xx1_axis_delta_min=delta_min,
        xx1_axis_delta_max=delta_max,
    )

    training_raw = _table(raw, "training")
    training_keys = {
        "seed",
        "adam_steps",
        "learning_rate",
        "min_learning_rate",
        "gradient_clip_value",
        "ssbroyden_steps",
        "ssbroyden_rtol",
        "ssbroyden_atol",
        "log_every",
        "checkpoint_every",
    }
    _exact_keys(training_raw, section="training", required=training_keys)
    learning_rate = _positive(training_raw["learning_rate"], "training.learning_rate")
    min_learning_rate = _positive(
        training_raw["min_learning_rate"], "training.min_learning_rate"
    )
    if min_learning_rate > learning_rate:
        raise ValueError("training.min_learning_rate must not exceed learning_rate")
    training = Training(
        seed=_nonnegative_int(training_raw["seed"], "training.seed"),
        adam_steps=_nonnegative_int(training_raw["adam_steps"], "training.adam_steps"),
        learning_rate=learning_rate,
        min_learning_rate=min_learning_rate,
        gradient_clip_value=_positive(
            training_raw["gradient_clip_value"], "training.gradient_clip_value"
        ),
        ssbroyden_steps=_nonnegative_int(
            training_raw["ssbroyden_steps"], "training.ssbroyden_steps"
        ),
        ssbroyden_rtol=_positive(
            training_raw["ssbroyden_rtol"], "training.ssbroyden_rtol"
        ),
        ssbroyden_atol=_positive(
            training_raw["ssbroyden_atol"], "training.ssbroyden_atol"
        ),
        log_every=_positive_int(training_raw["log_every"], "training.log_every"),
        checkpoint_every=_positive_int(
            training_raw["checkpoint_every"], "training.checkpoint_every"
        ),
    )

    continuation_raw = _table(raw, "continuation")
    _exact_keys(continuation_raw, section="continuation", required={"require_resume"})
    if not isinstance(continuation_raw["require_resume"], bool):
        raise ValueError("continuation.require_resume must be a boolean")

    return RunConfig(
        schema_version=SCHEMA_VERSION,
        name=str(raw["name"]),
        dtype=DTYPE,
        geometry=geometry,
        physics=physics,
        architecture=architecture,
        ansatz=ansatz,
        collocation=collocation,
        training=training,
        continuation=Continuation(require_resume=continuation_raw["require_resume"]),
        source_path=source_path,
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
    """Apply the deliberately small command-line override surface."""

    if run.is_multistage:
        assert isinstance(run.architecture, MultistageArchitecture)
        assert isinstance(run.collocation, MultistageCollocation)
        assert isinstance(run.training, MultistageTraining)

        stages = [deepcopy(stage) for stage in run.architecture.stages]
        new_n0 = run.collocation.Nxx0
        new_n1 = run.collocation.Nxx1
        new_n2 = run.collocation.Nxx2

        if Nxx0 is not None:
            new_n0 = _positive_int(Nxx0, "--Nxx0")
            if new_n0 < 2:
                raise ValueError("--Nxx0 must be >= 2")
            base_n0 = run.collocation.Nxx0
            for stage in stages:
                stage["Nxx0"] = max(2, int(round(int(stage["Nxx0"]) * new_n0 / base_n0)))
        if Nxx1 is not None:
            new_n1 = _positive_int(Nxx1, "--Nxx1")
            if new_n1 < 2:
                raise ValueError("--Nxx1 must be >= 2")
            base_n1 = run.collocation.Nxx1
            for stage in stages:
                stage["Nxx1"] = max(2, int(round(int(stage["Nxx1"]) * new_n1 / base_n1)))
        if Nxx2 is not None:
            new_n2 = _positive_int(Nxx2, "--Nxx2")
            if new_n2 < 2:
                raise ValueError("--Nxx2 must be >= 2")
            base_n2 = run.collocation.Nxx2
            for stage in stages:
                stage["Nxx2"] = max(2, int(round(int(stage["Nxx2"]) * new_n2 / base_n2)))
        if adam_steps is not None:
            _nonnegative_int(adam_steps, "--adam-steps")
        if ssbroyden_steps is not None:
            steps_val = _nonnegative_int(ssbroyden_steps, "--ssbroyden-steps")
            for stage in stages:
                if not stage["freeze_trunk"]:
                    stage["steps"] = steps_val

        validated_stages = tuple(
            _validate_multistage_stage(stage, idx, allow_small_nxx2=(Nxx2 is not None))
            for idx, stage in enumerate(stages)
        )
        collocation = replace(
            run.collocation,
            Nxx0=new_n0,
            Nxx1=new_n1,
            Nxx2=new_n2,
        )
        training = replace(
            run.training,
            seed=(
                run.training.seed
                if seed is None
                else _nonnegative_int(seed, "--seed")
            ),
        )
        architecture = replace(run.architecture, stages=validated_stages)
        settings = run.global_operator
        if settings and settings.patch_counts and (Nxx0 is not None or Nxx1 is not None):
            radial_ratio = new_n0 / run.collocation.Nxx0
            polar_ratio = new_n1 / run.collocation.Nxx1
            factors = (radial_ratio, polar_ratio, radial_ratio, polar_ratio)
            counts = tuple(tuple(max(2, round(n * f)) for n, f in zip(row, factors, strict=True))
                           for row in settings.patch_counts)
            settings = replace(settings, patch_counts=counts)
        return replace(
            run,
            architecture=architecture,
            global_operator=settings,
            collocation=collocation,
            training=training,
        )

    assert isinstance(run.collocation, Collocation)
    assert isinstance(run.training, Training)
    collocation = replace(
        run.collocation,
        Nxx0=(run.collocation.Nxx0 if Nxx0 is None else _positive_int(Nxx0, "--Nxx0")),
        Nxx1=(run.collocation.Nxx1 if Nxx1 is None else _positive_int(Nxx1, "--Nxx1")),
        Nxx2=(run.collocation.Nxx2 if Nxx2 is None else _positive_int(Nxx2, "--Nxx2")),
    )
    if collocation.xx0_sampling == "two-zone":
        assert collocation.Nxx0_inner is not None
        if collocation.Nxx0_inner >= collocation.Nxx0:
            raise ValueError(
                "--Nxx0 must remain greater than the configured " "two-zone Nxx0_inner"
            )
    training = replace(
        run.training,
        seed=(run.training.seed if seed is None else _nonnegative_int(seed, "--seed")),
        adam_steps=(
            run.training.adam_steps
            if adam_steps is None
            else _nonnegative_int(adam_steps, "--adam-steps")
        ),
        ssbroyden_steps=(
            run.training.ssbroyden_steps
            if ssbroyden_steps is None
            else _nonnegative_int(ssbroyden_steps, "--ssbroyden-steps")
        ),
    )
    return replace(run, collocation=collocation, training=training)


def source_parameter_dict(physics: Physics) -> dict[str, float]:
    """Return parameters in the stable order expected by NRPy source expressions."""

    values = asdict(physics)
    excluded = {
        "model",
        "residual",
        "theta_axis_regularity_weight",
        "phi_periodicity_weight",
        "outer_robin_weight",
        "outer_robin_scale",
    }
    return {key: float(value) for key, value in values.items() if key not in excluded}
