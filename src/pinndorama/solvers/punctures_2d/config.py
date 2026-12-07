"""Validated TOML configuration for the publication 2D SinhSymTP solver."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
from pathlib import Path
import tomllib
from typing import Any, Mapping

SCHEMA_VERSION = 2
MULTISTAGE_SCHEMA_VERSION = 3
SUPPORTED_SCHEMA_VERSIONS = {SCHEMA_VERSION, MULTISTAGE_SCHEMA_VERSION}
DTYPE = "float64"
OUTPUT_TRANSFORM = "smooth_inverse_radius"
ACTIVATION = "tanh"
RESIDUAL = "divergence_form_J_R_H"
MULTISTAGE_STAGE_ARCHS = {"tapered_cosine_rf_tanh", "rf_tanh_2d"}
MULTISTAGE_OPTIMIZERS = {"varpro", "varpro_lm", "ssbroyden"}
RESIDUAL_WEIGHTINGS = {
    "sqrt_axis_balanced",
    "cylindrical_axis_balanced",
    "axis_balanced",
    "unweighted",
}
RADIAL_BASIS_MODES = {"legacy", "overlap"}

# Defaults exist only to make the numerical helper functions convenient to use.
# Publication training always obtains these values from a checked-in TOML file.
DEFAULT_GEOMETRY = {"AMAX": 1.0e6, "bScale": 2.5, "SINHWAA": 0.07}
DEFAULT_PHYSICS = {
    "bare_mass_0": 0.5,
    "bare_mass_1": 0.5,
    "zPunc": 2.5,
    "P0_x": 0.0,
    "P0_y": 0.0,
    "P0_z": 0.0,
    "P1_x": 0.0,
    "P1_y": 0.0,
    "P1_z": 0.0,
    "S0_x": 0.0,
    "S0_y": 0.0,
    "S0_z": 0.2,
    "S1_x": 0.0,
    "S1_y": 0.0,
    "S1_z": -0.15,
}

# Numerical helper defaults. They are deliberately not a second training
# configuration: ``train.py`` always loads a TOML and passes its values.
AMAX = DEFAULT_GEOMETRY["AMAX"]
bScale = DEFAULT_GEOMETRY["bScale"]
SINHWAA = DEFAULT_GEOMETRY["SINHWAA"]
Nxx0 = 128
Nxx1 = 128
Nparity = 64
Nxx1_outer = 128
xx0_min = 0.0
xx0_max = 1.0
xx1_min = 0.0
xx1_max = math.pi
xx1_parity_delta_min = 0.0
xx1_parity_delta_max = 0.1


def source_parameter_dict() -> dict[str, float]:
    """Return the source defaults used only by standalone expression helpers."""

    return {**DEFAULT_GEOMETRY, **DEFAULT_PHYSICS}


class ConfigError(ValueError):
    """Raised when a publication configuration is incomplete or inconsistent."""


@dataclass(frozen=True)
class SolverConfig:
    """Deeply validated solver configuration."""

    path: Path
    name: str
    dtype: str
    geometry: dict[str, Any]
    physics: dict[str, float]
    architecture: dict[str, Any]
    ansatz: dict[str, Any]
    loss: dict[str, Any]
    collocation: dict[str, Any]
    training: dict[str, Any]
    schema_version: int = SCHEMA_VERSION

    @property
    def is_multistage(self) -> bool:
        return self.schema_version == MULTISTAGE_SCHEMA_VERSION

    def with_overrides(
        self,
        *,
        Nxx0: int | None = None,
        Nxx1: int | None = None,
        seed: int | None = None,
        adam_steps: int | None = None,
        ssbroyden_steps: int | None = None,
    ) -> "SolverConfig":
        """Return a validated copy with the allowed command-line overrides."""

        raw = self.as_dict()
        if self.is_multistage:
            if Nxx0 is not None:
                target_n0 = _integer(Nxx0, "collocation.Nxx0", minimum=2)
                base_n0 = int(raw["collocation"]["Nxx0"])
                raw["collocation"]["Nxx0"] = target_n0
                for stage in raw["architecture"]["stages"]:
                    scaled = int(round(int(stage["Nxx0"]) * target_n0 / base_n0))
                    stage["Nxx0"] = max(2, scaled)
            if Nxx1 is not None:
                target_n1 = _integer(Nxx1, "collocation.Nxx1", minimum=2)
                base_n1 = int(raw["collocation"]["Nxx1"])
                raw["collocation"]["Nxx1"] = target_n1
                for stage in raw["architecture"]["stages"]:
                    scaled = int(round(int(stage["Nxx1"]) * target_n1 / base_n1))
                    stage["Nxx1"] = max(2, scaled)
            if seed is not None:
                raw["training"]["seed"] = seed
            if adam_steps is not None:
                _integer(adam_steps, "training.adam_steps", minimum=0)
            if ssbroyden_steps is not None:
                steps_val = _integer(
                    ssbroyden_steps, "training.ssbroyden_steps", minimum=0
                )
                for stage in raw["architecture"]["stages"]:
                    if not stage["freeze_trunk"]:
                        stage["steps"] = steps_val
            return _validate(raw, self.path)

        if Nxx0 is not None:
            raw["collocation"]["Nxx0"] = Nxx0
        if Nxx1 is not None:
            raw["collocation"]["Nxx1"] = Nxx1
        if seed is not None:
            raw["training"]["seed"] = seed
        if adam_steps is not None:
            raw["training"]["adam_steps"] = adam_steps
        if ssbroyden_steps is not None:
            raw["training"]["ssbroyden_steps"] = ssbroyden_steps
        return _validate(raw, self.path)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "dtype": self.dtype,
            "geometry": deepcopy(self.geometry),
            "physics": deepcopy(self.physics),
            "architecture": deepcopy(self.architecture),
            "ansatz": deepcopy(self.ansatz),
            "loss": deepcopy(self.loss),
            "collocation": deepcopy(self.collocation),
            "training": deepcopy(self.training),
        }


_TOP_LEVEL = {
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
_SECTION_KEYS = {
    "geometry": {"coordinate_system", "AMAX", "bScale", "SINHWAA"},
    "physics": set(DEFAULT_PHYSICS),
    "architecture": {"layers", "activation", "initialization"},
    "ansatz": {"output_transform"},
    "loss": {
        "interior_residual",
        "interior_weight",
        "theta_parity_weight",
        "outer_robin_weight",
        "outer_robin_scale",
    },
    "collocation": {
        "sampling",
        "Nxx0",
        "Nxx1",
        "xx0_min",
        "xx0_max",
        "xx1_min",
        "xx1_max",
        "xx1_parity_delta_max",
    },
    "training": {
        "seed",
        "adam_steps",
        "adam_learning_rate",
        "adam_min_learning_rate",
        "gradient_clip",
        "ssbroyden_steps",
        "ssbroyden_rtol",
        "ssbroyden_atol",
        "log_every",
        "checkpoint_every",
    },
}
_SECTION_KEYS_V3 = {
    "geometry": {"coordinate_system", "AMAX", "bScale", "SINHWAA"},
    "physics": set(DEFAULT_PHYSICS),
    "architecture": {"kind", "activation", "stages"},
    "ansatz": {"output_transform"},
    "loss": {
        "interior_residual",
        "residual_weighting",
        "interior_weight",
        "theta_parity_weight",
        "outer_robin_weight",
        "outer_robin_scale",
    },
    "collocation": {
        "sampling",
        "Nxx0",
        "Nxx1",
        "spectrum_Nxx0",
        "spectrum_Nxx1",
        "xx0_min",
        "xx0_max",
        "xx1_min",
        "xx1_max",
        "xx1_parity_delta_max",
    },
    "training": {
        "seed",
        "anti_alias_guard",
        "lm_init_damping",
        "ssbroyden_rtol",
        "ssbroyden_atol",
        "log_every",
        "save_stage_checkpoints",
    },
}
_STAGE_KEYS_TAPERED_COSINE = {
    "arch",
    "n_core",
    "n_outer",
    "m_full",
    "m_max",
    "omega",
    "core_max",
    "Nxx0",
    "Nxx1",
    "optimizer",
    "steps",
    "freeze_trunk",
    "max_stage_amplitude",
}
_STAGE_KEYS_RF_2D = {
    "arch",
    "width",
    "omega",
    "omega_ang",
    "core_max",
    "Nxx0",
    "Nxx1",
    "optimizer",
    "steps",
    "freeze_trunk",
    "max_stage_amplitude",
}


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"[{name}] must be a TOML table")
    return dict(value)


def _require_exact_keys(raw: Mapping[str, Any], expected: set[str], name: str) -> None:
    missing = sorted(expected - set(raw))
    unknown = sorted(set(raw) - expected)
    if missing:
        raise ConfigError(f"{name} is missing keys: {', '.join(missing)}")
    if unknown:
        raise ConfigError(f"{name} has unknown keys: {', '.join(unknown)}")


def _real(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ConfigError(f"{name} must be finite")
    if positive and result <= 0.0:
        raise ConfigError(f"{name} must be positive")
    return result


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _boolean(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{name} must be a boolean")
    return value


def _validate_stage(raw_stage: Any, index: int) -> dict[str, Any]:
    prefix = f"architecture.stages[{index}]"
    stage = _mapping(raw_stage, prefix)
    arch = stage.get("arch")
    if arch not in MULTISTAGE_STAGE_ARCHS:
        choices = ", ".join(sorted(MULTISTAGE_STAGE_ARCHS))
        raise ConfigError(f"{prefix}.arch must be one of: {choices}")

    if arch == "tapered_cosine_rf_tanh":
        allowed = _STAGE_KEYS_TAPERED_COSINE | {"radial_basis"}
        missing = sorted(_STAGE_KEYS_TAPERED_COSINE - set(stage))
        unknown = sorted(set(stage) - allowed)
        if missing:
            raise ConfigError(f"{prefix} is missing keys: {', '.join(missing)}")
        if unknown:
            raise ConfigError(f"{prefix} has unknown keys: {', '.join(unknown)}")
        stage["n_core"] = _integer(stage["n_core"], f"{prefix}.n_core", minimum=1)
        stage["n_outer"] = _integer(stage["n_outer"], f"{prefix}.n_outer", minimum=0)
        stage["m_full"] = _integer(stage["m_full"], f"{prefix}.m_full", minimum=0)
        stage["m_max"] = _integer(stage["m_max"], f"{prefix}.m_max", minimum=0)
        if stage["m_full"] > stage["m_max"]:
            raise ConfigError(f"{prefix}.m_full cannot exceed {prefix}.m_max")
        stage["omega"] = _real(stage["omega"], f"{prefix}.omega", positive=True)
        radial_basis = stage.get("radial_basis", "legacy")
        if not isinstance(radial_basis, str) or radial_basis not in RADIAL_BASIS_MODES:
            choices = ", ".join(sorted(RADIAL_BASIS_MODES))
            raise ConfigError(f"{prefix}.radial_basis must be one of: {choices}")
        stage["radial_basis"] = radial_basis
    else:
        _require_exact_keys(stage, _STAGE_KEYS_RF_2D, prefix)
        stage["width"] = _integer(stage["width"], f"{prefix}.width", minimum=1)
        stage["omega"] = _real(stage["omega"], f"{prefix}.omega", positive=True)
        stage["omega_ang"] = _real(
            stage["omega_ang"], f"{prefix}.omega_ang", positive=True
        )

    core_max = _real(stage["core_max"], f"{prefix}.core_max", positive=True)
    if core_max > 1.0:
        raise ConfigError(f"{prefix}.core_max must lie in (0.0, 1.0]")
    stage["core_max"] = core_max

    stage["Nxx0"] = _integer(stage["Nxx0"], f"{prefix}.Nxx0", minimum=2)
    stage["Nxx1"] = _integer(stage["Nxx1"], f"{prefix}.Nxx1", minimum=2)
    stage["steps"] = _integer(stage["steps"], f"{prefix}.steps", minimum=0)
    stage["freeze_trunk"] = _boolean(stage["freeze_trunk"], f"{prefix}.freeze_trunk")
    stage["max_stage_amplitude"] = _real(
        stage["max_stage_amplitude"], f"{prefix}.max_stage_amplitude", positive=True
    )

    optimizer = stage["optimizer"]
    if optimizer not in MULTISTAGE_OPTIMIZERS:
        choices = ", ".join(sorted(MULTISTAGE_OPTIMIZERS))
        raise ConfigError(f"{prefix}.optimizer must be one of: {choices}")
    if stage["freeze_trunk"] and optimizer != "varpro":
        raise ConfigError(
            f"{prefix} has freeze_trunk=true and requires optimizer='varpro'"
        )
    if (not stage["freeze_trunk"]) and optimizer not in {"varpro_lm", "ssbroyden"}:
        raise ConfigError(
            f"{prefix} has freeze_trunk=false and requires optimizer 'varpro_lm' or 'ssbroyden'"
        )
    return stage


def _validate(raw_input: Mapping[str, Any], path: Path) -> SolverConfig:
    raw = deepcopy(dict(raw_input))
    _require_exact_keys(raw, _TOP_LEVEL, "configuration")
    schema_version = raw["schema_version"]
    if (
        isinstance(schema_version, bool)
        or schema_version not in SUPPORTED_SCHEMA_VERSIONS
    ):
        raise ConfigError(
            f"schema_version must be {SCHEMA_VERSION} or {MULTISTAGE_SCHEMA_VERSION}, "
            f"got {schema_version!r}"
        )
    multistage = schema_version == MULTISTAGE_SCHEMA_VERSION

    if not isinstance(raw["name"], str) or not raw["name"].strip():
        raise ConfigError("name must be a non-empty string")
    if raw["dtype"] != DTYPE:
        raise ConfigError(f"dtype must be {DTYPE!r}")

    section_keys = _SECTION_KEYS_V3 if multistage else _SECTION_KEYS
    sections: dict[str, dict[str, Any]] = {}
    for section_name, expected_keys in section_keys.items():
        section = _mapping(raw[section_name], section_name)
        _require_exact_keys(section, expected_keys, f"[{section_name}]")
        sections[section_name] = section

    geometry = sections["geometry"]
    if geometry["coordinate_system"] != "SinhSymTP":
        raise ConfigError("geometry.coordinate_system must be 'SinhSymTP'")
    for key in ("AMAX", "bScale", "SINHWAA"):
        geometry[key] = _real(geometry[key], f"geometry.{key}", positive=True)

    physics = sections["physics"]
    for key in _SECTION_KEYS["physics"]:
        physics[key] = _real(
            physics[key],
            f"physics.{key}",
            positive=key.startswith("bare_mass"),
        )
    if physics["zPunc"] <= 0.0:
        raise ConfigError("physics.zPunc must be positive")

    ansatz = sections["ansatz"]
    if ansatz["output_transform"] != OUTPUT_TRANSFORM:
        raise ConfigError(f"ansatz.output_transform must be {OUTPUT_TRANSFORM!r}")

    loss = sections["loss"]
    if loss["interior_residual"] != RESIDUAL:
        raise ConfigError(f"loss.interior_residual must be {RESIDUAL!r}")
    if loss["outer_robin_scale"] != "one_plus_r":
        raise ConfigError("loss.outer_robin_scale must be 'one_plus_r'")
    if multistage and loss["residual_weighting"] not in RESIDUAL_WEIGHTINGS:
        choices = ", ".join(sorted(RESIDUAL_WEIGHTINGS))
        raise ConfigError(f"loss.residual_weighting must be one of: {choices}")
    for key in ("interior_weight", "theta_parity_weight", "outer_robin_weight"):
        loss[key] = _real(loss[key], f"loss.{key}", positive=True)

    collocation = sections["collocation"]
    if collocation["sampling"] != "cell_centered":
        raise ConfigError("collocation.sampling must be 'cell_centered'")
    for key in ("Nxx0", "Nxx1"):
        collocation[key] = _integer(collocation[key], f"collocation.{key}", minimum=2)
    for key in (
        "xx0_min",
        "xx0_max",
        "xx1_min",
        "xx1_max",
        "xx1_parity_delta_max",
    ):
        collocation[key] = _real(collocation[key], f"collocation.{key}")
    if not collocation["xx0_min"] < collocation["xx0_max"]:
        raise ConfigError("collocation xx0_min must be smaller than xx0_max")
    if not collocation["xx1_min"] < collocation["xx1_max"]:
        raise ConfigError("collocation xx1_min must be smaller than xx1_max")
    if collocation["xx1_parity_delta_max"] <= 0.0:
        raise ConfigError("collocation.xx1_parity_delta_max must be positive")

    architecture = sections["architecture"]
    training = sections["training"]

    if multistage:
        for key in ("spectrum_Nxx0", "spectrum_Nxx1"):
            collocation[key] = _integer(
                collocation[key], f"collocation.{key}", minimum=16
            )
        if architecture["kind"] != "multistage":
            raise ConfigError("architecture.kind must be 'multistage'")
        if architecture["activation"] != ACTIVATION:
            raise ConfigError(f"architecture.activation must be {ACTIVATION!r}")
        raw_stages = architecture["stages"]
        if not isinstance(raw_stages, list) or not raw_stages:
            raise ConfigError("architecture.stages must be a non-empty list of tables")
        architecture["stages"] = [
            _validate_stage(raw_stage, idx) for idx, raw_stage in enumerate(raw_stages)
        ]

        training["seed"] = _integer(training["seed"], "training.seed")
        training["anti_alias_guard"] = _boolean(
            training["anti_alias_guard"], "training.anti_alias_guard"
        )
        training["save_stage_checkpoints"] = _boolean(
            training["save_stage_checkpoints"], "training.save_stage_checkpoints"
        )
        training["log_every"] = _integer(
            training["log_every"], "training.log_every", minimum=1
        )
        for key in ("lm_init_damping", "ssbroyden_rtol", "ssbroyden_atol"):
            training[key] = _real(training[key], f"training.{key}", positive=True)
    else:
        layers = architecture["layers"]
        if (
            not isinstance(layers, list)
            or len(layers) < 2
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value <= 0
                for value in layers
            )
        ):
            raise ConfigError("architecture.layers must be a list of positive integers")
        if layers[0] != 2 or layers[-1] != 1:
            raise ConfigError("architecture.layers must start with 2 and end with 1")
        if architecture["activation"] != ACTIVATION:
            raise ConfigError(f"architecture.activation must be {ACTIVATION!r}")
        if architecture["initialization"] not in {"he", "xavier"}:
            raise ConfigError("architecture.initialization must be 'he' or 'xavier'")
        architecture["layers"] = [int(value) for value in layers]

        training["seed"] = _integer(training["seed"], "training.seed")
        for key in ("adam_steps", "ssbroyden_steps"):
            training[key] = _integer(training[key], f"training.{key}")
        for key in ("log_every", "checkpoint_every"):
            training[key] = _integer(training[key], f"training.{key}", minimum=1)
        for key in (
            "adam_learning_rate",
            "adam_min_learning_rate",
            "gradient_clip",
            "ssbroyden_rtol",
            "ssbroyden_atol",
        ):
            training[key] = _real(training[key], f"training.{key}", positive=True)
        if training["adam_min_learning_rate"] > training["adam_learning_rate"]:
            raise ConfigError("Adam minimum learning rate cannot exceed its initial rate")

    return SolverConfig(
        path=path,
        name=raw["name"],
        dtype=raw["dtype"],
        geometry=geometry,
        physics=physics,
        architecture=architecture,
        ansatz=ansatz,
        loss=loss,
        collocation=collocation,
        training=training,
        schema_version=int(schema_version),
    )


def load_config(path: str | Path) -> SolverConfig:
    """Read and validate one publication TOML configuration."""

    config_path = Path(path).expanduser().resolve()
    try:
        with config_path.open("rb") as file:
            raw = tomllib.load(file)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ConfigError(f"could not read {config_path}: {error}") from error
    return _validate(raw, config_path)


def immutable_metadata(solver_config: SolverConfig) -> dict[str, Any]:
    """Return checkpoint fields that must match on continuation."""

    return {
        "dtype": solver_config.dtype,
        "architecture": deepcopy(solver_config.architecture),
        "geometry": deepcopy(solver_config.geometry),
        "physics": deepcopy(solver_config.physics),
        "ansatz": deepcopy(solver_config.ansatz),
    }


def enable_jax_x64() -> None:
    """Enable JAX float64 before any arrays are constructed."""

    from jax import config as jax_config

    jax_config.update("jax_enable_x64", True)


def jax_dtype():
    enable_jax_x64()
    import jax.numpy as jnp

    return jnp.float64
