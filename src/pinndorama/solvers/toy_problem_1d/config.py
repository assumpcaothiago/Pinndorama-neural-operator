"""Validated configuration for the 1D SinhSpherical toy solver."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
from pathlib import Path
import tomllib
from typing import Any, Mapping

SCHEMA_VERSION = 4
MULTISTAGE_SCHEMA_VERSION = 5
SUPPORTED_SCHEMA_VERSIONS = {SCHEMA_VERSION, MULTISTAGE_SCHEMA_VERSION}
DTYPE = "float64"
ACTIVATION = "tanh"
OUTPUT_TRANSFORM = "smooth_inverse_radius"
RESIDUAL = "r_squared_times_spherical_pde"
OUTER_BOUNDARY_CONDITIONS = {"first_order_robin", "second_order_robin"}
OUTER_BOUNDARY_REGIONS = {"endpoint", "radial_band"}
MULTISTAGE_STAGE_ARCHS = {"rf_tanh", "tanh"}
MULTISTAGE_OPTIMIZERS = {"varpro", "varpro_lm", "ssbroyden"}
RESIDUAL_WEIGHTINGS = {"ansatz_balanced", "unweighted"}


class ConfigError(ValueError):
    """Raised when a toy-problem configuration violates its schema."""


@dataclass(frozen=True)
class SolverConfig:
    """Fully validated configuration for one non-parametric run."""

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
        seed: int | None = None,
        adam_steps: int | None = None,
        ssbroyden_steps: int | None = None,
    ) -> "SolverConfig":
        raw = self.as_dict()
        if self.is_multistage:
            if Nxx0 is not None:
                target_n = _integer(Nxx0, "collocation.Nxx0", minimum=2)
                base_n = int(raw["collocation"]["Nxx0"])
                raw["collocation"]["Nxx0"] = target_n
                for stage in raw["architecture"]["stages"]:
                    scaled = int(round(int(stage["Nxx0"]) * target_n / base_n))
                    stage["Nxx0"] = max(2, scaled)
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
_SECTION_KEYS_V4 = {
    "geometry": {"coordinate_system", "AMPL", "SINHW"},
    "physics": {"m"},
    "architecture": {"layers", "activation", "initialization"},
    "ansatz": {"output_transform"},
    "collocation": {"sampling", "Nxx0", "xx0_min", "xx0_max"},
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
_SECTION_KEYS_V5 = {
    "geometry": {"coordinate_system", "AMPL", "SINHW"},
    "physics": {"m"},
    "architecture": {"kind", "activation", "core_center_fraction", "stages"},
    "ansatz": {"output_transform"},
    "collocation": {"sampling", "Nxx0", "spectrum_Nxx0", "xx0_min", "xx0_max"},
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
_STAGE_KEYS_V5 = {
    "arch",
    "width",
    "omega",
    "Nxx0",
    "optimizer",
    "steps",
    "freeze_trunk",
    "max_stage_amplitude",
}


def _require_exact_keys(raw: Mapping[str, Any], expected: set[str], name: str) -> None:
    missing = sorted(expected - set(raw))
    unknown = sorted(set(raw) - expected)
    if missing:
        raise ConfigError(f"{name} is missing keys: {', '.join(missing)}")
    if unknown:
        raise ConfigError(f"{name} has unknown keys: {', '.join(unknown)}")


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"[{name}] must be a TOML table")
    return dict(value)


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


def _validate_loss(
    raw_loss: Any, geometry: Mapping[str, Any], *, multistage: bool
) -> dict[str, Any]:
    loss = _mapping(raw_loss, "loss")
    loss_common_keys = {
        "interior_residual",
        "interior_weight",
        "origin_regularity_weight",
        "outer_boundary_condition",
        "outer_boundary_region",
        "outer_boundary_weight",
    }
    if multistage:
        loss_common_keys.add("residual_weighting")
    missing_common = sorted(loss_common_keys - set(loss))
    if missing_common:
        raise ConfigError(f"[loss] is missing keys: {', '.join(missing_common)}")
    if loss["outer_boundary_region"] not in OUTER_BOUNDARY_REGIONS:
        choices = ", ".join(sorted(OUTER_BOUNDARY_REGIONS))
        raise ConfigError(f"loss.outer_boundary_region must be one of: {choices}")
    expected_loss_keys = set(loss_common_keys)
    if loss["outer_boundary_region"] == "radial_band":
        expected_loss_keys.add("outer_boundary_r_min")
    _require_exact_keys(loss, expected_loss_keys, "[loss]")

    if loss["interior_residual"] != RESIDUAL:
        raise ConfigError(f"loss.interior_residual must be {RESIDUAL!r}")
    if multistage and loss["residual_weighting"] not in RESIDUAL_WEIGHTINGS:
        choices = ", ".join(sorted(RESIDUAL_WEIGHTINGS))
        raise ConfigError(f"loss.residual_weighting must be one of: {choices}")
    if loss["outer_boundary_condition"] not in OUTER_BOUNDARY_CONDITIONS:
        choices = ", ".join(sorted(OUTER_BOUNDARY_CONDITIONS))
        raise ConfigError(f"loss.outer_boundary_condition must be one of: {choices}")
    for key in (
        "interior_weight",
        "origin_regularity_weight",
        "outer_boundary_weight",
    ):
        loss[key] = _real(loss[key], f"loss.{key}", positive=True)
    if loss["outer_boundary_region"] == "radial_band":
        loss["outer_boundary_r_min"] = _real(
            loss["outer_boundary_r_min"],
            "loss.outer_boundary_r_min",
            positive=True,
        )
        if loss["outer_boundary_r_min"] >= geometry["AMPL"]:
            raise ConfigError(
                "loss.outer_boundary_r_min must be smaller than geometry.AMPL"
            )
    return loss


def _validate(raw_input: Mapping[str, Any], path: Path) -> SolverConfig:
    raw = deepcopy(dict(raw_input))
    _require_exact_keys(raw, _TOP_LEVEL, "configuration")
    schema_version = raw["schema_version"]
    if isinstance(schema_version, bool) or schema_version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ConfigError(
            f"schema_version must be {SCHEMA_VERSION} or {MULTISTAGE_SCHEMA_VERSION}"
        )
    multistage = schema_version == MULTISTAGE_SCHEMA_VERSION

    if not isinstance(raw["name"], str) or not raw["name"].strip():
        raise ConfigError("name must be a non-empty string")
    if raw["dtype"] != DTYPE:
        raise ConfigError(f"dtype must be {DTYPE!r}")

    section_keys = _SECTION_KEYS_V5 if multistage else _SECTION_KEYS_V4
    sections: dict[str, dict[str, Any]] = {}
    for name, expected in section_keys.items():
        section = _mapping(raw[name], name)
        _require_exact_keys(section, expected, f"[{name}]")
        sections[name] = section

    geometry = sections["geometry"]
    if geometry["coordinate_system"] != "SinhSpherical":
        raise ConfigError("geometry.coordinate_system must be 'SinhSpherical'")
    for key in ("AMPL", "SINHW"):
        geometry[key] = _real(geometry[key], f"geometry.{key}", positive=True)

    physics = sections["physics"]
    physics["m"] = _real(physics["m"], "physics.m", positive=True)

    ansatz = sections["ansatz"]
    if ansatz["output_transform"] != OUTPUT_TRANSFORM:
        raise ConfigError(f"ansatz.output_transform must be {OUTPUT_TRANSFORM!r}")

    loss = _validate_loss(raw["loss"], geometry, multistage=multistage)
    sections["loss"] = loss

    collocation = sections["collocation"]
    if collocation["sampling"] != "cell_centered":
        raise ConfigError("collocation.sampling must be 'cell_centered'")
    collocation["Nxx0"] = _integer(collocation["Nxx0"], "collocation.Nxx0", minimum=2)
    for key in ("xx0_min", "xx0_max"):
        collocation[key] = _real(collocation[key], f"collocation.{key}")
    if collocation["xx0_min"] != 0.0 or collocation["xx0_max"] != 1.0:
        raise ConfigError("SinhSpherical collocation must span 0 <= xx0 <= 1")

    architecture = sections["architecture"]
    training = sections["training"]

    if multistage:
        collocation["spectrum_Nxx0"] = _integer(
            collocation["spectrum_Nxx0"], "collocation.spectrum_Nxx0", minimum=16
        )
        if architecture["kind"] != "multistage":
            raise ConfigError("architecture.kind must be 'multistage'")
        if architecture["activation"] != ACTIVATION:
            raise ConfigError(f"architecture.activation must be {ACTIVATION!r}")
        ccf = _real(
            architecture["core_center_fraction"], "architecture.core_center_fraction"
        )
        if not 0.0 <= ccf <= 1.0:
            raise ConfigError(
                "architecture.core_center_fraction must lie in [0.0, 1.0]"
            )
        architecture["core_center_fraction"] = ccf
        raw_stages = architecture["stages"]
        if not isinstance(raw_stages, list) or not raw_stages:
            raise ConfigError("architecture.stages must be a non-empty list of tables")
        validated_stages: list[dict[str, Any]] = []
        for idx, raw_stage in enumerate(raw_stages):
            stage = _mapping(raw_stage, f"architecture.stages[{idx}]")
            _require_exact_keys(stage, _STAGE_KEYS_V5, f"architecture.stages[{idx}]")
            if stage["arch"] not in MULTISTAGE_STAGE_ARCHS:
                choices = ", ".join(sorted(MULTISTAGE_STAGE_ARCHS))
                raise ConfigError(
                    f"architecture.stages[{idx}].arch must be one of: {choices}"
                )
            stage["width"] = _integer(
                stage["width"], f"architecture.stages[{idx}].width", minimum=1
            )
            stage["omega"] = _real(
                stage["omega"], f"architecture.stages[{idx}].omega", positive=True
            )
            stage["Nxx0"] = _integer(
                stage["Nxx0"], f"architecture.stages[{idx}].Nxx0", minimum=2
            )
            stage["steps"] = _integer(
                stage["steps"], f"architecture.stages[{idx}].steps", minimum=0
            )
            stage["freeze_trunk"] = _boolean(
                stage["freeze_trunk"], f"architecture.stages[{idx}].freeze_trunk"
            )
            stage["max_stage_amplitude"] = _real(
                stage["max_stage_amplitude"],
                f"architecture.stages[{idx}].max_stage_amplitude",
                positive=True,
            )
            optimizer = stage["optimizer"]
            if optimizer not in MULTISTAGE_OPTIMIZERS:
                choices = ", ".join(sorted(MULTISTAGE_OPTIMIZERS))
                raise ConfigError(
                    f"architecture.stages[{idx}].optimizer must be one of: {choices}"
                )
            if stage["freeze_trunk"] and optimizer != "varpro":
                raise ConfigError(
                    f"architecture.stages[{idx}] has freeze_trunk=true and requires optimizer='varpro'"
                )
            if (not stage["freeze_trunk"]) and optimizer not in {
                "varpro_lm",
                "ssbroyden",
            }:
                raise ConfigError(
                    f"architecture.stages[{idx}] has freeze_trunk=false and requires optimizer 'varpro_lm' or 'ssbroyden'"
                )
            validated_stages.append(stage)
        architecture["stages"] = validated_stages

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
        if layers[0] != 1 or layers[-1] != 1:
            raise ConfigError("architecture.layers must start with 1 and end with 1")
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
    config_path = Path(path).expanduser().resolve()
    try:
        with config_path.open("rb") as stream:
            raw = tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ConfigError(f"could not read {config_path}: {error}") from error
    return _validate(raw, config_path)


def immutable_metadata(solver_config: SolverConfig) -> dict[str, Any]:
    return {
        "dtype": solver_config.dtype,
        "architecture": deepcopy(solver_config.architecture),
        "geometry": deepcopy(solver_config.geometry),
        "physics": deepcopy(solver_config.physics),
        "ansatz": deepcopy(solver_config.ansatz),
    }


def enable_jax_x64() -> None:
    from jax import config as jax_config

    jax_config.update("jax_enable_x64", True)


def jax_dtype():
    enable_jax_x64()
    import jax.numpy as jnp

    return jnp.float64
