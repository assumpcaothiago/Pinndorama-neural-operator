"""Configuration for the staged branch–trunk pilot on the three spherical charts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from pathlib import Path
import tomllib
from typing import Any, Mapping

from . import config


@dataclass(frozen=True)
class NeuralStage:
    width: int
    depth: int
    rank: int
    scale: float
    steps: int
    learning_rate: float
    max_seconds: float | None = None
    lbfgs_steps: int = 0
    lbfgs_max_evals: int = 0
    lbfgs_history: int = 10
    lbfgs_gtol: float = 1e-12
    lbfgs_ftol: float = 0.0
    lbfgs_line_search: int = 12
    readout_steps: int = 0
    readout_cutoff: float = 1e-10
    feature_map: str = "local"
    m_max: int = 0
    zero_trunk_head: bool = False
    lm_steps: int = 0
    lm_directions: int = 0
    lm_damping: float = 0.01
    lm_max_trials: int = 0
    gauss_moment_weight: float = 0.0
    n_core: int = 0
    n_outer: int = 0
    k_full: int = 0
    k_max: int = 0
    core_max: float = 0.0
    omega: float = 0.0
    c06_guard: bool = False
    c06_profile_radial: bool = False
    shell_radii: tuple[float, ...] = ()
    shell_degrees: tuple[int, ...] = (0,)
    shell_moment_weight: float = 0.0
    shell_ntheta: int = 0

    def to_dict(self):
        settings = asdict(self)
        if not self.shell_radii:
            for key in ("shell_radii", "shell_moment_weight", "shell_ntheta"):
                del settings[key]
        if self.shell_degrees == (0,):
            del settings["shell_degrees"]
        return settings


@dataclass(frozen=True)
class GridSizes:
    ball_n0: int
    ball_n1: int
    ext_n0: int
    ext_n1: int
    n_phi: int


@dataclass(frozen=True)
class SamplingWidths:
    """Optional radial sampling map, separate from the field and scoring geometry."""
    sinhw_0: float | None = None
    sinhw_1: float | None = None
    sinhw_ext: float | None = None

    def to_dict(self):
        return {key: value for key, value in asdict(self).items() if value is not None}


@dataclass(frozen=True)
class NeuralRun:
    name: str
    source_path: Path
    science_config: str
    geometry: config.Geometry
    physics: config.Physics
    ansatz: config.Ansatz
    loss: config.LossConfig
    collocation: GridSizes
    stages: tuple[NeuralStage, ...]
    seed: int
    batch_size: int
    resume_mode: str
    zero_initial_field: bool = False
    residual_weighting: str = "mp01"
    sampling_widths: SamplingWidths = SamplingWidths()

    def to_dict(self) -> dict[str, Any]:
        """Expanded scientific contract suitable for JSON checkpoint metadata."""
        return {
            "schema_version": 1,
            "name": self.name,
            "dtype": "float64",
            "science_config": self.science_config,
            "geometry": self.geometry.to_dict(),
            "physics": self.physics.to_dict(),
            "ansatz": self.ansatz.to_dict(),
            "loss": {**self.loss.to_dict(), "residual_weighting": self.residual_weighting},
            "architecture": {
                "kind": "multipatch_branch_trunk",
                "activation": "tanh",
                "stages": [stage.to_dict() for stage in self.stages],
            },
            "collocation": {"sampling": "cell_centered", **asdict(self.collocation),
                            **self.sampling_widths.to_dict()},
            "training": {
                "optimizer": _optimizer_name(self.stages),
                "seed": self.seed,
                "batch_size": self.batch_size,
                "resume_mode": self.resume_mode,
                "zero_initial_field": self.zero_initial_field,
            },
        }


def _optimizer_name(stages):
    if all(s.feature_map == "c06_tensor" for s in stages):
        return "c06_radial_readout" if any(s.steps for s in stages) else "c06_readout"
    parts = ["adam"]
    if any(stage.lbfgs_steps for stage in stages):
        parts.append("lbfgs")
    if any(stage.readout_steps for stage in stages):
        parts.append("readout")
    if any(stage.lm_steps for stage in stages):
        parts.append("lm")
    if any(s.feature_map == "c06_tensor" for s in stages):
        parts.append("c06")
    return "_".join(parts)


def _positive_int(table: Mapping[str, Any], key: str, section: str) -> int:
    value = config._require_int(table, key, section)
    if value <= 0:
        raise ValueError(f"{section}.{key} must be positive")
    return value


def _stage(table: Mapping[str, Any], index: int, outer_radius=float("inf")) -> NeuralStage:
    section = f"architecture.stages[{index}]"
    if not isinstance(table, dict):
        raise ValueError(f"{section} must be a table")
    lbfgs_fields = {
        "lbfgs_steps", "lbfgs_max_evals", "lbfgs_history", "lbfgs_gtol", "lbfgs_ftol",
        "lbfgs_line_search",
    }
    lm_fields = {"lm_steps", "lm_directions", "lm_damping", "lm_max_trials"}
    shell_fields = {"shell_radii", "shell_moment_weight", "shell_ntheta", "shell_degrees"}
    basis_fields = {"n_core", "n_outer", "k_full", "k_max", "core_max", "omega", "c06_guard", "c06_profile_radial"}
    config._check_keys(table, section, {"width", "depth", "rank", "scale", "steps", "learning_rate"},
                       lbfgs_fields | lm_fields | basis_fields | shell_fields | {"max_seconds", "readout_steps", "readout_cutoff", "feature_map", "gauss_moment_weight", "m_max", "zero_trunk_head"})
    scale = config._require_float(table, "scale", section)
    learning_rate = config._require_float(table, "learning_rate", section)
    if min(scale, learning_rate) <= 0:
        raise ValueError(f"{section} scale and learning rate must both be positive")
    # When the finish is enabled, its tolerances and work budget are explicit inputs.
    lbfgs = {}
    if lbfgs_fields.intersection(table):
        missing = lbfgs_fields.difference(table)
        if missing:
            raise ValueError(f"{section} requires all L-BFGS settings, missing {sorted(missing)}")
        for key in ("lbfgs_steps", "lbfgs_max_evals", "lbfgs_history", "lbfgs_line_search"):
            lbfgs[key] = _positive_int(table, key, section)
        if lbfgs["lbfgs_max_evals"] < 2:
            raise ValueError(f"{section}.lbfgs_max_evals must be at least 2")
        for key in ("lbfgs_gtol", "lbfgs_ftol"):
            lbfgs[key] = config._require_float(table, key, section)
            if lbfgs[key] < 0:
                raise ValueError(f"{section}.{key} must be nonnegative")
    readout = {}
    if "readout_steps" in table or "readout_cutoff" in table:
        readout["readout_steps"] = _positive_int(table, "readout_steps", section)
        cutoff = config._require_float(table, "readout_cutoff", section)
        if not 0 < cutoff < 1:
            raise ValueError(f"{section}.readout_cutoff must be between zero and one")
        readout["readout_cutoff"] = cutoff
    lm = {}
    if lm_fields.intersection(table):
        if not readout or lm_fields.difference(table):
            raise ValueError(f"{section} projected LM requires readout settings and all four lm_* fields")
        for key in ("lm_steps", "lm_directions", "lm_max_trials"):
            lm[key] = _positive_int(table, key, section)
        lm["lm_damping"] = config._require_float(table, "lm_damping", section)
        if lm["lm_damping"] <= 0:
            raise ValueError(f"{section}.lm_damping must be positive")
    weight = 0.0
    if "gauss_moment_weight" in table:
        weight = config._require_float(table, "gauss_moment_weight", section)
        if weight < 0 or (weight > 0 and not readout):
            raise ValueError(f"{section}.gauss_moment_weight must be nonnegative and requires readout_steps when positive")
    steps = config._require_int(table, "steps", section)
    if steps < 0 or (steps == 0 and not lbfgs and not readout):
        raise ValueError(f"{section} needs at least one configured fitting step")
    max_seconds = None
    if "max_seconds" in table:
        max_seconds = config._require_float(table, "max_seconds", section)
        if max_seconds <= 0:
            raise ValueError(f"{section}.max_seconds must be positive")
    feature_map = table.get("feature_map", "local")
    if feature_map not in ("local", "two_center", "fourier_output", "c06_tensor"):
        raise ValueError(f"unsupported {section}.feature_map")
    width = _positive_int(table, "width", section)
    basis = {}
    if feature_map == "c06_tensor":
        if not readout or lbfgs or lm:
            raise ValueError(f"{section} requires the C06 readout fitting schedule")
        if steps >= readout["readout_steps"]:
            raise ValueError(f"{section} requires a readout fit before and after each radial update")
        if max_seconds is not None:
            raise ValueError(f"{section} specifies C06 work in radial and readout steps")
        for key in ("n_core", "n_outer", "k_full", "k_max"):
            basis[key] = config._require_int(table, key, section)
        for key in ("omega", "core_max"):
            basis[key] = config._require_float(table, key, section)
        if "c06_guard" in table:
            basis["c06_guard"] = config._require_bool(table, "c06_guard", section)
        if "c06_profile_radial" in table:
            basis["c06_profile_radial"] = config._require_bool(table, "c06_profile_radial", section)
            if basis["c06_profile_radial"] and (not basis.get("c06_guard") or steps != 1
                                                or table.get("zero_trunk_head") is not True):
                raise ValueError(f"{section} profiled dilation requires c06_guard, zero_trunk_head and one radial step")
        if not (basis["n_core"] >= 1 and basis["n_outer"] >= 0
                and 0 <= basis["k_full"] <= basis["k_max"]
                and basis["omega"] > 0 and 0 < basis["core_max"] < 1):
            raise ValueError(f"{section} has invalid C06 radial or polar settings")
    elif basis_fields.intersection(table):
        raise ValueError(f"{section} contains C06 settings for a different feature map")
    m_max = 0
    if feature_map == "c06_tensor":
        m_max = config._require_int(table, "m_max", section)
        if m_max < 0:
            raise ValueError(f"{section}.m_max must be nonnegative")
    elif feature_map == "fourier_output":
        m_max = _positive_int(table, "m_max", section)
        if width < 2 * m_max + 1:
            raise ValueError(f"{section}.width must give every Fourier channel at least one hidden unit")
    elif "m_max" in table:
        raise ValueError(f"{section}.m_max applies only to fourier_output stages")
    if shell_fields.intersection(table):
        if feature_map != "c06_tensor" or m_max or steps:
            raise ValueError(f"{section} shell moments require a frozen m=0 C06 tensor readout")
        radii = table.get("shell_radii")
        if not isinstance(radii, list) or not radii or not all(
            isinstance(r, (int, float)) and not isinstance(r, bool) and math.isfinite(r)
            and 0 < r <= outer_radius for r in radii
        ):
            raise ValueError(f"{section}.shell_radii must be positive finite radii inside the Robin sphere")
        basis["shell_radii"] = tuple(map(float, radii))
        basis["shell_ntheta"] = _positive_int(table, "shell_ntheta", section)
        basis["shell_moment_weight"] = config._require_float(table, "shell_moment_weight", section)
        if basis["shell_moment_weight"] <= 0 or basis["shell_ntheta"] < 2:
            raise ValueError(f"{section} shell moments require positive weight and at least two polar nodes")
        if "shell_degrees" in table:
            degrees = table["shell_degrees"]
            if (not isinstance(degrees, list) or not degrees or not all(
                type(ell) is int and 0 <= ell < basis["shell_ntheta"] for ell in degrees
            ) or len(set(degrees)) != len(degrees)):
                raise ValueError(f"{section}.shell_degrees must be distinct nonnegative integers below shell_ntheta")
            if degrees != [0]:
                raise ValueError(f"{section} shell training currently implements only degree zero")
            basis["shell_degrees"] = tuple(degrees)
    zero_trunk_head = (
        config._require_bool(table, "zero_trunk_head", section) if "zero_trunk_head" in table else False
    )
    return NeuralStage(
        feature_map=feature_map,
        m_max=m_max,
        zero_trunk_head=zero_trunk_head,
        gauss_moment_weight=weight,
        width=width,
        depth=_positive_int(table, "depth", section),
        rank=_positive_int(table, "rank", section),
        scale=scale,
        steps=steps,
        learning_rate=learning_rate,
        max_seconds=max_seconds,
        **lbfgs,
        **readout,
        **lm,
        **basis,
    )


def _check_fourier_sampling(stages, n_phi):
    # Uniform azimuth must distinguish both quadratures of every represented
    # mode and all five real components of the squared Bowen–York source.
    for stage in stages:
        if stage.m_max and n_phi < 2 * max(stage.m_max, 2) + 1:
            raise ValueError("n_phi must resolve the Fourier head and the m=2 Bowen–York source")


def load(path: str | Path) -> NeuralRun:
    """Load the pilot TOML and its explicitly identified scientific configuration.

    Resolve relative science_config entries beside the pilot TOML. Import only
    the validated geometry, physics, ansatz and loss from that configuration.
    """
    path = Path(path).expanduser().resolve()
    with path.open("rb") as handle:
        doc = tomllib.load(handle)
    config._check_keys(
        doc,
        "root",
        {
            "schema_version",
            "name",
            "dtype",
            "science_config",
            "architecture",
            "collocation",
            "training",
        },
        {"loss"},
    )
    if (
        config._require_int(doc, "schema_version", "root") != 1
        or doc["dtype"] != "float64"
    ):
        raise ValueError("the neural pilot requires schema_version = 1 and float64")
    for key in ("name", "science_config"):
        if not isinstance(doc[key], str) or not doc[key].strip():
            raise ValueError(f"{key} must be a nonempty string")
    science = config.load(path.parent / Path(doc["science_config"]).expanduser())
    if science.loss.outer_robin_mode != "monopole_first_order":
        raise ValueError(
            "the neural pilot requires the scaled first-order Robin operator"
        )

    residual_weighting = "mp01"
    if "loss" in doc:
        loss = config._require_mapping(doc, "loss")
        config._check_keys(loss, "loss", {"residual_weighting"})
        residual_weighting = loss["residual_weighting"]
        if residual_weighting not in ("mp01", "c06_cylindrical_axis_balanced"):
            raise ValueError("unsupported multipatch neural loss.residual_weighting")

    arch = config._require_mapping(doc, "architecture")
    config._check_keys(arch, "architecture", {"kind", "activation", "stages"})
    if arch["kind"] != "multipatch_branch_trunk" or arch["activation"] != "tanh":
        raise ValueError(
            "expected the multipatch_branch_trunk architecture with tanh activation"
        )
    if not isinstance(arch["stages"], list) or not arch["stages"]:
        raise ValueError("architecture.stages must be a nonempty array of tables")
    stages = tuple(_stage(table, i, science.geometry.AMAX) for i, table in enumerate(arch["stages"]))

    col = config._require_mapping(doc, "collocation")
    counts = ("ball_n0", "ball_n1", "ext_n0", "ext_n1", "n_phi")
    width_keys = ("sinhw_0", "sinhw_1", "sinhw_ext")
    config._check_keys(col, "collocation", {"sampling", *counts}, set(width_keys))
    widths = {key: config._require_float(col, key, "collocation") for key in width_keys if key in col}
    if any(width <= 0.0 for width in widths.values()):
        raise ValueError("collocation radial sampling widths must be positive")

    if col["sampling"] != "cell_centered":
        raise ValueError("training collocation must be cell_centered")
    sizes = GridSizes(**{k: _positive_int(col, k, "collocation") for k in counts})

    _check_fourier_sampling(stages, sizes.n_phi)
    training = config._require_mapping(doc, "training")
    config._check_keys(
        training, "training", {"optimizer", "seed", "batch_size"}, {"resume_mode", "zero_initial_field"}
    )
    optimizer = _optimizer_name(stages)
    if training["optimizer"] != optimizer:
        raise ValueError(f"training.optimizer must be {optimizer!r} for the configured stages")
    seed = config._require_int(training, "seed", "training")
    if seed < 0:
        raise ValueError("training.seed must be nonnegative")
    resume_mode = training.get("resume_mode", "append")
    if resume_mode not in ("append", "continue_last"):
        raise ValueError("training.resume_mode must be append or continue_last")
    return NeuralRun(
        name=doc["name"],
        source_path=path,
        science_config=doc["science_config"],
        geometry=science.geometry,
        physics=science.physics,
        ansatz=science.ansatz,
        loss=science.loss,
        residual_weighting=residual_weighting,
        sampling_widths=SamplingWidths(**widths),
        collocation=sizes,
        stages=stages,
        seed=seed,
        batch_size=_positive_int(training, "batch_size", "training"),
        resume_mode=resume_mode,
        zero_initial_field=(
            config._require_bool(training, "zero_initial_field", "training")
            if "zero_initial_field" in training else False
        ),
    )


def with_overrides(
    run: NeuralRun,
    *,
    Nxx0: int | None = None,
    Nxx1: int | None = None,
    Nxx2: int | None = None,
    seed: int | None = None,
    adam_steps: int | None = None,
    ssbroyden_steps: int | None = None,
) -> NeuralRun:
    """Override exterior counts with proportional ball counts, or Adam length per stage."""
    for value in (Nxx0, Nxx1, Nxx2, adam_steps):
        if value is not None and value <= 0:
            raise ValueError("grid counts and per-stage Adam length must be positive")
    if seed is not None and seed < 0:
        raise ValueError("seed must be nonnegative")
    if ssbroyden_steps not in (None, 0):
        raise ValueError("the neural pilot requires zero SSBroyden steps")
    col = run.collocation
    ext_n0 = col.ext_n0 if Nxx0 is None else Nxx0
    ext_n1 = col.ext_n1 if Nxx1 is None else Nxx1
    sizes = GridSizes(
        ball_n0=max(1, round(col.ball_n0 * ext_n0 / col.ext_n0)),
        ball_n1=max(1, round(col.ball_n1 * ext_n1 / col.ext_n1)),
        ext_n0=ext_n0,
        ext_n1=ext_n1,
        n_phi=col.n_phi if Nxx2 is None else Nxx2,
    )
    _check_fourier_sampling(run.stages, sizes.n_phi)
    stages = run.stages
    if adam_steps is not None:
        if any(s.feature_map == "c06_tensor" for s in stages):
            raise ValueError("C06 radial and readout step counts must be set in the stage TOML")
        stages = tuple(replace(stage, steps=adam_steps) for stage in stages)
    return replace(
        run, collocation=sizes, stages=stages, seed=run.seed if seed is None else seed
    )
