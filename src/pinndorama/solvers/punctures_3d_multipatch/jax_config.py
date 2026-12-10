"""Configuration for the staged branch–trunk pilot on the three spherical charts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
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


@dataclass(frozen=True)
class GridSizes:
    ball_n0: int
    ball_n1: int
    ext_n0: int
    ext_n1: int
    n_phi: int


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
            "loss": self.loss.to_dict(),
            "architecture": {
                "kind": "multipatch_branch_trunk",
                "activation": "tanh",
                "stages": [asdict(stage) for stage in self.stages],
            },
            "collocation": {"sampling": "cell_centered", **asdict(self.collocation)},
            "training": {
                "optimizer": "adam",
                "seed": self.seed,
                "batch_size": self.batch_size,
                "resume_mode": self.resume_mode,
            },
        }


def _positive_int(table: Mapping[str, Any], key: str, section: str) -> int:
    value = config._require_int(table, key, section)
    if value <= 0:
        raise ValueError(f"{section}.{key} must be positive")
    return value


def _stage(table: Mapping[str, Any], index: int) -> NeuralStage:
    section = f"architecture.stages[{index}]"
    if not isinstance(table, dict):
        raise ValueError(f"{section} must be a table")
    config._check_keys(
        table, section, {"width", "depth", "rank", "scale", "steps", "learning_rate"}
    )
    scale = config._require_float(table, "scale", section)
    learning_rate = config._require_float(table, "learning_rate", section)
    if min(scale, learning_rate) <= 0:
        raise ValueError(f"{section} scale and learning rate must both be positive")
    return NeuralStage(
        width=_positive_int(table, "width", section),
        depth=_positive_int(table, "depth", section),
        rank=_positive_int(table, "rank", section),
        scale=scale,
        steps=_positive_int(table, "steps", section),
        learning_rate=learning_rate,
    )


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

    arch = config._require_mapping(doc, "architecture")
    config._check_keys(arch, "architecture", {"kind", "activation", "stages"})
    if arch["kind"] != "multipatch_branch_trunk" or arch["activation"] != "tanh":
        raise ValueError(
            "expected the multipatch_branch_trunk architecture with tanh activation"
        )
    if not isinstance(arch["stages"], list) or not arch["stages"]:
        raise ValueError("architecture.stages must be a nonempty array of tables")
    stages = tuple(_stage(table, i) for i, table in enumerate(arch["stages"]))

    col = config._require_mapping(doc, "collocation")
    counts = ("ball_n0", "ball_n1", "ext_n0", "ext_n1", "n_phi")
    config._check_keys(col, "collocation", {"sampling", *counts})
    if col["sampling"] != "cell_centered":
        raise ValueError("training collocation must be cell_centered")
    sizes = GridSizes(**{k: _positive_int(col, k, "collocation") for k in counts})

    training = config._require_mapping(doc, "training")
    config._check_keys(
        training, "training", {"optimizer", "seed", "batch_size"}, {"resume_mode"}
    )
    if training["optimizer"] != "adam":
        raise ValueError("the GWJ pilot supports Adam")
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
        collocation=sizes,
        stages=stages,
        seed=seed,
        batch_size=_positive_int(training, "batch_size", "training"),
        resume_mode=resume_mode,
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
        raise ValueError("the Adam-only pilot requires zero SSBroyden steps")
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
    stages = run.stages
    if adam_steps is not None:
        stages = tuple(replace(stage, steps=adam_steps) for stage in stages)
    return replace(
        run, collocation=sizes, stages=stages, seed=run.seed if seed is None else seed
    )
