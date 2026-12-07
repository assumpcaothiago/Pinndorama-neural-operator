"""Compare 2D puncture checkpoints, NRPyElliptic, and TwoPunctures binaries against TwoPunctures."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import subprocess
from typing import Mapping, Sequence

import numpy as np

from ..._paths import NRPYELLIPTIC_READER, TWOPUNCTURES_READER
from ...reproducibility.reference import (
    assert_same_problem,
    load_reference_metadata,
)
from ...reproducibility.twopunctures import (
    TwoPuncturesReferenceMetadata,
    assert_same_tp_physics,
    default_tp_reference_config,
    interpolate_twopunctures,
    load_tp_reference_metadata,
)
from . import checkpoint, config, model
from .relative_l2_nrpy import (
    CheckpointRecord,
    DEFAULT_CHECKPOINT_NAME,
    DEFAULT_EVALUATION_POINTS,
    DEFAULT_RADIUS,
    EvaluationGrid,
    GridKey,
    _metric_components,
    build_evaluation_grid,
    common_grid_key,
    default_reference_config,
    discover_checkpoints,
    interpolate_reference_once,
    load_checkpoint_records,
    write_tsv,
)

DEFAULT_TP_READER = TWOPUNCTURES_READER
DEFAULT_NRPY_READER = NRPYELLIPTIC_READER


def _positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("value must be finite and positive")
    return parsed


def interpolate_tp_grids_once(
    reader: Path,
    binary: Path,
    grids: Mapping[GridKey, EvaluationGrid],
    *,
    temporary_parent: Path,
) -> dict[GridKey, np.ndarray]:
    """Evaluate a TwoPunctures binary across all unique grids in one subprocess call."""

    ordered = [(key, grids[key]) for key in sorted(grids)]
    all_cartesian = np.concatenate([grid.cartesian for _key, grid in ordered], axis=0)
    flat_values = interpolate_twopunctures(
        reader, binary, all_cartesian, temporary_parent=temporary_parent
    )
    values: dict[GridKey, np.ndarray] = {}
    start = 0
    for key, grid in ordered:
        stop = start + grid.native.shape[0]
        values[key] = flat_values[start:stop]
        start = stop
    return values


def analyze(
    records: Sequence[CheckpointRecord],
    solver_config: config.SolverConfig,
    *,
    tp_reference: TwoPuncturesReferenceMetadata,
    tp_reader: Path,
    nrpy_binaries: Sequence[tuple[Path, str]] = (),
    nrpy_reader: Path | None = None,
    other_tp_references: Sequence[TwoPuncturesReferenceMetadata] = (),
    grid_mode: str = "common",
    common_nxx0: int = DEFAULT_EVALUATION_POINTS,
    common_nxx1: int = DEFAULT_EVALUATION_POINTS,
    radius_limit: float = DEFAULT_RADIUS,
    output: Path,
) -> list[dict[str, object]]:
    """Batch-evaluate TwoPunctures reference and compare all requested targets."""

    if not (records or nrpy_binaries or other_tp_references):
        raise ValueError(
            "at least one checkpoint, --nrpy-binary, or --other-tp-binary is required"
        )
    if grid_mode == "common":
        selected_key = common_grid_key(solver_config, common_nxx0, common_nxx1)
        keys = {selected_key}
    elif grid_mode == "native":
        if nrpy_binaries or other_tp_references:
            selected_key = common_grid_key(solver_config, common_nxx0, common_nxx1)
            keys = {selected_key, *(record.native_grid_key for record in records)}
        else:
            selected_key = None
            keys = {record.native_grid_key for record in records}
    else:
        raise ValueError(f"unsupported grid mode: {grid_mode!r}")

    grids: dict[GridKey, EvaluationGrid] = {}
    for key in sorted(keys):
        grid = build_evaluation_grid(key, solver_config.geometry, radius_limit)
        grids[key] = grid
        print(
            f"Grid {key.nxx0}x{key.nxx1}: retained {grid.native.shape[0]} "
            f"of {key.nxx0 * key.nxx1} points inside r<{radius_limit:g}."
        )

    total_points = sum(grid.native.shape[0] for grid in grids.values())
    print(
        f"Running TwoPunctures spectral reader once for {total_points} points "
        f"across {len(grids)} unique grid(s) ..."
    )
    reference_values = interpolate_tp_grids_once(
        tp_reader,
        tp_reference.binary_path,
        grids,
        temporary_parent=output.parent.resolve(),
    )
    print("TwoPunctures spectral interpolation complete.")

    tp_nA = int(tp_reference.spectral["npoints_A"])
    tp_nB = int(tp_reference.spectral["npoints_B"])
    tp_nphi = int(tp_reference.spectral["npoints_phi"])
    tp_res_inf = float(tp_reference.spectral["residual_inf"])

    rows: list[dict[str, object]] = []
    geometry = solver_config.geometry
    solver_config_sha256 = checkpoint.sha256_file(solver_config.path)

    def _make_row(
        *,
        source_kind: str,
        source_path: Path,
        source_sha256: str,
        config_sha256: str,
        seed: int | str,
        train_nxx0: int | str,
        train_nxx1: int | str,
        stage: str,
        step: int | str,
        key: GridKey,
        prediction: np.ndarray,
    ) -> dict[str, object]:
        grid = grids[key]
        ref = reference_values[key]
        numerator, denominator, relative_l2 = _metric_components(
            prediction, ref, grid.weights
        )
        max_abs_error = float(np.max(np.abs(prediction - ref)))
        return {
            "source_kind": source_kind,
            "source_path": str(source_path),
            "source_sha256": source_sha256,
            "config_sha256": config_sha256,
            "tp_binary_sha256": tp_reference.binary_sha256,
            "tp_npoints_A": tp_nA,
            "tp_npoints_B": tp_nB,
            "tp_npoints_phi": tp_nphi,
            "tp_residual_inf": f"{tp_res_inf:.17e}",
            "seed": seed,
            "train_Nxx0": train_nxx0,
            "train_Nxx1": train_nxx1,
            "stage": stage,
            "step": step,
            "grid_mode": grid_mode,
            "eval_Nxx0": key.nxx0,
            "eval_Nxx1": key.nxx1,
            "sample_count": int(grid.native.shape[0]),
            "radius_limit": f"{radius_limit:.17e}",
            "weighted_error_squared": f"{numerator:.17e}",
            "weighted_reference_squared": f"{denominator:.17e}",
            "relative_l2": f"{relative_l2:.17e}",
            "max_abs_error": f"{max_abs_error:.17e}",
        }

    if other_tp_references:
        assert selected_key is not None
        common_only = {selected_key: grids[selected_key]}
        for other_ref in other_tp_references:
            other_vals = interpolate_tp_grids_once(
                tp_reader,
                other_ref.binary_path,
                common_only,
                temporary_parent=output.parent.resolve(),
            )[selected_key]
            spec = other_ref.spectral
            stage_label = (
                f"tp_{int(spec['npoints_A'])}x{int(spec['npoints_B'])}x"
                f"{int(spec['npoints_phi'])}"
            )
            row = _make_row(
                source_kind="twopunctures_binary",
                source_path=other_ref.binary_path,
                source_sha256=other_ref.binary_sha256,
                config_sha256=solver_config_sha256,
                seed="",
                train_nxx0=int(spec["npoints_A"]),
                train_nxx1=int(spec["npoints_B"]),
                stage=stage_label,
                step=int(spec["npoints_phi"]),
                key=selected_key,
                prediction=other_vals,
            )
            rows.append(row)
            print(
                f"[TP {stage_label}] {other_ref.binary_path} -> "
                f"relative L2 = {float(row['relative_l2']):.8e}, "
                f"max_abs = {float(row['max_abs_error']):.8e}"
            )

    if nrpy_binaries:
        if nrpy_reader is None:
            raise ValueError("nrpy_reader is required when --nrpy-binary is supplied")
        assert selected_key is not None
        common_only = {selected_key: grids[selected_key]}
        for nrpy_binary, nrpy_sha256 in nrpy_binaries:
            nrpy_vals = interpolate_reference_once(
                nrpy_reader,
                nrpy_binary,
                common_only,
                temporary_parent=output.parent.resolve(),
            )[selected_key]
            row = _make_row(
                source_kind="nrpyelliptic_binary",
                source_path=nrpy_binary,
                source_sha256=nrpy_sha256,
                config_sha256=solver_config_sha256,
                seed="",
                train_nxx0="",
                train_nxx1="",
                stage=nrpy_binary.parent.name,
                step="",
                key=selected_key,
                prediction=nrpy_vals,
            )
            rows.append(row)
            print(
                f"[NRPyElliptic] {nrpy_binary} -> "
                f"relative L2 = {float(row['relative_l2']):.8e}, "
                f"max_abs = {float(row['max_abs_error']):.8e}"
            )

    total = len(records)
    for index, record in enumerate(records, start=1):
        key = selected_key if grid_mode == "common" else record.native_grid_key
        assert key is not None
        grid = grids[key]
        print(f"[PINN {index}/{total}] {record.path}")
        prediction = np.asarray(
            model.forward_numpy(
                record.params,
                grid.native,
                amax=geometry["AMAX"],
                bscale=geometry["bScale"],
                sinhwaa=geometry["SINHWAA"],
            )
        ).reshape(-1)
        metadata = record.metadata
        training = metadata.get("training")
        if not isinstance(training, Mapping):
            raise ValueError(f"checkpoint is missing training metadata: {record.path}")
        row = _make_row(
            source_kind="pinn_checkpoint",
            source_path=record.path,
            source_sha256=checkpoint.sha256_file(record.path),
            config_sha256=str(metadata.get("config_sha256", "")),
            seed=int(training["seed"]),
            train_nxx0=record.native_grid_key.nxx0,
            train_nxx1=record.native_grid_key.nxx1,
            stage=str(metadata.get("stage", "")),
            step=int(metadata.get("step", 0)),
            key=key,
            prediction=prediction,
        )
        rows.append(row)
        print(
            f"    relative L2 = {float(row['relative_l2']):.8e}, "
            f"max_abs = {float(row['max_abs_error']):.8e}"
        )

    write_tsv(output, rows)
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs",
        nargs="*",
        help="Optional checkpoint files or directories searched recursively.",
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--tp-binary", type=Path, required=True)
    parser.add_argument(
        "--tp-reference-config",
        type=Path,
        help="Authenticated .tp_reference.toml; defaults beside --tp-binary.",
    )
    parser.add_argument("--tp-reader", type=Path, default=DEFAULT_TP_READER)
    parser.add_argument(
        "--nrpy-binary",
        type=Path,
        action="append",
        default=[],
        help="Repeatable NRPyElliptic binary to compare against --tp-binary.",
    )
    parser.add_argument("--nrpy-reader", type=Path, default=DEFAULT_NRPY_READER)
    parser.add_argument(
        "--other-tp-binary",
        type=Path,
        action="append",
        default=[],
        help="Repeatable coarser TwoPunctures binary to check spectral convergence.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--grid-mode", choices=("common", "native"), default="common"
    )
    parser.add_argument(
        "--Nxx0", type=_positive_integer, default=DEFAULT_EVALUATION_POINTS
    )
    parser.add_argument(
        "--Nxx1", type=_positive_integer, default=DEFAULT_EVALUATION_POINTS
    )
    parser.add_argument("--radius", type=_positive_float, default=DEFAULT_RADIUS)
    parser.add_argument("--checkpoint-name", default=DEFAULT_CHECKPOINT_NAME)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if not (args.inputs or args.nrpy_binary or args.other_tp_binary):
            raise ValueError(
                "supply at least one checkpoint input, --nrpy-binary, or --other-tp-binary"
            )
        solver_config = config.load_config(args.config)
        records: list[CheckpointRecord] = []
        if args.inputs:
            paths = discover_checkpoints(
                args.inputs, checkpoint_name=args.checkpoint_name
            )
            print(f"Found {len(paths)} checkpoint(s).")
            records = load_checkpoint_records(paths, solver_config)

        tp_binary = args.tp_binary.expanduser().resolve()
        tp_ref_path = (
            args.tp_reference_config.expanduser().resolve()
            if args.tp_reference_config is not None
            else default_tp_reference_config(tp_binary).resolve()
        )
        tp_reference = load_tp_reference_metadata(tp_ref_path, tp_binary)
        assert_same_tp_physics(tp_reference, solver_config.physics)

        tp_reader = args.tp_reader.expanduser().resolve()
        if not tp_reader.is_file():
            raise FileNotFoundError(
                f"TwoPunctures reader not found at {tp_reader}; build it with "
                "`make -C reference_solvers/twopunctures`"
            )
        if not os.access(tp_reader, os.X_OK):
            raise PermissionError(f"TwoPunctures reader is not executable: {tp_reader}")

        nrpy_targets: list[tuple[Path, str]] = []
        nrpy_reader: Path | None = None
        if args.nrpy_binary:
            nrpy_reader = args.nrpy_reader.expanduser().resolve()
            if not nrpy_reader.is_file():
                raise FileNotFoundError(
                    f"canonical NRPy reader not found at {nrpy_reader}; build it with "
                    "`make -C reference_solvers/nrpyelliptic/"
                    "READER_nrpyelliptic_conformally_flat`"
                )
            if not os.access(nrpy_reader, os.X_OK):
                raise PermissionError(f"NRPy reader is not executable: {nrpy_reader}")
            for raw_binary in args.nrpy_binary:
                nrpy_bin = raw_binary.expanduser().resolve()
                nrpy_ref = load_reference_metadata(
                    default_reference_config(nrpy_bin).resolve(), nrpy_bin
                )
                assert_same_problem(
                    nrpy_ref,
                    {
                        name: solver_config.geometry[name]
                        for name in nrpy_ref.geometry
                    },
                    solver_config.physics,
                )
                nrpy_targets.append((nrpy_bin, nrpy_ref.binary_sha256))

        other_tp_refs: list[TwoPuncturesReferenceMetadata] = []
        for raw_other_tp in args.other_tp_binary:
            other_bin = raw_other_tp.expanduser().resolve()
            other_ref = load_tp_reference_metadata(
                default_tp_reference_config(other_bin).resolve(), other_bin
            )
            assert_same_tp_physics(other_ref, solver_config.physics)
            other_tp_refs.append(other_ref)

        output = args.output.expanduser().resolve()
        rows = analyze(
            records,
            solver_config,
            tp_reference=tp_reference,
            tp_reader=tp_reader,
            nrpy_binaries=nrpy_targets,
            nrpy_reader=nrpy_reader,
            other_tp_references=other_tp_refs,
            grid_mode=args.grid_mode,
            common_nxx0=args.Nxx0,
            common_nxx1=args.Nxx1,
            radius_limit=args.radius,
            output=output,
        )
    except (
        config.ConfigError,
        checkpoint.CheckpointError,
        FileNotFoundError,
        OSError,
        subprocess.CalledProcessError,
        ValueError,
    ) as error:
        parser.error(str(error))
    print(f"Done: wrote {len(rows)} comparison row(s) to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
