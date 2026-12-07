"""Compare 3D puncture checkpoints, NRPyElliptic, and TwoPunctures binaries against TwoPunctures."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import math
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Mapping, Sequence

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
from . import checkpoint, config, coordinates, model

DEFAULT_TP_READER = TWOPUNCTURES_READER
DEFAULT_NRPY_READER = NRPYELLIPTIC_READER
DEFAULT_CHECKPOINT_NAME = "checkpoint_final.npz"
DEFAULT_EVALUATION_NXX0 = 256
DEFAULT_EVALUATION_NXX1 = 256
DEFAULT_EVALUATION_NXX2 = 64
DEFAULT_RADIUS = 15.0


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


@dataclass(frozen=True)
class EvaluationGrid3D:
    """Retained 3D cell-centered SinhSymTP points inside ``r < radius_limit``."""

    nxx0: int
    nxx1: int
    nxx2: int
    xx0_2d: np.ndarray
    xx1_2d: np.ndarray
    xx2_1d: np.ndarray
    cartesian: np.ndarray
    weights: np.ndarray


@dataclass(frozen=True)
class CheckpointRecord3D:
    path: Path
    sha256: str
    params: Any
    metadata: dict[str, Any]


def build_evaluation_grid_3d(
    nxx0: int,
    nxx1: int,
    nxx2: int,
    run: config.RunConfig,
    radius_limit: float,
) -> EvaluationGrid3D:
    """Build cell-centered 3D evaluation points restricted to ``r < radius_limit``."""

    col = run.collocation
    geom = run.geometry
    dxx0 = (col.xx0_max - col.xx0_min) / float(nxx0)
    dxx1 = (col.xx1_max - col.xx1_min) / float(nxx1)
    dxx2 = (col.xx2_max - col.xx2_min) / float(nxx2)

    x0_1d = col.xx0_min + (np.arange(nxx0, dtype=np.float64) + 0.5) * dxx0
    x1_1d = col.xx1_min + (np.arange(nxx1, dtype=np.float64) + 0.5) * dxx1
    x2_1d = col.xx2_min + (np.arange(nxx2, dtype=np.float64) + 0.5) * dxx2

    g0, g1 = np.meshgrid(x0_1d, x1_1d, indexing="ij")
    xx0_all = g0.reshape(-1)
    xx1_all = g1.reshape(-1)
    r_sph = coordinates.spherical_radius_from_xx(xx0_all, xx1_all, geom, xp=np)
    mask = r_sph < float(radius_limit)
    if not np.any(mask):
        raise ValueError(
            f"no 3D grid points retained inside r<{radius_limit:g} on {nxx0}x{nxx1}x{nxx2}"
        )

    xx0_2d = xx0_all[mask]
    xx1_2d = xx1_all[mask]
    vol_j = coordinates.volume_element_from_xx(xx0_2d, xx1_2d, geom, xp=np)
    w_2d = vol_j * (dxx0 * dxx1 * dxx2)
    weights = np.broadcast_to(w_2d[:, None], (xx0_2d.size, nxx2)).reshape(-1).copy()

    aa = coordinates.aa_from_xx0(xx0_2d, geom, xp=np)
    rho = aa * np.sin(xx1_2d)
    z_2d = np.sqrt(aa * aa + geom.bScale**2) * np.cos(xx1_2d)
    x_3d = rho[:, None] * np.cos(x2_1d)[None, :]
    y_3d = rho[:, None] * np.sin(x2_1d)[None, :]
    z_3d = np.broadcast_to(z_2d[:, None], (xx0_2d.size, nxx2))
    cartesian = np.column_stack((x_3d.reshape(-1), y_3d.reshape(-1), z_3d.reshape(-1)))

    return EvaluationGrid3D(
        nxx0=int(nxx0),
        nxx1=int(nxx1),
        nxx2=int(nxx2),
        xx0_2d=xx0_2d,
        xx1_2d=xx1_2d,
        xx2_1d=x2_1d,
        cartesian=cartesian,
        weights=weights,
    )


def _metric_components(
    prediction: np.ndarray, reference: np.ndarray, weights: np.ndarray
) -> tuple[float, float, float]:
    diff = prediction - reference
    numerator = float(np.sum(weights * (diff * diff)))
    denominator = float(np.sum(weights * (reference * reference)))
    if denominator <= 0.0:
        raise ValueError("weighted reference L2 norm is non-positive")
    return numerator, denominator, math.sqrt(numerator / denominator)


def discover_checkpoints(
    inputs: Sequence[Path], *, checkpoint_name: str = DEFAULT_CHECKPOINT_NAME
) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    for raw_path in inputs:
        path = Path(raw_path).expanduser().resolve()
        if path.is_file():
            if path not in seen:
                seen.add(path)
                found.append(path)
        elif path.is_dir():
            for match in sorted(path.rglob(checkpoint_name)):
                resolved = match.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    found.append(resolved)
        else:
            raise FileNotFoundError(f"checkpoint input not found: {path}")
    if not found:
        raise ValueError("no checkpoint files found in inputs")
    return found


def load_checkpoint_records(
    paths: Sequence[Path], run: config.RunConfig
) -> list[CheckpointRecord3D]:
    records: list[CheckpointRecord3D] = []
    for path in paths:
        params, metadata, digest = checkpoint.load_for_run(run, path)
        records.append(
            CheckpointRecord3D(path=path, sha256=digest, params=params, metadata=metadata)
        )
    return records


def _interpolate_nrpy_cartesian(
    nrpy_reader: Path,
    nrpy_binary: Path,
    cartesian: np.ndarray,
    *,
    temporary_parent: Path,
) -> np.ndarray:
    with tempfile.TemporaryDirectory(
        prefix="pinndorama-3d-nrpy-", dir=temporary_parent
    ) as temporary:
        coords_path = Path(temporary) / "coords.txt"
        out_path = Path(temporary) / "nrpy_values.txt"
        np.savetxt(coords_path, cartesian, fmt="%.17e")
        subprocess.run(
            [
                str(nrpy_reader),
                "--binary",
                str(nrpy_binary),
                "--coords",
                str(coords_path),
                "--output",
                str(out_path),
            ],
            check=True,
        )
        table = np.loadtxt(out_path, comments="#", dtype=np.float64, ndmin=2)
        return table[:, -1].reshape(-1)


def write_tsv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        raise ValueError("cannot write empty comparison TSV")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _default_nrpy_reference_config(binary: Path) -> Path:
    return binary.with_suffix(".reference.toml")


def analyze(
    records: Sequence[CheckpointRecord3D],
    run: config.RunConfig,
    *,
    tp_reference: TwoPuncturesReferenceMetadata,
    tp_reader: Path,
    nrpy_binaries: Sequence[tuple[Path, str]] = (),
    nrpy_reader: Path | None = None,
    other_tp_references: Sequence[TwoPuncturesReferenceMetadata] = (),
    eval_nxx0: int = DEFAULT_EVALUATION_NXX0,
    eval_nxx1: int = DEFAULT_EVALUATION_NXX1,
    eval_nxx2: int = DEFAULT_EVALUATION_NXX2,
    radius_limit: float = DEFAULT_RADIUS,
    output: Path,
) -> list[dict[str, object]]:
    """Batch-evaluate TwoPunctures 3D reference and compare all requested targets."""

    if not (records or nrpy_binaries or other_tp_references):
        raise ValueError(
            "at least one checkpoint, --nrpy-binary, or --other-tp-binary is required"
        )

    grid = build_evaluation_grid_3d(eval_nxx0, eval_nxx1, eval_nxx2, run, radius_limit)
    total_points = int(grid.cartesian.shape[0])
    print(
        f"3D Grid {eval_nxx0}x{eval_nxx1}x{eval_nxx2}: retained {total_points} "
        f"of {eval_nxx0 * eval_nxx1 * eval_nxx2} points inside r<{radius_limit:g}."
    )
    print(f"Running TwoPunctures spectral reader once for {total_points} 3D points ...")
    output.parent.mkdir(parents=True, exist_ok=True)
    reference_values = interpolate_twopunctures(
        tp_reader,
        tp_reference.binary_path,
        grid.cartesian,
        temporary_parent=output.parent.resolve(),
    )
    print("TwoPunctures 3D spectral interpolation complete.")

    tp_nA = int(tp_reference.spectral["npoints_A"])
    tp_nB = int(tp_reference.spectral["npoints_B"])
    tp_nphi = int(tp_reference.spectral["npoints_phi"])
    tp_res_inf = float(tp_reference.spectral["residual_inf"])
    config_hash = checkpoint.sha256(run.source_path)

    rows: list[dict[str, object]] = []

    def _make_row(
        *,
        source_kind: str,
        source_path: Path,
        source_sha256: str,
        config_sha256: str,
        seed: int | str,
        stage: str,
        step: int | str,
        prediction: np.ndarray,
    ) -> dict[str, object]:
        numerator, denominator, relative_l2 = _metric_components(
            prediction, reference_values, grid.weights
        )
        max_abs_error = float(np.max(np.abs(prediction - reference_values)))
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
            "stage": stage,
            "step": step,
            "eval_Nxx0": grid.nxx0,
            "eval_Nxx1": grid.nxx1,
            "eval_Nxx2": grid.nxx2,
            "sample_count": total_points,
            "radius_limit": f"{radius_limit:.17e}",
            "weighted_error_squared": f"{numerator:.17e}",
            "weighted_reference_squared": f"{denominator:.17e}",
            "relative_l2": f"{relative_l2:.17e}",
            "max_abs_error": f"{max_abs_error:.17e}",
        }

    for other_ref in other_tp_references:
        other_vals = interpolate_twopunctures(
            tp_reader,
            other_ref.binary_path,
            grid.cartesian,
            temporary_parent=output.parent.resolve(),
        )
        spec = other_ref.spectral
        stage_label = (
            f"tp_{int(spec['npoints_A'])}x{int(spec['npoints_B'])}x"
            f"{int(spec['npoints_phi'])}"
        )
        row = _make_row(
            source_kind="twopunctures_binary",
            source_path=other_ref.binary_path,
            source_sha256=other_ref.binary_sha256,
            config_sha256=config_hash,
            seed="",
            stage=stage_label,
            step=int(spec["npoints_phi"]),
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
        for nrpy_binary, nrpy_sha256 in nrpy_binaries:
            nrpy_vals = _interpolate_nrpy_cartesian(
                nrpy_reader,
                nrpy_binary,
                grid.cartesian,
                temporary_parent=output.parent.resolve(),
            )
            row = _make_row(
                source_kind="nrpyelliptic_binary",
                source_path=nrpy_binary,
                source_sha256=nrpy_sha256,
                config_sha256=config_hash,
                seed="",
                stage=nrpy_binary.parent.name,
                step="",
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
        print(f"[PINN 3D {index}/{total}] {record.path}")
        prediction = model.forward_meridian_phi_numpy(
            record.params, grid.xx0_2d, grid.xx1_2d, grid.xx2_1d, run.geometry
        ).reshape(-1)
        metadata = record.metadata
        training = metadata.get("training", {})
        row = _make_row(
            source_kind="pinn_checkpoint",
            source_path=record.path,
            source_sha256=record.sha256,
            config_sha256=str(metadata.get("config_sha256", "")),
            seed=training.get("seed", "") if isinstance(training, Mapping) else "",
            stage=str(metadata.get("stage", "")),
            step=int(metadata.get("step", 0)),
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
        help="Optional 3D checkpoint files or directories searched recursively.",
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
        help="Repeatable 3D NRPyElliptic binary to compare against --tp-binary.",
    )
    parser.add_argument("--nrpy-reader", type=Path, default=DEFAULT_NRPY_READER)
    parser.add_argument(
        "--other-tp-binary",
        type=Path,
        action="append",
        default=[],
        help="Repeatable coarser 3D TwoPunctures binary to verify spectral convergence.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--Nxx0", type=_positive_integer, default=DEFAULT_EVALUATION_NXX0
    )
    parser.add_argument(
        "--Nxx1", type=_positive_integer, default=DEFAULT_EVALUATION_NXX1
    )
    parser.add_argument(
        "--Nxx2", type=_positive_integer, default=DEFAULT_EVALUATION_NXX2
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
        run = config.load(args.config)
        records: list[CheckpointRecord3D] = []
        if args.inputs:
            paths = discover_checkpoints(
                args.inputs, checkpoint_name=args.checkpoint_name
            )
            print(f"Found {len(paths)} 3D checkpoint(s).")
            records = load_checkpoint_records(paths, run)

        tp_binary = args.tp_binary.expanduser().resolve()
        tp_ref_path = (
            args.tp_reference_config.expanduser().resolve()
            if args.tp_reference_config is not None
            else default_tp_reference_config(tp_binary).resolve()
        )
        tp_reference = load_tp_reference_metadata(tp_ref_path, tp_binary)
        physics_dict = config.source_parameter_dict(run.physics)
        assert_same_tp_physics(tp_reference, physics_dict)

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
            geom_dict = {
                "AMAX": run.geometry.AMAX,
                "bScale": run.geometry.bScale,
                "SINHWAA": run.geometry.SINHWAA,
            }
            for raw_binary in args.nrpy_binary:
                nrpy_bin = raw_binary.expanduser().resolve()
                nrpy_ref = load_reference_metadata(
                    _default_nrpy_reference_config(nrpy_bin).resolve(), nrpy_bin
                )
                assert_same_problem(nrpy_ref, geom_dict, physics_dict)
                nrpy_targets.append((nrpy_bin, nrpy_ref.binary_sha256))

        other_tp_refs: list[TwoPuncturesReferenceMetadata] = []
        for raw_other_tp in args.other_tp_binary:
            other_bin = raw_other_tp.expanduser().resolve()
            other_ref = load_tp_reference_metadata(
                default_tp_reference_config(other_bin).resolve(), other_bin
            )
            assert_same_tp_physics(other_ref, physics_dict)
            other_tp_refs.append(other_ref)

        output = args.output.expanduser().resolve()
        rows = analyze(
            records,
            run,
            tp_reference=tp_reference,
            tp_reader=tp_reader,
            nrpy_binaries=nrpy_targets,
            nrpy_reader=nrpy_reader,
            other_tp_references=other_tp_refs,
            eval_nxx0=args.Nxx0,
            eval_nxx1=args.Nxx1,
            eval_nxx2=args.Nxx2,
            radius_limit=args.radius,
            output=output,
        )
    except (
        FileNotFoundError,
        OSError,
        subprocess.CalledProcessError,
        ValueError,
    ) as error:
        parser.error(str(error))
    print(f"Done: wrote {len(rows)} 3D comparison row(s) to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
