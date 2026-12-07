"""Compare checkpoint predictions against an authenticated TwoPunctures binary."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .._paths import TWOPUNCTURES_READER
from .compare import atomic_json, last_column
from .metrics import volume_weighted_relative_l2
from .reference import load_solver_problem, sha256_file
from .twopunctures import (
    assert_same_tp_physics,
    default_tp_reference_config,
    load_tp_reference_metadata,
)

DEFAULT_READER = TWOPUNCTURES_READER


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tp-binary", type=Path, required=True)
    parser.add_argument(
        "--reference-config",
        type=Path,
        help="Authenticated .tp_reference.toml; defaults beside --tp-binary.",
    )
    parser.add_argument("--solver-config", type=Path, required=True)
    parser.add_argument("--coords", type=Path, required=True)
    parser.add_argument(
        "--nn-values",
        type=Path,
        required=True,
        help="Text table whose final column contains checkpoint predictions.",
    )
    parser.add_argument(
        "--volume-weights",
        type=Path,
        required=True,
        help="Text file containing one positive quadrature weight per point.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reader", type=Path, default=DEFAULT_READER)
    parser.add_argument(
        "--equal-spin-sz",
        type=float,
        help="Raw Bowen-York S_z for a parametric checkpoint member.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    binary = args.tp_binary.expanduser().resolve()
    reference_config = (
        args.reference_config.expanduser().resolve()
        if args.reference_config is not None
        else default_tp_reference_config(binary).resolve()
    )
    reference = load_tp_reference_metadata(reference_config, binary)
    _geometry, physics = load_solver_problem(
        args.solver_config, equal_spin_sz=args.equal_spin_sz
    )
    assert_same_tp_physics(reference, physics)

    reader = args.reader.expanduser().resolve()
    if not reader.is_file():
        raise FileNotFoundError(
            f"TwoPunctures reader not found at {reader}; build it with "
            "`make -C reference_solvers/twopunctures`"
        )
    if not os.access(reader, os.X_OK):
        raise PermissionError(f"TwoPunctures reader is not executable: {reader}")

    output_path = args.output.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="pinndorama-tp-compare-", dir=output_path.parent
    ) as temporary:
        tp_values_path = Path(temporary) / "tp_values.txt"
        subprocess.run(
            [
                str(reader),
                "--binary",
                str(binary),
                "--coords",
                str(args.coords),
                "--output",
                str(tp_values_path),
            ],
            check=True,
        )
        reference_values = last_column(tp_values_path)

    prediction = last_column(args.nn_values)
    weights = last_column(args.volume_weights)
    metric = volume_weighted_relative_l2(prediction, reference_values, weights)
    max_abs_error = float(np.max(np.abs(prediction - reference_values)))
    document: dict[str, object] = {
        "schema_version": 1,
        "reference_type": "twopunctures",
        "metric": "volume_weighted_relative_l2",
        "value": metric,
        "max_abs_error": max_abs_error,
        "sample_count": int(prediction.size),
        "tp_binary": str(binary),
        "tp_binary_sha256": reference.binary_sha256,
        "spectral": dict(reference.spectral),
        "reference_config": str(reference.path),
        "solver_config": str(args.solver_config.expanduser().resolve()),
        "checkpoint_values": str(args.nn_values.expanduser().resolve()),
        "checkpoint_values_sha256": sha256_file(args.nn_values.expanduser().resolve()),
        "coords": str(args.coords.expanduser().resolve()),
        "volume_weights": str(args.volume_weights.expanduser().resolve()),
        "reader": str(reader),
    }
    if args.equal_spin_sz is not None:
        document["equal_spin_sz"] = float(args.equal_spin_sz)
    atomic_json(output_path, document)
    print(
        f"volume-weighted relative L2 = {metric:.17e} "
        f"(max_abs_error = {max_abs_error:.17e})"
    )
    print(f"Wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
