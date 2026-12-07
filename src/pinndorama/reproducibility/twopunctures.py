"""Authenticated TwoPunctures spectral reference metadata and solver CLI."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import tomllib
from typing import Any, Mapping

import numpy as np

from .._paths import TWOPUNCTURES_READER, TWOPUNCTURES_SOLVER
from .reference import (
    PHYSICS_KEYS,
    RETIRED_TRANSVERSE_SEPARATION_NAME,
    load_solver_problem,
    sha256_file,
)

TP_BINARY_MAGIC = b"TPSPEC01"
TP_BINARY_VERSION = 1
TP_BINARY_HEADER = struct.Struct("=8s5i21d")
SPECTRAL_INT_KEYS = ("npoints_A", "npoints_B", "npoints_phi")
SPECTRAL_FLOAT_KEYS = (
    "newton_tol",
    "residual_inf",
    "residual_l2",
    "mp_adm",
    "mm_adm",
    "adm_mass",
)
SPECTRAL_KEYS = SPECTRAL_INT_KEYS + SPECTRAL_FLOAT_KEYS
DEFAULT_TP_SOLVER = TWOPUNCTURES_SOLVER
DEFAULT_TP_READER = TWOPUNCTURES_READER

_PHYSICS_CLI_FLAGS: tuple[tuple[str, str], ...] = (
    ("bare_mass_0", "--bare-mass-0"),
    ("bare_mass_1", "--bare-mass-1"),
    ("zPunc", "--zPunc"),
    ("P0_x", "--P0-x"),
    ("P0_y", "--P0-y"),
    ("P0_z", "--P0-z"),
    ("P1_x", "--P1-x"),
    ("P1_y", "--P1-y"),
    ("P1_z", "--P1-z"),
    ("S0_x", "--S0-x"),
    ("S0_y", "--S0-y"),
    ("S0_z", "--S0-z"),
    ("S1_x", "--S1-x"),
    ("S1_y", "--S1-y"),
    ("S1_z", "--S1-z"),
)


@dataclass(frozen=True)
class TwoPuncturesBinaryHeader:
    """Validated metadata unpacked from a version-1 ``TPSPEC01`` binary."""

    version: int
    npoints_A: int
    npoints_B: int
    npoints_phi: int
    total_coeffs: int
    physics: dict[str, float]
    newton_tol: float
    residual_inf: float
    residual_l2: float
    mp_adm: float
    mm_adm: float
    adm_mass: float

    @property
    def spectral_dict(self) -> dict[str, int | float]:
        return {
            "npoints_A": self.npoints_A,
            "npoints_B": self.npoints_B,
            "npoints_phi": self.npoints_phi,
            "newton_tol": self.newton_tol,
            "residual_inf": self.residual_inf,
            "residual_l2": self.residual_l2,
            "mp_adm": self.mp_adm,
            "mm_adm": self.mm_adm,
            "adm_mass": self.adm_mass,
        }


@dataclass(frozen=True)
class TwoPuncturesReferenceMetadata:
    """Authenticated sidecar metadata paired with a ``TPSPEC01`` binary."""

    path: Path
    binary_path: Path
    binary_sha256: str
    spectral: dict[str, int | float]
    physics: dict[str, float]


def default_tp_reference_config(binary: str | Path) -> Path:
    """Return the conventional authenticated-reference path for a TP binary."""

    return Path(binary).with_suffix(".tp_reference.toml")


def load_tp_binary_header(binary: str | Path) -> TwoPuncturesBinaryHeader:
    """Read and validate the header and byte length of a ``TPSPEC01`` binary."""

    binary_path = Path(binary).expanduser().resolve()
    file_size = binary_path.stat().st_size
    if file_size < TP_BINARY_HEADER.size:
        raise ValueError(f"{binary_path} is too short to contain a TPSPEC01 header")
    with binary_path.open("rb") as stream:
        payload = stream.read(TP_BINARY_HEADER.size)
    unpacked = TP_BINARY_HEADER.unpack(payload)
    magic = unpacked[0]
    version, n1, n2, n3, total_coeffs = unpacked[1:6]
    doubles = unpacked[6:]

    if magic != TP_BINARY_MAGIC:
        raise ValueError(f"{binary_path} does not use the TPSPEC01 binary format")
    if version != TP_BINARY_VERSION:
        raise ValueError(f"unsupported TPSPEC01 binary version {version}")
    if n1 < 4 or n2 < 4 or n3 < 4 or (n3 % 2) != 0:
        raise ValueError(
            f"{binary_path} has invalid spectral grid ({n1}, {n2}, {n3}); "
            "need npoints_A>=4, npoints_B>=4, and even npoints_phi>=4"
        )
    if total_coeffs != n1 * n2 * n3:
        raise ValueError(
            f"{binary_path} total_coeffs={total_coeffs} does not equal "
            f"{n1}*{n2}*{n3}={n1 * n2 * n3}"
        )
    expected_size = TP_BINARY_HEADER.size + total_coeffs * 8
    if file_size != expected_size:
        raise ValueError(
            f"{binary_path} size {file_size} differs from expected {expected_size} bytes"
        )
    if not all(math.isfinite(value) for value in doubles):
        raise ValueError(f"{binary_path} contains non-finite header values")

    physics = {
        key: float(doubles[index]) for index, key in enumerate(PHYSICS_KEYS)
    }
    if physics["bare_mass_0"] < 0.0 or physics["bare_mass_1"] < 0.0:
        raise ValueError(f"{binary_path} has negative bare mass")
    if not (physics["zPunc"] > 0.0):
        raise ValueError(f"{binary_path} has non-positive zPunc")

    newton_tol, residual_inf, residual_l2, mp_adm, mm_adm, adm_mass = (
        float(value) for value in doubles[15:21]
    )
    if not (newton_tol > 0.0) or residual_inf < 0.0 or residual_l2 < 0.0:
        raise ValueError(f"{binary_path} has invalid tolerance or residual diagnostics")

    return TwoPuncturesBinaryHeader(
        version=int(version),
        npoints_A=int(n1),
        npoints_B=int(n2),
        npoints_phi=int(n3),
        total_coeffs=int(total_coeffs),
        physics=physics,
        newton_tol=newton_tol,
        residual_inf=residual_inf,
        residual_l2=residual_l2,
        mp_adm=mp_adm,
        mm_adm=mm_adm,
        adm_mass=adm_mass,
    )


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, text=True
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def write_tp_reference_metadata(
    binary: str | Path, output_toml: str | Path
) -> TwoPuncturesReferenceMetadata:
    """Create an authenticated ``.tp_reference.toml`` beside a ``TPSPEC01`` binary."""

    binary_path = Path(binary).expanduser().resolve()
    output_path = Path(output_toml).expanduser().resolve()
    if output_path.parent != binary_path.parent:
        raise ValueError(
            "TwoPunctures reference TOML must be stored beside the binary"
        )
    header = load_tp_binary_header(binary_path)
    digest = sha256_file(binary_path)
    lines = [
        "schema_version = 1\n",
        'reference_type = "twopunctures"\n',
        f'binary_file = "{binary_path.name}"\n',
        f'binary_sha256 = "{digest}"\n',
        "\n[spectral]\n",
        f"npoints_A = {header.npoints_A}\n",
        f"npoints_B = {header.npoints_B}\n",
        f"npoints_phi = {header.npoints_phi}\n",
        f"newton_tol = {header.newton_tol!r}\n",
        f"residual_inf = {header.residual_inf!r}\n",
        f"residual_l2 = {header.residual_l2!r}\n",
        f"mp_adm = {header.mp_adm!r}\n",
        f"mm_adm = {header.mm_adm!r}\n",
        f"adm_mass = {header.adm_mass!r}\n",
        "\n[physics]\n",
    ]
    for key in PHYSICS_KEYS:
        lines.append(f"{key} = {header.physics[key]!r}\n")
    _atomic_write_text(output_path, "".join(lines))
    return TwoPuncturesReferenceMetadata(
        path=output_path,
        binary_path=binary_path,
        binary_sha256=digest,
        spectral=header.spectral_dict,
        physics=dict(header.physics),
    )


def _validate_physics_table(document: Mapping[str, Any]) -> dict[str, float]:
    table = document.get("physics")
    if not isinstance(table, Mapping):
        raise ValueError("TwoPunctures reference TOML requires a [physics] table")
    unknown = set(table) - set(PHYSICS_KEYS)
    missing = set(PHYSICS_KEYS) - set(table)
    if unknown or missing:
        raise ValueError(
            f"[physics] keys differ: missing={sorted(missing)}, unknown={sorted(unknown)}"
        )
    result: dict[str, float] = {}
    for key in PHYSICS_KEYS:
        value = table[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"physics.{key} must be numeric")
        parsed = float(value)
        if not math.isfinite(parsed):
            raise ValueError(f"physics.{key} must be finite")
        result[key] = parsed
    return result


def _validate_spectral_table(
    document: Mapping[str, Any],
) -> dict[str, int | float]:
    table = document.get("spectral")
    if not isinstance(table, Mapping):
        raise ValueError("TwoPunctures reference TOML requires a [spectral] table")
    unknown = set(table) - set(SPECTRAL_KEYS)
    missing = set(SPECTRAL_KEYS) - set(table)
    if unknown or missing:
        raise ValueError(
            f"[spectral] keys differ: missing={sorted(missing)}, "
            f"unknown={sorted(unknown)}"
        )
    result: dict[str, int | float] = {}
    for key in SPECTRAL_INT_KEYS:
        value = table[key]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"spectral.{key} must be an integer")
        result[key] = int(value)
    for key in SPECTRAL_FLOAT_KEYS:
        value = table[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"spectral.{key} must be numeric")
        parsed = float(value)
        if not math.isfinite(parsed):
            raise ValueError(f"spectral.{key} must be finite")
        result[key] = parsed
    return result


def load_tp_reference_metadata(
    reference_toml: str | Path, binary: str | Path
) -> TwoPuncturesReferenceMetadata:
    """Load and authenticate a ``.tp_reference.toml`` beside its ``TPSPEC01`` binary."""

    reference_path = Path(reference_toml).expanduser().resolve()
    binary_path = Path(binary).expanduser().resolve()
    if reference_path.parent != binary_path.parent:
        raise ValueError(
            "TwoPunctures reference TOML must be stored beside the binary"
        )
    with reference_path.open("rb") as stream:
        document = tomllib.load(stream)
    if document.get("schema_version") != 1:
        raise ValueError("TwoPunctures reference TOML schema_version must equal 1")
    if document.get("reference_type") != "twopunctures":
        raise ValueError(
            'TwoPunctures reference TOML reference_type must equal "twopunctures"'
        )
    if RETIRED_TRANSVERSE_SEPARATION_NAME in str(document):
        raise ValueError(
            "a retired transverse puncture-separation parameter is not part "
            "of the publication source model"
        )
    expected_name = document.get("binary_file")
    expected_hash = document.get("binary_sha256")
    if expected_name != binary_path.name:
        raise ValueError(
            f"reference binary_file={expected_name!r} does not name {binary_path.name!r}"
        )
    if not isinstance(expected_hash, str) or len(expected_hash) != 64:
        raise ValueError("reference binary_sha256 must be a 64-character digest")
    actual_hash = sha256_file(binary_path)
    if actual_hash != expected_hash.lower():
        raise ValueError(
            f"TwoPunctures binary SHA-256 mismatch: expected {expected_hash}, "
            f"got {actual_hash}"
        )
    spectral = _validate_spectral_table(document)
    physics = _validate_physics_table(document)
    header = load_tp_binary_header(binary_path)
    if spectral != header.spectral_dict:
        raise ValueError(
            f"reference [spectral] does not match {binary_path.name} header: "
            f"reference={spectral}, binary={header.spectral_dict}"
        )
    if physics != header.physics:
        raise ValueError(
            f"reference [physics] does not match {binary_path.name} header: "
            f"reference={physics}, binary={header.physics}"
        )
    return TwoPuncturesReferenceMetadata(
        path=reference_path,
        binary_path=binary_path,
        binary_sha256=actual_hash,
        spectral=spectral,
        physics=physics,
    )


def assert_same_tp_physics(
    reference: TwoPuncturesReferenceMetadata,
    physics: Mapping[str, float],
) -> None:
    """Require exact physical parameter equality between TwoPunctures and solver."""

    if set(physics) != set(reference.physics):
        raise ValueError("physics parameter names do not match")
    for key, expected_value in reference.physics.items():
        if float(physics[key]) != expected_value:
            raise ValueError(
                f"physics.{key} differs: "
                f"reference={expected_value!r}, supplied={physics[key]!r}"
            )


def interpolate_twopunctures(
    reader: Path,
    binary: Path,
    cartesian_coords: np.ndarray,
    *,
    temporary_parent: Path,
) -> np.ndarray:
    """Evaluate a ``TPSPEC01`` binary at Cartesian coordinates via ``tp_reader``."""

    coords = np.asarray(cartesian_coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3 or coords.shape[0] == 0:
        raise ValueError(
            f"cartesian_coords must have shape (N, 3) with N > 0, got {coords.shape}"
        )
    if not np.all(np.isfinite(coords)):
        raise ValueError("cartesian_coords must be finite")

    temporary_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="pinndorama-tp-reader-", dir=temporary_parent
    ) as temporary:
        temp_path = Path(temporary)
        coords_path = temp_path / "cartesian_points.txt"
        output_path = temp_path / "spectral_uu.txt"
        np.savetxt(coords_path, coords, fmt="%.17e")
        subprocess.run(
            [
                str(reader),
                "--binary",
                str(binary),
                "--coords",
                str(coords_path),
                "--output",
                str(output_path),
            ],
            check=True,
        )
        table = np.loadtxt(output_path, comments="#", ndmin=2)
    if table.shape != (coords.shape[0], 4):
        raise ValueError(
            "tp_reader output shape differs from submitted coordinates: "
            f"expected {(coords.shape[0], 4)}, got {table.shape}"
        )
    if not np.all(np.isfinite(table)):
        raise ValueError("tp_reader output contains non-finite values")
    if not np.allclose(table[:, :3], coords, rtol=0.0, atol=1.0e-12):
        raise ValueError("tp_reader output coordinates do not preserve input order")
    return np.asarray(table[:, 3], dtype=np.float64)


def solve_twopunctures_reference(
    *,
    solver_config: str | Path,
    output_binary: str | Path,
    reference_output: str | Path | None = None,
    equal_spin_sz: float | None = None,
    npoints_A: int = 48,
    npoints_B: int = 48,
    npoints_phi: int = 4,
    newton_tol: float = 1.0e-12,
    newton_maxit: int = 15,
    tp_solver: str | Path = DEFAULT_TP_SOLVER,
    quiet: bool = False,
) -> TwoPuncturesReferenceMetadata:
    """Solve TwoPunctures for a solver TOML's physics and write sidecar metadata."""

    solver_executable = Path(tp_solver).expanduser().resolve()
    if not solver_executable.is_file():
        raise FileNotFoundError(
            f"TwoPunctures solver not found at {solver_executable}; build it with "
            "`make -C reference_solvers/twopunctures`"
        )
    if not os.access(solver_executable, os.X_OK):
        raise PermissionError(f"TwoPunctures solver is not executable: {solver_executable}")
    if npoints_A < 4 or npoints_B < 4 or npoints_phi < 4 or (npoints_phi % 2) != 0:
        raise ValueError(
            "TwoPunctures grid requires npoints_A>=4, npoints_B>=4, and even npoints_phi>=4"
        )
    if not math.isfinite(newton_tol) or newton_tol <= 0.0:
        raise ValueError("newton_tol must be finite and positive")
    if newton_maxit < 1:
        raise ValueError("newton_maxit must be >= 1")

    _geometry, physics = load_solver_problem(
        solver_config, equal_spin_sz=equal_spin_sz
    )
    binary_path = Path(output_binary).expanduser().resolve()
    binary_path.parent.mkdir(parents=True, exist_ok=True)
    ref_path = (
        Path(reference_output).expanduser().resolve()
        if reference_output is not None
        else default_tp_reference_config(binary_path)
    )
    if ref_path.parent != binary_path.parent:
        raise ValueError(
            "TwoPunctures reference TOML must be stored beside the output binary"
        )

    command = [str(solver_executable), "--output", str(binary_path)]
    for key, flag in _PHYSICS_CLI_FLAGS:
        command.extend([flag, f"{physics[key]:.17e}"])
    command.extend(
        [
            "--npoints-A",
            str(int(npoints_A)),
            "--npoints-B",
            str(int(npoints_B)),
            "--npoints-phi",
            str(int(npoints_phi)),
            "--newton-tol",
            f"{float(newton_tol):.17e}",
            "--newton-maxit",
            str(int(newton_maxit)),
        ]
    )
    if quiet:
        command.append("--quiet")

    subprocess.run(command, check=True)
    return write_tp_reference_metadata(binary_path, ref_path)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("value must be finite and positive")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--reference-output",
        type=Path,
        help="Authenticated sidecar TOML; defaults beside --output.",
    )
    parser.add_argument(
        "--equal-spin-sz",
        type=float,
        help="Raw Bowen-York S_z for a parametric solver configuration.",
    )
    parser.add_argument("--npoints-A", type=_positive_int, default=48)
    parser.add_argument("--npoints-B", type=_positive_int, default=48)
    parser.add_argument("--npoints-phi", type=_positive_int, default=4)
    parser.add_argument("--newton-tol", type=_positive_float, default=1.0e-12)
    parser.add_argument("--newton-maxit", type=_positive_int, default=15)
    parser.add_argument("--tp-solver", type=Path, default=DEFAULT_TP_SOLVER)
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        metadata = solve_twopunctures_reference(
            solver_config=args.solver_config,
            output_binary=args.output,
            reference_output=args.reference_output,
            equal_spin_sz=args.equal_spin_sz,
            npoints_A=args.npoints_A,
            npoints_B=args.npoints_B,
            npoints_phi=args.npoints_phi,
            newton_tol=args.newton_tol,
            newton_maxit=args.newton_maxit,
            tp_solver=args.tp_solver,
            quiet=args.quiet,
        )
    except (FileNotFoundError, OSError, subprocess.CalledProcessError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Wrote {metadata.binary_path}")
    print(f"Wrote {metadata.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
