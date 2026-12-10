"""Compare ``punctures_3d_multipatch`` checkpoints against converged 3D TwoPunctures.

Supports:
- Exact apples-to-apples scoring on ``C06``'s ``SinhSymTP(AMAX=1e6, bScale=5, SINHWAA=0.07)``
  ``256x256x64`` cell-centered grid restricted to ``r_code < radius_limit`` (retaining
  the exact 925,440 points at ``radius_limit = 15.0``), plus arbitrary full-domain radii
  and quadrature refinement checks.
- Per-region physical-volume-weighted relative L2 and pointwise max_abs breakdown across
  ``r_lt_15``, ``core_0``, ``annulus_0``, ``core_1``, ``annulus_1``, ``exterior_near``,
  and ``full``.
- Cancellation-free vectorized Python ``TPSPEC01`` spectral evaluator eliminating the
  large-radius float64 subtraction loss in ``TP_FuncAndJacobian.c`` (``sqrt(-aux1+aux2)``
  and ``(A - 1) * result``) for reliable far-shell and full-domain certification.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import math
import os
from pathlib import Path
import struct
import subprocess
from typing import Any, Mapping, Sequence

import numpy as np

from ..._paths import TWOPUNCTURES_READER
from ...reproducibility.twopunctures import (
    TP_BINARY_HEADER,
    TwoPuncturesReferenceMetadata,
    assert_same_tp_physics,
    default_tp_reference_config,
    interpolate_twopunctures,
    load_tp_binary_header,
    load_tp_reference_metadata,
)
from ..punctures_3d import config as p3d_config
from ..punctures_3d import coordinates as p3d_coords
from . import checkpoint, config, jax_config, model

DEFAULT_TP_READER = TWOPUNCTURES_READER
DEFAULT_CHECKPOINT_NAME = "checkpoint_final.npz"
DEFAULT_EVALUATION_NXX0 = 256
DEFAULT_EVALUATION_NXX1 = 256
DEFAULT_EVALUATION_NXX2 = 64
DEFAULT_RADIUS = 15.0
DEFAULT_C06_AMAX = 1.0e6
DEFAULT_C06_SINHWAA = 0.07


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


def load_tpspec01_coefficients(binary: str | Path) -> tuple[Any, np.ndarray]:
    """Read validated header and float64 spectral tensor ``(n3, n2, n1)`` from ``TPSPEC01``."""

    binary_path = Path(binary).expanduser().resolve()
    header = load_tp_binary_header(binary_path)
    with binary_path.open("rb") as stream:
        stream.seek(TP_BINARY_HEADER.size)
        raw = stream.read(header.total_coeffs * 8)
    coeffs = np.frombuffer(raw, dtype="<f8").copy().reshape(
        (header.npoints_phi, header.npoints_B, header.npoints_A)
    )
    return header, coeffs


def evaluate_tpspec01_cancellation_free(
    binary: str | Path,
    cartesian_coords: np.ndarray,
    *,
    batch_size: int = 32768,
) -> np.ndarray:
    """Evaluate a ``TPSPEC01`` binary at Pinndorama Cartesian ``(x, y, z)`` without large-r cancellation.

    Matches ``reader_main.c`` cyclic rotation ``(X_TP, Y_TP, Z_TP) = (z, x, y)`` and
    ``PunctIntPolAtArbitPositionFast`` to ~1e-15 in the near field while replacing
    ``sqrt(-aux1 + aux2)`` by ``sqrt(rs2 / (aux1 + aux2))`` for ``aux1 >= 0`` and
    ``A - 1`` by ``-4 / (exp(X) + 1)`` to eliminate catastrophic float64 cancellation
    at large radius (``r = 1e3..1e6``).
    """

    coords = np.asarray(cartesian_coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3 or coords.shape[0] == 0:
        raise ValueError(f"cartesian_coords must have shape (N, 3), got {coords.shape}")
    header, coeffs = load_tpspec01_coefficients(binary)
    b = float(header.physics["zPunc"])
    n1 = int(header.npoints_A)
    n2 = int(header.npoints_B)
    n3 = int(header.npoints_phi)
    m_half = n3 // 2

    out = np.empty(coords.shape[0], dtype=np.float64)

    for s0 in range(0, coords.shape[0], int(batch_size)):
        s1 = min(s0 + int(batch_size), coords.shape[0])
        pts = coords[s0:s1]
        # Right-handed cyclic SO(3) rotation from Pinndorama (x,y,z) to TwoPunctures (X_TP,Y_TP,Z_TP) = (z,x,y).
        xs = pts[:, 2] / b
        ys = pts[:, 0] / b
        zs = pts[:, 1] / b
        rs = np.hypot(ys, zs)
        rs2 = ys * ys + zs * zs
        phi = np.arctan2(zs, ys)
        phi = np.where(phi < 0.0, phi + 2.0 * math.pi, phi)

        aux1 = 0.5 * (xs * xs + rs2 - 1.0)
        aux2 = np.hypot(aux1, rs)

        # Cancellation-free algebraic rationalization for both signs of aux1.
        pos = aux1 >= 0.0
        sum_pos = aux1 + aux2
        diff_neg = -aux1 + aux2
        plus_term = np.where(pos, sum_pos, np.where(diff_neg > 0.0, rs2 / np.where(diff_neg > 0.0, diff_neg, 1.0), 0.0))
        minus_term = np.where(pos, np.where(sum_pos > 0.0, rs2 / np.where(sum_pos > 0.0, sum_pos, 1.0), 0.0), diff_neg)

        X = np.arcsinh(np.sqrt(np.maximum(plus_term, 0.0)))
        R = np.arcsin(np.minimum(1.0, np.sqrt(np.maximum(minus_term, 0.0))))
        R = np.where(xs < 0.0, math.pi - R, R)

        # Cancellation-free A - 1 = -4 / (exp(X) + 1) = -4 * exp(-X) / (1 + exp(-X))
        exp_neg_x = np.exp(-X)
        a_minus_1 = (-4.0 * exp_neg_x) / (1.0 + exp_neg_x)
        A = 1.0 + a_minus_1
        B = np.tan(0.5 * R - 0.25 * math.pi)

        # Build Chebyshev polynomials T_0..T_{n-1} using T_0 = 1 during recurrence, then apply 0.5 weight on j=0 matching NR chebev.
        n_b = s1 - s0
        ta = np.empty((n_b, n1), dtype=np.float64)
        ta[:, 0] = 1.0
        if n1 > 1:
            ta[:, 1] = A
            two_a = 2.0 * A
            for j in range(2, n1):
                ta[:, j] = two_a * ta[:, j - 1] - ta[:, j - 2]
        ta[:, 0] = 0.5

        tb = np.empty((n_b, n2), dtype=np.float64)
        tb[:, 0] = 1.0
        if n2 > 1:
            tb[:, 1] = B
            two_b = 2.0 * B
            for j in range(2, n2):
                tb[:, j] = two_b * tb[:, j - 1] - tb[:, j - 2]
        tb[:, 0] = 0.5

        # Build Fourier basis matching TP_utilities.c::fourev!
        tf = np.empty((n_b, n3), dtype=np.float64)
        tf[:, 0] = 0.5
        tf[:, m_half] = 0.5 * np.cos(float(m_half) * phi)
        for l_idx in range(1, m_half):
            ang = float(l_idx) * phi
            tf[:, l_idx] = np.cos(ang)
            tf[:, m_half + l_idx] = np.sin(ang)

        # Contract (k, j, i) with (tf, tb, ta): first over i -> (n_b, n3, n2), then j -> (n_b, n3), then k.
        # Reshape coeffs as (n3 * n2, n1) so BLAS dgemm does the inner contraction fast!
        c_flat = coeffs.reshape(n3 * n2, n1)
        v_kj = (ta @ c_flat.T).reshape(n_b, n3, n2)
        v_k = np.einsum("bkj,bj->bk", v_kj, tb)
        result = np.einsum("bk,bk->b", v_k, tf)
        out[s0:s1] = a_minus_1 * result

    return out


@dataclass(frozen=True)
class EvaluationGrid3D:
    """Retained 3D cell-centered SinhSymTP quadrature points inside ``r < radius_limit``."""

    nxx0: int
    nxx1: int
    nxx2: int
    rho_2d: np.ndarray
    z_2d: np.ndarray
    phi_1d: np.ndarray
    cartesian: np.ndarray
    weights: np.ndarray


def build_c06_evaluation_grid_3d(
    nxx0: int,
    nxx1: int,
    nxx2: int,
    *,
    z_punc: float,
    radius_limit: float,
    amax: float = DEFAULT_C06_AMAX,
    sinhwaa: float = DEFAULT_C06_SINHWAA,
) -> EvaluationGrid3D:
    """Build C06's exact cell-centered 3D SinhSymTP evaluation grid inside ``r < radius_limit``."""

    geom_symtp = p3d_config.Geometry(
        AMAX=float(amax),
        bScale=float(z_punc),
        SINHWAA=float(sinhwaa),
    )
    dxx0 = 1.0 / float(nxx0)
    dxx1 = math.pi / float(nxx1)
    dxx2 = (2.0 * math.pi) / float(nxx2)

    x0_1d = (np.arange(nxx0, dtype=np.float64) + 0.5) * dxx0
    x1_1d = (np.arange(nxx1, dtype=np.float64) + 0.5) * dxx1
    x2_1d = (-math.pi + (np.arange(nxx2, dtype=np.float64) + 0.5) * dxx2).astype(
        np.float64, copy=False
    )

    g0, g1 = np.meshgrid(x0_1d, x1_1d, indexing="ij")
    xx0_all = g0.reshape(-1)
    xx1_all = g1.reshape(-1)
    r_sph = p3d_coords.spherical_radius_from_xx(xx0_all, xx1_all, geom_symtp, xp=np)
    mask = r_sph < float(radius_limit)
    if not np.any(mask):
        raise ValueError(
            f"no 3D grid points retained inside r<{radius_limit:g} on {nxx0}x{nxx1}x{nxx2}"
        )

    xx0_2d = xx0_all[mask]
    xx1_2d = xx1_all[mask]
    vol_j = p3d_coords.volume_element_from_xx(xx0_2d, xx1_2d, geom_symtp, xp=np)
    w_2d = vol_j * (dxx0 * dxx1 * dxx2)
    weights = np.broadcast_to(w_2d[:, None], (xx0_2d.size, nxx2)).reshape(-1).copy()

    aa = p3d_coords.aa_from_xx0(xx0_2d, geom_symtp, xp=np)
    rho_2d = aa * np.sin(xx1_2d)
    z_2d = np.sqrt(aa * aa + geom_symtp.bScale**2) * np.cos(xx1_2d)
    x_3d = rho_2d[:, None] * np.cos(x2_1d)[None, :]
    y_3d = rho_2d[:, None] * np.sin(x2_1d)[None, :]
    z_3d = np.broadcast_to(z_2d[:, None], (xx0_2d.size, nxx2))
    cartesian = np.column_stack((x_3d.reshape(-1), y_3d.reshape(-1), z_3d.reshape(-1)))

    return EvaluationGrid3D(
        nxx0=int(nxx0),
        nxx1=int(nxx1),
        nxx2=int(nxx2),
        rho_2d=rho_2d,
        z_2d=z_2d,
        phi_1d=x2_1d,
        cartesian=cartesian,
        weights=weights,
    )


def regional_meridian_masks(
    grid: EvaluationGrid3D,
    geometry: config.Geometry,
    z_punc: float,
) -> dict[str, np.ndarray]:
    """Select full azimuthal rings for each region of the C06 field comparison."""
    r_ext_2d = np.hypot(grid.rho_2d, grid.z_2d)
    r0_2d = np.hypot(grid.rho_2d, grid.z_2d - float(z_punc))
    r1_2d = np.hypot(grid.rho_2d, grid.z_2d + float(z_punc))

    return {
        "all": np.ones(grid.rho_2d.size, dtype=bool),
        "r_lt_15": r_ext_2d < 15.0,
        "core_0": r0_2d <= geometry.R1_0,
        "annulus_0": (r0_2d > geometry.R1_0) & (r0_2d < geometry.R2_0),
        "core_1": r1_2d <= geometry.R1_1,
        "annulus_1": (r1_2d > geometry.R1_1) & (r1_2d < geometry.R2_1),
        "exterior_near": (r_ext_2d < 15.0) & (r0_2d >= geometry.R2_0) & (r1_2d >= geometry.R2_1),
    }


def regional_error_metrics(
    prediction: np.ndarray,
    reference: np.ndarray,
    grid: EvaluationGrid3D,
    geometry: config.Geometry,
    z_punc: float,
) -> dict[str, dict[str, float]]:
    """Compute volume-weighted relative L2 and pointwise max_abs across spatial regions."""
    diff = prediction - reference
    n_mer = grid.rho_2d.size
    n_phi = grid.phi_1d.size
    masks_2d = regional_meridian_masks(grid, geometry, z_punc)
    diff_2d = diff.reshape(n_mer, n_phi)
    ref_2d = reference.reshape(n_mer, n_phi)
    w_2d = grid.weights.reshape(n_mer, n_phi)

    out: dict[str, dict[str, float]] = {}
    for name, m2d in masks_2d.items():
        if not np.any(m2d):
            out[name] = {"rel_l2": float("nan"), "max_abs": float("nan"), "count": 0}
            continue
        num = float(np.sum(w_2d[m2d] * (diff_2d[m2d] ** 2)))
        den = float(np.sum(w_2d[m2d] * (ref_2d[m2d] ** 2)))
        rel = math.sqrt(num / den) if den > 0.0 else float("nan")
        out[name] = {
            "rel_l2": rel,
            "max_abs": float(np.max(np.abs(diff_2d[m2d]))),
            "count": int(np.sum(m2d)) * n_phi,
        }
    return out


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


def analyze(
    checkpoint_paths: Sequence[Path],
    run: config.RunConfig,
    *,
    tp_reference: TwoPuncturesReferenceMetadata,
    tp_reader: Path,
    other_tp_references: Sequence[TwoPuncturesReferenceMetadata] = (),
    eval_nxx0: int = DEFAULT_EVALUATION_NXX0,
    eval_nxx1: int = DEFAULT_EVALUATION_NXX1,
    eval_nxx2: int = DEFAULT_EVALUATION_NXX2,
    radius_limit: float = DEFAULT_RADIUS,
    use_cancellation_free_python_tp: bool = False,
    output: Path,
) -> list[dict[str, object]]:
    """Compare multipatch checkpoints and coarser TP references against converged TwoPunctures."""

    if not (checkpoint_paths or other_tp_references):
        raise ValueError("at least one checkpoint input or --other-tp-binary is required")

    grid = build_c06_evaluation_grid_3d(
        eval_nxx0,
        eval_nxx1,
        eval_nxx2,
        z_punc=run.physics.zPunc,
        radius_limit=radius_limit,
    )
    total_points = int(grid.cartesian.shape[0])
    output.parent.mkdir(parents=True, exist_ok=True)

    def _eval_tp(binary_path: Path) -> np.ndarray:
        if use_cancellation_free_python_tp:
            return evaluate_tpspec01_cancellation_free(binary_path, grid.cartesian)
        return interpolate_twopunctures(
            tp_reader,
            binary_path,
            grid.cartesian,
            temporary_parent=output.parent.resolve(),
        )

    ref_vals = _eval_tp(tp_reference.binary_path)
    tp_spec = tp_reference.spectral
    cfg_sha = checkpoint.sha256(run.source_path) if run.source_path is not None else ""
    rows: list[dict[str, object]] = []

    def _pack_row(
        *,
        source_kind: str,
        source_path: Path,
        source_sha256: str,
        stage: str,
        step: int | str,
        prediction: np.ndarray,
    ) -> dict[str, object]:
        reg = regional_error_metrics(
            prediction, ref_vals, grid, run.geometry, run.physics.zPunc
        )
        return {
            "source_kind": source_kind,
            "source_path": str(source_path),
            "source_sha256": source_sha256,
            "config_sha256": cfg_sha,
            "outer_robin_mode": run.loss.outer_robin_mode,
            "tp_evaluator": "python_cancellation_free" if use_cancellation_free_python_tp else "c_tp_reader",
            "tp_binary_sha256": tp_reference.binary_sha256,
            "tp_npoints_A": int(tp_spec["npoints_A"]),
            "tp_npoints_B": int(tp_spec["npoints_B"]),
            "tp_npoints_phi": int(tp_spec["npoints_phi"]),
            "stage": stage,
            "step": step,
            "eval_Nxx0": grid.nxx0,
            "eval_Nxx1": grid.nxx1,
            "eval_Nxx2": grid.nxx2,
            "sample_count": total_points,
            "radius_limit": f"{radius_limit:.17e}",
            "relative_l2": f"{reg['all']['rel_l2']:.17e}",
            "max_abs_error": f"{reg['all']['max_abs']:.17e}",
            "rel_l2_r_lt_15": f"{reg['r_lt_15']['rel_l2']:.17e}",
            "rel_l2_core_0": f"{reg['core_0']['rel_l2']:.17e}",
            "max_abs_core_0": f"{reg['core_0']['max_abs']:.17e}",
            "rel_l2_annulus_0": f"{reg['annulus_0']['rel_l2']:.17e}",
            "rel_l2_core_1": f"{reg['core_1']['rel_l2']:.17e}",
            "max_abs_core_1": f"{reg['core_1']['max_abs']:.17e}",
            "rel_l2_annulus_1": f"{reg['annulus_1']['rel_l2']:.17e}",
            "rel_l2_exterior_near": f"{reg['exterior_near']['rel_l2']:.17e}",
        }

    for other_ref in other_tp_references:
        other_vals = _eval_tp(other_ref.binary_path)
        ospec = other_ref.spectral
        stage_label = f"tp_{int(ospec['npoints_A'])}x{int(ospec['npoints_B'])}x{int(ospec['npoints_phi'])}"
        row = _pack_row(
            source_kind="twopunctures_binary",
            source_path=other_ref.binary_path,
            source_sha256=other_ref.binary_sha256,
            stage=stage_label,
            step=int(ospec["npoints_phi"]),
            prediction=other_vals,
        )
        rows.append(row)
        print(
            f"[TP {stage_label}] rel_L2={float(row['relative_l2']):.4e} "
            f"core0={float(row['rel_l2_core_0']):.4e} core1={float(row['rel_l2_core_1']):.4e} "
            f"max_abs={float(row['max_abs_error']):.4e}"
        )

    for ckpt_path in checkpoint_paths:
        if isinstance(run, jax_config.NeuralRun):
            from . import jax_checkpoint, jax_tensor_evaluate

            params, meta, digest = jax_checkpoint.load(run, ckpt_path)
            pred = jax_tensor_evaluate.predict_grid(run, params, grid)
        else:
            params, meta, digest = checkpoint.load_for_run(run, ckpt_path)
            pred = model.forward_meridian_phi_numpy(
                params, grid.rho_2d, grid.z_2d, grid.phi_1d, run.geometry, run.physics.zPunc
            ).reshape(-1)
        row = _pack_row(
            source_kind="multipatch_checkpoint",
            source_path=ckpt_path,
            source_sha256=digest,
            stage=str(meta.get("stage", "")),
            step=int(meta.get("step", 0)),
            prediction=pred,
        )
        rows.append(row)
        print(
            f"[MP {ckpt_path.name}] rel_L2={float(row['relative_l2']):.4e} "
            f"core0={float(row['rel_l2_core_0']):.4e} ann0={float(row['rel_l2_annulus_0']):.4e} "
            f"core1={float(row['rel_l2_core_1']):.4e} ann1={float(row['rel_l2_annulus_1']):.4e} "
            f"ext={float(row['rel_l2_exterior_near']):.4e} max_abs={float(row['max_abs_error']):.4e}"
        )

    write_tsv(output, rows)
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="*", help="Multipatch checkpoint files or directories.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--tp-binary", type=Path, required=True)
    parser.add_argument("--tp-reference-config", type=Path, default=None)
    parser.add_argument("--tp-reader", type=Path, default=DEFAULT_TP_READER)
    parser.add_argument("--other-tp-binary", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--Nxx0", type=_positive_int, default=DEFAULT_EVALUATION_NXX0)
    parser.add_argument("--Nxx1", type=_positive_int, default=DEFAULT_EVALUATION_NXX1)
    parser.add_argument("--Nxx2", type=_positive_int, default=DEFAULT_EVALUATION_NXX2)
    parser.add_argument("--radius", type=_positive_float, default=DEFAULT_RADIUS)
    parser.add_argument("--checkpoint-name", default=DEFAULT_CHECKPOINT_NAME)
    parser.add_argument(
        "--python-cancellation-free-tp",
        action="store_true",
        help="Use cancellation-free Python TPSPEC01 spectral evaluator (required for r >> 10^3).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if not (args.inputs or args.other_tp_binary):
            raise ValueError("supply at least one checkpoint input or --other-tp-binary")
        run = config.load_for_backend(args.config)
        ckpt_paths = (
            discover_checkpoints(args.inputs, checkpoint_name=args.checkpoint_name)
            if args.inputs
            else []
        )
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
        if not args.python_cancellation_free_tp:
            if not tp_reader.is_file():
                raise FileNotFoundError(
                    f"TwoPunctures reader not found at {tp_reader}; build it with "
                    "`make -C reference_solvers/twopunctures`"
                )
            if not os.access(tp_reader, os.X_OK):
                raise PermissionError(f"TwoPunctures reader is not executable: {tp_reader}")

        other_tp_refs: list[TwoPuncturesReferenceMetadata] = []
        for raw_other in args.other_tp_binary:
            other_bin = raw_other.expanduser().resolve()
            other_ref = load_tp_reference_metadata(
                default_tp_reference_config(other_bin).resolve(), other_bin
            )
            assert_same_tp_physics(other_ref, physics_dict)
            other_tp_refs.append(other_ref)

        output = args.output.expanduser().resolve()
        rows = analyze(
            ckpt_paths,
            run,
            tp_reference=tp_reference,
            tp_reader=tp_reader,
            other_tp_references=other_tp_refs,
            eval_nxx0=args.Nxx0,
            eval_nxx1=args.Nxx1,
            eval_nxx2=args.Nxx2,
            radius_limit=args.radius,
            use_cancellation_free_python_tp=args.python_cancellation_free_tp,
            output=output,
        )
    except (FileNotFoundError, OSError, subprocess.CalledProcessError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Done: wrote {len(rows)} multipatch comparison row(s) to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
