"""Compare saved JAX and fixed C06 fields on the same physical-volume quadrature."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ...reproducibility.twopunctures import assert_same_tp_physics, load_tp_reference_metadata
from ..punctures_3d import checkpoint as fixed_checkpoint
from ..punctures_3d import config as fixed_config
from ..punctures_3d import coordinates as fixed_coordinates
from ..punctures_3d import model as fixed_model
from ..punctures_3d.relative_l2_twopunctures import build_evaluation_grid_3d
from . import config, jax_checkpoint, jax_config, jax_tensor_evaluate
from . import relative_l2_twopunctures as comparison


@dataclass
class Field:
    kind: str
    path: Path
    sha256: str
    config_sha256: str
    stage: str
    values: np.ndarray


def _regional_grid(native, geometry):
    """Make a regional view of the original grid, keeping its Cartesian points and weights."""
    aa = fixed_coordinates.aa_from_xx0(native.xx0_2d, geometry, xp=np)
    nphi = native.xx2_1d.size
    return comparison.EvaluationGrid3D(
        native.nxx0, native.nxx1, native.nxx2,
        aa * np.sin(native.xx1_2d), native.cartesian[::nphi, 2],
        native.xx2_1d, native.cartesian, native.weights,
    )


def _fixed_field(params, native, geometry, chunk=512):
    """Use the original separated Fourier evaluator in bounded meridian blocks."""
    n_meridian = native.xx0_2d.size
    values = np.empty((n_meridian, native.nxx2), dtype=np.float64)
    for start in range(0, n_meridian, chunk):
        block = slice(start, start + chunk)
        values[block] = fixed_model.forward_meridian_phi_numpy(
            params, native.xx0_2d[block], native.xx1_2d[block], native.xx2_1d, geometry
        )
    return values.ravel()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="JAX model and regional geometry TOML.")
    parser.add_argument("--checkpoint", action="append", type=Path, default=[], help="Repeat for compatible JAX checkpoints.")
    parser.add_argument("--c06-config", type=Path, required=True)
    parser.add_argument("--c06-checkpoint", action="append", type=Path, required=True)
    parser.add_argument("--tp-binary", type=Path, required=True)
    parser.add_argument("--tp-reference-config", type=Path, required=True)
    parser.add_argument("--Nxx0", type=comparison._positive_int, default=comparison.DEFAULT_EVALUATION_NXX0)
    parser.add_argument("--Nxx1", type=comparison._positive_int, default=comparison.DEFAULT_EVALUATION_NXX1)
    parser.add_argument("--Nxx2", type=comparison._positive_int, default=comparison.DEFAULT_EVALUATION_NXX2)
    parser.add_argument("--radius", type=comparison._positive_float, default=comparison.DEFAULT_RADIUS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    run = jax_config.load(args.config)
    fixed = fixed_config.load(args.c06_config)
    tp = load_tp_reference_metadata(args.tp_reference_config, args.tp_binary)
    assert_same_tp_physics(tp, config.source_parameter_dict(run.physics))
    assert_same_tp_physics(tp, fixed_config.source_parameter_dict(fixed.physics))
    native = build_evaluation_grid_3d(args.Nxx0, args.Nxx1, args.Nxx2, fixed, args.radius)
    grid = _regional_grid(native, fixed.geometry)
    reference = Field(
        "twopunctures", tp.binary_path, tp.binary_sha256, fixed_checkpoint.sha256(tp.path),
        f"tp_{tp.spectral['npoints_A']}x{tp.spectral['npoints_B']}x{tp.spectral['npoints_phi']}",
        comparison.evaluate_tpspec01_cancellation_free(tp.binary_path, grid.cartesian, batch_size=2048),
    )
    rows = []

    def record(prediction, against):
        regions = comparison.regional_error_metrics(
            prediction.values, against.values, grid, run.geometry, run.physics.zPunc
        )
        for name, metrics in regions.items():
            rows.append({
                "prediction_kind": prediction.kind, "prediction_path": str(prediction.path),
                "prediction_sha256": prediction.sha256, "prediction_stage": prediction.stage,
                "prediction_config_sha256": prediction.config_sha256,
                "reference_kind": against.kind, "reference_path": str(against.path),
                "reference_sha256": against.sha256, "reference_stage": against.stage,
                "reference_config_sha256": against.config_sha256,
                "tp_binary_sha256": tp.binary_sha256, "tp_reference_config_sha256": reference.config_sha256,
                "c06_config_sha256": fixed_hash, "jax_config_sha256": jax_hash,
                "eval_Nxx0": native.nxx0, "eval_Nxx1": native.nxx1, "eval_Nxx2": native.nxx2,
                "radius_limit": args.radius, "region": name, "sample_count": metrics["count"],
                "relative_l2": metrics["rel_l2"], "max_abs_error": metrics["max_abs"],
            })

    controls = []
    fixed_hash = fixed_checkpoint.sha256(args.c06_config)
    jax_hash = fixed_checkpoint.sha256(args.config)
    for path in args.c06_checkpoint:
        params, meta, digest = fixed_checkpoint.load_for_run(fixed, path)
        control = Field("c06", path, digest, fixed_hash, meta["stage"], _fixed_field(params, native, fixed.geometry))
        controls.append(control)
        record(control, reference)
    for path in args.checkpoint:
        params, meta, digest = jax_checkpoint.load(run, path)
        candidate = Field("jax", path, digest, jax_hash, meta["stage"], jax_tensor_evaluate.predict_grid(run, params, grid))
        record(candidate, reference)
        for control in controls:
            record(candidate, control)
    comparison.write_tsv(args.output, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
