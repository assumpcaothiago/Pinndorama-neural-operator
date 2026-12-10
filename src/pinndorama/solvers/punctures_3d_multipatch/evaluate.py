"""Evaluate a ``punctures_3d_multipatch`` checkpoint at explicit Cartesian points."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

from . import checkpoint, config, jax_config, model


def load_cartesian_coordinates(
    path: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Load Cartesian ``(x, y, z)`` from 3-col text, 6-col ``xx0 xx1 xx2 x y z`` text, or NPZ.

    Returns ``(x, y, z, prefix_native_or_none)``. For 6-column tables (or 6-key NPZ
    containing ``xx0, xx1, xx2, x, y, z``), explicitly selects columns ``3:6`` as
    Cartesian ``(x, y, z)`` and returns the native columns ``0:3`` for table preservation.
    """

    coord_path = Path(path).expanduser().resolve()
    if coord_path.suffix.lower() == ".npz":
        with np.load(coord_path, allow_pickle=False) as archive:
            keys = set(archive.files)
            if keys == {"x", "y", "z"}:
                x = np.asarray(archive["x"], dtype=np.float64).reshape(-1)
                y = np.asarray(archive["y"], dtype=np.float64).reshape(-1)
                z = np.asarray(archive["z"], dtype=np.float64).reshape(-1)
                prefix = None
            elif keys == {"xx0", "xx1", "xx2", "x", "y", "z"}:
                x = np.asarray(archive["x"], dtype=np.float64).reshape(-1)
                y = np.asarray(archive["y"], dtype=np.float64).reshape(-1)
                z = np.asarray(archive["z"], dtype=np.float64).reshape(-1)
                prefix = np.column_stack(
                    (
                        np.asarray(archive["xx0"], dtype=np.float64).reshape(-1),
                        np.asarray(archive["xx1"], dtype=np.float64).reshape(-1),
                        np.asarray(archive["xx2"], dtype=np.float64).reshape(-1),
                    )
                )
            else:
                raise ValueError(
                    "coordinate NPZ must contain either {x, y, z} or {xx0, xx1, xx2, x, y, z}"
                )
    else:
        values = np.loadtxt(coord_path, comments="#", dtype=np.float64, ndmin=2)
        if values.shape[1] == 3:
            x, y, z = values[:, 0], values[:, 1], values[:, 2]
            prefix = None
        elif values.shape[1] == 6:
            prefix = values[:, :3]
            x, y, z = values[:, 3], values[:, 4], values[:, 5]
        else:
            raise ValueError(
                "coordinate text file must contain either 3 columns (x y z) "
                f"or 6 columns (xx0 xx1 xx2 x y z); got {values.shape[1]}"
            )

    if x.size == 0 or not (x.shape == y.shape == z.shape):
        raise ValueError("coordinate arrays must be nonempty with matching shapes")
    if not (
        np.all(np.isfinite(x)) and np.all(np.isfinite(y)) and np.all(np.isfinite(z))
    ):
        raise ValueError("Cartesian coordinates must be finite")
    if prefix is not None and not np.all(np.isfinite(prefix)):
        raise ValueError("native prefix columns must be finite")
    return x, y, z, prefix


def evaluate_checkpoint(
    run: config.RunConfig,
    checkpoint_path: str | Path,
    coordinates_path: str | Path,
    output_path: str | Path,
    *,
    batch_size: int = 65536,
) -> Path:
    """Evaluate a checkpoint at explicit Cartesian coordinates and write a text table."""

    if batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    x, y, z, prefix = load_cartesian_coordinates(coordinates_path)

    if isinstance(run, jax_config.NeuralRun):
        from . import jax_checkpoint

        params, _, ckpt_sha = jax_checkpoint.load(run, checkpoint_path)
        solution = jax_checkpoint.predict(
            run, params, np.column_stack((x, y, z)), batch_size
        )
    else:
        params, _, ckpt_sha = checkpoint.load_for_run(run, checkpoint_path)
        batches: list[np.ndarray] = []
        for start in range(0, x.size, int(batch_size)):
            stop = min(start + int(batch_size), x.size)
            batches.append(
                model.forward_cartesian_numpy(
                    params,
                    x[start:stop],
                    y[start:stop],
                    z[start:stop],
                    run.geometry,
                    run.physics.zPunc,
                )
            )
        solution = np.concatenate(batches).astype(np.float64, copy=False)

    if prefix is not None:
        table = np.column_stack((prefix, x, y, z, solution))
        header = "xx0 xx1 xx2 x_cartesian y_cartesian z_cartesian u_nn"
    else:
        table = np.column_stack((x, y, z, solution))
        header = "x_cartesian y_cartesian z_cartesian u_nn"

    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(output, table, header=header, fmt="%.17e")
    print(f"Wrote {table.shape[0]} values to {output} (checkpoint sha256={ckpt_sha})")
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, required=True, help="Multipatch solver TOML"
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint NPZ")
    parser.add_argument(
        "--coords",
        type=Path,
        required=True,
        help="3-col (x y z), 6-col (xx0 xx1 xx2 x y z) text file, or Cartesian NPZ",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output text table")
    parser.add_argument("--batch-size", type=int, default=65536)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run = config.load_for_backend(args.config)
        output = evaluate_checkpoint(
            run,
            args.checkpoint,
            args.coords,
            args.output,
            batch_size=args.batch_size,
        )
    except (FileNotFoundError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
