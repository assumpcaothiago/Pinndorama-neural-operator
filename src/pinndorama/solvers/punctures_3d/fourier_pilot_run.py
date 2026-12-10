"""Build and authenticate a reference-free Fourier Newton pilot for a frozen checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
import tomllib

import numpy as np

from . import checkpoint, config, multistage


def _check_resolution(shape, m_max):
    if not isinstance(shape, list) or len(shape) != 3 or any(type(n) is not int or n < 4 for n in shape):
        raise ValueError("pilot resolution requires three integer dimensions of at least four")
    if type(m_max) is not int or m_max < 0 or shape[2] < 2 * m_max + 1:
        raise ValueError("azimuth samples must resolve all retained real Fourier channels")


def load_pilot(path, run, checkpoint_digest):
    """Load raw, cell-centered modal data and its outer ghost; check its parent and map."""
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {"xx0", "xx1", "raw_modes", "metadata"}:
            raise ValueError("unexpected Fourier pilot arrays")
        encoded = data["metadata"]
        if encoded.dtype != np.uint8 or encoded.ndim != 1:
            raise ValueError("invalid Fourier pilot metadata")
        meta = json.loads(encoded.tobytes().decode("utf-8"))
        if meta["schema_version"] != 1 or meta["representation"] != "real_fourier_raw_outer_ghost":
            raise ValueError("incompatible Fourier pilot representation")
        if meta["parent_sha256"] != checkpoint_digest or meta["config_sha256"] != checkpoint.sha256(run.source_path):
            raise ValueError("pilot parent or parent configuration mismatch")
        shape, m_max = meta["grid_shape"], meta["m_max"]
        _check_resolution(shape, m_max)
        xx0, xx1, modes = (data[key] for key in ("xx0", "xx1", "raw_modes"))
    if any(a.dtype != np.float64 or not np.all(np.isfinite(a)) for a in (xx0, xx1, modes)):
        raise ValueError("pilot arrays must be finite float64")
    n0, n1, _ = shape
    col = run.collocation
    if (not np.array_equal(xx0, multistage._cell_centers_1d(col.xx0_min, col.xx0_max, n0))
            or not np.array_equal(xx1, multistage._cell_centers_1d(col.xx1_min, col.xx1_max, n1))
            or modes.shape != (2 * m_max + 1, n0 + 1, n1)):
        raise ValueError("invalid modal array extent or native collocation")
    return {"xx0": xx0, "xx1": xx1, "raw_modes": modes, "metadata": meta}


def main(argv=None):
    from .fourier_pilot import solve

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "checkpoint", "settings", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--resolution", choices=["base", "fine"], required=True)
    args = parser.parse_args(argv)
    if args.output.resolve() in (args.config.resolve(), args.checkpoint.resolve(), args.settings.resolve()):
        parser.error("pilot output must be a separate file")
    with args.settings.open("rb") as stream:
        settings = tomllib.load(stream)
    if set(settings) != {"base", "fine", "m_max"}:
        parser.error("pilot settings require base, fine and m_max")
    shape, m_max = settings[args.resolution], settings["m_max"]
    _check_resolution(shape, m_max)
    run = config.load(args.config)
    if not run.is_multistage or run.global_operator is not None:
        parser.error("a native multistage parent is required")
    params, _, parent_sha = checkpoint.load_for_run(run, args.checkpoint)
    start = perf_counter()
    xx0, xx1, raw, diagnostics = solve(run, params["stages"], tuple(shape), m_max)
    meta = {
        "schema_version": 1, "representation": "real_fourier_raw_outer_ghost",
        "m_max": m_max, "grid_shape": shape, "settings_sha256": checkpoint.sha256(args.settings),
        "config_sha256": checkpoint.sha256(args.config), "parent_sha256": parent_sha,
        "parent_stage_count": len(params["stages"]), "solve_seconds": perf_counter() - start,
        "diagnostics": diagnostics,
    }
    encoded = json.dumps(meta, sort_keys=True, allow_nan=False).encode("utf-8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    digest = checkpoint._atomic_write_npz(args.output, {
        "xx0": xx0, "xx1": xx1, "raw_modes": raw, "metadata": np.frombuffer(encoded, dtype=np.uint8),
    })
    print(f"Pilot {args.output} {shape} M={m_max}, {meta['solve_seconds']:.2f} s, sha256={digest}")
    print(json.dumps(diagnostics, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
