"""Compare a horizon-adapted and a uniform fourth-order native equation target."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
import tomllib

import numpy as np

from ...reproducibility.compare import atomic_json
from . import checkpoint, config, multistage, pn_model, pn_native_map, pn_native_newton, pn_native_order
from . import pn_native_stencil, pn_newton_teacher, pn_signed_spin_orbit, pn_spin_orbit

FORMAT = "pinndorama_pn_native_sampling_v1"


def mapped_state(cfg, parent, case, shape, maps, *, prepared=None):
    knots = tuple(multistage._cell_centers_1d(0.0, f.extent, n) for f, n in zip(maps, shape[:2], strict=True))
    native = tuple(f.evaluate(k)[0] for f, k in zip(maps, knots, strict=True))
    physical = pn_newton_teacher.initial_state(cfg, parent, case, shape, meridional_axes=native, prepared=prepared)
    radii = pn_native_map.horizon_radii(case)
    counts = np.sum(0.5 / physical.green <= radii, axis=0)
    if all(f.left == f.right == 1.0 for f in maps):
        initial = physical
        ratio = np.ones_like(physical.green[:, 0])
    else:
        grid, ratio = pn_native_map.grid_coefficients(physical.grid, *knots, maps)
        initial = physical._replace(
            x=knots[0],
            t=knots[1],
            grid=grid,
            lap=physical.lap * ratio[:, None],
            coefficient=physical.coefficient * ratio[:, None],
        )
    stats = dict(
        horizon_radii=radii.tolist(),
        horizon_meridian_counts=counts.tolist(),
        min_jacobian_ratio=float(ratio.min()),
        max_jacobian_ratio=float(ratio.max()),
        native_spacing_ranges=[
            [float(np.min(np.diff(axis))), float(np.max(np.diff(axis)))] for axis in native
        ],
    )
    return initial, native, stats


def verify_uniform(path, source, x, t, raw):
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(bytes(f["metadata_json"]))
        required = dict(source, format=pn_native_order.FORMAT, spatial_order=4, steps=1, cumulative=True)
        if any(meta.get(key) != value for key, value in required.items()):
            raise ValueError("uniform control has a different case, native target or parent")
        for key, value in (("xx0", x), ("xx1", t), ("raw_modes", raw)):
            np.testing.assert_array_equal(f[key], value)
    return checkpoint.sha256(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("config", "checkpoint", "pn-table", "settings", "output-dir"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--uniform-control", type=Path)
    parser.add_argument("--case-index", type=int, required=True)
    args = parser.parse_args(argv)
    config.enable_jax_x64()
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.checkpoint, for_training=True)
    _, meta, _ = pn_spin_orbit._score_record(parent)
    case, _ = pn_model.authenticated_case(cfg, meta, args.pn_table, args.case_index)
    with args.settings.open("rb") as f:
        settings = tomllib.load(f)
    if (
        settings.get("schema_version") != 1
        or settings.get("comparison") != "horizon_sampling"
        or not 0 <= settings["identity_spin"] < 1
    ):
        raise ValueError("invalid native horizon sampling settings")
    shape, bandwidth = settings["fine"], settings["m_max"]
    if (
        len(shape) != 3
        or any(type(n) is not int for n in shape)
        or min(shape[:2]) < 6
        or type(bandwidth) is not int
        or not 0 <= 2 * bandwidth < shape[2]
    ):
        raise ValueError("insufficient native grid or Fourier resolution")
    identity_case = case.inputs[0] == 1.0 and all(
        abs(case.inputs[i]) == settings["identity_spin"] for i in (4, 7)
    )
    if not identity_case and args.uniform_control is None:
        raise ValueError("supply the matched fourth-order uniform control for this binary")
    source = dict(
        parent_sha256=parent.sha256,
        config_sha256=checkpoint.sha256(cfg.path),
        inputs=list(case.inputs),
        pn_table_sha256=checkpoint.sha256(args.pn_table),
        case_index=args.case_index,
        grid_shape=shape,
        m_max=bandwidth,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    previous = None
    control = None
    records, pilots = [], []
    for sampling in ("uniform", "horizon"):
        start = perf_counter()
        maps = pn_native_map.maps_for_arm(case, settings, sampling)
        if identity_case and any(f.left != 1.0 or f.right != 1.0 for f in maps):
            raise ValueError("equal-mass identity control changes the coordinate map")
        initial, native, stats = mapped_state(cfg, parent, case, shape, maps)
        setup_seconds = perf_counter() - start
        start = perf_counter()
        x, t, raw, diagnostics = next(
            pn_newton_teacher.native_steps(initial, bandwidth, 1, mode_matrix=pn_native_stencil.matrix)
        )
        solve_seconds = perf_counter() - start
        if sampling == "uniform" and args.uniform_control:
            control = verify_uniform(args.uniform_control, source, x, t, raw)
        if sampling == "horizon" and identity_case:
            with np.load(args.output_dir / "uniform.npz", allow_pickle=False) as f:
                for key, value in (
                    ("xx0", x),
                    ("xx1", t),
                    ("native_xx0", native[0]),
                    ("native_xx1", native[1]),
                    ("raw_modes", raw),
                ):
                    np.testing.assert_array_equal(f[key], value)
            if diagnostics != records[0]["diagnostics"]:
                raise ValueError("equal-mass identity control changed the discrete solve")
        info = dict(
            **source,
            format=FORMAT,
            spatial_order=4,
            steps=1,
            cumulative=True,
            sampling=sampling,
            coordinate_map=[asdict(f) for f in maps],
            previous_output_sha256=previous,
            uniform_control_sha256=control,
            settings_sha256=checkpoint.sha256(args.settings),
            diagnostics=diagnostics,
        )
        path = args.output_dir / (sampling + ".npz")
        previous = checkpoint._atomic_write_npz(
            path,
            dict(
                xx0=x,
                xx1=t,
                native_xx0=native[0],
                native_xx1=native[1],
                raw_modes=raw,
                metadata_json=np.frombuffer(checkpoint._json_bytes(info), np.uint8),
            ),
        )
        records.append(
            dict(sha256=previous, **info, **stats, setup_seconds=setup_seconds, solve_seconds=solve_seconds)
        )
        with np.load(path, allow_pickle=False) as f:
            pilots.append(pn_native_map.MappedPilot(f, maps))
        print(sampling, previous, stats["horizon_meridian_counts"], setup_seconds, solve_seconds, flush=True)
        del initial
    start = perf_counter()
    independent = pn_native_newton.audit(
        cfg, parent, case, pilots, settings["audit_shape"], settings["audit_offsets"]
    )
    atomic_json(
        args.output_dir / "equation.json",
        dict(arms=records, independent=independent, audit_seconds=perf_counter() - start),
    )


if __name__ == "__main__":
    main()
