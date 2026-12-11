"""Evaluate a 3D publication checkpoint at explicit native coordinates."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from . import checkpoint, config

if TYPE_CHECKING:
    from .mass_ratio_model import MassRatioConfig
    from .pn_model import PNConfig


def load_coordinates(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load ``xx0, xx1, xx2`` from a three-column text file or named NPZ."""

    coordinate_path = Path(path)
    if coordinate_path.suffix.lower() == ".npz":
        with np.load(coordinate_path, allow_pickle=False) as archive:
            if set(archive.files) != {"xx0", "xx1", "xx2"}:
                raise ValueError(
                    "coordinate NPZ must contain exactly xx0, xx1, and xx2"
                )
            arrays = tuple(
                np.asarray(archive[name], dtype=np.float64).reshape(-1)
                for name in ("xx0", "xx1", "xx2")
            )
    else:
        values = np.loadtxt(coordinate_path, dtype=np.float64, ndmin=2)
        if values.shape[1] != 3:
            raise ValueError("coordinate text file must contain exactly three columns")
        arrays = values[:, 0], values[:, 1], values[:, 2]
    xx0, xx1, xx2 = arrays
    if xx0.size == 0 or not (xx0.shape == xx1.shape == xx2.shape):
        raise ValueError("coordinate arrays must be nonempty and have matching shapes")
    if not all(np.all(np.isfinite(array)) for array in arrays):
        raise ValueError("coordinates must be finite")
    return xx0, xx1, xx2


def _validate_domain(
    xx0: np.ndarray,
    xx1: np.ndarray,
    xx2: np.ndarray,
    collocation: config.Collocation | config.MultistageCollocation,
) -> None:
    bounds = (
        (xx0, collocation.xx0_min, collocation.xx0_max, "xx0"),
        (xx1, collocation.xx1_min, collocation.xx1_max, "xx1"),
        (xx2, collocation.xx2_min, collocation.xx2_max, "xx2"),
    )
    for values, lower, upper, name in bounds:
        if np.any((values < lower) | (values > upper)):
            raise ValueError(
                f"native {name} coordinates must lie in [{lower}, {upper}]"
            )


def evaluate_checkpoint(
    run: config.RunConfig | MassRatioConfig | PNConfig,
    checkpoint_path: str | Path,
    coordinates_path: str | Path,
    output_path: str | Path,
    *,
    batch_size: int = 65536,
    mass_ratio: float | None = None,
    pn_inputs: tuple[float, ...] | None = None,
    parent_checkpoint: str | Path | None = None,
    sensor_head: str | Path | None = None,
    chart_stage: str | Path | None = None,
    second_band_dir: str | Path | None = None,
) -> Path:
    """Write native and Cartesian points and u; schema 6 also returns both bare masses."""

    if batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    from . import coordinates, model

    from .pn_model import PNConfig

    pn_family = isinstance(run, PNConfig)
    parametric = not isinstance(run, (config.RunConfig, PNConfig))
    if pn_family != (pn_inputs is not None):
        raise ValueError("--pn-inputs is required for an NRPyPN target-mass operator and only applies to that family")
    if parametric != (mass_ratio is not None):
        raise ValueError("--mass-ratio is required for a mass-ratio operator and only applies to that family")
    masses = None
    component_hashes = {}
    snapshot_inputs = (parent_checkpoint, sensor_head, chart_stage, second_band_dir)
    if not pn_family and any(p is not None for p in snapshot_inputs):
        raise ValueError("the additional snapshot weights require an NRPyPN POD decoder")
    if pn_family:
        import jax
        import json
        from . import pn_model, pn_sensor_branch, pn_spin_orbit, pn_signed_spin_orbit, pn_snapshot_patch

        with np.load(checkpoint_path, allow_pickle=False) as archive:
            kind = json.loads(archive["metadata_json"].tobytes()).get("format")
        if kind != pn_snapshot_patch.FORMAT and any(p is not None for p in snapshot_inputs):
            raise ValueError("the additional snapshot weights require an NRPyPN POD decoder")
        if kind == pn_snapshot_patch.FORMAT:
            from . import pn_snapshot_charts, pn_snapshot_sensors
            if parent_checkpoint is None or sensor_head is None:
                raise ValueError("POD inference requires --parent-checkpoint and --sensor-head")
            parent = pn_signed_spin_orbit.read(run, parent_checkpoint)
            net, info = pn_snapshot_patch.load(run, parent, checkpoint_path)
            heads, _ = pn_snapshot_sensors.read(sensor_head, run, parent, checkpoint_path)
            component_hashes.update(parent=parent.sha256, sensor_head=checkpoint.sha256(sensor_head))
            stage = None
            if chart_stage is not None:
                stage = pn_snapshot_charts.load(run, parent, checkpoint_path, sensor_head, chart_stage)
                component_hashes["chart_stage"] = checkpoint.sha256(chart_stage)
            if second_band_dir is None:
                field_at = pn_snapshot_sensors.prepare(run, parent, net, heads, pn_inputs, "conditioned", stage).predict
            else:
                from . import pn_snapshot_rank
                net, tail, stage, hashes = pn_snapshot_rank.load_chart_pair(
                    run, parent, net, info, sensor_head, chart_stage, stage, Path(second_band_dir))
                component_hashes.update(hashes)
                field_at = pn_snapshot_rank.prepare(run, parent, net, heads, tail[1], pn_inputs, stage).predict
            checkpoint_hash = checkpoint.sha256(checkpoint_path)
        elif kind in (pn_spin_orbit.FORMAT, pn_signed_spin_orbit.FORMAT):
            adapter = pn_signed_spin_orbit if kind == pn_signed_spin_orbit.FORMAT else pn_spin_orbit
            snapshot = adapter.read(run, checkpoint_path)
            checkpoint_hash = snapshot.sha256
            field_at = adapter.prepare(run, snapshot, pn_inputs).predict
        elif kind == pn_sensor_branch.FORMAT:
            branch, stages, _, checkpoint_hash = pn_sensor_branch.read(run, checkpoint_path)
            prepared = pn_sensor_branch.prepare(run, branch, stages, pn_inputs)
            def field_at(batch):
                return pn_sensor_branch.forward(run, prepared, *batch.T)
        else:
            stages, _, checkpoint_hash = pn_model.load(run, checkpoint_path)
            def field_at(batch):
                return pn_model.predict(run, stages, pn_inputs, batch)
        xx0, xx1, xx2 = load_coordinates(coordinates_path)
        _validate_domain(xx0, xx1, xx2, run.run.collocation)
        points = np.column_stack((xx0, xx1, xx2))
        fields = []
        for start in range(0, len(points), batch_size):
            result = jax.device_get(field_at(points[start:start + batch_size]))
            fields.append(np.asarray(result.field).ravel())
            masses = np.asarray(result.bare_masses)
        solution = np.concatenate(fields)
        if not np.isfinite(solution).all() or not np.isfinite(masses).all() or np.any(masses <= 0):
            raise ValueError("operator produced a nonfinite field or invalid bare mass")
        geo = pn_model.geometry_for_input(run, pn_inputs)
    elif parametric or run.global_operator is not None:
        from functools import partial
        import jax

        if parametric:
            from . import mass_ratio_model

            stages, _, checkpoint_hash = mass_ratio_model.load(run, checkpoint_path)
            predict = partial(mass_ratio_model.predict, run, stages, mass_ratio)
            run = run.run
        else:
            from . import global_model

            stages, _, checkpoint_hash = global_model.load(run, checkpoint_path)
            predict = partial(global_model.predict, run, stages)
        xx0, xx1, xx2 = load_coordinates(coordinates_path)
        _validate_domain(xx0, xx1, xx2, run.collocation)
        points = np.column_stack((xx0, xx1, xx2))
        solution = np.concatenate([jax.device_get(predict(points[i:i + batch_size]))
                                   for i in range(0, len(points), batch_size)])
    elif run.is_multistage:
        params, _metadata, checkpoint_hash = checkpoint.load_for_run(
            run, checkpoint_path
        )
        xx0, xx1, xx2 = load_coordinates(coordinates_path)
        _validate_domain(xx0, xx1, xx2, run.collocation)
        batches = []
        for start in range(0, xx0.size, batch_size):
            stop = min(start + batch_size, xx0.size)
            native_points = np.column_stack(
                (xx0[start:stop], xx1[start:stop], xx2[start:stop])
            )
            batches.append(model.forward_numpy(params, native_points, run.geometry)[:, 0])
        solution = np.concatenate(batches).astype(np.float64, copy=False)
    else:
        config.enable_jax_x64()
        import jax
        import jax.numpy as jnp

        leaves, metadata, checkpoint_hash = checkpoint.load(checkpoint_path)
        checkpoint.validate_resume(run, metadata)
        assert isinstance(run.architecture, config.Architecture)
        params = model.params_from_leaves(leaves, run.architecture.layers)
        xx0, xx1, xx2 = load_coordinates(coordinates_path)
        _validate_domain(xx0, xx1, xx2, run.collocation)

        @jax.jit
        def batch_forward(native_points):
            return model.forward(params, native_points, run.geometry)[:, 0]

        batches = []
        for start in range(0, xx0.size, batch_size):
            stop = min(start + batch_size, xx0.size)
            native_points = jnp.asarray(
                np.column_stack((xx0[start:stop], xx1[start:stop], xx2[start:stop])),
                dtype=jnp.float64,
            )
            batches.append(np.asarray(jax.device_get(batch_forward(native_points))))
        solution = np.concatenate(batches).astype(np.float64, copy=False)
    x_cart, y_cart, z_cart = coordinates.xx_to_cart(xx0, xx1, xx2, geo if pn_family else run.geometry, xp=np)
    table = np.column_stack((xx0, xx1, xx2, x_cart, y_cart, z_cart, solution))
    header = "xx0 xx1 xx2 x_cartesian y_cartesian z_cartesian u_nn"
    if masses is not None:
        table = np.column_stack((table, np.broadcast_to(masses, (len(table), 2))))
        header += " bare_mass_0 bare_mass_1"
    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        output,
        table,
        header=header,
        fmt="%.17e",
    )
    print(
        f"Wrote {table.shape[0]} values to {output} "
        f"(checkpoint sha256={checkpoint_hash})"
    )
    for name, digest in component_hashes.items():
        print(f"{name} sha256={digest}")
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Reference C04/C05 TOML")
    parser.add_argument(
        "--checkpoint", required=True, help="Publication NPZ checkpoint"
    )
    parser.add_argument(
        "--coords",
        required=True,
        help="Three-column native-coordinate text file or xx0/xx1/xx2 NPZ",
    )
    parser.add_argument("--output", required=True, help="Output text table")
    parser.add_argument("--batch-size", type=int, default=65536)
    parser.add_argument("--mass-ratio", type=float, help="Bare mass ratio m0/m1 for a parametric 3D checkpoint")
    parser.add_argument("--pn-inputs", type=float, nargs="+", metavar="PARAM",
                        help="Eight NRPyPN inputs, or q, light spin, heavy spin for a fixed-D aligned operator")
    parser.add_argument("--parent-checkpoint", type=Path, help="Frozen first stage for an NRPyPN POD decoder")
    parser.add_argument("--sensor-head", type=Path, help="Conditioned amplitude weights trained for that decoder")
    parser.add_argument("--chart-stage", type=Path, help="Additive three-chart restriction weights")
    parser.add_argument("--second-band-dir", type=Path, help="Second-band decoder, parameter head and chart weights")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run = config.load(args.config)
        output = evaluate_checkpoint(
            run,
            args.checkpoint,
            args.coords,
            args.output,
            batch_size=args.batch_size,
            mass_ratio=args.mass_ratio,
            pn_inputs=args.pn_inputs,
            parent_checkpoint=args.parent_checkpoint,
            sensor_head=args.sensor_head,
            chart_stage=args.chart_stage,
            second_band_dir=args.second_band_dir,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
