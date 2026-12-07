"""Plot pointwise toy-solution errors for resolutions or labeled checkpoints."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

from . import checkpoint, coordinates, equation, model, relative_l2


CurveKey = int | str


@dataclass(frozen=True)
class SelectedCheckpoint:
    """A final checkpoint selected by training resolution and seed."""

    path: Path
    params: list[dict[str, np.ndarray]]
    metadata: dict[str, Any]
    training_Nxx0: int
    seed: int
    context: dict[str, Any]


def parse_resolutions(value: str) -> list[int]:
    """Parse a comma-separated list of distinct positive resolutions."""

    pieces = [piece.strip() for piece in value.split(",")]
    if not pieces or any(not piece for piece in pieces):
        raise ValueError("resolutions must be a comma-separated list of integers")
    try:
        resolutions = [int(piece) for piece in pieces]
    except ValueError as error:
        raise ValueError("resolutions must be a comma-separated list of integers") from error
    if any(value < 1 for value in resolutions):
        raise ValueError("resolutions must be positive")
    if len(set(resolutions)) != len(resolutions):
        raise ValueError("resolutions must not contain duplicates")
    return sorted(resolutions)


def load_labeled_checkpoints(
    curve_specs: Sequence[str],
) -> tuple[list[str], list[SelectedCheckpoint]]:
    """Load explicit ``LABEL=CHECKPOINT`` curves in command-line order."""

    if not curve_specs:
        raise ValueError("at least one labeled curve is required")
    labels: list[str] = []
    selected: list[SelectedCheckpoint] = []
    for spec in curve_specs:
        if "=" not in spec:
            raise ValueError(
                f"curve must use LABEL=CHECKPOINT syntax, received {spec!r}"
            )
        raw_label, raw_path = spec.split("=", 1)
        label = raw_label.strip()
        path_text = raw_path.strip()
        if not label or not path_text:
            raise ValueError(
                f"curve must have a nonempty label and checkpoint: {spec!r}"
            )
        if label in labels:
            raise ValueError(f"duplicate curve label: {label!r}")
        path = Path(path_text).expanduser().resolve()
        if not path.is_file() or path.suffix != ".npz":
            raise ValueError(f"curve checkpoint is not an NPZ file: {path}")
        params, metadata = checkpoint.load_checkpoint(path)
        labels.append(label)
        selected.append(
            SelectedCheckpoint(
                path=path,
                params=params,
                metadata=metadata,
                training_Nxx0=relative_l2._metadata_integer(
                    metadata, "collocation", "Nxx0"
                ),
                seed=relative_l2._metadata_integer(metadata, "training", "seed"),
                context=relative_l2._evaluation_context(metadata),
            )
        )

    common_context = selected[0].context
    for item in selected[1:]:
        if item.context != common_context:
            raise checkpoint.CheckpointError(
                f"checkpoint {item.path} does not share the common evaluation context"
            )
    return labels, selected


def select_checkpoints(
    checkpoint_paths: Sequence[str | Path],
    *,
    resolutions: Sequence[int],
    seed: int,
) -> list[SelectedCheckpoint]:
    """Select exactly one checkpoint for every requested resolution."""

    requested = set(resolutions)
    selected: dict[int, SelectedCheckpoint] = {}
    for raw_path in checkpoint_paths:
        path = Path(raw_path).expanduser().resolve()
        params, metadata = checkpoint.load_checkpoint(path)
        training_Nxx0 = relative_l2._metadata_integer(
            metadata, "collocation", "Nxx0"
        )
        checkpoint_seed = relative_l2._metadata_integer(metadata, "training", "seed")
        if training_Nxx0 not in requested or checkpoint_seed != seed:
            continue
        if training_Nxx0 in selected:
            raise ValueError(
                f"multiple checkpoints match Nxx0={training_Nxx0}, seed={seed}: "
                f"{selected[training_Nxx0].path} and {path}"
            )
        selected[training_Nxx0] = SelectedCheckpoint(
            path=path,
            params=params,
            metadata=metadata,
            training_Nxx0=training_Nxx0,
            seed=checkpoint_seed,
            context=relative_l2._evaluation_context(metadata),
        )

    missing = sorted(requested.difference(selected))
    if missing:
        values = ", ".join(str(value) for value in missing)
        raise ValueError(f"no checkpoint with seed={seed} was found for Nxx0={values}")

    ordered = [selected[value] for value in sorted(requested)]
    common_context = ordered[0].context
    for item in ordered[1:]:
        if item.context != common_context:
            raise checkpoint.CheckpointError(
                f"checkpoint {item.path} does not share the common evaluation context"
            )
    return ordered


def evaluate_selected(
    selected: Sequence[SelectedCheckpoint],
    *,
    evaluation_Nxx0: int,
    curve_keys: Sequence[CurveKey] | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[CurveKey, np.ndarray],
    dict[CurveKey, np.ndarray],
]:
    """Evaluate selected networks and pointwise relative errors on one grid."""

    if not selected:
        raise ValueError("at least one selected checkpoint is required")
    if isinstance(evaluation_Nxx0, bool) or evaluation_Nxx0 < 1:
        raise ValueError("evaluation_Nxx0 must be a positive integer")
    context = selected[0].context
    xx0 = np.asarray(
        coordinates.cell_centered_xx0(
            Nxx0=evaluation_Nxx0,
            xx0_min=context["xx0_min"],
            xx0_max=context["xx0_max"],
            xp=np,
        ),
        dtype=np.float64,
    )
    radius = np.asarray(
        coordinates.radius_from_xx0(
            xx0, ampl=context["AMPL"], sinhw=context["SINHW"], xp=np
        ),
        dtype=np.float64,
    )
    exact = np.asarray(equation.exact_solution(radius, context["m"], xp=np))
    if np.any(exact == 0.0) or not np.all(np.isfinite(exact)):
        raise ValueError("exact solution must be finite and nonzero on the evaluation grid")

    keys: list[CurveKey]
    if curve_keys is None:
        keys = [item.training_Nxx0 for item in selected]
    else:
        keys = list(curve_keys)
        if len(keys) != len(selected):
            raise ValueError("curve_keys must match the selected checkpoint count")
    if len(set(keys)) != len(keys):
        raise ValueError("curve keys must be unique")

    values_by_resolution: dict[CurveKey, np.ndarray] = {}
    errors_by_resolution: dict[CurveKey, np.ndarray] = {}
    for key, item in zip(keys, selected, strict=True):
        values = np.asarray(
            model.forward_numpy(
                item.params,
                xx0[:, None],
                ampl=context["AMPL"],
                sinhw=context["SINHW"],
            )
        ).reshape(-1)
        relative_error = np.abs(values - exact) / np.abs(exact)
        if not np.all(np.isfinite(values)) or not np.all(np.isfinite(relative_error)):
            raise ValueError(f"nonfinite evaluation encountered for {item.path}")
        values_by_resolution[key] = values
        errors_by_resolution[key] = relative_error
    return xx0, radius, exact, values_by_resolution, errors_by_resolution


def _ordered_curve_keys(values: Mapping[CurveKey, np.ndarray]) -> list[CurveKey]:
    keys = list(values)
    if all(isinstance(key, int) for key in keys):
        return sorted(keys)
    return keys


def _curve_column_suffix(key: CurveKey) -> str:
    if isinstance(key, int):
        return f"N{key:03d}"
    suffix = re.sub(r"[^A-Za-z0-9]+", "_", key).strip("_")
    if not suffix:
        raise ValueError(f"curve label cannot form a TSV column name: {key!r}")
    return suffix


def write_table(
    output_path: str | Path,
    *,
    xx0: np.ndarray,
    radius: np.ndarray,
    exact: np.ndarray,
    values_by_resolution: Mapping[CurveKey, np.ndarray],
    errors_by_resolution: Mapping[CurveKey, np.ndarray],
) -> Path:
    """Write plot-ready values and errors in a wide TSV table."""

    output = Path(output_path).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    resolutions = _ordered_curve_keys(values_by_resolution)
    suffixes = [_curve_column_suffix(resolution) for resolution in resolutions]
    if len(set(suffixes)) != len(suffixes):
        raise ValueError("curve labels produce duplicate TSV column names")
    fields = ["xx0", "r", "u_exact"]
    for suffix in suffixes:
        fields.extend((f"u_nn_{suffix}", f"relative_error_{suffix}"))
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(fields)
        for index in range(xx0.size):
            row = [xx0[index], radius[index], exact[index]]
            for resolution in resolutions:
                row.extend(
                    (
                        values_by_resolution[resolution][index],
                        errors_by_resolution[resolution][index],
                    )
                )
            writer.writerow(f"{float(value):.16e}" for value in row)
    return output


def plot_errors(
    output_prefix: str | Path,
    *,
    radius: np.ndarray,
    errors_by_resolution: Mapping[CurveKey, np.ndarray],
    r_min: float | None = None,
    r_max: float | None = None,
    dpi: int = 240,
) -> tuple[Path, Path]:
    """Create publication-style PNG and PDF log-log error plots."""

    if dpi < 1:
        raise ValueError("dpi must be positive")
    if r_min is not None and (not np.isfinite(r_min) or r_min <= 0.0):
        raise ValueError("r_min must be positive and finite")
    if r_max is not None and (not np.isfinite(r_max) or r_max <= 0.0):
        raise ValueError("r_max must be positive and finite")
    if r_min is not None and r_max is not None and r_min >= r_max:
        raise ValueError("r_min must be smaller than r_max")

    figure, axis = plt.subplots(figsize=(6.6, 4.8))
    plotted = 0
    for resolution in _ordered_curve_keys(errors_by_resolution):
        relative_error = errors_by_resolution[resolution]
        mask = np.isfinite(radius) & np.isfinite(relative_error)
        mask &= (radius > 0.0) & (relative_error > 0.0)
        if r_min is not None:
            mask &= radius >= r_min
        if r_max is not None:
            mask &= radius <= r_max
        if not np.any(mask):
            raise ValueError(
                f"curve {resolution!r} has no positive points in the plot range"
            )
        label = rf"$N={resolution}$" if isinstance(resolution, int) else resolution
        axis.loglog(
            radius[mask],
            relative_error[mask],
            linewidth=1.35,
            label=label,
        )
        plotted += 1
    if plotted == 0:
        raise ValueError("no curves were available to plot")

    axis.set_xlabel(r"$r$")
    axis.set_ylabel(
        r"Pointwise relative error "
        r"$\left|u_{\mathrm{NN}}-u_{\mathrm{exact}}\right|/\left|u_{\mathrm{exact}}\right|$"
    )
    axis.grid(True, which="both", alpha=0.25, linewidth=0.6)
    axis.legend(frameon=False, ncol=2)
    figure.tight_layout()

    prefix = Path(output_prefix).expanduser()
    if prefix.suffix:
        raise ValueError("output_prefix must not have a file extension")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    png = prefix.with_suffix(".png")
    pdf = prefix.with_suffix(".pdf")
    figure.savefig(png, dpi=dpi)
    figure.savefig(pdf)
    plt.close(figure)
    return png, pdf


def write_metadata(
    output_path: str | Path,
    *,
    selected: Sequence[SelectedCheckpoint],
    evaluation_Nxx0: int,
    table_path: Path,
    png_path: Path,
    pdf_path: Path,
    r_min: float | None,
    r_max: float | None,
    curve_keys: Sequence[CurveKey] | None = None,
) -> Path:
    """Write checkpoint and evaluation provenance as JSON."""

    payload = {
        "metric": "pointwise_absolute_relative_error",
        "evaluation_grid": {
            "sampling": "cell_centered",
            "Nxx0": evaluation_Nxx0,
            "xx0_min": selected[0].context["xx0_min"],
            "xx0_max": selected[0].context["xx0_max"],
        },
        "plot_range": {"r_min": r_min, "r_max": r_max},
        "training_resolutions": [item.training_Nxx0 for item in selected],
        "checkpoints": [
            {
                "path": str(item.path),
                "sha256": checkpoint.sha256_file(item.path),
                "training_Nxx0": item.training_Nxx0,
                "seed": item.seed,
                "stage": str(item.metadata.get("stage", "")),
                "step": int(item.metadata.get("step", -1)),
            }
            for item in selected
        ],
        "outputs": {
            "table": str(table_path),
            "png": str(png_path),
            "pdf": str(pdf_path),
        },
    }
    if curve_keys is None:
        payload["seed"] = selected[0].seed
    else:
        payload["curves"] = [
            {
                "label": str(key),
                "checkpoint": str(item.path),
                "training_Nxx0": item.training_Nxx0,
                "seed": item.seed,
            }
            for key, item in zip(curve_keys, selected, strict=True)
        ]
    output = Path(output_path).expanduser()
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs",
        nargs="*",
        help="Checkpoint files or directories searched recursively in resolution mode",
    )
    parser.add_argument(
        "--resolutions",
        help="Comma-separated training resolutions, for example 80,152,224,296,380",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Initialization seed in resolution mode (default: 503)",
    )
    parser.add_argument(
        "--curve",
        action="append",
        default=[],
        metavar="LABEL=CHECKPOINT",
        help="Explicit labeled checkpoint; repeat to compare curves at the same resolution",
    )
    parser.add_argument(
        "--evaluation-Nxx0",
        type=int,
        default=760,
        help="Independent cell-centered evaluation resolution",
    )
    parser.add_argument("--output-prefix", required=True, help="Suffix-free output prefix")
    parser.add_argument("--r-min", type=float, help="Optional lower plotting radius")
    parser.add_argument("--r-max", type=float, help="Optional upper plotting radius")
    parser.add_argument("--dpi", type=int, default=240, help="PNG resolution")
    parser.add_argument(
        "--checkpoint-name",
        default="checkpoint_final.npz",
        help="File name discovered recursively inside directory inputs",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        curve_keys: Sequence[CurveKey] | None = None
        if args.curve:
            if args.inputs or args.resolutions is not None or args.seed is not None:
                raise ValueError(
                    "--curve cannot be combined with inputs, --resolutions, or --seed"
                )
            labels, selected = load_labeled_checkpoints(args.curve)
            curve_keys = labels
            print(f"Loaded {len(selected)} labeled checkpoint(s):", flush=True)
            for label, item in zip(labels, selected, strict=True):
                print(
                    f"  {label}: Nxx0={item.training_Nxx0}, seed={item.seed}, "
                    f"{item.path}",
                    flush=True,
                )
        else:
            if not args.inputs or args.resolutions is None:
                raise ValueError(
                    "resolution mode requires inputs and --resolutions, or use --curve"
                )
            seed = 503 if args.seed is None else args.seed
            resolutions = parse_resolutions(args.resolutions)
            print(
                f"Searching {len(args.inputs)} input path(s) for "
                f"{args.checkpoint_name!r} ...",
                flush=True,
            )
            paths = relative_l2.discover_checkpoints(
                args.inputs, checkpoint_name=args.checkpoint_name
            )
            print(f"Found {len(paths)} checkpoint(s).", flush=True)
            print(
                f"Selecting seed={seed} at "
                f"Nxx0={','.join(map(str, resolutions))} ...",
                flush=True,
            )
            selected = select_checkpoints(paths, resolutions=resolutions, seed=seed)
            for item in selected:
                print(f"  Nxx0={item.training_Nxx0}: {item.path}", flush=True)
        print(
            f"Evaluating {len(selected)} checkpoint(s) on one independent "
            f"Nxx0={args.evaluation_Nxx0} cell-centered grid ...",
            flush=True,
        )
        xx0, radius, exact, values, errors = evaluate_selected(
            selected,
            evaluation_Nxx0=args.evaluation_Nxx0,
            curve_keys=curve_keys,
        )
        prefix = Path(args.output_prefix).expanduser()
        table = write_table(
            Path(f"{prefix}.tsv"),
            xx0=xx0,
            radius=radius,
            exact=exact,
            values_by_resolution=values,
            errors_by_resolution=errors,
        )
        png, pdf = plot_errors(
            prefix,
            radius=radius,
            errors_by_resolution=errors,
            r_min=args.r_min,
            r_max=args.r_max,
            dpi=args.dpi,
        )
        metadata = write_metadata(
            Path(f"{prefix}.json"),
            selected=selected,
            evaluation_Nxx0=args.evaluation_Nxx0,
            table_path=table,
            png_path=png,
            pdf_path=pdf,
            r_min=args.r_min,
            r_max=args.r_max,
            curve_keys=curve_keys,
        )
    except (checkpoint.CheckpointError, OSError, ValueError) as error:
        parser.error(str(error))

    print("Done. Outputs:", flush=True)
    for output in (png, pdf, table, metadata):
        print(f"  {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
