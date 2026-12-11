"""Plot pointwise errors in the regular puncture field along the physical separation axis."""

import argparse
import importlib.util
from pathlib import Path
import tomllib

import numpy as np

from . import pn_reference
from .compare import atomic_json
from .twopunctures import load_tp_reference_metadata
from ..solvers.punctures_3d import checkpoint, config, global_sampling, pn_inputs, pn_model
from ..solvers.punctures_3d import (
    pn_signed_spin_orbit,
    pn_snapshot_charts,
    pn_snapshot_patch,
    pn_snapshot_sensors,
)
from ..solvers.punctures_3d_multipatch.relative_l2_twopunctures import evaluate_tpspec01_cancellation_free


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "config",
        "parent-checkpoint",
        "decoder",
        "third-stage",
        "fourth-stage",
        "references",
        "reference-plan",
        "paper-style",
        "output-dir",
    ):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args(argv)
    config.enable_jax_x64()
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint)
    net, _ = pn_snapshot_patch.load(cfg, parent, args.decoder)
    layers, metadata = [], {}
    for name, directory in (("GWJ-086 stage 3", args.third_stage), ("GWJ-088 stage 4", args.fourth_stage)):
        head, chart = directory / "full.npz", directory / "chart.npz"
        pack, info = pn_snapshot_sensors.read(head, cfg, parent, args.decoder)
        if info["training_count"] != 10000 or info["stage_count"] != 3 + len(layers):
            raise ValueError("wrong operator stage or training design")
        if layers and info["stage_parent_sha256"] != metadata["GWJ-086 stage 3"]["head"]:
            raise ValueError("fourth-stage parent mismatch")
        stage = pn_snapshot_charts.load(cfg, parent, args.decoder, head, chart)
        layers.append((name, pack, stage))
        metadata[name] = dict(head=checkpoint.sha256(head), chart=checkpoint.sha256(chart))
    with args.reference_plan.open("rb") as f:
        plan = tomllib.load(f)
    cases = {}
    for item in plan["reference"]:
        path = args.references / item["table"]
        case = pn_inputs.load_table(path)[0][item["index"]]
        name = item["name"]
        tp = load_tp_reference_metadata(
            args.references / (name + ".tp_reference.toml"), args.references / (name + ".bin")
        )
        report = args.references / (name + ".pn_target.json")
        if checkpoint.sha256(report) != item["report_sha256"]:
            raise ValueError("reference report checksum mismatch")
        pn_reference.authenticate_target(
            tp, case, pn_table=path, report=report, expected_revision=cfg.nrpypn_revision
        )
        dims = tuple(int(tp.spectral[k]) for k in ("npoints_A", "npoints_B", "npoints_phi"))
        if case.inputs not in cases or dims > cases[case.inputs][0]:
            cases[case.inputs] = dims, name, tp, bool(item["anchor"])
    if len(cases) != 6:
        raise ValueError("expected six distinct open cases")
    style_spec = importlib.util.spec_from_file_location("paper3d", args.paper_style)
    style = importlib.util.module_from_spec(style_spec)
    style_spec.loader.exec_module(style)
    plt = style.pyplot("off")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    # Resolve narrow features at all three chart centers on the same signed axis.
    separations = {inputs[1] for inputs in cases}
    if len(separations) != 1:
        raise ValueError("the shared axis grid requires a common puncture separation")
    focus = separations.pop() / 2
    centers = (-focus, 0.0, focus)
    offsets = np.linspace(-0.02, 0.02, 201)
    samples = [np.linspace(-20.0, 20.0, 2001), *(center + offsets for center in centers)]
    z = np.unique(np.round(np.concatenate(samples), 12))
    plus = np.flatnonzero(z == round(focus, 12)).item()
    minus = np.flatnonzero(z == round(-focus, 12)).item()
    xyz = np.column_stack((np.zeros_like(z), np.zeros_like(z), z))
    figure, axes = plt.subplots(3, 2, figsize=(13.6, 13.3), sharex=True, sharey=True, layout="constrained")
    xlab, ylab = r"$z/M$", r"$|u_{\rm NO}-u_{\rm TP}|/|u_{\rm TP}|$"
    notes = {}
    held = [v for v in cases.items() if not v[1][3]]
    anchors = sorted((v for v in cases.items() if v[1][3]), key=lambda v: v[0][0])
    ordered = [v for pair in zip(held, anchors, strict=True) for v in pair]
    for ax, (row, (dims, name, tp, anchor)) in zip(axes.flat, ordered, strict=True):
        u = evaluate_tpspec01_cancellation_free(tp.binary_path, xyz, batch_size=128)
        if not np.isfinite(u).all() or np.any(u == 0):
            raise ValueError("undefined TP relative error on separation axis")
        s, theta = global_sampling.native_meridian(xyz[:, 0], z, pn_model.geometry_for_input(cfg, row))
        fields = []
        for label, pack, stage in layers:
            pred = pn_snapshot_sensors.prepare(cfg, parent, net, pack, row, "conditioned", stage)
            field = np.asarray(pred.rings(s, theta, np.zeros(1)))[:, 0]
            np.testing.assert_allclose(field[[plus, minus]], pred.focus(), atol=3e-13, rtol=3e-12)
            if not np.isfinite(field).all():
                raise ValueError("non-finite axis prediction")
            fields.append(field)
        errors = np.abs(np.array(fields) - u) / np.abs(u)
        tag = "Training anchor" if anchor else "Held out"
        title = (
            rf"$q={row[0]:.4g},\quad \chi_{{\rm light}}={row[4]:+.4g},\quad "
            rf"\chi_{{\rm heavy}}={row[7]:+.4g}$"
        )
        res = r"$%d\!\times\!%d\!\times\!%d$" % dims
        small, one = plt.subplots(figsize=(7, 5.1), layout="constrained")
        for target, individual in ((ax, False), (one, True)):
            for (label, _, _), err, color, ls in zip(
                layers, errors, (style.COLORS["C04"], style.COLORS["C05"]), ("-", "--"), strict=True
            ):
                target.plot(
                    z, np.ma.masked_equal(err, 0.0), color=color, linestyle=ls, linewidth=1.8, label=label
                )
            for focus_z in (-focus, focus):
                target.axvline(focus_z, color=".4", linestyle=":", linewidth=2.0)
            target.set_xlim(-20, 20)
            target.set_yscale("log")
            target.set_title(title + "\n" + f"{tag}, TP " + res, fontsize=15 if individual else 14)
            style.decorate(
                target, xlab if individual else None, ylab if individual else None, legend=individual
            )
        ax.tick_params(labelsize=13)
        small.savefig(out / (name + ".png"), dpi=220, bbox_inches="tight")
        small.savefig(out / (name + ".pdf"), bbox_inches="tight")
        plt.close(small)
        np.savetxt(
            out / (name + ".tsv"),
            np.column_stack((z, u, *fields, *errors)),
            delimiter="\t",
            header="z_over_M\tu_tp\tu_G086_s3\tu_G088_s4\trelative_s3\trelative_s4",
        )
        notes[name] = dict(
            inputs=row,
            anchor=anchor,
            spectral_resolution=dims,
            reference_sha256=tp.binary_sha256,
            relative_error_at_punctures=[list(err[[minus, plus]]) for err in errors],
        )
    for ax in axes[-1]:
        ax.set_xlabel(xlab)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylab, fontsize=16)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False, fontsize=16)
    figure.savefig(out / "z_axis_relative_error.png", dpi=200, bbox_inches="tight")
    figure.savefig(out / "z_axis_relative_error.pdf", bbox_inches="tight")
    plt.close(figure)
    atomic_json(
        out / "metadata.json",
        dict(
            quantity="regular field u",
            axis="x = y = 0",
            points=len(z),
            limits=[-20, 20],
            chart_centers=centers,
            local_spacing=.0002,
            style_sha256=checkpoint.sha256(args.paper_style),
            stages=metadata,
            cases=notes,
        ),
    )
    print(out / "z_axis_relative_error.pdf", flush=True)


if __name__ == "__main__":
    main()
