"""Compare first-band radial refinement at fixed forward weights and equation-fitted amplitudes."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter
import tomllib
from types import SimpleNamespace

import numpy as np

from ...reproducibility.compare import atomic_json
from ..punctures_3d_multipatch import config as patch_config
from ..punctures_3d_multipatch.relative_l2_twopunctures import regional_meridian_masks
from . import checkpoint, config, pn_chart_attainability as attainable, pn_inputs, pn_model, pn_native_map
from . import pn_newton_branch, pn_newton_student as student, pn_patch_student as patch, pn_projection_audit
from . import pn_signed_spin_orbit, pn_snapshot_branch as branch, pn_snapshot_charts as charts
from . import pn_snapshot_patch as decoder, pn_snapshot_rank as rank, pn_snapshot_sensors as sensors
from .fourier_pilot import real_fourier_basis


def compare_shifted(sample, case, geometry, prior, source, columns, amplitudes):
    """Use the shifted physical volume in the same seven regions as the spectrum comparison."""
    n = sample["n"]
    x, t = sample["x"][:n], sample["t"][:n]
    xyz = patch._xyz(x, t, prior.geometry)
    masks = regional_meridian_masks(
        SimpleNamespace(rho_2d=xyz[:, 0], z_2d=xyz[:, 2]), geometry, case.inputs[1] / 2
    )
    true_coeffs = source.modes(x, t) / np.hypot(1.0, sample["radius"][:n, None])
    phi = 2 * np.pi * (np.arange(64) + 0.37) / 64
    phase = real_fourier_basis(phi, source.m_max)
    true_power = []
    for start in range(0, n, 512):
        sl = slice(start, min(start + 512, n))
        values = prior.rings(x[sl], t[sl], phi) + true_coeffs[sl] @ phase
        true_power.extend(np.asarray((values**2).mean(axis=1)))
    metrics = {}
    for name, amp in amplitudes.items():
        diff = columns[:n] @ amp - true_coeffs
        err_power = diff[:, 0] ** 2 + (diff[:, 1:] ** 2).sum(axis=1) / 2
        result = {}
        for key, mask in masks.items():
            volume = sample["volume"] * mask
            energy = np.dot(volume, true_power)
            if energy <= 0:
                raise ValueError(f"unresolved shifted equation region {key}")
            result[key] = float(np.sqrt(np.dot(volume, err_power) / energy))
        metrics[name] = result
    return metrics


def equation_gate(all_cases, settings):
    """Freeze the gate decision using only the independent numerical equation fields."""
    checks = {}
    for case, results in all_cases.items():
        for arm in ("forward", "fit"):
            ref, new = [results[key][arm] for key in ("control", "refined")]
            for region, value in ref.items():
                cap = (
                    value * (1 + settings["maximum_fractional_increase"])
                    + settings["absolute_nonregression_allowance"]
                )
                checks[f"{case}/{arm}/{region}"] = dict(
                    value=new[region], limit=cap, passed=bool(new[region] <= cap)
                )
    weak = all_cases["weak77_60"]
    for region in ("r_lt_15", "annulus_1"):
        cap = weak["control"]["fit"][region] * (1 - settings["required_fractional_drop"])
        if region == "r_lt_15":
            cap = min(cap, settings["inner_limit"])
        v = weak["refined"]["fit"][region]
        checks["weak_required/" + region] = dict(value=v, limit=cap, passed=bool(v <= cap))
    return dict(passed=all(v["passed"] for v in checks.values()), checks=checks)


def load_pair(cfg, parent, args, net, info, directory):
    head, first_path = directory / "full.npz", directory / "chart.npz"
    first, _ = sensors.read(head, cfg, parent, args.decoder)
    stage = charts.load(cfg, parent, args.decoder, head, first_path)
    combined, (_, other_head), joint, hashes = rank.load_chart_pair(
        cfg, parent, net, info, head, first_path, stage, directory / "second"
    )
    manifest = json.loads((directory / "composition.json").read_text())
    actual = {
        "full.npz": checkpoint.sha256(head),
        "chart.npz": checkpoint.sha256(first_path),
        **{
            f"second/{f}": hashes[k]
            for f, k in (
                ("checkpoint.npz", "tail_decoder"),
                ("full.npz", "tail_head"),
                ("chart.npz", "tail_chart"),
            )
        },
    }
    if actual != manifest["weights"]:
        raise ValueError("composition digest mismatch")
    return combined, first, other_head, joint, stage, manifest


def run(args):
    start = perf_counter()
    config.enable_jax_x64()
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    net, info = decoder.load(cfg, parent, args.decoder)
    base = load_pair(cfg, parent, args, net, info, args.control_dir)
    refined = load_pair(cfg, parent, args, net, info, args.refined_dir)
    n, head, second, original, first, origin = base
    _, new_head, new_second, candidate, finer, new_origin = refined
    if (
        first.spec.radial_count != 192
        or first.spec.polar_count != 64
        or finer.spec != replace(first.spec, radial_count=384, radial_samples=768)
    ):
        raise ValueError("only first-band radial spline and sample counts can change")
    for k in ("radii", "units"):
        np.testing.assert_array_equal(getattr(first, k), getattr(finer, k))
    for k in origin["sources"]:
        if k != "first_chart" and origin["sources"][k] != new_origin["sources"][k]:
            raise ValueError(f"the frozen inputs or learned weights changed: {k}")
    for old, new in ((head, new_head), (second, new_second)):
        for k in old:
            np.testing.assert_array_equal(old[k], new[k])
    np.testing.assert_array_equal(original.second.weights, candidate.second.weights)
    plan = tomllib.loads(args.reference_plan.read_text())
    settings = tomllib.loads(args.settings.read_text())
    patch_cfg = patch_config.load(cfg.run.source_path.parent / cfg.run.global_operator.patch_config)
    fields, cases, shifted, diag = {}, {}, {}, {}
    points = np.loadtxt(args.coords, ndmin=2)
    probes = {}
    for name, path in (
        ("middle60", args.middle_target),
        ("weak77_60", args.weak_target),
        ("openface8_72", args.face_target),
    ):
        (rec,) = [r for r in plan["reference"] if r["name"] == name and not r["anchor"]]
        table = args.references / rec["table"]
        case = pn_inputs.load_table(table)[0][rec["index"]]
        if checkpoint.sha256(path) != settings["targets"][name]:
            raise ValueError("equation field hash mismatch")
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(bytes(f["metadata_json"]))
            if (
                meta["parent_sha256"] != parent.sha256
                or meta["pn_table_sha256"] != checkpoint.sha256(table)
                or not np.array_equal(case.inputs, meta["inputs"])
            ):
                raise ValueError("equation source and binary differ")
            source = pn_native_map.MappedPilot(
                f, tuple(pn_native_map.AxisMap(**m) for m in meta["coordinate_map"])
            )
        prior = pn_signed_spin_orbit.prepare(cfg, parent, case.inputs)
        readings = pn_newton_branch.signature(cfg, parent, case.inputs, prior)
        amp = np.concatenate(
            [
                np.asarray(sensors.predict_amplitudes("conditioned", h, case.inputs, readings))
                for h in (head, second)
            ]
        )
        _, region = pn_inputs.case_configs(cfg.run, patch_cfg, case)
        cases[name] = case, table, rec
        fields[name] = dict(target=pn_projection_audit.native_field(source, prior))
        shifted[name], diag[name], probes[name] = {}, {}, {}
        samples = [
            student._samples(cfg, case, branch.UnitRawField(), v, cfg.core.grid_stage - 1)
            for v in (False, True)
        ]
        scales = patch.chart_scales(cfg, case, "stock")
        for key, model in (("control", original), ("refined", candidate)):
            time0 = perf_counter()
            train, guard = samples
            cols = attainable.spatial_columns(n, model, prior.geometry, scales, train)
            mat, rhs, constraints, values = attainable.design(train, cols, source, prior)
            fit, fit_info = attainable.constrained_amplitudes(mat, rhs, constraints, values)
            fitted = perf_counter()
            amps = dict(forward=amp, fit=fit)
            cols = attainable.spatial_columns(n, model, prior.geometry, scales, guard)
            shifted[name][key] = compare_shifted(guard, case, region.geometry, prior, source, cols, amps)
            diag[name][key] = dict(
                fit_info,
                fit_seconds=fitted - time0,
                shifted_seconds=perf_counter() - fitted,
                fitted_amplitudes=fit.tolist(),
                forward_amplitudes=amp.tolist(),
            )
            for label, weights in amps.items():
                pred = model.prepare(
                    decoder.prepare_amplitudes(cfg, parent, n, case.inputs, weights, case, prior), weights
                )
                fields[name][key + "_" + label] = pred.rings
                if label == "forward":
                    probes[name][key] = dict(
                        field=np.asarray(pred.predict(points).field).tolist(),
                        masses=np.asarray(pred.masses()).tolist(),
                    )
        np.testing.assert_array_equal(probes[name]["refined"]["masses"], probes[name]["control"]["masses"])
    decision = equation_gate(shifted, settings)
    atomic_json(
        args.output_dir / "equation_gate.json",
        dict(
            decision=decision,
            shifted=shifted,
            fit=diag,
            public_probes=probes,
            control=origin["weights"],
            refined=new_origin["weights"],
            targets=settings["targets"],
            settings_sha256=checkpoint.sha256(args.settings),
            coords_sha256=checkpoint.sha256(args.coords),
            case_inputs={k: v[0].inputs for k, v in cases.items()},
            seconds=perf_counter() - start,
        ),
    )
    print("signed held-out equation decision", decision["passed"], flush=True)
    for name, (case, table, rec) in cases.items():
        for dims, scores, ref, reader in attainable.score_open_fields(
            cfg, patch_cfg, case, table, name, rec, args.references, plan, fields[name]
        ):
            atomic_json(
                args.output_dir / f"{name}_{dims[0]}.json",
                dict(
                    reference=name,
                    grid=dims,
                    scores=scores,
                    reference_sha256=ref,
                    reader_difference=reader,
                    equation_gate_sha256=checkpoint.sha256(args.output_dir / "equation_gate.json"),
                ),
            )
    print("scored all open diagnostic fields", perf_counter() - start, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "config",
        "settings",
        "parent-checkpoint",
        "decoder",
        "control-dir",
        "refined-dir",
        "reference-plan",
        "references",
        "middle-target",
        "weak-target",
        "face-target",
        "coords",
        "output-dir",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    args = p.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()
