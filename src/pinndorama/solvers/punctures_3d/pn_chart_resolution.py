"""Compare radial and polar spline resolution at fixed predicted or projected field amplitudes."""

import argparse
from pathlib import Path
import json
import tomllib

import numpy as np

from ...reproducibility import pn_reference
from ...reproducibility.compare import atomic_json
from ...reproducibility.twopunctures import load_tp_reference_metadata
from ..punctures_3d_multipatch import config as patch_config, jax_c06_control
from ..punctures_3d_multipatch import relative_l2_twopunctures as compare
from . import checkpoint, config, global_score, pn_campaign_score, pn_inputs, pn_model, pn_native_map
from . import (
    pn_newton_branch,
    pn_score,
    pn_signed_spin_orbit,
    pn_snapshot_charts,
    pn_snapshot_patch,
    pn_snapshot_sensors,
)


def run(args):
    config.enable_jax_x64()
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    net, info = pn_snapshot_patch.load(cfg, parent, args.decoder)
    head, meta = pn_snapshot_sensors.read(args.sensor_head, cfg, parent, args.decoder)
    if meta["stage_count"] != 3 or meta["training_count"] != 10000:
        raise ValueError("expected the G86 full-design final conditioned amplitudes")
    chart_paths = {name: getattr(args, name) for name in ("baseline", "radial", "polar", "joint")}
    charts = {
        name: pn_snapshot_charts.load(cfg, parent, args.decoder, args.sensor_head, path)
        for name, path in chart_paths.items()
    }
    base_spec = charts["baseline"].spec
    for key, factors in (("baseline", (1, 1)), ("radial", (2, 1)), ("polar", (1, 2)), ("joint", (2, 2))):
        s = charts[key].spec
        r, t = factors
        if (
            (s.radial_count, s.polar_count, s.radial_samples, s.polar_samples)
            != (96 * r, 32 * t, 192 * r, 64 * t)
            or s.taper_count != 96
            or s.azimuthal_degree != 4
            or not s.fit_inactive_exterior
            or any(
                getattr(s, k) != getattr(base_spec, k)
                for k in ("horizon_fraction", "outer_scale_fraction", "ridge")
            )
        ):
            raise ValueError("resolution comparison changed the training or taper convention")
        for k in ("units", "radii"):
            np.testing.assert_array_equal(getattr(charts[key], k), getattr(charts["baseline"], k))
    with np.load(args.native_modes, allow_pickle=False) as arc:
        spatial = json.loads(bytes(arc["metadata_json"]))
        if spatial["branch_sha256"] != info["branch_sha256"] or spatial["parent_sha256"] != parent.sha256:
            raise ValueError("native reference tensor incompatible with the saved decoder")
        m, x, t = [arc[k] for k in ("raw_modes", "xx0", "xx1")]
        maps = tuple(pn_native_map.AxisMap(**a) for a in spatial["common_coordinate_map"])
    plan = tomllib.loads(args.reference_plan.read_text())
    geom = patch_config.load(cfg.run.source_path.parent / cfg.run.global_operator.patch_config)
    stage_sha = checkpoint.sha256(args.sensor_head)
    native_sha = checkpoint.sha256(args.native_modes)
    hashes = {name: checkpoint.sha256(path) for name, path in chart_paths.items()}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for rec in plan["reference"]:
        name = rec["name"]
        # First six entries are the six independent physical inputs at the latest open resolutions.
        if name in ("openface8_60", "cornerA84_tol1e9", "cornerB48"):
            continue
        table = args.references / rec["table"]
        case = pn_inputs.load_table(table)[0][rec["index"]]
        prior = pn_signed_spin_orbit.prepare(cfg, parent, case.inputs)
        signature = pn_newton_branch.signature(cfg, parent, case.inputs, prior)
        amplitudes = dict(
            learned=np.asarray(
                pn_snapshot_sensors.predict_amplitudes("conditioned", head, case.inputs, signature)
            )
        )
        old_path = args.projection_dir / (name + ".json")
        if not rec["anchor"]:
            diag = json.loads(old_path.read_text())
            if (
                diag["stage_head_sha256"][-1] != stage_sha
                or diag["parent_sha256"] != parent.sha256
                or diag["native_mode_sha256"] != native_sha
                or not np.array_equal(case.inputs, diag["inputs"])
            ):
                raise ValueError("projected diagnostic amplitudes belong to different modes or input")
            np.testing.assert_allclose(
                diag["amplitudes"]["stage_03"], amplitudes["learned"], rtol=1e-11, atol=1e-14
            )
            amplitudes["equation"] = np.asarray(diag["amplitudes"]["equation"], dtype=np.float64)
        report = args.references / (name + ".pn_target.json")
        if checkpoint.sha256(report) != rec["report_sha256"]:
            raise ValueError("reference target receipt changed")
        tp = load_tp_reference_metadata(
            args.references / (name + ".tp_reference.toml"), args.references / (name + ".bin")
        )
        ref_mass = np.asarray(
            pn_reference.authenticate_target(
                tp, case, pn_table=table, report=report, expected_revision=cfg.nrpypn_revision
            )["bare_masses"]
        )
        ref_focus, _ = pn_score._reference_focus(tp, ref_mass, case.inputs[1])
        run_cfg, region = pn_inputs.case_configs(cfg.run, geom, case, ref_mass)
        grids = [plan["grid"], plan["fine_grid"]] if rec["refined_grid"] else [plan["grid"]]
        for dims in grids:
            grid = pn_score.build_evaluation_grid_3d(*dims, run_cfg, plan["radius"])
            native = jax_c06_control._regional_grid(grid, run_cfg.geometry)
            truth, reader = pn_campaign_score.reference_rings(tp.binary_path, native)
            out = {}

            def score(field):
                return compare.regional_error_metrics(
                    field, truth, native, region.geometry, run_cfg.physics.zPunc
                )

            for arm, amp in amplitudes.items():
                model = pn_snapshot_patch.prepare_amplitudes(cfg, parent, net, case.inputs, amp, case, prior)
                pilot = pn_native_map.MappedPilot(
                    dict(xx0=x, xx1=t, raw_modes=np.tensordot(amp, m, axes=1)), maps
                )

                def native_field(u, v, p):
                    return prior.rings(u, v, p) + pilot.field(u, v, p, prior.geometry)

                ideal = global_score._field(native_field, grid.xx0_2d, grid.xx1_2d, grid.xx2_1d).ravel()
                out[arm] = {"native": score(ideal)}
                for key, chart in charts.items():
                    fitted = chart.prepare(model, amp)
                    u = global_score._field(fitted.rings, grid.xx0_2d, grid.xx1_2d, grid.xx2_1d).ravel()
                    np.testing.assert_allclose(fitted.masses(), model.masses(), rtol=1e-12, atol=1e-14)
                    out[arm][key] = dict(
                        fields=score(u),
                        chart_to_native=score(truth + (u - ideal)),
                        **pn_score._mass_errors(
                            fitted.masses(), ref_mass, case.targets, case.inputs[1], fitted.focus(), ref_focus
                        ),
                    )
            atomic_json(
                args.output_dir / f"{name}_{dims[0]}.json",
                dict(
                    output=out,
                    inputs=case.inputs,
                    reference_binary_sha256=tp.binary_sha256,
                    open_anchor=rec["anchor"],
                    reference=name,
                    grid=dims,
                    chart_sha256=hashes,
                    head_sha256=stage_sha,
                    native_sha256=native_sha,
                    reader_difference=reader,
                ),
            )
            print(
                name,
                dims[0],
                {k: v["fields"]["r_lt_15"]["rel_l2"] for k, v in out["learned"].items() if k != "native"},
                flush=True,
            )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "config",
        "parent-checkpoint",
        "decoder",
        "sensor-head",
        "baseline",
        "radial",
        "polar",
        "joint",
        "native-modes",
        "references",
        "reference-plan",
        "projection-dir",
        "output-dir",
    ):
        p.add_argument("--" + key, type=Path, required=True)
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
