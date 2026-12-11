"""Separate meridional resolution and Newton iteration in the mapped equation teacher."""

import argparse
from functools import partial
from pathlib import Path
from time import monotonic
import tomllib

import numpy as np

from ...reproducibility import pn_reference
from ...reproducibility.compare import atomic_json
from ..punctures_3d_multipatch import config as patch_config, multistage as patch_grid
from . import checkpoint, config, global_score, pn_campaign_score, pn_inputs, pn_model, pn_native_map
from . import pn_native_newton, pn_native_sampling, pn_native_stencil, pn_newton_teacher, pn_score
from . import pn_signed_spin_orbit, pn_snapshot_branch, pn_snapshot_charts, pn_snapshot_patch
from . import pn_snapshot_sensors, pn_snapshot_stream, pn_spin_orbit, pn_newton_branch
from .fourier_pilot_physics import _surface_increment


def delta_projection(modes, delta):
    """Coefficients and lost energy of a signed discrepancy in the original G74 norm."""
    projected = modes @ delta
    energy = float(delta @ delta)
    if energy == 0:
        return projected, 0.0
    remainder = delta - projected @ modes
    return projected, float(np.linalg.norm(remainder) / np.sqrt(energy))


def generate(args, cfg, parent, case, table_path, settings, prior):
    maps = pn_native_map.axes(case, settings)
    pilots, records = {}, {}
    parent_hash = parent.sha256
    for n in settings["meridional_counts"]:
        shape = (n, n, settings["azimuth_count"])
        start = monotonic()
        state, _, counts = pn_native_sampling.mapped_state(cfg, parent, case, shape, maps, prepared=prior)
        setup_time = monotonic() - start
        steps = pn_newton_teacher.native_steps(
            state, settings["m_max"], settings["newton_steps"], mode_matrix=pn_native_stencil.matrix
        )
        previous = None
        for step in range(1, settings["newton_steps"] + 1):
            start = monotonic()
            x, t, raw, diag = next(steps)
            seconds = monotonic() - start
            label = f"n{n}_step{step}"
            info = dict(
                format="pinndorama_mapped_target_convergence_v1",
                parent_sha256=parent_hash,
                config_sha256=checkpoint.sha256(cfg.path),
                settings_sha256=checkpoint.sha256(args.settings),
                table_sha256=checkpoint.sha256(table_path),
                inputs=list(case.inputs),
                grid_shape=shape,
                coordinate_map=pn_native_map.map_record(maps),
                spatial_order=4,
                m_max=settings["m_max"],
                cumulative=True,
                steps=step,
                previous_sha256=previous,
                diagnostics=diag,
            )
            path = args.output_dir / (label + ".npz")
            previous = checkpoint._atomic_write_npz(
                path, dict(xx0=x, xx1=t, raw_modes=raw, metadata_json=pn_snapshot_stream.metadata(info))
            )
            with np.load(path, allow_pickle=False) as data:
                pilots[label] = pn_native_map.MappedPilot(data, maps)
            records[label] = dict(
                sha256=previous,
                setup_seconds=setup_time,
                solve_seconds=seconds,
                sampling=counts,
                diagnostics=diag,
            )
            print(label, seconds, diag["bare_after"], flush=True)
        del steps, state
    return pilots, records


def run(args):
    config.enable_jax_x64()
    settings = tomllib.loads(args.settings.read_text())
    spec = settings["case"][args.case]
    ref_plan = tomllib.loads(args.reference_plan.read_text())
    reference_by_name = {r["name"]: r for r in ref_plan["reference"]}
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    table = args.inputs / spec["table"]
    case, _ = pn_model.authenticated_case(cfg, pn_spin_orbit._score_record(parent)[1], table, spec["index"])
    prior = pn_signed_spin_orbit.prepare(cfg, parent, case.inputs)
    net, decoder_info = pn_snapshot_patch.load(cfg, parent, args.decoder)
    head, head_info = pn_snapshot_sensors.read(args.head, cfg, parent, args.decoder)
    spatial = pn_snapshot_charts.load(cfg, parent, args.decoder, args.head, args.chart_stage)
    if head_info.get("training_count") != 10000 or head_info.get("stage_count") != 3:
        raise ValueError("the frozen forward model must be the three-stage 10000-binary fit")
    amp = pn_snapshot_sensors.predict_amplitudes(
        "conditioned", head, case.inputs, pn_newton_branch.signature(cfg, parent, case.inputs, prior)
    )
    model_case = pn_signed_spin_orbit.momentum_case(parent, case.inputs)

    def forward(a):
        part = pn_snapshot_patch.prepare_amplitudes(cfg, parent, net, case.inputs, a, model_case, prior)
        return spatial.prepare(part, a)

    prefix = forward(amp)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pilots, records = generate(args, cfg, parent, case, table, settings, prior)
    with np.load(args.templates, allow_pickle=False) as data:
        templ = pn_snapshot_stream.read_metadata(data)
        if (
            templ["format"] != pn_snapshot_stream.TEMPLATE
            or templ["parent_sha256"] != parent.sha256
            or templ["original_table_sha256"] != checkpoint.sha256(cfg.table_path)
            or templ["fold_order"][-1] != "full"
            or templ["fold_sha256"][-1] != decoder_info["branch_sha256"]
        ):
            raise ValueError("templates use a different spatial operator or frozen basis")
        sample = {k: data[k] for k in pn_snapshot_stream.SAMPLES}
        sample["n"] = len(sample["weight"])
        modes = data["modes"][-1]
    metrics = {
        label: pn_snapshot_branch.features(sample, pilot.modes(sample["x"], sample["t"]))[0]
        for label, pilot in pilots.items()
    }
    first = next(iter(pilots))
    signed_delta = {}
    projections = {}
    for label, signal in metrics.items():
        difference = signal - metrics[first]
        coefficients, relative = delta_projection(modes, difference)
        projections[label] = coefficients
        signed_delta[label] = dict(
            subtract_sha256=records[first]["sha256"],
            add_sha256=records[label]["sha256"],
            delta_norm=float(np.linalg.norm(difference)),
            outside_rank24_relative=relative,
            amplitudes=coefficients.tolist(),
        )
    audit = pn_native_newton.audit(
        cfg,
        parent,
        case,
        list(pilots.values()),
        settings["audit_shape"],
        settings["audit_offsets"],
        prepared=prior,
    )
    for i, label in enumerate(pilots, 1):
        records[label]["independent_equation"] = audit["fields"][i]
    identity = dict(
        inputs=case.inputs,
        config_sha256=checkpoint.sha256(cfg.path),
        parent_sha256=parent.sha256,
        head_sha256=checkpoint.sha256(args.head),
        decoder_sha256=checkpoint.sha256(args.decoder),
        chart_sha256=checkpoint.sha256(args.chart_stage),
        templates_sha256=checkpoint.sha256(args.templates),
        reference_plan_sha256=checkpoint.sha256(args.reference_plan),
    )
    atomic_json(
        args.output_dir / "equation.json", dict(source=identity, targets=records, signed_delta=signed_delta)
    )
    patch = patch_config.load(cfg.run.source_path.parent / cfg.run.global_operator.patch_config)
    # Apertures and coordinates are common to all models for this physical case. Source audits use each model's masses.
    run, region = pn_inputs.case_configs(cfg.run, patch, case, prior.masses())
    native = pn_score.build_evaluation_grid_3d(*settings["evaluation_shape"], run, settings["radius"])
    grid = pn_score.jax_c06_control._regional_grid(native, run.geometry)
    grid_args = (native.xx0_2d, native.xx1_2d, native.xx2_1d)
    pfields = {
        "G23": global_score._field(prior.rings, *grid_args).ravel(),
        "G86": global_score._field(prefix.rings, *grid_args).ravel(),
    }
    focus = {"G23": np.asarray(prior.focus()), "G86": np.asarray(prefix.focus())}
    foci = np.asarray(pn_model.FOCI)
    flux = {}
    for label, pilot in pilots.items():
        delta = partial(pilot.field, geometry=run.geometry)
        pfields[label] = pfields["G23"] + global_score._field(delta, *grid_args).ravel()
        focus[label] = focus["G23"] + delta(*foci[:, :2].T, [0.0])[:, 0]
        bare = pn_model.bare_masses(case.targets, focus[label], case.inputs[1])
        np.testing.assert_allclose(bare, records[label]["diagnostics"]["bare_after"], rtol=1e-12, atol=1e-14)
        sim_region = pn_inputs.case_configs(cfg.run, patch, case, bare)[1]
        counts = dict(ball_n0=80, ball_n1=52, ext_n0=144, ext_n1=64, n_phi=24)
        quadrature = patch_grid.get_grid_system(
            **counts,
            geometry=sim_region.geometry,
            physics=sim_region.physics,
            loss_cfg=sim_region.loss,
            kind="audit",
        )
        audit_flux = global_score._measure_flux(
            run.geometry,
            quadrature,
            counts,
            field=lambda x, t, p: np.asarray(prior.rings(x, t, p)) + delta(x, t, p),
            surface_field=prior.rings,
            surface_increment=partial(_surface_increment, pilot),
        )
        flux[label] = audit_flux["minus_outward_flux_over_4pi"] / audit_flux["source_integral_over_4pi"]
        if label != first:
            direct = label + "_exact_increment"
            pfields[direct] = pfields["G86"] + (pfields[label] - pfields[first])
            focus[direct] = focus["G86"] + (focus[label] - focus[first])
            decoded = forward(amp + projections[label])
            projected = label + "_rank24_increment"
            pfields[projected] = global_score._field(decoded.rings, *grid_args).ravel()
            focus[projected] = np.asarray(decoded.focus())

    def errors(values, truth):
        return pn_score.comparison.regional_error_metrics(
            values, truth, grid, region.geometry, run.physics.zPunc
        )

    paired = {}
    for count, n in enumerate(settings["meridional_counts"]):
        pairs = [(f"n{n}_step1", f"n{n}_step2")]
        if count:
            prev = settings["meridional_counts"][count - 1]
            pairs += [(f"n{prev}_step{k}", f"n{n}_step{k}") for k in (1, 2)]
        for old, new in pairs:
            m0, m1 = [
                np.asarray(pn_model.bare_masses(case.targets, focus[key], case.inputs[1]))
                for key in (old, new)
            ]
            paired[old + "__" + new] = dict(
                fields=errors(pfields[old], pfields[new]), relative_bare_change=(m1 / m0 - 1).tolist()
            )
    atomic_json(
        args.output_dir / "adjacent.json", dict(source=identity, comparisons=paired, flux_over_source=flux)
    )
    for name in spec["references"]:
        rec = reference_by_name[name]
        receipt = args.inputs / (name + ".pn_target.json")
        if (
            rec["table"] != spec["table"]
            or rec["index"] != spec["index"]
            or checkpoint.sha256(receipt) != rec["report_sha256"]
        ):
            raise ValueError("incorrect open reference for target")
        tp = pn_score.load_tp_reference_metadata(
            args.inputs / (name + ".tp_reference.toml"), args.inputs / (name + ".bin")
        )
        tp_data = pn_reference.authenticate_target(
            tp, case, pn_table=table, report=receipt, expected_revision=cfg.nrpypn_revision
        )
        truth, check = pn_campaign_score.reference_rings(tp.binary_path, grid)
        bare = np.asarray(tp_data["bare_masses"])
        tp_focus, _ = pn_score._reference_focus(tp, bare, case.inputs[1])
        checks = {}
        for label, values in pfields.items():
            predicted = pn_model.bare_masses(case.targets, focus[label], case.inputs[1])
            checked = pn_score._mass_errors(
                predicted, bare, case.targets, case.inputs[1], focus[label], tp_focus
            )
            checks[label] = dict(**checked, fields=errors(values, truth))
        atomic_json(
            args.output_dir / (name + ".json"),
            dict(
                source=identity,
                tp_sha256=tp.binary_sha256,
                reader_max_absolute=check,
                reference_bare_masses=bare.tolist(),
                models=checks,
            ),
        )
        print("scored", name, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "config",
        "settings",
        "reference-plan",
        "inputs",
        "templates",
        "parent-checkpoint",
        "decoder",
        "head",
        "chart-stage",
        "output-dir",
    ):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--case", choices=("strong_a", "same_sign_face"), required=True)
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
