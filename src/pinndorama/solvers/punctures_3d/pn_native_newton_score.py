"""Score independently stored one- and two-step native targets against an authenticated reference."""
import argparse
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path
import tomllib

import numpy as np

from ...reproducibility import pn_reference
from ...reproducibility.compare import atomic_json
from ..punctures_3d_multipatch import config as patch_config, multistage as patch_grid
from . import checkpoint, global_score, pn_inputs, pn_model, pn_native_newton, pn_score, pn_signed_spin_orbit, pn_spin_orbit
from .fourier_pilot_field import PilotInterpolator
from .fourier_pilot_physics import _surface_increment


def score(args):
    cfg = pn_model.load_config(args.config)
    model = pn_signed_spin_orbit.read(cfg, args.checkpoint, for_training=True)
    _, info, _ = pn_spin_orbit._score_record(model)
    case, _ = pn_model.authenticated_case(cfg, info, args.pn_table, args.case_index)
    frozen = pn_signed_spin_orbit.prepare(cfg, model, case.inputs)
    identity = dict(inputs=list(case.inputs), case_index=args.case_index, cumulative=True,
                    config_sha256=checkpoint.sha256(cfg.path), parent_sha256=model.sha256,
                    pn_table_sha256=checkpoint.sha256(args.pn_table), settings_sha256=checkpoint.sha256(args.settings))
    with args.settings.open("rb") as f:
        settings = tomllib.load(f)
    order_comparison = settings.get("comparison") == "stencil_order"
    sampling_comparison = settings.get("comparison") == "horizon_sampling"
    layout = {"xx0", "xx1", "raw_modes", "metadata_json"}
    if sampling_comparison:
        from . import pn_native_map, pn_native_sampling
        layout.update(("native_xx0", "native_xx1"))
        identity["format"] = pn_native_sampling.FORMAT
    elif order_comparison:
        from .pn_native_order import FORMAT
        identity["format"] = FORMAT
    else:
        identity["format"] = pn_native_newton.FORMAT
    pilots = []
    previous = None
    for step, path in enumerate(args.fields, start=1):
        with np.load(path, allow_pickle=False) as f:
            if set(f.files) != layout or f["metadata_json"].dtype != np.uint8:
                raise ValueError("invalid native target archive layout")
            meta = json.loads(bytes(f["metadata_json"]))
            expected = dict(**identity, steps=step, previous_output_sha256=previous)
            if sampling_comparison:
                sampling = ("uniform", "horizon")[step-1]
                maps = pn_native_map.maps_for_arm(case, settings, sampling)
                expected.update(spatial_order=4, steps=1, sampling=sampling, coordinate_map=[asdict(f) for f in maps])
                for axis, name in zip(maps, ("xx0", "xx1"), strict=True):
                    np.testing.assert_array_equal(f["native_"+name], axis.evaluate(f[name])[0])
            elif order_comparison:
                expected.update(spatial_order=2*step, steps=1)
            if any(meta.get(k) != v for k, v in expected.items()):
                raise ValueError("native target source, order or lineage mismatch")
            shape, bandwidth = meta["grid_shape"], meta["m_max"]
            if shape not in [settings[k] for k in ("base", "fine", "refined") if k in settings] or bandwidth != settings["m_max"]:
                raise ValueError("invalid target grid shape or bandwidth")
            if step == 2 and shape != pilots[0][2]["grid_shape"]:
                raise ValueError("successive solutions must use the same grid")
            pn_model._float_array(f["raw_modes"], (2*bandwidth+1, shape[0]+1, shape[1]), "native correction")
            np.testing.assert_allclose(f["xx0"], (np.arange(shape[0])+.5)/shape[0], atol=1e-15, rtol=0)
            np.testing.assert_allclose(f["xx1"], (np.arange(shape[1])+.5)*np.pi/shape[1], atol=2e-15, rtol=0)
            previous = checkpoint.sha256(path)
            pilot = pn_native_map.MappedPilot(f, maps) if sampling_comparison else PilotInterpolator(f)
            pilots.append((previous, pilot, meta))

    return measure(args, cfg, case, frozen, identity, pilots)


def measure(args, cfg, case, frozen, identity, pilots):
    """Compare the physical prefix and any additive native fields listed in pilots."""
    tp = pn_score.load_tp_reference_metadata(args.tp_reference_config, args.tp_binary)
    reference = pn_reference.authenticate_target(tp, case, pn_table=args.pn_table, report=args.reference_report,
                                                 expected_revision=cfg.nrpypn_revision)
    bare = np.array(reference["bare_masses"])
    tp_focus, _ = pn_score._reference_focus(tp, bare, case.inputs[1])
    chart = patch_config.load(cfg.run.source_path.parent/cfg.run.global_operator.patch_config)
    run, region = pn_inputs.case_configs(cfg.run, chart, case, bare)
    native = pn_score.build_evaluation_grid_3d(256, 256, 64, run, 1e6)
    score_grid = pn_score.jax_c06_control._regional_grid(native, run.geometry)
    truth = pn_score.comparison.evaluate_tpspec01_cancellation_free(tp.binary_path, score_grid.cartesian, batch_size=2048)
    grid_args = (native.xx0_2d, native.xx1_2d, native.xx2_1d)
    base_values = global_score._field(frozen.rings, *grid_args)
    poles = np.asarray(pn_model.FOCI)
    results = []
    for digest, pilot, meta in pilots:
        values, focal = base_values, np.asarray(frozen.focus())
        rings, surface_increment = frozen.rings, None
        if pilot is not None:
            delta = partial(pilot.field, geometry=run.geometry)
            values = base_values + global_score._field(delta, *grid_args)
            focal = focal + delta(poles[:, 0], poles[:, 1], [0.])[:, 0]
            def rings(x, t, p):
                return np.asarray(frozen.rings(x, t, p)) + delta(x, t, p)
            surface_increment = partial(_surface_increment, pilot)
        masses = np.asarray(pn_model.bare_masses(case.targets, focal, case.inputs[1]))
        np.testing.assert_allclose(masses, meta["diagnostics"]["bare_after"], rtol=1e-12, atol=1e-14)
        fields = pn_score.comparison.regional_error_metrics(values.ravel(), truth, score_grid, region.geometry, run.physics.zPunc)
        mass = pn_score._mass_errors(masses, bare, case.targets, case.inputs[1], focal, tp_focus)
        model_region = pn_inputs.case_configs(cfg.run, chart, case, masses)[1]
        counts = dict(ball_n0=80, ball_n1=52, ext_n0=144, ext_n1=64, n_phi=24)
        audit_grid = patch_grid.get_grid_system(**counts, geometry=model_region.geometry, physics=model_region.physics,
                                                loss_cfg=model_region.loss, kind="audit")
        flux = global_score._measure_flux(run.geometry, audit_grid, counts, field=rings, surface_field=frozen.rings,
                                         surface_increment=surface_increment)
        flux["flux_over_source"] = flux["minus_outward_flux_over_4pi"]/flux["source_integral_over_4pi"]
        record = dict(sha256=digest, fields=fields, **mass, flux=flux)
        if "spatial_order" in meta:
            record["spatial_order"] = meta["spatial_order"]
        if "sampling" in meta:
            record["sampling"] = meta["sampling"]
        results.append(record)
    return dict(source=identity, tp_sha256=tp.binary_sha256, historical_grid=[256,256,64], steps=results)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "checkpoint", "pn-table", "settings", "tp-binary", "tp-reference-config", "reference-report", "output"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--fields", type=Path, nargs=2, required=True)
    p.add_argument("--case-index", type=int, required=True)
    args = p.parse_args(argv)
    atomic_json(args.output, score(args))


if __name__ == "__main__":
    main()
