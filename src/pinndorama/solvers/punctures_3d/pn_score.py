"""Score a saved target-mass operator and an independent TwoPunctures target solve."""

import argparse
from functools import partial
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from ...reproducibility.compare import atomic_json
from ...reproducibility import pn_reference
from ...reproducibility.twopunctures import load_tp_reference_metadata
from ..punctures_3d_multipatch import config as patch_config
from ..punctures_3d_multipatch import jax_c06_control, multistage as patch_grid
from ..punctures_3d_multipatch import relative_l2_twopunctures as comparison
from . import checkpoint, config, global_score, pn_inputs, pn_model
from .relative_l2_twopunctures import build_evaluation_grid_3d


def _adm_masses(focus, bare, separation):
    return (1 + np.asarray(focus)) * bare + np.prod(bare) / (2*separation)


def _reference_focus(tp, bare, separation):
    # The solved scalar masses in the header can pass every target check even
    # when a writer accidentally serializes the wrong spectral coefficients.
    points = np.array([[0., 0., separation / 2], [0., 0., -separation / 2]])
    focus = comparison.evaluate_tpspec01_cancellation_free(tp.binary_path, points)
    achieved = np.array([tp.spectral["mp_adm"], tp.spectral["mm_adm"]])
    if not np.allclose(_adm_masses(focus, bare, separation), achieved, rtol=0, atol=2.e-12):
        raise ValueError("reference field at the foci disagrees with the TwoPunctures ADM mass header")
    return focus, achieved


def _mass_errors(predicted, reference, targets, separation, focus, tp_focus):
    predicted = np.asarray(predicted, dtype=np.float64)
    if (predicted.shape != (2,) or not np.isfinite(predicted).all() or np.any(predicted <= 0)
            or not np.isfinite(focus).all() or np.any(1 + focus <= 0)):
        raise ValueError("network returned invalid puncture values or bare masses")
    error = predicted - reference
    identity = _adm_masses(focus, predicted, separation) - targets
    if np.max(np.abs(identity)) > 1.e-12:
        raise ValueError("network field and exported bare masses violate the target ADM identities")
    return {
        "bare_masses": predicted.tolist(), "bare_errors": error.tolist(),
        "bare_relative_errors": (np.abs(error) / reference).tolist(),
        "focus_u": focus.tolist(), "mass_identity_errors": identity.tolist(),
        "adm_errors_using_reference_focus": (_adm_masses(tp_focus, predicted, separation) - targets).tolist(),
    }


def _flux(geometry, region, rings):
    # GWJ-021 one-third-cell audit rule as used by GWJ-033, with this node's
    # physical source and its own predicted bare masses at this prefix.
    counts = dict(ball_n0=80, ball_n1=52, ext_n0=144, ext_n1=64, n_phi=24)
    grid = patch_grid.get_grid_system(**counts, geometry=region.geometry, physics=region.physics,
                                     loss_cfg=region.loss, kind="audit")
    result = global_score._measure_flux(geometry, grid, counts, field=rings, surface_field=rings)
    if not np.isfinite(list(result.values())).all() or result["source_integral_over_4pi"] <= 0:
        raise ValueError("invalid source or surface flux integral")
    return {**result, "flux_over_source": result["minus_outward_flux_over_4pi"] / result["source_integral_over_4pi"],
            "counts": counts}


def _point_samples(native):
    size = native.xx0_2d.size * native.nxx2
    sampled = np.linspace(0, size - 1, min(113, size), dtype=int)
    ring, angle = np.divmod(sampled, native.nxx2)
    points = np.column_stack((native.xx0_2d[ring], native.xx1_2d[ring], native.xx2_1d[angle]))
    return sampled, np.vstack((points, pn_model.FOCI))


def _check_points(field, sampled, values):
    discrepancy = float(np.max(np.abs(field.ravel()[sampled] - values[:-2])))
    if not np.isfinite(discrepancy) or discrepancy > 1.e-9:
        raise ValueError(f"ordinary forward and ring evaluations disagree by {discrepancy}")
    return discrepancy


def score(args):
    config.enable_jax_x64()
    cfg = pn_model.load_config(args.config)
    sensed = getattr(args, "sensor_branch", False)
    composite = getattr(args, "spin_orbit", False)
    if args.spatial_control:
        from . import pn_spatial_control
        stages, meta, sha = pn_spatial_control.load(cfg, args.checkpoint, args.pn_table, args.case_index)
        case = pn_inputs.load_table(args.pn_table)[0][args.case_index]
        is_training = True
        predictor, ring_predictor, query = pn_spatial_control.predict, pn_spatial_control.predict_rings, case
    else:
        if sensed or composite:
            if composite:
                if getattr(cfg, "binary_prior", None) == "isolated_spin_boost_orbit":
                    from . import pn_signed_spin_orbit as adapter
                else:
                    from . import pn_spin_orbit as adapter
            else:
                from . import pn_sensor_branch as adapter
            stages, meta, sha = adapter.load_for_scoring(cfg, args.checkpoint)
        else:
            stages, meta, sha = pn_model.load(cfg, args.checkpoint)
            predictor, ring_predictor = pn_model.predict, pn_model.predict_rings
        case, is_training = pn_model.authenticated_case(cfg, meta, args.pn_table, args.case_index)
        query = case.inputs
    tp = load_tp_reference_metadata(args.tp_reference_config, args.tp_binary)
    report = pn_reference.authenticate_target(tp, case, pn_table=args.pn_table, report=args.reference_report,
                                              expected_revision=cfg.nrpypn_revision)
    reference_bare = np.array([tp.physics["bare_mass_0"], tp.physics["bare_mass_1"]])
    targets = np.asarray(case.targets)
    separation = case.inputs[1]
    path = cfg.run.source_path.parent / cfg.run.global_operator.patch_config
    base_patch = patch_config.load(path)
    run, region = pn_inputs.case_configs(cfg.run, base_patch, case, reference_bare)
    native = build_evaluation_grid_3d(args.Nxx0, args.Nxx1, args.Nxx2, run, args.radius)
    grid = jax_c06_control._regional_grid(native, run.geometry)
    start = perf_counter()
    tp_focus, achieved = _reference_focus(tp, reference_bare, separation)
    reference = comparison.evaluate_tpspec01_cancellation_free(tp.binary_path, grid.cartesian, batch_size=2048)
    reference_seconds = perf_counter() - start
    if not np.isfinite(reference).all():
        raise ValueError("TwoPunctures spectral interpolation returned a nonfinite field")
    identity = dict(prediction_sha256=sha, reference_sha256=tp.binary_sha256,
                    reference_report_sha256=checkpoint.sha256(args.reference_report),
                    tp_reference_config_sha256=checkpoint.sha256(tp.path),
                    training_pn_table_sha256=meta["source_provenance"]["pn_table_sha256"],
                    checkpoint_config_sha256=meta["config_sha256"], score_config_sha256=checkpoint.sha256(args.config),
                    pn_table_sha256=checkpoint.sha256(args.pn_table), case_index=args.case_index)
    rows, summaries = [], []
    prefixes = [(stages[:n], {}) for n in range(1, len(stages) + 1)]
    aligned = {}
    if args.aligned_head:
        from . import pn_aligned_head
        inputs = np.asarray(case.inputs)
        if np.any(inputs[[2, 3, 5, 6]] != 0):
            raise ValueError("the aligned-head comparison requires zero transverse spins")
        four = inputs[[0, 1, 4, 7]]
        _, coeff, _, head_sha = pn_aligned_head.load(cfg, args.aligned_head, args.checkpoint)
        scaled = pn_aligned_head.scaled_stages(cfg, stages, coeff, four)
        aligned = {"aligned_head_sha256": head_sha, "frozen_parent_sha256": sha,
                   "learned_scale": float(pn_aligned_head.amplitude(cfg, coeff, four))}
        prefixes.append((scaled, {**aligned, "prediction_sha256": head_sha}))
    sampled, points = _point_samples(native)
    def evaluators(prefix):
        if sensed or composite:
            return adapter.score_functions(cfg, prefix, query)
        return partial(predictor, cfg, prefix, query), partial(ring_predictor, cfg, prefix, query)

    for n, (prefix, variant) in enumerate(prefixes, start=1):
        start = perf_counter()
        prediction, rings = evaluators(prefix)
        field = global_score._field(rings, native.xx0_2d, native.xx1_2d, native.xx2_1d)
        values, masses = jax.device_get(prediction(points))
        forward_seconds = perf_counter() - start
        focus = np.asarray(values[-2:])
        discrepancy = _check_points(field, sampled, values)
        stage = _mass_errors(masses, reference_bare, targets, separation, focus, tp_focus)
        if args.time_forward:
            # Repeat with loaded weights and warm executable. Stop after CPU
            # arrays materialize; include model-to-host copies but no TP or diagnostics.
            start = perf_counter()
            prediction, rings = evaluators(prefix)
            repeated = global_score._field(rings, native.xx0_2d, native.xx1_2d, native.xx2_1d)
            _, repeated_masses = jax.device_get(prediction(points))
            stage["warm_field_and_masses_seconds"] = perf_counter() - start
            if not np.array_equal(repeated, field) or not np.allclose(repeated_masses, masses, rtol=0, atol=2e-13):
                raise ValueError("repeated forward evaluation changed the field or bare masses")
            del repeated
        metrics = comparison.regional_error_metrics(field.ravel(), reference, grid, region.geometry, run.physics.zPunc)
        del field
        for name, stat in metrics.items():
            if stat["count"] <= 0 or not np.isfinite([stat["rel_l2"], stat["max_abs"]]).all():
                raise ValueError(f"{name} needs finite comparison metrics and at least one evaluation point")
            row = {**identity, "prediction_sha256": variant.get("prediction_sha256", sha),
                   "prediction_stage": n, "region": name, "sample_count": stat["count"],
                   "relative_l2": stat["rel_l2"], "max_abs_error": stat["max_abs"]}
            for i in (0, 1):
                row.update({f"bare_mass_{i}": masses[i], f"tp_bare_mass_{i}": reference_bare[i],
                            f"bare_mass_{i}_relative_error": stage["bare_relative_errors"][i]})
            rows.append(row)
        _, model_region = pn_inputs.case_configs(cfg.run, base_patch, case, masses)
        summaries.append({**stage, **variant, "stage": n, "field_errors": metrics, "pointwise_ring_max_abs": discrepancy,
                          "first_field_and_masses_seconds": forward_seconds,
                          "flux": _flux(run.geometry, model_region, rings)})
    summary = {**identity, **aligned, "spatial_control": args.spatial_control,
               "nrpypn_revision": cfg.nrpypn_revision, "pn_inputs": list(case.inputs),
               "input_order": list(pn_inputs.INPUT_ORDER), "is_training_node": is_training,
               "p_t": case.p_t, "p_r": case.p_r, "target_adm_masses": list(case.targets),
               "bare_mass_order": ["heavy_plus_z", "light_minus_z"], "tp_bare_masses": reference_bare.tolist(),
               "tp_focus_u": tp_focus.tolist(), "tp_achieved_adm_masses": achieved.tolist(),
               "tp_adm_errors": (achieved - targets).tolist(), "tp_adm_tol": report["adm_tol"],
               "tp_solve_seconds": report["tp_solve_seconds"], "tp_interpolation_seconds": reference_seconds,
               "tp_solver_sha256": report["tp_solver_sha256"], "tp_spectral": tp.spectral,
               "eval_grid": [args.Nxx0, args.Nxx1, args.Nxx2], "radius_limit": args.radius, "stages": summaries}
    comparison.write_tsv(args.output, rows)
    atomic_json(args.summary, summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "checkpoint", "pn-table", "tp-binary", "tp-reference-config",
                 "reference-report", "output", "summary"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--case-index", type=int, required=True, help="Zero-based evaluation table row")
    for name, default in (("Nxx0", 256), ("Nxx1", 256), ("Nxx2", 64)):
        parser.add_argument("--"+name, type=comparison._positive_int, default=default)
    parser.add_argument("--radius", type=comparison._positive_float, default=1e6)
    parser.add_argument("--time-forward", action="store_true", help="Repeat and time warmed field and mass evaluation")
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--spin-orbit", action="store_true", help="Score a frozen spin-orbit prior and its corrections")
    variant.add_argument("--sensor-branch", action="store_true", help="Score a saved residual-conditioned PN operator")
    variant.add_argument("--aligned-head", type=Path, help="Also score a saved four-input correction to this parent")
    variant.add_argument("--spatial-control", action="store_true", help="Score an independently fitted single binary")
    score(parser.parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
