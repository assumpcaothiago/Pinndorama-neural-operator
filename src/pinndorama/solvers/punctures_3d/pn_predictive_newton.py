"""Archive a blind 640-grid forecast, then distinguish mesh and coupled-Newton errors."""

import argparse
from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path
import tomllib

import numpy as np

from ...reproducibility import pn_reference
from ...reproducibility.compare import atomic_json
from ..punctures_3d_multipatch import config as patch_config
from . import checkpoint, config, global_score, pn_campaign_score, pn_inputs, pn_model
from . import pn_native_newton, pn_predictive_grid, pn_score, pn_signed_spin_orbit
from . import pn_snapshot_branch, pn_snapshot_stream, pn_spin_orbit, pn_target_convergence


@dataclass
class Field:
    value: np.ndarray
    focus: np.ndarray
    amplitude: np.ndarray

    def forecast(self, coarse, gain):
        def advance(hi, lo):
            return hi + gain * (hi - lo)
        return Field(advance(self.value, coarse.value), advance(self.focus, coarse.focus),
                     advance(self.amplitude, coarse.amplitude))


def trust(candidate, baseline, settings):
    def errors(record):
        return np.array([record["fields"][k]["rel_l2"] for k in ("r_lt_15", "all")]
                        + np.abs(record["signed_bare_relative"]).tolist())
    new, old = errors(candidate), errors(baseline)
    return bool(np.all(new <= settings["field_and_mass_tolerance"])
                and np.max(new) * settings["minimum_improvement"] <= np.max(old))


def run(args):
    config.enable_jax_x64()
    settings = tomllib.loads(args.settings.read_text())
    spec = settings["case"][args.case]
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    table = args.inputs / spec["table"]
    case, _ = pn_model.authenticated_case(cfg, pn_spin_orbit._score_record(parent)[1], table, spec["index"])
    prior = pn_signed_spin_orbit.prepare(cfg, parent, case.inputs)
    inputs = [args.coarse_dir / "equation.json", args.fine_dir / "equation.json"]
    coarse, fine = [json.loads(path.read_bytes()) for path in inputs]
    if not (coarse["source"]["config_sha256"] == checkpoint.sha256(cfg.path)
            and fine["source"]["previous_sha256"] == checkpoint.sha256(inputs[0])):
        raise ValueError("coarse and fine input experiments lack a common source")
    for run in (coarse, fine):
        if (run["source"]["inputs"] != list(case.inputs) or run["source"]["parent_sha256"] != parent.sha256
                or run["source"]["templates_sha256"] != checkpoint.sha256(args.templates)):
            raise ValueError("incompatible equation inputs or feature frame")
    source = dict(inputs=list(case.inputs), parent_sha256=parent.sha256, config_sha256=checkpoint.sha256(cfg.path),
                  table_sha256=checkpoint.sha256(table), settings_sha256=checkpoint.sha256(args.settings),
                  templates_sha256=checkpoint.sha256(args.templates), inputs_sha256=[checkpoint.sha256(p) for p in inputs])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    forecast_path = args.output_dir / "forecast.npz"
    receipt = args.output_dir / "forecast.json"
    result = args.output_dir / "equation.json"
    if args.action != "forecast":
        report = json.loads(receipt.read_bytes())
        if report["source"] != source or report["forecast_sha256"] != checkpoint.sha256(forecast_path):
            raise ValueError("stored forecast was modified after registration")
        proof = dict(source=source, forecast_receipt_sha256=checkpoint.sha256(receipt))
    if args.action == "generate":
        pilots, records = pn_target_convergence.generate(args, cfg, parent, case, table, settings, prior)
        audit = pn_native_newton.audit(cfg, parent, case, list(pilots.values()), settings["audit_shape"],
                                       settings["audit_offsets"], prepared=prior)
        for i, key in enumerate(pilots, 1):
            records[key]["independent_equation"] = audit["fields"][i]
        atomic_json(result, dict(**proof, targets=records))
        return

    patch = patch_config.load(cfg.run.source_path.parent / cfg.run.global_operator.patch_config)
    run_cfg, region = pn_inputs.case_configs(cfg.run, patch, case, prior.masses())
    native = pn_score.build_evaluation_grid_3d(*settings["evaluation_shape"], run_cfg, settings["radius"])
    grid = pn_score.jax_c06_control._regional_grid(native, run_cfg.geometry)
    coords = native.xx0_2d, native.xx1_2d, native.xx2_1d
    base = global_score._field(prior.rings, *coords).ravel()
    with np.load(args.templates, allow_pickle=False) as data:
        sample = {k: data[k] for k in pn_snapshot_stream.SAMPLES}
        sample["n"] = len(sample["weight"])
        modes = data["modes"][-1]

    def masses(focal):
        return np.asarray(pn_model.bare_masses(case.targets, focal, case.inputs[1]))

    def direct(directory, records, n, step):
        tag = f"n{n}_step{step}"
        rec = records["targets"][tag]
        pilot = pn_predictive_grid.open_field(directory, tag, rec, case, parent, settings, n, step)
        delta = partial(pilot.field, geometry=run_cfg.geometry)
        value = base + global_score._field(delta, *coords).ravel()
        focal = np.asarray(prior.focus()) + delta(*np.asarray(pn_model.FOCI)[:, :2].T, [0.0])[:, 0]
        np.testing.assert_allclose(masses(focal), rec["diagnostics"]["bare_after"], rtol=1e-12, atol=1e-14)
        signal = pn_snapshot_branch.features(sample, pilot.modes(sample["x"], sample["t"]))[0]
        return Field(value, focal, modes @ signal)

    if args.action == "forecast":
        if receipt.exists() or forecast_path.exists() or any(args.output_dir.glob("n640_step*.npz")):
            raise ValueError("forecast and direct outputs already exist; preserve the first registration")
        gain = pn_predictive_grid.increment_gain(384, 512, 640, settings["power"])
        cheap = pn_predictive_grid.increment_gain(160, 256, 512, settings["cheap_power"])
        arrays, closures = {}, {}
        for step in (1, 2):
            a, b, c = [direct(args.coarse_dir, coarse, n, step) for n in (160, 256, 384)]
            d = direct(args.fine_dir, fine, 512, step)
            fields = {"n512": d, "finite512_160_256": b.forecast(a, cheap), "finite640_384_512": d.forecast(c, gain)}
            for name, field in fields.items():
                tag = f"{name}_step{step}"
                for k, v in vars(field).items():
                    arrays[f"{tag}_{k}"] = v
                closures[tag] = dict(focus=field.focus.tolist(), bare=masses(field.focus).tolist(),
                                     signed_amplitudes=field.amplitude.tolist())
        arrays["metadata_json"] = pn_snapshot_stream.metadata(source)
        digest = checkpoint._atomic_write_npz(forecast_path, arrays)
        atomic_json(receipt, dict(source=source, forecast_sha256=digest, gain=gain, cheap_gain=cheap, models=closures))
        return
    measured = json.loads(result.read_bytes())
    if any(measured[k] != v for k, v in proof.items()):
        raise ValueError("direct equation fields refer to a different registered forecast")
    with np.load(forecast_path, allow_pickle=False) as data:
        if pn_snapshot_stream.read_metadata(data) != source:
            raise ValueError("forecast artifact provenance differs")
        fields = {name: Field(*(data[name + "_" + k] for k in ("value", "focus", "amplitude")))
                  for name in report["models"]}
    for step in range(1, 4):
        fields[f"n640_step{step}"] = direct(args.output_dir, measured, 640, step)

    def regional(a, b):
        return pn_score.comparison.regional_error_metrics(a, b, grid, region.geometry, run_cfg.physics.zPunc)

    def difference(a, b):
        v = a.value - b.value
        return dict(fields=regional(a.value, b.value), signed_bare_relative=(masses(a.focus)/masses(b.focus)-1).tolist(),
                    signed_field_projection=float((v * grid.weights) @ b.value / ((grid.weights*b.value) @ b.value)),
                    signed_amplitudes=(a.amplitude - b.amplitude).tolist())

    pairs = {}
    for tag, field in fields.items():
        step = int(tag[-1])
        if not tag.startswith("n640"):
            pairs[tag + "_vs_640"] = difference(field, fields[f"n640_step{step}"])
            if step == 2:
                pairs[tag + "_vs_640_step3"] = difference(field, fields["n640_step3"])
    for step in (1, 2):
        pairs[f"newton_{step}_to_{step+1}"] = difference(fields[f"n640_step{step}"], fields[f"n640_step{step+1}"])
    accepted = trust(pairs["finite640_384_512_step2_vs_640"], pairs["n512_step2_vs_640"], settings)
    atomic_json(args.output_dir / "comparisons.json", dict(**proof, comparisons=pairs, forecast_pass=accepted))

    plan = tomllib.loads(args.reference_plan.read_text())["reference"]
    initial = next(x for x in plan if x["name"] == spec["reference"])
    ref = args.inputs / spec["reference"]
    refs = [ref]
    if args.refined_toml:
        refined = args.refined_toml
        if not refined.name.endswith(".tp_reference.toml"):
            raise ValueError("require an explicit authenticated spectral sidecar")
        refs.append(refined.with_name(refined.name.removesuffix(".tp_reference.toml")))
    previous = None
    for i, ref in enumerate(refs):
        report_path = ref.with_suffix(".pn_target.json")
        tp = pn_score.load_tp_reference_metadata(ref.with_suffix(".tp_reference.toml"), ref.with_suffix(".bin"))
        target = pn_reference.authenticate_target(tp, case, pn_table=table, report=report_path,
                                                  expected_revision=cfg.nrpypn_revision)
        if i == 0 and (initial["table"] != spec["table"] or initial["index"] != spec["index"]
                       or checkpoint.sha256(report_path) != initial["report_sha256"]):
            raise ValueError("wrong original open spectrum")
        if i and (target["tp_continuation"]["tp_binary_sha256"] != previous["binary"]
                  or target["tp_continuation"]["tp_target_report_sha256"] != previous["receipt"]):
            raise ValueError("refined spectrum does not use the original open seed")
        previous = dict(binary=tp.binary_sha256, receipt=checkpoint.sha256(report_path))
        exact, reader = pn_campaign_score.reference_rings(tp.binary_path, grid)
        bare = np.asarray(target["bare_masses"])
        focal, _ = pn_score._reference_focus(tp, bare, case.inputs[1])
        table_scores = {}
        for key, field in fields.items():
            table_scores[key] = dict(fields=regional(field.value, exact), **pn_score._mass_errors(
                masses(field.focus), bare, case.targets, case.inputs[1], field.focus, focal))
        atomic_json(args.output_dir / (ref.name + ".json"), dict(**proof, reference=previous,
            spectral=tp.spectral, adm_tol=target["adm_tol"], reader_max_abs=reader, models=table_scores))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("forecast", "generate", "score"))
    parser.add_argument("--case", choices=("strong_a", "same_sign_face"), required=True)
    for key in ("config", "settings", "parent-checkpoint", "inputs", "templates", "coarse-dir", "fine-dir",
                "output-dir", "reference-plan"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--refined-toml", type=Path)
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
