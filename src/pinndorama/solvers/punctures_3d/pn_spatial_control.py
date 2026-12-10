"""Fit independent target-ADM readouts to distinguish spatial and parameter errors."""

import argparse
from dataclasses import replace
from pathlib import Path
import tomllib

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq

from ..punctures_3d_multipatch import config as patch_config
from ..punctures_3d_multipatch import coordinates as patch_coords
from . import checkpoint, config, pn_fit, pn_inputs, pn_model, pn_residual_audit


def load_experiment(path):
    path = Path(path).resolve()
    with path.open("rb") as stream:
        raw = tomllib.load(stream)
    config._exact_keys(raw, section="fixed-binary spatial controls", required={
        "schema_version", "pn_template", "sampling_arms", "reference_target_mass_ratio"},
        optional={"stage_sweeps"})
    arms = raw["sampling_arms"]
    if (raw["schema_version"] != 1 or not isinstance(arms, list) or not arms
            or any(a not in ("original", "mass_scaled") for a in arms) or len(set(arms)) != len(arms)):
        raise ValueError("expected schema-1 spatial controls with distinct sampling arms")
    qref = float(raw["reference_target_mass_ratio"])
    if not np.isfinite(qref) or qref < 1:
        raise ValueError("reference target mass ratio must be finite and >= 1")
    cfg = pn_model.load_config(path.parent / raw["pn_template"])
    if "stage_sweeps" in raw:
        sweeps = raw["stage_sweeps"]
        stages = cfg.run.architecture.stages
        if (not isinstance(sweeps, list) or len(sweeps) != len(stages)
                or any(type(n) is not int or n < 1 for n in sweeps)):
            raise ValueError("stage_sweeps requires one positive integer per spatial stage")
        specs = tuple(dict(spec, steps=n) for spec, n in zip(stages, sweeps, strict=True))
        cfg = replace(cfg, run=replace(cfg.run, architecture=replace(cfg.run.architecture, stages=specs)))
    return cfg, arms, qref


def _mass_width(radius, width, reference_mass, target_mass):
    """Hold s(r=M_i) fixed while changing the individual target mass and preserving R2."""
    if not (0 < reference_mass < radius and 0 < target_mass < radius and width > 0):
        raise ValueError("one target mass must lie strictly inside the sampling ball")
    if target_mass == reference_mass:
        return width
    location = patch_coords.sinh_map_s_from_r(reference_mass, length=radius, width=width)
    # For positive widths s(M_i) varies continuously between M_i/R2 and one.
    if target_mass / radius >= location:
        raise ValueError("no finite positive sinh width gives the requested mass concentration")
    def difference(trial):
        return patch_coords.sinh_map_s_from_r(target_mass, length=radius, width=trial) - location
    return float(brentq(difference, 1.e-4, 1.e4, xtol=1.e-14))


def sampling_patch(patch, case, reference_q, arm):
    if arm == "original":
        return patch
    if arm != "mass_scaled":
        raise ValueError("unknown fixed-case sampling arm")
    g = patch.geometry
    heavy, light = case.targets
    den = 1. + reference_q
    return replace(patch, geometry=replace(g,
        sinhw_0=_mass_width(g.R2_0, g.sinhw_0, reference_q/den, heavy),
        sinhw_1=_mass_width(g.R2_1, g.sinhw_1, 1./den, light)))


def _config_hashes(cfg):
    base = cfg.run.source_path
    opts = cfg.run.global_operator
    return {name: checkpoint.sha256(path) for name, path in (
        ("config_sha256", cfg.path), ("base_config_sha256", base),
        ("science_config_sha256", base.parent / opts.science_config),
        ("patch_config_sha256", base.parent / opts.patch_config))}


def _source_row(cfg, table_path, index):
    cases, source = pn_inputs.load_table(table_path)
    if source["nrpypn_revision"] != cfg.nrpypn_revision:
        raise ValueError("spatial controls require the configured NRPyPN revision")
    if type(index) is not int or not 0 <= index < len(cases):
        raise ValueError("case index outside the PN table")
    case = cases[index]
    identity = {"pn_table_sha256": checkpoint.sha256(table_path),
                "pn_source": source, "case_index": index,
                "inputs": list(case.inputs), "p_t": case.p_t, "p_r": case.p_r}
    return case, identity


def fit(cfg, table_path, index, arm, reference_q, output_dir, *, experiment_sha256):
    config.enable_jax_x64()
    case, identity = _source_row(cfg, table_path, index)
    opts = cfg.run.global_operator
    base_patch = patch_config.load(cfg.run.source_path.parent / opts.patch_config)
    run, patch = pn_inputs.case_configs(cfg.run, base_patch, case)
    patch = sampling_patch(patch, case, reference_q, arm)
    widths = [patch.geometry.sinhw_0, patch.geometry.sinhw_1]
    dest = Path(output_dir) / arm / f"case_{index:02d}"
    stages, history, parent = [], [], None
    tag = {**identity, "sampling": arm, "sampling_widths": widths, "reference_q": reference_q,
           "experiment_config_sha256": experiment_sha256,
           "stage_sweeps": [spec["steps"] for spec in cfg.run.architecture.stages]}
    print(f"start arm={arm} case={index} targets={case.targets} widths={widths}", flush=True)
    for i, counts in enumerate(opts.patch_counts):
        record, diag = pn_fit.fit_stage(run=run, patch=patch, counts=counts, stage_index=i,
                                       base_stages=stages, targets=case.targets)
        record = jax.device_get(record)
        stages.append(record)
        history.append(diag)
        # Standard readers see this prefix's actual derived masses in the physics metadata.
        physics = replace(run.physics, bare_mass_0=diag["bare_masses"][0], bare_mass_1=diag["bare_masses"][1])
        meta = checkpoint.build_multistage_metadata(replace(run, physics=physics), stage="pn_spatial_control",
            step=i+1, parent_sha256=parent, accepted_stages=stages)
        meta.update(_config_hashes(cfg), format="pn_spatial_control", control=tag, sampling=arm, history=history,
                    source_provenance={"pn_table_sha256": identity["pn_table_sha256"],
                                       "nrpypn_revision": cfg.nrpypn_revision})
        params = {"kind": "multistage", "stages": stages}
        parent = checkpoint.save_multistage(dest / f"checkpoint_stage_{i+1:02d}.npz", params, meta)
        print(f"stage={i+1} arm={arm} case={index} train={diag['norm_final']:.8g} "
              f"guard={diag['mid_norm_final']:.8g} seconds={diag['elapsed_seconds']:.3f} sha={parent}", flush=True)
    meta["parent_checkpoint_sha256"] = parent
    return checkpoint.save_multistage(dest / "checkpoint_final.npz", params, meta)


def load(cfg, path, table_path, index):
    """Authenticate a fixed-case control using the PN template and exact evaluation table row."""
    config.enable_jax_x64()
    case, identity = _source_row(cfg, table_path, index)
    params, meta, sha = checkpoint.load_multistage(path)
    if meta.get("format") != "pn_spatial_control":
        raise ValueError("expected a fixed-binary PN control")
    tag = meta["control"]
    if any(tag.get(k) != v for k, v in identity.items()):
        raise ValueError("fixed-binary checkpoint differs from supplied PN table or case")
    pn_residual_audit.verified_config_hashes(cfg, meta)
    stages = params["stages"]
    if not 0 < len(stages) <= len(cfg.run.architecture.stages):
        raise ValueError("invalid stage count for the spatial control")
    if (len(meta["history"]) != len(stages) or meta["geometry"]["bScale"] != case.inputs[1]/2
            or meta["physics"]["zPunc"] != case.inputs[1]/2):
        raise ValueError("fixed-binary checkpoint geometry or history mismatch")
    for i, stage in enumerate(stages):
        if not checkpoint._stage_immutable_match(stage, cfg.run.architecture.stages[i]):
            raise ValueError("spatial control trunk architecture differs from its template")
    return stages, meta, sha


def _forward(cfg, stages, case, x0, x1, phi, rings):
    specs = cfg.run.architecture.stages[:len(stages)]
    descriptors = tuple(tuple(sorted(spec.items())) for spec in specs)
    params = [{"head": s["W"][None, :], "theta": s["theta"], "eps": s["eps"]} for s in stages]
    fn = pn_model._kernel(cfg.run.geometry, descriptors, rings)
    return fn(params, jnp.ones(1, dtype=jnp.float64), case.inputs[0], case.inputs[1],
              jnp.asarray(x0), jnp.asarray(x1), jnp.asarray(phi))


def predict(cfg, stages, case, points):
    x0, x1, phi = jnp.asarray(points, dtype=config.jax_dtype()).T
    return _forward(cfg, stages, case, x0, x1, phi, False)


def predict_rings(cfg, stages, case, x0, x1, phi):
    return _forward(cfg, stages, case, x0, x1, phi, True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--pn-table", type=Path, required=True)
    parser.add_argument("--case-index", type=int, nargs="+", required=True)
    parser.add_argument("--arm", nargs="+", help="Subset of the experiments declared in the control TOML")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    cfg, arms, qref = load_experiment(args.config)
    selected = arms if args.arm is None else args.arm
    if len(set(args.case_index)) != len(args.case_index) or len(set(selected)) != len(selected):
        parser.error("case indices and arms must be unique")
    if any(a not in arms for a in selected):
        parser.error("sampling arm absent from the configuration")
    for arm in selected:
        for index in args.case_index:
            fit(cfg, args.pn_table, index, arm, qref, args.output_dir,
                experiment_sha256=checkpoint.sha256(args.config))


if __name__ == "__main__":
    main()
