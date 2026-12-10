"""Fit a shared NRPyPN branch–trunk operator by collocation in parameter space."""

from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from ..punctures_3d_multipatch import config as patch_config
from . import checkpoint, config, pn_fit, pn_inputs, pn_model, pn_wide_fit


def train(cfg, *, output_dir, resume_checkpoint=None):
    """Fit new shared heads, freezing completed additive stages.

    Both designs fit physics-only proposals at their prescribed parameter points.
    The aligned family projects the proposals, rechecks the resulting nonlinear
    field, then freezes its accepted shared readout for the next correction.
    """
    config.enable_jax_x64()
    destination = Path(output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    cases, manifest = pn_inputs.load_table(cfg.table_path, expected_inputs=pn_model.training_inputs(cfg))
    if manifest["nrpypn_revision"] != cfg.nrpypn_revision:
        raise ValueError("prepared momenta do not match the configured NRPyPN revision")
    provenance = {"pn_table_sha256": checkpoint.sha256(cfg.table_path),
                  "nrpypn_revision": cfg.nrpypn_revision}
    stages, history, parent = [], [], None
    parent_bytes, records, node_diagnostics, prior_seconds = b"", [], [], 0.
    run_identity = pn_wide_fit.identity(cfg, provenance["pn_table_sha256"]) if cfg.wide else None
    if resume_checkpoint is not None:
        partial = pn_wide_fit.resume_partial(cfg, resume_checkpoint, run_identity) if cfg.wide else None
        if partial is not None:
            stages, history, parent, parent_bytes, records, node_diagnostics, prior_seconds = partial
        else:
            stages, metadata, parent = pn_model.load(cfg, resume_checkpoint, for_resume=True)
            history = list(metadata["history"])
            if cfg.wide:
                parent_bytes = Path(resume_checkpoint).read_bytes()
    settings = cfg.run.global_operator
    patch = patch_config.load(cfg.run.source_path.parent / settings.patch_config)
    case_grids = [pn_inputs.case_configs(cfg.run, patch, case) for case in cases]
    design = np.asarray(pn_model.branch_values(cfg, pn_model.training_inputs(cfg))) if cfg.wide else None
    print(f"backend={jax.default_backend()} x64={jax.config.x64_enabled} "
          f"parameter_nodes={len(cases)} rank={cfg.rank} frozen_stages={len(stages)}", flush=True)
    for index in range(len(stages), len(cfg.run.architecture.stages)):
        started = perf_counter()
        for node in range(len(records), len(cases)):
            case, (run, patches) = cases[node], case_grids[node]
            if cfg.wide:
                # Contract the projected head even at training points. Those rows
                # are generally different from the previous independent proposals.
                prefix = pn_model._effective(run.architecture.stages[:index], stages, design[node])
            else:
                prefix = [pn_model.node_stage(cfg, i, stage, node) for i, stage in enumerate(stages)]
            record, diagnostics = pn_fit.fit_stage(run=run, patch=patches, counts=settings.patch_counts[index],
                                                   stage_index=index, base_stages=prefix, targets=case.targets)
            records.append({key: np.asarray(jax.device_get(record[key])) for key in ("eps", "theta", "W")})
            node_diagnostics.append(diagnostics)
            elapsed = prior_seconds + perf_counter() - started
            print(f"stage={index+1} node={node+1}/{len(cases)} elapsed={elapsed:.2f}s", flush=True)
            if cfg.wide and ((node+1) % 16 == 0 or node+1 == len(cases)):
                pn_wide_fit.save_partial(destination / "checkpoint_partial.npz", index, records,
                                         node_diagnostics, parent_bytes, run_identity, elapsed)
        if cfg.wide:
            # Keep an independent atomic snapshot when the rolling restart file
            # advances. This also works when resuming into a new directory.
            pn_wide_fit.save_partial(destination / f"checkpoint_stage_{index+1:02d}_proposals.npz",
                                     index, records, node_diagnostics, parent_bytes, run_identity,
                                     prior_seconds + perf_counter() - started)
        next_stage = pn_model.pack_stage(cfg, index, records)
        stage_log = {"stage": index + 1, "nodes": node_diagnostics}
        if cfg.wide:
            stage_log["projection"] = pn_wide_fit.projection_check(cfg, index, next_stage, records, design)
            next_stage, stage_log["shared_guard"] = pn_wide_fit.guard(
                cfg, index, stages, next_stage, design, cases, case_grids)
            print(f"projected_stage={index+1} fraction={next_stage['eps']} "
                  f"normalized_train_guard_rms={stage_log['shared_guard']['normalized_rms']}", flush=True)
        stages = [*stages, next_stage]
        stage_log["seconds"] = prior_seconds + perf_counter() - started
        history.append(stage_log)
        path = destination / f"checkpoint_stage_{index+1:02d}.npz"
        parent = pn_model.save(cfg, path, stages, history, parent, source_provenance=provenance)
        print(f"completed_stage={index+1} sha256={parent}", flush=True)
        records, node_diagnostics, prior_seconds = [], [], 0.
        if cfg.wide:
            parent_bytes = path.read_bytes()
    final = destination / "checkpoint_final.npz"
    pn_model.save(cfg, final, stages, history, parent, source_provenance=provenance)
    return final
