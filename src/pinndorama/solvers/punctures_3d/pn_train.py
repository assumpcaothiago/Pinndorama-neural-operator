"""Fit a shared NRPyPN branch–trunk operator by collocation in parameter space."""

from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from ..punctures_3d_multipatch import config as patch_config
from . import checkpoint, config, pn_fit, pn_inputs, pn_model, pn_wide_fit


def _case_grid(cfg, patch, case):
    """Use the core's sampling contract for its shared guard and all subsequent corrections."""
    run, patch = pn_inputs.case_configs(cfg.run, patch, case)
    if cfg.core is not None:
        from . import pn_core
        patch = pn_core.sampling_patch(cfg.core, patch, case)
    return run, patch


def train(cfg, *, output_dir, resume_checkpoint=None):
    """Fit new shared heads, freezing completed additive stages.

    Both designs fit physics-only proposals at their prescribed parameter points.
    The aligned family projects the proposals, rechecks the resulting nonlinear
    field, then freezes its accepted shared readout for the next correction.
    """
    config.enable_jax_x64()
    destination = Path(output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    cases, manifest = pn_model.load_training_table(cfg)
    if manifest["nrpypn_revision"] != cfg.nrpypn_revision:
        raise ValueError("prepared momenta do not match the configured NRPyPN revision")
    provenance = {"pn_table_sha256": checkpoint.sha256(cfg.table_path),
                  "nrpypn_revision": cfg.nrpypn_revision}
    stages, history, parent = [], [], None
    parent_bytes, records, node_diagnostics, prior_seconds = b"", [], [], 0.
    core_partial = None
    run_identity = pn_wide_fit.identity(cfg, provenance["pn_table_sha256"]) if cfg.wide else None
    if resume_checkpoint is not None:
        if cfg.core:
            from . import pn_core_train
            core_partial = pn_core_train.read_partial(cfg, resume_checkpoint, run_identity)
        if core_partial is None:
            partial = pn_wide_fit.resume_partial(cfg, resume_checkpoint, run_identity) if cfg.wide else None
            if partial is not None:
                stages, history, parent, parent_bytes, records, node_diagnostics, prior_seconds = partial
            else:
                stages, metadata, parent = pn_model.load(cfg, resume_checkpoint, for_resume=True)
                if metadata["format"] == pn_model.LEARNED_STAGE_FORMAT:
                    raise ValueError("fixed-branch training cannot resume a learned parameter branch")
                history = list(metadata["history"])
                if cfg.wide:
                    parent_bytes = Path(resume_checkpoint).read_bytes()
    settings = cfg.run.global_operator
    patch = patch_config.load(cfg.run.source_path.parent / settings.patch_config)
    case_grids = [_case_grid(cfg, patch, case) for case in cases]
    design = np.asarray(pn_model.branch_values(cfg, [case.inputs for case in cases])) if cfg.wide else None
    print(f"backend={jax.default_backend()} x64={jax.config.x64_enabled} "
          f"parameter_nodes={len(cases)} rank={cfg.rank} frozen_stages={len(stages)}", flush=True)
    offset = int(cfg.core is not None)
    if cfg.core and not stages:
        from . import pn_core_train
        shared_core, core_log = pn_core_train.fit_shared(
            cfg, cases, case_grids, design, destination, run_identity, core_partial)
        stages.append(shared_core)
        history.append(core_log)
        path = destination / "checkpoint_stage_01.npz"
        parent = pn_model.save(cfg, path, stages, history, None, source_provenance=provenance)
        parent_bytes = path.read_bytes()
        print(f"completed_stage=1 sha256={parent}", flush=True)
    for index in range(len(stages) - offset, len(cfg.run.architecture.stages)):
        stage_number = index + offset + 1
        started = perf_counter()
        for node in range(len(records), len(cases)):
            case, (run, patches) = cases[node], case_grids[node]
            if cfg.wide:
                # Contract the projected head even at training points. Those rows
                # are generally different from the previous independent proposals.
                prefix = pn_model._effective(run.architecture.stages[:index], stages[offset:], design[node])
            else:
                prefix = [pn_model.node_stage(cfg, i, stage, node) for i, stage in enumerate(stages)]
            core_prefix = pn_model.effective_core(cfg, stages[0], case.inputs) if cfg.core else None
            record, diagnostics = pn_fit.fit_stage(run=run, patch=patches, counts=settings.patch_counts[index],
                                                   stage_index=index, base_stages=prefix, targets=case.targets,
                                                   core_prefix=core_prefix)
            records.append({key: np.asarray(jax.device_get(record[key])) for key in ("eps", "theta", "W")})
            node_diagnostics.append(diagnostics)
            elapsed = prior_seconds + perf_counter() - started
            print(f"stage={stage_number} node={node+1}/{len(cases)} elapsed={elapsed:.2f}s", flush=True)
            if cfg.wide and ((node+1) % 16 == 0 or node+1 == len(cases)):
                pn_wide_fit.save_partial(destination / "checkpoint_partial.npz", index, records,
                                         node_diagnostics, parent_bytes, run_identity, elapsed)
        if cfg.wide:
            # Keep an independent atomic snapshot when the rolling restart file
            # advances. This also works when resuming into a new directory.
            pn_wide_fit.save_partial(destination / f"checkpoint_stage_{stage_number:02d}_proposals.npz",
                                     index, records, node_diagnostics, parent_bytes, run_identity,
                                     prior_seconds + perf_counter() - started)
        next_stage = pn_model.pack_stage(cfg, index, records, design=design)
        stage_log = {"stage": stage_number, "nodes": node_diagnostics}
        if cfg.wide:
            stage_log["projection"] = pn_wide_fit.projection_check(cfg, index, next_stage, records, design)
            next_stage, stage_log["shared_guard"] = pn_wide_fit.guard(
                cfg, index, stages, next_stage, design, cases, case_grids)
            print(f"projected_stage={stage_number} fraction={next_stage['eps']} "
                  f"normalized_train_guard_rms={stage_log['shared_guard']['normalized_rms']}", flush=True)
        stages = [*stages, next_stage]
        stage_log["seconds"] = prior_seconds + perf_counter() - started
        history.append(stage_log)
        path = destination / f"checkpoint_stage_{stage_number:02d}.npz"
        parent = pn_model.save(cfg, path, stages, history, parent, source_provenance=provenance)
        print(f"completed_stage={stage_number} sha256={parent}", flush=True)
        records, node_diagnostics, prior_seconds = [], [], 0.
        if cfg.wide:
            parent_bytes = path.read_bytes()
    final = destination / "checkpoint_final.npz"
    pn_model.save(cfg, final, stages, history, parent, source_provenance=provenance)
    return final
