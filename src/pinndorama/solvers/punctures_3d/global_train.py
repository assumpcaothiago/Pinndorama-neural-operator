"""Sequential physics-only fitting of global branch-conditioned C06 stages."""
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from . import config, global_model, multistage


def train(run, *, output_dir, resume_checkpoint=None):
    from .global_jax_fit import fit_global_stage

    config.enable_jax_x64()
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    settings = run.global_operator
    history, stages, parent = [], [], None
    if resume_checkpoint:
        stages, meta, parent = global_model.load(run, resume_checkpoint)
        history = list(meta["history"])

    patch_run = None
    if settings.sampling == "three_patch":
        from ..punctures_3d_multipatch import config as mp_config
        from .global_sampling import build_global_patch_grid

        patch_run = mp_config.load(run.source_path.parent / settings.patch_config)

    for index in range(len(stages), len(run.architecture.stages)):
        start = perf_counter()
        spec = run.architecture.stages[index]
        grids = None
        if patch_run:
            grids = tuple(build_global_patch_grid(run, spec, patch_run, settings.patch_counts[index],
                                                  shifted=shifted, xp=jnp) for shifted in (False, True))
        fitted, diag = fit_global_stage(stage_index=index, base_stages=global_model.device_effective_stages(run, stages),
                                       stage_spec=spec, run=run, grids=grids,
                                       branch_prefit=settings.branch_prefit)
        if settings.branch_prefit:
            stages.append(fitted["operator_params"])
        else:
            stages.append(global_model.condition_readout(run, index, fitted))
        effective = global_model.effective_stages(run, stages)
        diag["readout_max_abs_roundtrip"] = float(np.max(np.abs(effective[-1]["W"] - jax.device_get(fitted["W"]))))
        diag["offgrid"] = multistage.audit_physics_3d({"kind": "multistage", "stages": effective}, run)
        diag["stage_wall_s"] = perf_counter() - start
        history.append(diag)
        digest = global_model.save(run, destination / f"checkpoint_stage_{index+1:02d}.npz",
                                   stages, history, parent)
        parent = digest
        print(f"Stage {index+1} took {diag['stage_wall_s']:.2f}s, sha256={digest}", flush=True)

    path = destination / "checkpoint_final.npz"
    global_model.save(run, path, stages, history, parent)
    return path
