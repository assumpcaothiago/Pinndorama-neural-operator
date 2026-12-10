"""Fit a shared NRPyPN branch–trunk operator by collocation in parameter space."""

from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from ..punctures_3d_multipatch import config as patch_config
from . import checkpoint, config, pn_fit, pn_inputs, pn_model


def train(cfg, *, output_dir, resume_checkpoint=None):
    """Fit new shared heads, freezing completed additive stages.

    The branch has cardinal values at the prescribed training nodes. At those
    nodes the physics loss separates over rows of the shared readout matrix.
    Its evaluation at any other input uses all contributing rows.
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
    if resume_checkpoint is not None:
        stages, metadata, parent = pn_model.load(cfg, resume_checkpoint, for_resume=True)
        history = list(metadata["history"])
    settings = cfg.run.global_operator
    patch = patch_config.load(cfg.run.source_path.parent / settings.patch_config)
    case_grids = [pn_inputs.case_configs(cfg.run, patch, case) for case in cases]
    print(f"backend={jax.default_backend()} x64={jax.config.x64_enabled} "
          f"parameter_nodes={len(cases)} frozen_stages={len(stages)}", flush=True)
    for index in range(len(stages), len(cfg.run.architecture.stages)):
        started = perf_counter()
        records, node_diagnostics = [], []
        for node, (case, (run, patches)) in enumerate(zip(cases, case_grids, strict=True)):
            prefix = [pn_model.node_stage(cfg, i, stage, node) for i, stage in enumerate(stages)]
            record, diagnostics = pn_fit.fit_stage(run=run, patch=patches, counts=settings.patch_counts[index],
                                                   stage_index=index, base_stages=prefix, targets=case.targets)
            records.append({key: np.asarray(jax.device_get(record[key])) for key in ("eps", "theta", "W")})
            node_diagnostics.append(diagnostics)
            print(f"stage={index+1} node={node+1}/{len(cases)} elapsed={perf_counter()-started:.2f}s", flush=True)
        stages = [*stages, pn_model.pack_stage(cfg, index, records)]
        history.append({"stage": index + 1, "seconds": perf_counter() - started, "nodes": node_diagnostics})
        path = destination / f"checkpoint_stage_{index+1:02d}.npz"
        parent = pn_model.save(cfg, path, stages, history, parent, source_provenance=provenance)
        print(f"completed_stage={index+1} sha256={parent}", flush=True)
    final = destination / "checkpoint_final.npz"
    pn_model.save(cfg, final, stages, history, parent, source_provenance=provenance)
    return final
