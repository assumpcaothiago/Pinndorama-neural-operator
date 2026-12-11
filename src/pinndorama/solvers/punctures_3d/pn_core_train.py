"""Train and select a shared mass-scaled core using physics data alone."""

import json
from time import perf_counter

import jax
import numpy as np

from . import checkpoint, pn_core_fit, pn_model, pn_wide_fit


PARTIAL_FORMAT = "wide_pn_core_proposals_v1"


def _save(path, weights, nodes, identity, seconds):
    meta = {"format": PARTIAL_FORMAT, "identity": identity, "nodes": nodes, "elapsed_seconds": seconds}
    return checkpoint._atomic_write_npz(path, {
        "metadata_json": np.frombuffer(checkpoint._json_bytes(meta), np.uint8),
        "readouts": np.stack(weights)})


def read_partial(cfg, path, identity):
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(archive["metadata_json"].tobytes())
        if meta.get("format") != PARTIAL_FORMAT:
            return None
        nodes, seconds = meta["nodes"], float(meta["elapsed_seconds"])
        if (meta["identity"] != identity or set(archive.files) != {"metadata_json", "readouts"}
                or not isinstance(nodes, list) or not 0 < len(nodes) <= cfg.wide.design_count + 27
                or not np.isfinite(seconds) or seconds < 0):
            raise ValueError("incompatible partial core training checkpoint")
        weights = pn_model._float_array(archive["readouts"], (len(nodes), cfg.core.size), "core proposals")
    return list(weights), nodes, seconds


def fit_shared(cfg, cases, grids, design, destination, identity, partial):
    started = perf_counter()
    weights, nodes, prior = partial if partial is not None else ([], [], 0.)
    for index in range(len(weights), len(cases)):
        proposal, diagnostics = pn_core_fit.fit(cfg.core, cfg, cases[index])
        weights.append(np.asarray(jax.device_get(proposal)))
        nodes.append(diagnostics)
        seconds = prior + perf_counter() - started
        print(f"core_node={index+1}/{len(cases)} elapsed={seconds:.2f}s", flush=True)
        if (index + 1) % 16 == 0 or index + 1 == len(cases):
            _save(destination / "checkpoint_partial.npz", weights, nodes, identity, seconds)
    _save(destination / "checkpoint_stage_01_proposals.npz", weights, nodes, identity,
          prior + perf_counter() - started)
    candidates = pn_model.core_candidates(cfg, [case.inputs for case in cases], np.stack(weights), design=design)
    guards, guarded = {}, {}
    for name, candidate in candidates.items():
        guarded[name], guards[name] = pn_wide_fit.guard(
            cfg, 0, [], candidate, design, cases, grids, core_stage=True)
        print(f"core_projection={name} fraction={guards[name]['fraction']} "
              f"normalized_train_guard_rms={guards[name]['normalized_rms']}", flush=True)
    selected = min(guards, key=lambda name: max(guards[name]["normalized_rms"]))
    history = {"stage": 1, "nodes": nodes, "projection_choice": selected, "candidate_guards": guards,
               "shared_guard": guards[selected], "seconds": prior + perf_counter() - started}
    return guarded[selected], history
