"""Train one additive interaction stage from a saved aligned-spin and orbital operator."""
import argparse
import fcntl
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from ..punctures_3d_multipatch import config as patch_config
from . import checkpoint, global_jax_fit, model, pn_core_fit, pn_fit, pn_model, pn_train, pn_wide_fit

NODE_FORMAT = "pn_spin_orbit_interaction_node_v1"


def _operator(cfg):
    if cfg.binary_prior == "isolated_spin_boost_orbit":
        from . import pn_signed_spin_orbit

        return pn_signed_spin_orbit
    from . import pn_spin_orbit

    return pn_spin_orbit


def _binary_fit(cfg, parent, case, patch, index):
    # pn_fit adds its Fourier prefixes separately so it can use the configured
    # stage's own initialization and bandwidth on each continuation.
    frozen = _operator(cfg).prepare(cfg, parent, case.inputs, correction_count=min(len(parent.corrections), 1))
    if index is None:
        weights, diagnostics = pn_core_fit.fit(cfg.core, cfg, case, frozen_prefix=frozen)
        return {"weights": np.asarray(weights)}, diagnostics
    row = pn_model.branch_values(cfg, case.inputs)
    fourier = pn_model._effective(cfg.run.architecture.stages[:index], parent.corrections[1:], row)
    run, sampling = pn_train._case_grid(cfg, patch, case, fourier=True)
    stage, diagnostics = pn_fit.fit_stage(
        run=run, patch=sampling, counts=run.global_operator.patch_counts[index],
        stage_index=index, base_stages=fourier, targets=case.targets, core_prefix=frozen,
    )
    return {key: np.asarray(stage[key]) for key in ("theta", "eps", "W")}, diagnostics


def _node(cfg, parent, case, patch, index, node_index, output, identity):
    path = output / f"node_{node_index:04d}.npz"
    expected = {**identity, "index": node_index, "inputs": list(case.inputs)}
    if not path.exists():
        started = perf_counter()
        arrays, diagnostics = _binary_fit(cfg, parent, case, patch, index)
        note = dict(identity=expected, diagnostics=diagnostics, seconds=perf_counter()-started)
        checkpoint._atomic_write_npz(path, {
            **arrays, "metadata_json": np.frombuffer(checkpoint._json_bytes(note), np.uint8),
        })
    with np.load(path, allow_pickle=False) as archive:
        if archive["metadata_json"].dtype != np.uint8 or archive["metadata_json"].ndim != 1:
            raise ValueError(f"invalid interaction node metadata in {path}")
        note = json.loads(archive["metadata_json"].tobytes())
        if note["identity"] != expected:
            raise ValueError(f"interaction node belongs to a different fit: {path}")
        shapes = {"weights": (cfg.core.size,)}
        if index is not None:
            spec = cfg.run.architecture.stages[index]
            shapes = {"theta": (model.trunk_param_size(spec),), "eps": (), "W": (model.readout_param_size(spec),)}
        if set(archive.files) != {*shapes, "metadata_json"}:
            raise ValueError(f"unexpected interaction node arrays in {path}")
        arrays = {k: pn_model._float_array(archive[k], size, k) for k, size in shapes.items()}
    return arrays, note


def _candidates(cfg, index, nodes, design, inputs, frozen_fields):
    if index is None:
        weights = np.stack([r["weights"] for r in nodes])
        candidates = pn_model.core_candidates(cfg, inputs, weights, design=design)
        update = np.asarray(pn_model.core_field_probes(cfg, inputs, weights))
        total_norm = np.linalg.norm(frozen_fields + update, axis=1)
        candidates["relative_total_field"] = pn_model.pack_core(cfg, weights, design=design, field_norms=total_norm)
        return candidates
    uniform = pn_model.pack_stage(cfg, index, nodes, design=design)
    if cfg.fourier_projection != "relative_total_field":
        return {"uniform": uniform}
    weights = np.stack([r["eps"] * r["W"] for r in nodes])
    update = pn_model.fourier_field_probes(cfg, index, uniform["theta"], weights)
    total_norm = np.linalg.norm(frozen_fields + update, axis=1)
    positive = total_norm[total_norm > 0.]
    factors = np.median(positive) / np.maximum(total_norm, positive.min()) if positive.size else np.ones_like(total_norm)
    scaled = [{**r, "eps": r["eps"] * fac} for r, fac in zip(nodes, factors, strict=True)]
    relative = pn_model.pack_stage(cfg, index, scaled, design=design*factors[:, None])
    return {"uniform": uniform, "relative_total_field": relative}


def _guard(cfg, index, parents, candidates, design, cases, patch):
    """Evaluate every candidate on the original and shifted full, nonlinear grids."""
    metrics = {key: [] for key in candidates}
    grid_index = cfg.core.grid_stage - 1 if index is None else index
    counts = cfg.run.global_operator.patch_counts[grid_index]
    for row, case, frozen in zip(design, cases, parents, strict=True):
        run, sampling = pn_train._case_grid(cfg, patch, case, fourier=index is not None)
        _, grids, equations = pn_fit._setup(run, sampling, counts, grid_index, case.targets, (False, True))
        focus = frozen.focus()
        bases = [frozen.grid_state(g) for g in grids]
        for key, candidate in candidates.items():
            if index is None:
                extra, deltas = pn_fit._core_state(pn_model.effective_core(cfg, candidate, case.inputs), grids)
            else:
                update = pn_model._effective([run.architecture.stages[index]], [candidate], row)
                extra = pn_fit._focus_values(update, run.physics.zPunc)
                deltas = [global_jax_fit._base_state(update, g) for g in grids]
            scores = [pn_wide_fit._trial_grid(base, delta, focus, extra, equation)
                      for base, delta, equation in zip(bases, deltas, equations, strict=True)]
            metrics[key].append(np.asarray(jax.device_get(scores)))
    return {key: pn_wide_fit.select_fraction(candidate, np.asarray(metrics[key]), protect_anchors=index is None)
            for key, candidate in candidates.items()}


def _publish(stage_path, final_path):
    """Atomically publish the exact bytes of the immutable stage on the same filesystem."""
    with TemporaryDirectory(dir=final_path.parent) as temporary:
        pending = Path(temporary) / "checkpoint.npz"
        os.link(stage_path, pending)
        os.replace(pending, final_path)


def _fit(cfg, parent_path, output):
    operator = _operator(cfg)
    parent = operator.read(cfg, parent_path, for_training=True)
    parent_sha = parent.sha256
    count = len(parent.corrections)
    index = count-1 if count else None
    if index is not None and index >= len(cfg.run.architecture.stages):
        raise ValueError("all configured binary interaction stages are complete")
    cases, provenance = pn_model.load_training_table(cfg)
    if provenance["nrpypn_revision"] != cfg.nrpypn_revision:
        raise ValueError("training momenta and configured NRPyPN revisions differ")
    number = count + 2
    run_key = parent.metadata["identity"]
    identity = dict(format=NODE_FORMAT, run=run_key, parent_sha256=parent_sha, stage=number)
    path = output / f"checkpoint_stage_{number:02d}.npz"
    final = output / "checkpoint_final.npz"
    if path.exists():
        saved = operator.read(cfg, path)
        if len(saved.corrections) != count+1 or saved.metadata["parent_checkpoint_sha256"] != parent_sha:
            raise ValueError("completed interaction stage belongs to a different parent")
        if not final.exists() or checkpoint.sha256(final) == parent_sha:
            _publish(path, final)
        return path
    if final.exists() and checkpoint.sha256(final) != parent_sha:
        raise ValueError("use a separate output directory to branch from this parent")
    directory = output / f"stage_{number:02d}_nodes"
    directory.mkdir(exist_ok=True)
    patch = patch_config.load(cfg.run.source_path.parent / cfg.run.global_operator.patch_config)
    inputs = np.asarray([c.inputs for c in cases])
    design = np.asarray(pn_model.branch_values(cfg, inputs))
    started = perf_counter()
    nodes, history = [], []
    print(f"backend={jax.default_backend()} x64={jax.config.x64_enabled} stage={number} "
          f"binaries={len(cases)} parent={parent_sha}", flush=True)
    for i, case in enumerate(cases):
        record, note = _node(cfg, parent, case, patch, index, i, directory, identity)
        nodes.append(record)
        history.append(note)
        diag = note["diagnostics"]
        print(f"stage={number} node={i+1}/{len(cases)} train={diag['norm_final']:.9g} "
              f"shifted={diag['mid_norm_final']:.9g} elapsed={perf_counter()-started:.2f}s", flush=True)
    parents = [operator.prepare(cfg, parent, c.inputs) for c in cases]
    probes = jnp.asarray(pn_model.projection_probes()).T
    frozen_fields = np.stack([np.asarray(f.point(*probes)) for f in parents])
    candidates = _candidates(cfg, index, nodes, design, inputs, frozen_fields)
    guarded = _guard(cfg, index, parents, candidates, design, cases, patch)
    winner = min(guarded, key=lambda k: max(guarded[k][1]["normalized_rms"]))
    accepted, guard = guarded[winner]
    for name, (_, entry) in guarded.items():
        print(f"stage={number} projection={name} fraction={entry['fraction']} "
              f"normalized_train_shifted={entry['normalized_rms']}", flush=True)
    info = dict(stage=number, nodes=history, projection_choice=winner, shared_guard=guard,
                candidate_guards={k: info for k, (_, info) in guarded.items()},
                source_provenance=dict(pn_table_sha256=run_key["pn_table"],
                                       nrpypn_revision=cfg.nrpypn_revision),
                seconds=perf_counter()-started)
    digest = operator.write_next(cfg, parent, accepted, info, parent_sha, path)
    _publish(path, final)
    print(f"completed_stage={number} sha256={digest}", flush=True)
    return path


def train(cfg, parent_path, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".spin_orbit_train.lock").open("a+b") as writer:
        try:
            fcntl.flock(writer.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as err:
            raise RuntimeError("another interaction fit is writing this output directory") from err
        return _fit(cfg, Path(parent_path), output)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "resume-checkpoint", "output-dir"):
        p.add_argument("--"+key, required=True, type=Path)
    args = p.parse_args(argv)
    train(pn_model.load_config(args.config), args.resume_checkpoint, args.output_dir)


if __name__ == "__main__":
    main()
