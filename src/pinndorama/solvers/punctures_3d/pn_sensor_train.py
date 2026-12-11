"""Bootstrap or extend a frozen-core, residual-conditioned wide-family operator."""

import argparse
from dataclasses import asdict
import fcntl
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from ..punctures_3d_multipatch import config as patch_config
from . import (
    checkpoint,
    model,
    pn_core,
    pn_fit,
    pn_model,
    pn_sensor_branch as sensor,
    pn_train,
    pn_wide_fit,
)


def _calibrate(cfg, settings, core, cases):
    rows = np.array([c.inputs for c in cases])
    legendre = np.asarray(pn_model.branch_values(cfg, rows))
    eta = rows[:, 0] / (1 + rows[:, 0]) ** 2
    factors = np.stack((eta, eta**2), axis=1)
    momenta = np.array([(c.p_t, c.p_r) for c in cases])
    head, _, rank, _ = jnp.linalg.lstsq(jnp.asarray(legendre), jnp.asarray(momenta / factors))
    if int(rank) != cfg.rank:
        raise ValueError("rank-deficient training design for PN momentum features")
    predicted = (legendre @ np.asarray(head)) * factors
    weights = core["eps"] * (legendre @ core["head"])
    evaluate = jax.jit(jax.vmap(lambda row, w, p: sensor.residual(cfg.core, row, w, p[0], p[1])))
    values = evaluate(jnp.asarray(rows), jnp.asarray(weights), jnp.asarray(predicted))
    mean, dev = jnp.mean(values, axis=0), jnp.std(values, axis=0)
    if not np.all(np.isfinite(dev) & (np.asarray(dev) > 0)):
        raise ValueError("degenerate defect coordinates in the training design")
    z = (values - mean) / dev
    _, singular, vt = jnp.linalg.svd(z, full_matrices=False)
    k = settings.rank
    if k > len(singular) or singular[k - 1] <= np.finfo(float).eps * max(z.shape) * singular[0]:
        raise ValueError("insufficient rank in the observed core defects")
    pca = vt[:k].T / (singular[:k] / np.sqrt(len(rows)))
    return dict(
        core_head=core["head"],
        core_eps=core["eps"],
        momenta=np.asarray(head),
        mean=np.asarray(mean),
        dev=np.asarray(dev),
        pca=np.asarray(pca),
    )


def _core_values(cfg, branch, rows):
    x, t, p = jnp.asarray(pn_model.projection_probes()).T
    geometry = pn_model.geometry_for_input(cfg, rows[0])
    weights = branch["core_eps"] * (pn_model.branch_values(cfg, rows) @ branch["core_head"])
    evaluate = jax.jit(
        jax.vmap(lambda row, w: pn_core.field(cfg.core, w, row[0], row[1], geometry, x, t, p))
    )
    return np.asarray(evaluate(jnp.asarray(rows), weights))


def _project(cfg, branch, stages, design, rows, records, ridge):
    index = len(stages)
    theta = records[0]["theta"]
    if any(not np.allclose(theta, r["theta"], rtol=5e-14, atol=1e-14) for r in records):
        raise ValueError("per-binary proposals do not share the same frozen trunk")
    weights = np.stack([r["eps"] * r["W"] for r in records])
    updates = pn_model.fourier_field_probes(cfg, index, theta, weights)
    total = _core_values(cfg, branch, rows) + updates
    for i, s in enumerate(stages):
        total += pn_model.fourier_field_probes(cfg, i, s["theta"], s["eps"] * (design @ s["head"]))
    norms = np.linalg.norm(total, axis=1)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("invalid proposed total-field norm")
    weighted = jnp.asarray(design / norms[:, None])
    col = jnp.linalg.norm(weighted, axis=0)
    if not np.all(np.asarray(col) > 0):
        raise ValueError("zero column in the residual-conditioned branch")
    u, s, vt = jnp.linalg.svd(weighted / col, full_matrices=False)
    inverse = (vt.T / col[:, None]) @ ((s / (s * s + (ridge * s[0]) ** 2))[:, None] * u.T)
    readout = np.asarray(inverse @ jnp.asarray(weights / norms[:, None]))
    projected = design @ np.asarray(inverse @ jnp.asarray(updates / norms[:, None]))
    physical = pn_model.fourier_field_probes(cfg, index, theta, design @ readout)
    discrepancy = float(np.max(np.abs(physical - projected)))
    if not np.isfinite(discrepancy) or discrepancy > 1.0e-9 + 5.0e-7 * float(np.max(np.abs(projected))):
        raise ValueError("direct field projection and saved readout disagree")
    return {"head": readout, "theta": theta, "eps": np.array(1.0)}, discrepancy


def _node(path, parent_sha, number, i, case, cfg, run, patch, branch, stages, design):
    identity = dict(
        format="pinndorama_residual_sensor_proposal_v1",
        parent_sha256=parent_sha,
        node=i,
        stage=number,
        inputs=list(case.inputs),
    )
    index = len(stages)
    spec = run.architecture.stages[index]
    if not path.exists():
        prefix = pn_model._effective(run.architecture.stages[:index], stages, design)
        core = pn_model.effective_core(
            cfg, {"head": branch["core_head"], "eps": branch["core_eps"]}, case.inputs
        )
        rec, diag = pn_fit.fit_stage(
            run=run,
            patch=patch,
            counts=run.global_operator.patch_counts[index],
            stage_index=index,
            base_stages=prefix,
            targets=case.targets,
            core_prefix=core,
        )
        header = np.frombuffer(checkpoint._json_bytes({**identity, "diagnostics": diag}), np.uint8)
        checkpoint._atomic_write_npz(
            path, {**{k: np.asarray(rec[k]) for k in ("theta", "eps", "W")}, "metadata_json": header}
        )
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != {"metadata_json", "theta", "eps", "W"} or f["metadata_json"].dtype != np.uint8:
            raise ValueError("invalid residual-branch node proposal")
        saved = json.loads(f["metadata_json"].tobytes())
        if any(saved.get(k) != v for k, v in identity.items()):
            raise ValueError("incompatible stage, input, or frozen parent for a saved node proposal")
        shapes = {
            "eps": (),
            "theta": (model.trunk_param_size(spec),),
            "W": (model.readout_param_size(spec),),
        }
        rec = {k: pn_model._float_array(f[k], sh, k) for k, sh in shapes.items()}
    return rec, saved["diagnostics"]


def train(cfg, design_path, parent, output_dir, *, proposals=None):
    output = Path(output_dir)
    output.mkdir(exist_ok=True, parents=True)
    # Protect the hashes recorded for each atomic node if an interrupted Slurm job is retried.
    with (output / ".training.lock").open("a+b") as writer:
        try:
            fcntl.flock(writer.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError("another trainer owns this residual-branch output directory") from e
        return _train(cfg, design_path, parent, output, proposals)


def _train(cfg, design_path, parent, output, proposals):
    settings = sensor.load_settings(design_path)
    if cfg.core is None or cfg.wide is None:
        raise ValueError("a residual branch needs a core-augmented aligned family")
    started = perf_counter()
    parent = Path(parent)
    cases, _ = pn_model.load_training_table(cfg)
    ident = pn_wide_fit.identity(cfg, checkpoint.sha256(cfg.table_path))
    patch = patch_config.load(cfg.run.source_path.parent / cfg.run.global_operator.patch_config)
    grids = [pn_train._case_grid(cfg, patch, c, fourier=True) for c in cases]
    rows = np.asarray([c.inputs for c in cases])
    if proposals is not None:
        frozen, _, sha = pn_model.load(cfg, parent, for_resume=True)
        data = pn_wide_fit.resume_partial(cfg, proposals, ident)
        if len(frozen) != 1 or data is None or data[2] != sha or len(data[4]) != len(cases):
            raise ValueError("bootstrap requires all first Fourier proposals from the supplied shared core")
        branch = _calibrate(cfg, settings, frozen[0], cases)
        stages, records = [], data[4]
        meta = dict(
            format=sensor.FORMAT,
            schema_version=1,
            identity=ident,
            branch=asdict(settings),
            source_core_sha256=sha,
            history=[dict(stage=1, checkpoint_sha256=sha)],
        )
        extra = {"proposal_sha256": checkpoint.sha256(proposals)}
    else:
        branch, stages, meta, sha = sensor.read(cfg, parent, for_training=True)
        if asdict(settings) != meta["branch"] or len(stages) >= len(cfg.run.architecture.stages):
            raise ValueError("incompatible design or exhausted Fourier correction schedule")
        extra = {}
    number = len(stages) + 2
    destination = output / f"checkpoint_stage_{number:02}.npz"
    final = output / "checkpoint_final.npz"
    if destination.exists():
        b, old, m, existing_sha = sensor.read(cfg, destination, for_training=True)
        if (
            m["parent_checkpoint_sha256"] != sha
            or m["branch"] != asdict(settings)
            or m["stage_count"] != number
            or (
                proposals is not None
                and m["history"][-1].get("proposal_sha256") != extra["proposal_sha256"]
            )
        ):
            raise ValueError("destination already contains an unrelated stage")
        if final.exists():
            final_branch, final_stages, _, final_sha = sensor.read(cfg, final, for_training=True)
            if final_sha != existing_sha and final_sha != sha:
                if (
                    len(final_stages) <= len(old)
                    or any(not np.array_equal(b[k], final_branch[k]) for k in b)
                    or any(not np.array_equal(s[k], t[k]) for s, t in zip(old, final_stages) for k in s)
                ):
                    raise ValueError("destination has a final checkpoint from an unrelated continuation")
                return destination
        sensor.write(final, b, old, m)
        return destination
    if final.exists() and checkpoint.sha256(final) != sha:
        raise ValueError("output directory already has a different final checkpoint")
    design = np.asarray(sensor.design_matrix(cfg, branch, rows))
    if proposals is None:
        node_directory = output / f"stage{number:02}_nodes"
        node_directory.mkdir(exist_ok=True)
        records, hashes = [], []
        for i, (case, (run, grid)) in enumerate(zip(cases, grids, strict=True)):
            path = node_directory / f"node_{i:04}.npz"
            rec, diag = _node(path, sha, number, i, case, cfg, run, grid, branch, stages, design[i])
            records.append(rec)
            hashes.append(checkpoint.sha256(path))
            print(f"stage={number} node={i+1}/{len(cases)} norm={diag['norm_final']:.8g}", flush=True)
        extra["node_sha256"] = hashes
    candidate, discrepancy = _project(cfg, branch, stages, design, rows, records, settings.relative_ridge)
    core = {"head": branch["core_head"], "eps": branch["core_eps"]}
    accepted, guard = pn_wide_fit.guard(cfg, len(stages), [core, *stages], candidate, design, cases, grids)
    note = dict(
        stage=number,
        guard=guard,
        seconds=perf_counter() - started,
        max_physical_projection_discrepancy=discrepancy,
        **extra,
    )
    completed = {
        **meta,
        "stage_count": number,
        "parent_checkpoint_sha256": sha,
        "history": [*meta["history"], note],
    }
    stages = [*stages, accepted]
    digest = sensor.write(destination, branch, stages, completed)
    sensor.write(final, branch, stages, completed)
    print(
        f"completed_stage={number} sha256={digest} fraction={guard['fraction']} normalized_rms={guard['normalized_rms']}",
        flush=True,
    )
    return destination


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--branch-config", type=Path, required=True)
    p.add_argument("--resume-checkpoint", type=Path, required=True)
    p.add_argument(
        "--proposals",
        type=Path,
        help="Bootstrap only, all Fourier proposals derived from the frozen shared core",
    )
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args(argv)
    train(
        pn_model.load_config(a.config),
        a.branch_config,
        a.resume_checkpoint,
        a.output_dir,
        proposals=a.proposals,
    )


if __name__ == "__main__":
    main()
