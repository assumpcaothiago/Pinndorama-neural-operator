"""Equation-only pilot. Add six quadratic physical gains on the top eight frozen sensor components."""

from pathlib import Path
import argparse
import numpy as np
import jax
import jax.numpy as jnp
from . import config, pn_model, pn_snapshot_sensors as s, pn_snapshot_branch as branch
from ...reproducibility.compare import atomic_json


@jax.jit
def design(p, z):
    gains = jnp.stack([p[:, i] * p[:, j] for i in range(3) for j in range(i, 3)], axis=1)
    return (gains[:, :, None] * z[:, None, :8]).reshape((p.shape[0], 48))


@jax.jit
def fit(x, y, a, target):
    # Remove the span of the existing conditioned head in its original row weighting.
    w = jnp.median(jnp.linalg.norm(target, axis=1)) / jnp.linalg.norm(target, axis=1)
    wm = w[:, None]
    means = jnp.average(x, axis=0, weights=w * w)
    std = jnp.std(x, axis=0)
    old = jnp.column_stack([jnp.ones(len(x)), (x - means) / jnp.where(std > 1e-14, std, 1.0)])
    proj = jnp.linalg.lstsq(wm * old, wm * y, rcond=1e-10)[0]
    t = y - old @ proj
    scale = jnp.sqrt(jnp.average(t * t, axis=0, weights=w * w))
    u, sv, vt = jnp.linalg.svd(wm * t / jnp.where(scale > 1e-14, scale, 1.0), full_matrices=False)
    weights = (vt.T * (sv / (sv**2 + (1e-3 * sv[0]) ** 2))) @ (u.T @ (wm * (target - a)))
    return means, std, proj, scale, weights


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "snapshot", "heads", "sensor-bank", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args(argv)
    config.enable_jax_x64()
    cfg = pn_model.load_config(args.config)
    cases, _ = pn_model.load_training_table(cfg)
    rows = np.array([case.inputs for case in cases])
    with np.load(args.snapshot / "metric.npz", allow_pickle=False) as data:
        gram, foci, base = [data[k] for k in ("gram", "foci", "baseline")]
    with np.load(args.sensor_bank, allow_pickle=False) as data:
        old = data["sensors"]
    report = {}
    for i in range(4):
        with np.load(args.snapshot / f"fold_{i}.npz") as f:
            train = f["rows"]
            mix = f["mix"]
        test = np.setdiff1d(np.arange(len(rows)), train)
        with np.load(args.heads / f"fold_{i}.npz") as f:
            h = {k: f[k] for k in f if k != "metadata_json"}
        projected = gram[:, train] @ mix
        rr, rs, tt = rows[train], old[train], projected[train]

        def inputs(phys, read):
            x = s.design("conditioned", phys, read, h["sensor_mean"], h["sensor_std"], h["basis"])
            return x, design(x[:, :3], x[:, 3:27]), s.predict_amplitudes("conditioned", h, phys, read)

        x, y, a = inputs(rr, rs)
        means, std, proj, scale, weights = fit(x, y, a, tt)
        x, y, initial = inputs(rows[test], old[test])
        mod = np.column_stack([np.ones(len(test)), (x - means) / np.where(std > 1e-14, std, 1.0)]) @ proj
        result = initial + ((y - mod) / np.where(scale > 1e-14, scale, 1.0)) @ weights
        report[str(i)] = {
            k: branch.score(rows, gram, train, test, mix, projected, np.asarray(p), foci, base)
            for k, p in [("before", initial), ("after", result)]
        }
    atomic_json(args.output, report)
    for key in ["before", "after"]:
        cases = np.concatenate([v[key]["rows"] for v in report.values()])
        err = np.concatenate([v[key]["relative"] for v in report.values()])
        mass = np.concatenate([v[key]["bare_relative"] for v in report.values()])
        weak = np.max(np.abs(rows[cases][:, [4, 7]]), axis=1) < 0.3
        print(
            key,
            "all / weak / remaining correction RMS and heavy/light relative mass RMS",
            np.sqrt(np.mean(err**2)),
            np.sqrt(np.mean(err[weak] ** 2)),
            np.sqrt(np.mean(err[~weak] ** 2)),
            np.sqrt(np.mean(mass**2, axis=0)),
            flush=True,
        )


if __name__ == "__main__":
    main()
