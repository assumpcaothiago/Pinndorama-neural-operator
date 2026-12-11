"""Fit a shared DeepONet branch to equation-derived field corrections in a physical POD norm."""
import argparse
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from ...reproducibility.compare import atomic_json
from . import checkpoint, pn_learned_branch as learned, pn_model, pn_native_map, pn_newton_branch_train
from . import pn_newton_full_train, pn_newton_student, pn_signed_spin_orbit

RANK = 24
ARMS = ("fixed", "learned")


class UnitRawField:
    """One raw monopole supplies analytic normalization for each physical volume."""
    @staticmethod
    def modes(x, t):
        return np.ones((len(x), 1))


def corner(cases, q):
    return next(c for c in cases if np.array_equal(np.asarray(c.inputs)[[0, 4, 7]], [q, .9, .9]))


def sampling_settings(manifest):
    fmt = manifest.get("target_format")
    if fmt is None and "sampling_settings" not in manifest:
        return None
    if (fmt != pn_native_map.TARGET_FORMAT or manifest.get("sampling_settings") != dict(identity_spin=.9, endpoint_power=8)
            or manifest.get("grid_shape") != [160, 160, 40]):
        raise ValueError("unregistered snapshot target representation")
    return manifest["sampling_settings"]


def features(sample, raw):
    env = np.hypot(1., sample["radius"])
    field = raw/env[:, None]
    n = sample["n"]
    modes = field[:n]*sample["weight"][:, None]
    modes[:, 1:] /= np.sqrt(2.)
    focus = field[n:n+2, 0]
    outer = sample["quadrature"] @ raw[n+2:, 0]
    return np.r_[modes.ravel(), focus, outer], focus


def metric(cfg, parent, cases, manifest, directory):
    sample = pn_newton_student._samples(cfg, corner(cases, 10.), UnitRawField(), False)
    records = manifest["cases"]
    table_sha = checkpoint.sha256(cfg.table_path)
    if (manifest["parent_sha256"] != parent.sha256 or manifest["config_sha256"] != checkpoint.sha256(cfg.path)
            or manifest["pn_table_sha256"] != table_sha or len(records) != len(cases)):
        raise ValueError("equation target manifest does not belong to the frozen training problem")
    signals, foci, base_foci = [], [], []
    sampling = sampling_settings(manifest)
    for i, (case, rec) in enumerate(zip(cases, records, strict=True)):
        if rec["index"] != i or not np.array_equal(rec["inputs"], case.inputs):
            raise ValueError("equation target and original table ordering differ")
        teacher, digest = pn_newton_branch_train._teacher(cfg, parent, directory/f"node_{i:04d}.npz",
                                                          case, table_sha, i, grid_shape=manifest.get("grid_shape", (96, 96, 32)),
                                                          sampling_settings=sampling, settings_sha256=manifest["settings_sha256"])
        if digest != rec["sha256"]:
            raise ValueError(f"equation target changed at row {i}")
        signal, focus = features(sample, teacher.modes(sample["x"], sample["t"]))
        signals.append(signal)
        foci.append(focus)
        base_foci.append(np.asarray(pn_signed_spin_orbit.prepare(cfg, parent, case.inputs).focus()))
        if (i+1) % 50 == 0:
            print(f"Integrated {i+1} equation corrections", flush=True)
    matrix = np.stack(signals)
    return matrix @ matrix.T, np.array(foci), np.array(base_foci)


def pod(gram, train, rank=RANK):
    """Return training-only mode mixtures and orthogonal projection amplitudes for all rows."""
    diagonal = np.diag(gram)[train]
    if np.any(diagonal <= 0) or not np.isfinite(gram).all():
        raise ValueError("the correction energy must be positive and finite")
    scale = 1/np.sqrt(diagonal)
    metric = gram[np.ix_(train, train)]*scale[:, None]*scale
    eigenvalues, vectors = np.linalg.eigh(metric)
    use = np.arange(len(train)-1, len(train)-1-rank, -1)
    if rank > len(train) or eigenvalues[use[-1]] <= 1e-12*eigenvalues[-1]:
        raise ValueError("selected physical POD exceeds the resolved numerical rank")
    mix = scale[:, None]*vectors[:, use]/np.sqrt(eigenvalues[use])
    return mix, gram[:, train] @ mix


def train_head(cfg, settings, rows, target, arm):
    if arm == "learned":
        return learned.fit_hidden(cfg, settings, rows, target, target)
    hidden = learned.initial_hidden(settings)
    design = learned.branch_values(cfg, dict(base_degree=settings.base_degree, hidden=hidden), rows)
    norm = np.linalg.norm(target, axis=1)
    weights = np.asarray(learned._readout(design, jnp.asarray(target), jnp.asarray(np.median(norm)/norm), settings.ridge))
    return hidden, weights, {}


def score(rows, gram, train, test, mix, projected, coeff, foci, baseline):
    # Pythagoras measures the loss from discarding spatial modes separately from branch training.
    energy = np.diag(gram)[test]
    unresolved = np.maximum(0., energy - np.sum(projected[test]**2, axis=1))
    relative = np.sqrt((unresolved + np.sum((projected[test]-coeff)**2, axis=1))/energy)
    predicted_focus = coeff @ (mix.T @ foci[train])
    true_m = np.asarray(pn_model.bare_masses(pn_model.target_masses(rows[test, 0]), baseline[test]+foci[test], rows[test, 1]))
    pred_m = np.asarray(pn_model.bare_masses(pn_model.target_masses(rows[test, 0]), baseline[test]+predicted_focus, rows[test, 1]))
    return dict(rows=test.tolist(), relative=relative.tolist(), projection_relative=np.sqrt(unresolved/energy).tolist(),
                focal_abs=np.abs(predicted_focus-foci[test]).tolist(), bare_relative=np.abs(pred_m/true_m-1).tolist())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "parent-checkpoint", "manifest", "settings", "output-dir"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--precomputed-metric", type=Path, help="reuse the authenticated physical Gram and focal values")
    args = p.parse_args(argv)
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    cases, _ = pn_model.load_training_table(cfg)
    if parent.corrections or len(cases) != 283 or cfg.wide is None:
        raise ValueError("expected the original 283-case G23 first-stage operator")
    settings = learned.load_settings(args.settings)
    rows = np.array([c.inputs for c in cases])
    labels = pn_newton_full_train.labels(rows)
    identity = dict(config_sha256=checkpoint.sha256(cfg.path), parent_sha256=parent.sha256,
                    manifest_sha256=checkpoint.sha256(args.manifest), table_sha256=checkpoint.sha256(cfg.table_path),
                    settings_sha256=checkpoint.sha256(args.settings), rank=RANK, base_degree=settings.base_degree)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.precomputed_metric or args.output_dir/"metric.npz"
    if args.precomputed_metric and not path.is_file():
        raise ValueError("supplied physical metric must already exist")
    metadata = np.frombuffer(checkpoint._json_bytes(identity), np.uint8)
    if not path.is_file():
        gram, foci, baseline = metric(cfg, parent, cases, json.loads(args.manifest.read_text()), args.manifest.parent)
        checkpoint._atomic_write_npz(path, dict(gram=gram, foci=foci, baseline=baseline, metadata_json=metadata))
    with np.load(path, allow_pickle=False) as f:
        if json.loads(bytes(f["metadata_json"])) != identity:
            raise ValueError("incompatible cached snapshot norm")
        gram = pn_model._float_array(f["gram"], (283, 283), "gram")
        foci = pn_model._float_array(f["foci"], (283, 2), "foci")
        baseline = pn_model._float_array(f["baseline"], (283, 2), "baseline")
    report = dict(identity=identity, folds={})
    for fold in (0, 1, 2, 3, -1):
        full = fold < 0
        train = np.arange(len(rows)) if full else np.flatnonzero(labels != fold)
        test = np.array([], int) if full else np.flatnonzero(labels == fold)
        mix, projected = pod(gram, train)
        scores = {}
        pack = dict(mix=mix, rows=train, metadata_json=metadata)
        for arm in ARMS:
            hidden, head, info = train_head(cfg, settings, rows[train], projected[train], arm)
            if not full:
                design = learned.branch_values(cfg, dict(hidden=hidden, base_degree=settings.base_degree), rows[test])
                scores[arm] = dict(**score(rows, gram, train, test, mix, projected,
                                            np.asarray(design) @ head, foci, baseline), optimizer=info)
            pack[arm+"_hidden"] = hidden
            pack[arm+"_head"] = head
        name = "full" if full else f"fold_{fold}"
        checkpoint._atomic_write_npz(args.output_dir/(name+".npz"), pack)
        report["folds"][name] = scores
        atomic_json(args.output_dir/"validation.json", report)
        print(f"Completed {name}", flush=True)


if __name__ == "__main__":
    main()
