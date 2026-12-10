"""Fit a shared four-input amplitude correction from the integrated Hamiltonian equation."""

import argparse
from functools import partial
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from ...reproducibility.compare import atomic_json
from . import checkpoint, pn_aligned_head, pn_flux_audit, pn_inputs, pn_model, pn_residual_audit


def _balance(scale, field, foci, flux, source, greens, separation, targets):
    masses = pn_model.bare_masses(targets, scale * foci, separation)
    psi = 1. + (greens @ masses)[:, None] + scale * field
    integral = jnp.sum(source * psi**-7)
    return jnp.where(jnp.all(psi > 0.), scale * flux / integral - 1., jnp.nan)


@jax.jit
def _physical_scale(field, foci, flux, source, greens, separation, targets):
    operands = (field, foci, flux, source, greens, separation, targets)

    def update(_, scale):
        mismatch, tangent = jax.value_and_grad(_balance)(scale, *operands)
        return scale - mismatch / tangent

    one = jnp.array(1., dtype=jnp.float64)
    scale = jax.lax.fori_loop(0, 4, update, one)
    return scale, _balance(scale, *operands), _balance(one, *operands)


def _roots(cfg, stages, cases, rule):
    values = []
    for i, case in enumerate(cases):
        point = pn_model.predict(cfg, stages, case.inputs, np.asarray(pn_model.FOCI))
        rings = partial(pn_model.predict_rings, cfg, stages, case.inputs)
        data = pn_flux_audit.prepare_flux(cfg.run, case, rings, np.asarray(point.field), rule)
        root, defect, initial = map(float, _physical_scale(data.u, data.focus_u, data.flux,
            data.weighted_source, data.greens, data.separation, data.targets))
        if not np.isfinite((root, defect, initial)).all() or root <= 0. or abs(defect) > 5e-13:
            raise ValueError(f"global Hamiltonian scalar failed at case {i}: {root}, {defect}")
        values.append({"scale": root, "root_defect": defect, "parent_defect": initial})
        if (i + 1) % 32 == 0:
            print(f"Integrated source and outer flux for {i + 1}/{len(cases)} binaries", flush=True)
    return values


def design(cfg):
    train = pn_aligned_head.stratified_rows(cfg)
    validation = pn_aligned_head.independent_validation_rows(cfg)
    if set(map(tuple, train)) & set(map(tuple, validation)):
        raise ValueError("training and validation parameter rows overlap")
    return train, validation


def train(cfg, parent, train_table, validation_table, output_dir):
    start = perf_counter()
    stages, meta, parent_sha = pn_model.load(cfg, parent)
    provenance = pn_residual_audit.verified_config_hashes(cfg, meta)
    train_rows, val_rows = design(cfg)
    tables = []
    for path, rows in ((train_table, train_rows), (validation_table, val_rows)):
        tables.append(pn_inputs.load_table(path, expected_inputs=pn_aligned_head.expand_inputs(rows)))
    _, original = pn_inputs.load_table(cfg.table_path, expected_inputs=pn_model.training_inputs(cfg))
    if (checkpoint.sha256(cfg.table_path) != meta["source_provenance"]["pn_table_sha256"]
            or original["nrpypn_revision"] != cfg.nrpypn_revision
            or any(source != original for _, source in tables)):
        raise ValueError("parent and aligned PN training tables require identical source provenance")
    identity = {**provenance, "parent_sha256": parent_sha, "nrpypn_revision": cfg.nrpypn_revision,
                "training_pn_table_sha256": checkpoint.sha256(train_table)}
    coarse, fine = pn_flux_audit.RULES
    roots = _roots(cfg, stages, tables[0][0], coarse)
    root_path = output_dir / "training_roots.json"
    atomic_json(root_path, {**identity, "quadrature": coarse, "rows": roots})
    truth = np.array([r["scale"] for r in roots])
    coeff = pn_aligned_head.fit(cfg, train_rows, truth)
    destination = output_dir / "checkpoint_final.npz"
    pn_aligned_head.save(cfg, destination, parent, coeff, training_count=len(train_rows),
                         training_pn_table_sha256=identity["training_pn_table_sha256"],
                         physics_roots_sha256=checkpoint.sha256(root_path))
    train_seconds = perf_counter() - start
    # The head is already frozen. Use independent binaries and a finer, disjoint quadrature.
    checks = _roots(cfg, stages, tables[1][0], fine)
    scales = [float(pn_aligned_head.amplitude(cfg, coeff, row)) for row in val_rows]
    errors = np.array(scales) - [v["scale"] for v in checks]
    before = 1. - np.array([v["scale"] for v in checks])
    summary = {**identity, "head_sha256": checkpoint.sha256(destination),
               "validation_pn_table_sha256": checkpoint.sha256(validation_table),
               "backend": jax.default_backend(), "jax": jax.__version__, "train_seconds": train_seconds,
               "validation_seconds": perf_counter() - start - train_seconds,
               "validation_quadrature": fine, "train_count": len(train_rows), "validation_count": len(val_rows),
               "initial_scale_rms": float(np.sqrt(np.mean(before**2))),
               "predicted_scale_rms": float(np.sqrt(np.mean(errors**2))),
               "predicted_scale_max_abs_error": float(np.abs(errors).max()),
               "validation": [dict(**r, predicted_scale=s) for r, s in zip(checks, scales, strict=True)]}
    atomic_json(output_dir / "physics_validation.json", summary)
    print(f"Validation scale RMS {summary['initial_scale_rms']:.4g} -> {summary['predicted_scale_rms']:.4g}",
          flush=True)
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--train-table", required=True, type=Path)
    parser.add_argument("--validation-table", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    cfg = pn_model.load_config(args.config)
    return train(cfg, args.parent, args.train_table, args.validation_table, args.output_dir)


if __name__ == "__main__":
    main()
