"""Compare signed spin coordinates for a fixed set of wide-family cold core readouts."""
import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from numpy.polynomial.legendre import leggauss

from ...reproducibility.compare import atomic_json
from . import (
    checkpoint, pn_core, pn_core_train, pn_inputs, pn_isolated_spin, pn_model,
    pn_residual_audit, pn_validation_panel, pn_wide, pn_wide_fit,
)

MAPS = ("raw", "signed_sqrt_tau", "signed_iso_bare_deficit")
SEED = 150959
ANCHORS = 27
GROUPS = ("weak", "middle", "high")


def design(cfg, kernel, name, rows):
    """Map only the two branch spin coordinates, leaving physical inputs for the trunk and PDE."""
    inputs = jnp.asarray(rows, dtype=jnp.float64)
    if name == "raw":
        return pn_wide.branch_values(cfg.wide, inputs)
    chi = inputs[..., jnp.array([4, 7])]
    if name == "signed_sqrt_tau":
        scaled = chi / jnp.sqrt((1 + jnp.sqrt((1 - chi) * (1 + chi))) * pn_isolated_spin.TAU_MAX)
    elif name == "signed_iso_bare_deficit":
        if float(kernel.spin_factor) != 1.:
            raise ValueError("the isolated mass map requires a spin-squared-factored focal table")
        # The isolated focal field is chi² times the interpolated first coefficient.
        # Express 1-b = u/(1+u) before taking the signed square root to retain its slope at zero.
        unfactored = kernel._replace(spin_factor=jnp.asarray(0., dtype=jnp.float64))
        coeff = pn_isolated_spin.spin_weights(unfactored, chi)[..., 0]
        umax = pn_isolated_spin.spin_weights(kernel, jnp.asarray(.9))[0]
        scaled = chi * jnp.sqrt(coeff / ((1 + chi**2 * coeff) * (umax / (1 + umax))))
    else:
        raise ValueError(f"unknown spin coordinate {name}")
    mapped = jnp.where(abs(chi) == .9, chi, .9 * scaled)
    return pn_wide.branch_values(cfg.wide, inputs.at[..., jnp.array([4, 7])].set(mapped))


def _groups(rows):
    size = np.max(np.abs(rows[:, [4, 7]]), axis=1)
    return np.select([size <= .3, size >= .7], [0, 2], default=1)


def _folds(rows):
    """Keep all 27 anchors in training and cover each of the remaining rows once."""
    rng = np.random.default_rng(SEED)
    index = np.arange(len(rows))
    group = _groups(rows)
    q_bin = np.digitize(np.log10(rows[:, 0]), [1/3, 2/3])
    labels = np.full(len(rows), -1)
    offset = 0
    for spin in range(3):
        for q in range(3):
            members = rng.permutation(index[(index >= ANCHORS) & (group == spin) & (q_bin == q)])
            labels[members] = (offset + np.arange(len(members))) % 5
            offset = (offset + len(members)) % 5
    return labels


def _fit(design_matrix, weights, norm, rows):
    """Fit the relative-field-weighted coefficient objective on training rows only."""
    factor = norm[rows].min() / norm[rows]
    head, _, rank, _ = np.linalg.lstsq(
        design_matrix[rows] * factor[:, None], weights[rows] * factor[:, None], rcond=None)
    if rank != design_matrix.shape[1]:
        raise ValueError("rank-deficient parameter head")
    return head


def _physical_grams(cfg):
    nodes, wr = leggauss(24)
    mu, wt = leggauss(12)
    phi = (np.arange(9) + .39) * (2 * np.pi / 9) - np.pi
    separation = cfg.wide.separation
    b = separation / 2
    phase = pn_core._phase(cfg.core, jnp.asarray(phi))
    gram_phi = phase.T @ phase / len(phi)

    @jax.jit
    def gram(q):
        def region(center, scale, lo, hi):
            r = scale * jnp.exp(.5 * (np.log(hi) + np.log(lo) + nodes * np.log(hi / lo)))
            radius, angle = jnp.broadcast_arrays(r[:, None], mu[None, :])
            z = center + (radius * angle).ravel()
            rho = (radius * jnp.sqrt(1 - angle**2)).ravel()
            dist = jnp.stack((jnp.hypot(rho, z - b), jnp.hypot(rho, z + b)), axis=1)
            val = pn_core._components(cfg.core, q, separation, dist, z, rho)[0]
            # Physical volume per logarithmic radius; constants cancel in the regional relative norm.
            weight = (r[:, None]**3 * (wr[:, None] * wt[None, :])).ravel()
            return jnp.einsum("rac,ab,rbd,r->cd", val, gram_phi, val, weight / weight.sum())

        heavy, light = pn_model.target_masses(q)
        return jnp.stack((region(b, heavy, .02, 4), region(-b, light, .02, 4),
                          region(0., 1., .002, 15), region(0., 1., 15., 1000)))
    return gram


def _cross_validate(cfg, rows, weights, norm, designs):
    gram = _physical_grams(cfg)
    grams = np.stack([np.asarray(gram(q)) for q in rows[:, 0]])
    denom = np.einsum("ni,nkij,nj->nk", weights, grams, weights)
    if np.any(denom <= 0):
        raise ValueError("a target field has zero norm on a physical probe shell")
    foci = np.stack([pn_core._focus_basis(cfg.core, q, d) for q, d in rows[:, :2]])
    targets = pn_model.target_masses(rows[:, 0])

    def masses(w):
        return np.asarray(pn_model.bare_masses(targets, np.einsum("nrc,nc->nr", foci, w), rows[:, 1]))

    actual_mass = masses(weights)
    groups = _groups(rows)
    folds = _folds(rows)
    heads, report = {}, {}
    for name, matrix in designs.items():
        heads[name] = _fit(matrix, weights, norm, np.arange(len(rows)))
        fitted = weights.copy()
        for k in range(5):
            test = folds == k
            fitted[test] = matrix[test] @ _fit(matrix, weights, norm, ~test)
        diff = fitted - weights
        rel2 = np.einsum("ni,nkij,nj->nk", diff, grams, diff) / denom
        if rel2.min() < -1e-11:
            raise ValueError("negative field Gram norm")
        err = np.sqrt(np.maximum(0., rel2))
        mass_err = abs(masses(fitted) / actual_mass - 1)
        slices = {"all": folds >= 0, **{key: (folds >= 0) & (groups == i) for i, key in enumerate(GROUPS)}}
        stats = {}
        for key, mask in slices.items():
            per_case = np.sqrt(np.mean(err[mask]**2, axis=1))
            stats[key] = dict(count=int(mask.sum()), rms=float(np.sqrt(np.mean(per_case**2))),
                              median=float(np.median(per_case)), p95=float(np.quantile(per_case, .95)),
                              maximum=float(per_case.max()), regional_rms=np.sqrt(np.mean(err[mask]**2, axis=0)).tolist(),
                              bare_rms=np.sqrt(np.mean(mass_err[mask]**2, axis=0)).tolist(),
                              fold_rms=[float(np.sqrt(np.mean(err[mask & (folds == k)]**2))) for k in range(5)])
        stats["individual"] = [dict(index=int(i), fold=int(folds[i]), regional=err[i].tolist(),
                                    bare_relative=mass_err[i].tolist()) for i in np.where(folds >= 0)[0]]
        report[name] = stats
    return heads, report


def _panel(cfg, kernel, heads, table, excluded, kind):
    cases, provenance = pn_inputs.load_table(table)
    rows = np.array([c.inputs for c in cases])
    pn_validation_panel._verify_design(cfg, rows, kind)
    if pn_validation_panel._exclude(cfg, rows, excluded, kind) != provenance:
        raise ValueError("panel and training orbit sources differ")
    axes = pn_residual_audit._axes()
    group_names, group_size, _ = pn_validation_panel.PANELS[kind]
    report = {}
    for name, head in heads.items():
        values = []
        local = np.asarray(design(cfg, kernel, name, rows)) @ head
        for case, weights in zip(cases, local, strict=True):
            core = pn_core.Prefix(cfg.core, weights, *case.inputs[:2], pn_model.geometry_for_input(cfg, case.inputs))
            focus = np.asarray(core.focus())
            direct = pn_model.Prediction(focus, pn_model.bare_masses(case.targets, focus, case.inputs[1]))
            rec = pn_residual_audit._measure_effective(cfg, [], case, axes, direct, core=core)
            values.append(rec["rows"][-1])
        report[name] = dict(summary=pn_validation_panel._summarize(values), values=values,
                            groups={key: pn_validation_panel._summarize(values[i*group_size:(i+1)*group_size])
                                    for i, key in enumerate(group_names)})
    return report


def run(args):
    cfg = pn_model.load_config(args.config)
    if (cfg.core is None or cfg.wide is None or cfg.wide.degree != 6
            or not np.array_equal(cfg.wide.bounds[1:], [[-.9, .9], [-.9, .9]])):
        raise ValueError("this diagnosis requires a degree-six core head covering both signed spins through 0.9")
    saved, info, source_sha = pn_model.load(cfg, args.checkpoint, for_resume=True)
    if (len(saved) != 1 or info["history"][0]["projection_choice"] != "relative_field"
            or float(saved[0]["eps"]) != 1.):
        raise ValueError("the matched control must be one full-amplitude relative-field-weighted core")
    kernel, _, isolated_sha = pn_isolated_spin.load(args.isolated_checkpoint)
    identity = pn_wide_fit.identity(cfg, checkpoint.sha256(cfg.table_path))
    w, _, _ = pn_core_train.read_partial(cfg, args.proposals, identity)
    weights = np.asarray(w)
    cases, _ = pn_model.load_training_table(cfg)
    rows = np.asarray([c.inputs for c in cases])
    if len(weights) != len(rows):
        raise ValueError("incomplete set of local proposals")
    norm = pn_model.core_field_norms(cfg, rows, weights)
    if np.any(norm <= 0) or not np.isfinite(norm).all():
        raise ValueError("expected nonzero finite local cold fields")
    designs = {key: np.asarray(design(cfg, kernel, key, rows)) for key in MAPS}
    heads, cv = _cross_validate(cfg, rows, weights, norm, designs)
    np.testing.assert_allclose(heads["raw"], saved[0]["head"], atol=2e-9, rtol=3e-10)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source = dict(config=checkpoint.sha256(cfg.path), original_checkpoint=source_sha,
                  proposals=checkpoint.sha256(args.proposals), isolated=isolated_sha,
                  training_pn_table=identity["pn_table"])
    atomic_json(args.output_dir / "cv.json", dict(seed=SEED, source=source, groups=cv))
    data = {f"head_{k}": v for k, v in heads.items()}
    data["metadata_json"] = np.frombuffer(checkpoint._json_bytes(dict(
        format="g17_spin_coordinate_diagnostic_v1", source=source, maps=MAPS)), dtype=np.uint8)
    checkpoint._atomic_write_npz(args.output_dir / "diagnostic_heads.npz", data)
    panels = {}
    for kind, table in (("mass-ratio", args.mass_ratio_panel), ("spin-faces", args.spin_panel)):
        panels[kind] = _panel(cfg, kernel, heads, table, args.excluded_table, kind)
    atomic_json(args.output_dir / "panels.json", panels)
    viable = [key for key in MAPS[1:] if cv[key]["all"]["rms"] < cv["raw"]["all"]["rms"]
              and all(p[key]["summary"]["residual_ratio_rms"] < p["raw"]["summary"]["residual_ratio_rms"]
                      for p in panels.values())]
    summary = dict(source=source, viable_for_reference_comparison=viable,
                   cross_validated_field_rms={k: cv[k]["all"]["rms"] for k in MAPS},
                   panel_rms={key: {k: p[k]["summary"]["residual_ratio_rms"] for k in MAPS} for key, p in panels.items()},
                   panel_sources={kind: checkpoint.sha256(path) for kind, path in
                                  (("mass-ratio", args.mass_ratio_panel), ("spin-faces", args.spin_panel))})
    atomic_json(args.output_dir / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "checkpoint", "proposals", "isolated-checkpoint", "mass-ratio-panel",
                "spin-panel", "excluded-table", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    print(run(parser.parse_args(argv)), flush=True)


if __name__ == "__main__":
    main()
