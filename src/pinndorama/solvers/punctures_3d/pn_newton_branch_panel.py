"""Check shared Newton correction heads on disjoint mass-ratio or signed-spin equation panels."""
import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from ...reproducibility.compare import atomic_json
from . import pn_newton_local_branch as local
from . import checkpoint, multistage, pn_core, pn_inputs, pn_model, pn_newton_branch as branch
from . import pn_residual_audit, pn_signed_spin_orbit, pn_validation_panel


def score(cfg, parent, heads_dir, table, excluded, kind, arms=branch.ARMS):
    cases, source = pn_inputs.load_table(table)
    pn_validation_panel._verify_design(cfg, np.asarray([c.inputs for c in cases]), kind)
    if pn_validation_panel._exclude(cfg, np.asarray([c.inputs for c in cases]), excluded, kind) != source:
        raise ValueError("panel and training orbit sources differ")
    heads = {}
    for arm in arms:
        adapter = local if arm == local.NAME else branch
        head, meta = adapter.read(heads_dir/(arm+".npz"), parent_sha=parent.sha256, size=cfg.core.size)
        extra = {tuple(r) for r in meta["provenance"].get("input_rows", [])}
        if extra.intersection(tuple(c.inputs) for c in cases):
            raise ValueError("equation panel overlaps the shared correction fit")
        heads[arm] = head
    axes = pn_residual_audit._axes()
    records = []
    for c in cases:
        frozen = pn_signed_spin_orbit.prepare(cfg, parent, c.inputs)
        signature = branch.signature(cfg, parent, c.inputs, frozen) if "residual_pca" in heads else None
        run = replace(cfg.run, geometry=frozen.geometry, physics=replace(cfg.run.physics, **c.source_parameters()))
        grid = multistage._precompute_3d_grid_system(*axes, xx0_max=1., geometry=run.geometry,
                                                    physics=run.physics, loss_cfg=run.loss)
        base = tuple(np.asarray(x) for x in frozen.grid_state(grid))
        f0 = np.asarray(frozen.focus())
        source_term, green = pn_residual_audit._cartesian_source(grid, run)
        def norm(state, focal):
            u, lap, bc = state
            m = pn_residual_audit._masses(c.targets, focal, c.inputs[1])
            psi = 1 + u + (green@m)[:, None]
            if np.min(psi) <= 0 or not np.isfinite(psi).all():
                raise ValueError("nonphysical field on the independent panel")
            jr = grid["w_int_2d"][:, None]*(lap+source_term*psi**-7)
            return float(np.hypot(np.linalg.norm(jr), np.linalg.norm(grid["w_bc_1d"][:, None]*bc)))
        zero = norm([np.zeros_like(v) for v in base], np.zeros(2))
        row = {"frozen": norm(base, f0)/zero}
        for arm, head in heads.items():
            adapter = local if arm == local.NAME else branch
            weights = adapter.readout(head, c.inputs, signature)
            update = pn_core.Prefix(cfg.core, weights, *c.inputs[:2], frozen.geometry)
            total = tuple(v+np.asarray(d) for v, d in zip(base, update.grid_state(grid), strict=True))
            row[arm] = norm(total, f0+np.asarray(update.focus()))/zero
        records.append(row)
    labels, n, _ = pn_validation_panel.PANELS[kind]
    groups = {k: records[i*n:(i+1)*n] for i, k in enumerate(labels)}
    groups["all"] = records
    return dict(parent=parent.sha256, table_sha256=checkpoint.sha256(table), kind=kind, cases=records,
                heads={arm: checkpoint.sha256(heads_dir/(arm+".npz")) for arm in heads},
                normalized_rms={label: {arm: float(np.mean([r[arm]**2 for r in panel])**.5)
                                        for arm in records[0]} for label, panel in groups.items()})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "parent-checkpoint", "heads-dir", "panel", "excluded-table", "output"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--arms", nargs="+", choices=(*branch.ARMS, local.NAME), default=branch.ARMS)
    p.add_argument("--kind", choices=tuple(pn_validation_panel.PANELS), required=True)
    args = p.parse_args(argv)
    start = perf_counter()
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    report = score(cfg, parent, args.heads_dir, args.panel, args.excluded_table, args.kind, args.arms)
    report["seconds"] = perf_counter()-start
    atomic_json(args.output, report)
    print(report["normalized_rms"], flush=True)


if __name__ == "__main__":
    main()
