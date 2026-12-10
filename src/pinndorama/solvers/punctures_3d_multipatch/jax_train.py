"""Train additive neural stages on the three spherical charts."""

from pathlib import Path
import time

from ...reproducibility.compare import atomic_json
from . import jax_checkpoint, jax_fit, jax_grid, jax_model


def _initial_stage(run, index):
    spec = run.stages[index]
    basis = {}
    if spec.feature_map == "c06_tensor":
        basis = {key: getattr(spec, key) for key in
                 ("n_core", "n_outer", "k_full", "k_max", "core_max", "omega")}
    return jax_model.init_stage(
        run.seed + index,
        spec.width,
        spec.rank,
        depth=spec.depth,
        feature_map=spec.feature_map,
        m_max=spec.m_max,
        zero_trunk_head=spec.zero_trunk_head,
        zero_readout=index > 0 or run.zero_initial_field,
        **basis,
    )


def train(run, output_dir, resume_checkpoint=None):
    start = time.perf_counter()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    train_rows = jax_grid.build_grid(run, "train")
    audit_rows = jax_grid.build_grid(run, "audit")
    guard_rows = None
    stages, history, parent = [], [], None
    if resume_checkpoint is not None:
        stages, meta, parent = jax_checkpoint.load(run, resume_checkpoint)
        history = list(meta["history"])
    active = None
    if run.resume_mode == "continue_last":
        if not stages:
            raise ValueError("continue_last requires a stage checkpoint")
        active = stages.pop()
    for i in range(len(stages), len(run.stages)):
        spec = run.stages[i]
        previous = [(p, s.scale) for p, s in zip(stages, run.stages)]
        if active is None:
            active = _initial_stage(run, i)
        phase_start = time.monotonic()
        if spec.feature_map == "c06_tensor":
            from . import jax_c06_fit

            if spec.c06_guard and guard_rows is None:
                guard_rows = jax_grid.build_grid(run, "guard")
            refine = jax_c06_fit.refine
            if spec.shell_radii:
                from . import jax_shell_moment

                refine = jax_shell_moment.refine
            active, fit = refine(
                run, i, active, previous, train_rows,
                guard_grid=guard_rows if spec.c06_guard else None,
            )
        else:
            active, fit = jax_fit.fit_stage(run, i, active, previous, train_rows)
        if spec.lm_steps:
            from . import jax_varpro

            deadline = phase_start + spec.max_seconds if spec.max_seconds is not None else None
            active, fit["varpro_lm"] = jax_varpro.refine(
                run, i, active, previous, train_rows, deadline=deadline,
            )
        elif spec.readout_steps and spec.feature_map != "c06_tensor":
            from . import jax_readout

            active, fit["readout"] = jax_readout.refine(
                run, i, active, previous, train_rows,
                steps=spec.readout_steps, svd_rel_cutoff=spec.readout_cutoff,
            )
        stages.append(active)
        accumulated = previous + [(active, spec.scale)]
        if spec.feature_map == "c06_tensor":
            audit = jax_c06_fit.audit(run, accumulated, audit_rows)
        else:
            audit = jax_fit.audit(run, accumulated, audit_rows)
        history.append(
            {
                "stage": i + 1,
                "fit": fit,
                "audit": audit,
                "elapsed_seconds": time.perf_counter() - start,
            }
        )
        jax_checkpoint.save(
            run, stages, output / f"checkpoint_stage_{i+1:02d}.npz", parent, history
        )
        print(f"Stage {i+1} {history[-1]}", flush=True)
        active = None
    digest = jax_checkpoint.save(
        run, stages, output / "checkpoint_final.npz", parent, history
    )
    from .multistage import peak_rss_mib

    atomic_json(
        output / "audit_report.json",
        {
            "checkpoint_sha256": digest,
            "peak_rss_mib": peak_rss_mib(),
            "history": history,
            "elapsed_seconds": time.perf_counter() - start,
        },
    )
    print(f"Saved {output / 'checkpoint_final.npz'} ({digest})", flush=True)
