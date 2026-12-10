"""Physics-only three-patch training of one shared mass-ratio operator."""

from functools import partial
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp

from ..punctures_3d_multipatch import config as patch_config
from . import config, coordinates, global_sampling


@partial(jax.jit, static_argnames=("geometry",))
def mass_backgrounds(xx0, xx1, ratios, total_mass, z_punc, geometry):
    """Pinned z-axis Brill–Lindquist background, shaped (case, meridian, 1).

    Only the bare masses change in this family. The Bowen–York contraction,
    Jacobian, Robin operator and quadrature can be shared across the batch.
    """
    rho, _, z = coordinates.xx_to_cart(xx0, xx1, 0., geometry, xp=jnp)
    r0 = jnp.hypot(rho, z - z_punc)
    r1 = jnp.hypot(rho, z + z_punc)
    m1 = total_mass / (1. + ratios[:, None])
    m0 = ratios[:, None] * m1
    return (1. + 0.5 * (m0 / r0 + m1 / r1))[:, :, None]


def train(cfg, *, output_dir, resume_checkpoint=None):
    from . import mass_ratio_fit, mass_ratio_model

    config.enable_jax_x64()
    run = cfg.run
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    stages, history, parent = [], [], None
    completed = sweep = 0
    if resume_checkpoint is not None:
        stages, meta, parent = mass_ratio_model.load(cfg, resume_checkpoint, for_resume=True)
        history = list(meta["history"])
        completed, sweep = meta["completed_stages"], meta["sweep"]
    settings = run.global_operator
    patch = patch_config.load(run.source_path.parent / settings.patch_config)
    ratios = jax.device_put(jnp.asarray(cfg.train_ratios, dtype=jnp.float64))
    total_mass = run.physics.bare_mass_0 + run.physics.bare_mass_1
    print(f"backend={jax.default_backend()} x64={jax.config.x64_enabled} "
          f"cases={list(cfg.train_ratios)} rank={cfg.rank}", flush=True)

    for index in range(completed, len(run.architecture.stages)):
        start = perf_counter()
        spec = run.architecture.stages[index]
        grids = tuple(global_sampling.build_global_patch_grid(
            run, spec, patch, settings.patch_counts[index], shifted=shifted, xp=jnp
        ) for shifted in (False, True))
        backgrounds = tuple(mass_backgrounds(
            grid["pde"]["xx0"], grid["pde"]["xx1"], ratios, total_mass,
            run.physics.zPunc, run.geometry) for grid in grids)
        prefix = stages[:index]

        def save_sweep(current, completed_sweeps, diag):
            nonlocal parent
            path = destination / f"checkpoint_stage_{index + 1:02d}_sweep_{completed_sweeps:03d}.npz"
            parent = mass_ratio_model.save(
                cfg, path, [*prefix, current], history, parent,
                completed_stages=index, sweep=completed_sweeps)
            print(f"stage={index + 1} sweep={completed_sweeps} "
                  f"wall_s={perf_counter() - start:.3f} checkpoint={path.name}", flush=True)

        initial = stages[index] if len(stages) > index else None
        stage, diag = mass_ratio_fit.fit_stage(
            cfg=cfg, stage_index=index, grids=grids, backgrounds=backgrounds, ratios=ratios,
            prefix=prefix, initial=initial, completed_sweeps=sweep, on_sweep=save_sweep)
        stages = [*prefix, stage]
        sweep = 0
        diag = {**diag, "stage_wall_s": perf_counter() - start}
        history.append(diag)
        path = destination / f"checkpoint_stage_{index + 1:02d}.npz"
        parent = mass_ratio_model.save(cfg, path, stages, history, parent)
        print(f"completed_stage={index + 1} wall_s={diag['stage_wall_s']:.3f} sha256={parent}", flush=True)

    path = destination / "checkpoint_final.npz"
    mass_ratio_model.save(cfg, path, stages, history, parent)
    return path
