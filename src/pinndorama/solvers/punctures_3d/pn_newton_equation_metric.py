"""Full three-patch Hamiltonian and Robin tangent metric for a shared readout stage."""

import jax
import jax.numpy as jnp
import numpy as np

from ..punctures_3d_multipatch import config as patch_config
from . import pn_core, pn_core_fit, pn_train


@jax.jit
def quadratic(equation, foci, targets, separation):
    """Expand ||R0+Jw||²/||R0||² into 1 + 2 gᵀw + wᵀHw."""
    zero = jnp.zeros(foci.shape[1], dtype=jnp.float64)
    norm = pn_core_fit._values(zero, equation, foci, targets, separation)[0]
    jac, residual = pn_core_fit._projected_system(zero, equation, foci, targets, separation)
    jac = jac / norm
    return jac.T @ jac, jac.T @ (residual / norm), norm


def metric(cfg, case, frozen):
    patch = patch_config.load(cfg.run.source_path.parent / cfg.run.global_operator.patch_config)
    run, sampling = pn_train._case_grid(cfg, patch, case)
    i = cfg.core.grid_stage - 1
    equation = pn_core_fit._equation(cfg.core, run, sampling, run.global_operator.patch_counts[i],
                                     run.architecture.stages[i], case, False, frozen)
    foci = pn_core._focus_basis(cfg.core, *case.inputs[:2])
    H, g, norm = map(np.asarray, quadratic(equation, foci, jnp.asarray(case.targets), case.inputs[1]))
    if norm <= 0 or not np.isfinite(norm) or not np.isfinite(H).all() or not np.isfinite(g).all():
        raise ValueError("invalid frozen PN equation metric or zero parent residual")
    return H, g, norm
