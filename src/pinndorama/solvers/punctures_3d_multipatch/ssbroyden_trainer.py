"""Faithful float64 SSBroyden polish helper using the shared vendored runtime."""

from __future__ import annotations

import time
from typing import Any, Callable, Mapping

import numpy as np

from ..._ssbroyden import load_ssbroyden_api
from . import config


def run_ssbroyden_subspace_polish(
    init_weights: np.ndarray,
    objective_fn: Callable[[Any], Any],
    *,
    max_steps: int,
    rtol: float = 1.0e-12,
    atol: float = 1.0e-12,
) -> dict[str, Any]:
    """Optimize a low-dimensional float64 vector using the pinned shared SSBroyden solver."""

    config.enable_jax_x64()
    import jax.numpy as jnp

    SSBroyden, run_optimization = load_ssbroyden_api()
    started = time.perf_counter()
    p_np = np.asarray(init_weights, dtype=np.float64).reshape(-1)
    if p_np.size < 2:
        raise ValueError("SSBroyden optimization requires at least 2 scalar parameters")
    p0 = jnp.asarray(p_np, dtype=jnp.float64)
    init_loss = float(objective_fn(p0))
    best: dict[str, Any] = {"params": np.asarray(p0, dtype=np.float64).copy(), "loss": init_loss}
    history: list[float] = []

    def callback(_iteration: int, current_params: Any, _state: Any, current_loss: float) -> bool:
        val = float(current_loss)
        history.append(val)
        if np.isfinite(val) and val < best["loss"]:
            best["loss"] = val
            best["params"] = np.asarray(current_params, dtype=np.float64).copy()
        return False

    result = run_optimization(
        SSBroyden(rtol=float(rtol), atol=float(atol)),
        objective_fn,
        p0,
        maxiter=int(max_steps),
        callback=callback,
        verbose=False,
    )
    return {
        "best_params": best["params"],
        "initial_loss": init_loss,
        "best_loss": float(best["loss"]),
        "history": history,
        "num_iters": int(result.num_iters),
        "elapsed_s": time.perf_counter() - started,
        "result": str(result.result),
    }


def run_ssbroyden_stage_scale_polish(
    stage_u_blocks: list[np.ndarray],
    stage_lap_blocks: list[np.ndarray],
    stage_bc_blocks: list[np.ndarray],
    row_weights: list[np.ndarray],
    rob_weight: np.ndarray,
    source_data: list[Mapping[str, np.ndarray]],
    *,
    max_steps: int = 25,
    rtol: float = 1.0e-12,
    atol: float = 1.0e-12,
) -> dict[str, Any]:
    """Float64 SSBroyden polish over scalar stage amplitudes ``alpha_k`` (for smoke & scale refinement)."""

    config.enable_jax_x64()
    import jax.numpy as jnp

    if not stage_u_blocks:
        raise ValueError("at least one patch block is required for SSBroyden scale polish")
    n_stages = int(stage_u_blocks[0].shape[0])
    if n_stages == 0:
        raise ValueError("at least one stage is required for SSBroyden scale polish")

    # Pack arrays as JAX float64 outside the objective.
    u_j = [jnp.asarray(arr, dtype=jnp.float64) for arr in stage_u_blocks]
    l_j = [jnp.asarray(arr, dtype=jnp.float64) for arr in stage_lap_blocks]
    bc_j = [jnp.asarray(arr, dtype=jnp.float64) for arr in stage_bc_blocks]
    rw_j = [jnp.asarray(arr, dtype=jnp.float64) for arr in row_weights]
    robw_j = jnp.asarray(rob_weight, dtype=jnp.float64)

    packed_src = []
    for s in source_data:
        if bool(s["factored"]):
            packed_src.append(
                (
                    True,
                    jnp.asarray(s["r_local"][:, None], dtype=jnp.float64),
                    jnp.asarray(s["psi_hat_bg"][:, None], dtype=jnp.float64),
                    jnp.asarray(s["a2_hat_3d"], dtype=jnp.float64),
                )
            )
        else:
            packed_src.append(
                (
                    False,
                    jnp.asarray(s["psi_bg"][:, None], dtype=jnp.float64),
                    jnp.asarray(s["a2_3d"], dtype=jnp.float64),
                    None,
                )
            )

    def objective(alpha):
        total = jnp.asarray(0.0, dtype=jnp.float64)
        ok = jnp.asarray(True)
        for p_idx in range(len(u_j)):
            u_tot = jnp.tensordot(alpha, u_j[p_idx], axes=(0, 0))
            lap_tot = jnp.tensordot(alpha, l_j[p_idx], axes=(0, 0))
            if packed_src[p_idx][0]:
                _, r_loc, psi_hat_bg, a2_hat = packed_src[p_idx]
                psi_hat = psi_hat_bg + r_loc * u_tot
                ok = ok & jnp.all(psi_hat > 0.0)
                n_val = 0.125 * a2_hat * r_loc * (psi_hat ** (-7.0))
            else:
                _, psi_bg, a2, _ = packed_src[p_idx]
                psi = psi_bg + u_tot
                ok = ok & jnp.all(psi > 0.0)
                n_val = 0.125 * a2 * (psi ** (-7.0))
            res = rw_j[p_idx][:, None] * (lap_tot + n_val)
            total = total + 0.5 * jnp.sum(res * res)
        bc_tot = jnp.tensordot(alpha, bc_j[0], axes=(0, 0))
        res_b = robw_j[:, None] * bc_tot
        total = total + 0.5 * jnp.sum(res_b * res_b)
        return jnp.where(ok & jnp.isfinite(total), total, jnp.asarray(jnp.inf, dtype=jnp.float64))

    return run_ssbroyden_subspace_polish(
        np.ones(n_stages, dtype=np.float64),
        objective,
        max_steps=max_steps,
        rtol=rtol,
        atol=atol,
    )
