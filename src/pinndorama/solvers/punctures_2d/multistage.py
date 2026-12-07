"""Multi-stage sequential PINN engine for the fixed 2D SinhSymTP puncture problem.

Trains a sequence of frozen additive neural stages directly from the governing
divergence-form Hamiltonian constraint ``J R_H = 0``, exact polar/axis parity,
and scaled outer Robin falloff ``(1 + r)(r u_r + u) = 0`` without using any
reference solution as training data or targets.
"""

from __future__ import annotations

import math
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np

from ..._ssbroyden import load_ssbroyden_api
from . import checkpoint, config, coordinates, model, operator

_STAGE_KERNEL_CACHE: dict[tuple[Any, ...], tuple[Any, ...]] = {}
_RIDGE_LADDER = (
    1.0e-13,
    1.0e-12,
    1.0e-11,
    1.0e-10,
    1.0e-9,
    1.0e-8,
    1.0e-6,
    1.0e-4,
    1.0e-2,
)


def init_stage_trunk(stage_spec: Mapping[str, Any], seed: int) -> np.ndarray:
    """Initialize flat float64 trunk parameters ``theta`` for one 2D stage."""

    rng = np.random.default_rng(int(seed))
    arch = str(stage_spec["arch"])
    omega = float(stage_spec["omega"])
    core_max = float(stage_spec["core_max"])

    if arch == "tapered_cosine_rf_tanh":
        n_core = int(stage_spec["n_core"])
        n_outer = int(stage_spec["n_outer"])
        radial_basis = str(stage_spec.get("radial_basis", "legacy"))

        nc1 = max(1, int(round(0.60 * n_core)))
        nc2 = n_core - nc1
        if radial_basis == "overlap":
            c_c1 = np.linspace(0.0, core_max, nc1) + rng.uniform(-0.001, 0.001, nc1)
            dc1 = core_max / float(max(nc1 - 1, 1))
            s_c1 = np.minimum(
                omega * np.linspace(0.55, 1.0, nc1),
                1.35 / max(dc1, 1.0e-4),
            ) * (1.0 + rng.uniform(-0.03, 0.03, nc1))
            if nc2 > 0:
                hi2 = max(0.18, 2.4 * core_max)
                c_c2 = np.linspace(0.0, hi2, nc2) + rng.uniform(-0.002, 0.002, nc2)
                dc2 = hi2 / float(max(nc2 - 1, 1))
                s_c2 = np.minimum(
                    (0.45 * omega) * np.linspace(0.45, 1.0, nc2),
                    1.35 / max(dc2, 1.0e-4),
                ) * (1.0 + rng.uniform(-0.03, 0.03, nc2))
                w_core = np.concatenate((s_c1, s_c2))
                c_core = np.concatenate((c_c1, c_c2))
            else:
                w_core = s_c1
                c_core = c_c1

            w_parts = [w_core]
            c_parts = [c_core]
            if n_outer > 0:
                no1 = n_outer // 2
                no2 = n_outer - no1
                if no1 > 0:
                    c_o1 = np.linspace(0.04, 0.38, no1) + rng.uniform(
                        -0.003, 0.003, no1
                    )
                    dco1 = 0.34 / float(max(no1 - 1, 1))
                    s_o1 = np.minimum(
                        max(10.0, 0.30 * omega) * np.linspace(0.55, 1.0, no1),
                        1.35 / max(dco1, 1.0e-4),
                    ) * (1.0 + rng.uniform(-0.03, 0.03, no1))
                    w_parts.append(s_o1)
                    c_parts.append(c_o1)
                if no2 > 0:
                    c_o2 = np.linspace(0.08, 0.76, no2) + rng.uniform(
                        -0.006, 0.006, no2
                    )
                    dco2 = 0.68 / float(max(no2 - 1, 1))
                    s_o2 = np.minimum(
                        max(6.0, 0.14 * omega) * np.linspace(0.55, 1.0, no2),
                        1.30 / max(dco2, 1.0e-4),
                    ) * (1.0 + rng.uniform(-0.03, 0.03, no2))
                    w_parts.append(s_o2)
                    c_parts.append(c_o2)
        else:
            c_c1 = np.linspace(0.0, core_max, nc1) + rng.uniform(-0.001, 0.001, nc1)
            s_c1 = (
                omega
                * np.linspace(0.55, 1.0, nc1)
                * (1.0 + rng.uniform(-0.03, 0.03, nc1))
            )
            if nc2 > 0:
                c_c2 = np.linspace(0.0, max(0.16, 2.2 * core_max), nc2) + rng.uniform(
                    -0.002, 0.002, nc2
                )
                s_c2 = (
                    (0.45 * omega)
                    * np.linspace(0.45, 1.0, nc2)
                    * (1.0 + rng.uniform(-0.03, 0.03, nc2))
                )
                w_core = np.concatenate((s_c1, s_c2))
                c_core = np.concatenate((c_c1, c_c2))
            else:
                w_core = s_c1
                c_core = c_c1

            w_parts = [w_core]
            c_parts = [c_core]
            if n_outer > 0:
                no1 = n_outer // 2
                no2 = n_outer - no1
                if no1 > 0:
                    c_o1 = np.linspace(0.04, 0.36, no1) + rng.uniform(
                        -0.003, 0.003, no1
                    )
                    s_o1 = (
                        max(10.0, 0.30 * omega)
                        * np.linspace(0.50, 1.0, no1)
                        * (1.0 + rng.uniform(-0.03, 0.03, no1))
                    )
                    w_parts.append(s_o1)
                    c_parts.append(c_o1)
                if no2 > 0:
                    # Keep outer centers <= 0.68 so tanh neurons saturate smoothly
                    # across the asymptotic region xx0 in [0.8, 1.0].
                    c_o2 = np.linspace(0.08, 0.68, no2) + rng.uniform(
                        -0.008, 0.008, no2
                    )
                    s_o2 = (
                        max(6.0, 0.14 * omega)
                        * np.linspace(0.50, 1.0, no2)
                        * (1.0 + rng.uniform(-0.03, 0.03, no2))
                    )
                    w_parts.append(s_o2)
                    c_parts.append(c_o2)

        w_full = np.concatenate(w_parts)
        c_full = np.concatenate(c_parts)
        b_full = -w_full * c_full
        return np.concatenate((w_full, b_full)).astype(np.float64, copy=False)

    if arch == "rf_tanh_2d":
        width = int(stage_spec["width"])
        omega_ang = float(stage_spec["omega_ang"])

        n_p0 = int(round(0.38 * width))
        n_p1 = int(round(0.38 * width))
        n_gl = width - n_p0 - n_p1

        c0_parts: list[np.ndarray] = []
        cmu_parts: list[np.ndarray] = []
        w0_parts: list[np.ndarray] = []
        w1_parts: list[np.ndarray] = []

        if n_p0 > 0:
            c0_0 = rng.uniform(0.0, core_max, n_p0)
            d_mu0 = np.exp(rng.uniform(math.log(0.002), math.log(0.45), n_p0))
            c0_parts.append(c0_0)
            cmu_parts.append(1.0 - d_mu0)
            w0_parts.append(omega * rng.uniform(0.6, 1.4, n_p0))
            w1_parts.append(
                omega_ang / np.sqrt(d_mu0 + 0.005) * rng.uniform(0.7, 1.4, n_p0)
            )
        if n_p1 > 0:
            c0_1 = rng.uniform(0.0, core_max, n_p1)
            d_mu1 = np.exp(rng.uniform(math.log(0.002), math.log(0.45), n_p1))
            c0_parts.append(c0_1)
            cmu_parts.append(-1.0 + d_mu1)
            w0_parts.append(omega * rng.uniform(0.6, 1.4, n_p1))
            w1_parts.append(
                omega_ang / np.sqrt(d_mu1 + 0.005) * rng.uniform(0.7, 1.4, n_p1)
            )
        if n_gl > 0:
            c0_parts.append(rng.uniform(0.0, min(0.65, max(0.30, 3.0 * core_max)), n_gl))
            cmu_parts.append(rng.uniform(-1.0, 1.0, n_gl))
            w0_parts.append(0.35 * omega * rng.uniform(0.4, 1.4, n_gl))
            w1_parts.append(omega_ang * rng.uniform(0.5, 2.0, n_gl))

        c0 = np.concatenate(c0_parts)
        cmu = np.concatenate(cmu_parts)
        w0 = np.concatenate(w0_parts) * rng.choice([-1.0, 1.0], width)
        w1 = np.concatenate(w1_parts) * rng.choice([-1.0, 1.0], width)
        b = -(w0 * c0 + w1 * cmu)
        return np.concatenate((w0, w1, b)).astype(np.float64, copy=False)

    raise ValueError(f"unsupported stage architecture: {arch!r}")


def _cell_centers_1d(lo: float, hi: float, count: int) -> np.ndarray:
    spacing = (hi - lo) / float(count)
    return (lo + (np.arange(count, dtype=np.float64) + 0.5) * spacing).astype(
        np.float64, copy=False
    )


def _midpoint_1d(centers: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Return a disjoint midpoint grid of identical length for anti-aliasing checks."""

    count = int(centers.size)
    spacing = (hi - lo) / float(count)
    shift = 0.5 * spacing * np.where(np.arange(count) < count - 1, 1.0, -1.0)
    return np.clip(centers + shift, lo + 1.0e-8, hi - 1.0e-8).astype(
        np.float64, copy=False
    )


def _interior_weights(
    sin1: np.ndarray,
    *,
    interior_weight: float,
    residual_weighting: str,
    tanh0: np.ndarray | None = None,
) -> np.ndarray:
    scale = math.sqrt(float(interior_weight) / float(sin1.size))
    if residual_weighting == "unweighted":
        return np.full_like(sin1, scale, dtype=np.float64)
    if residual_weighting == "sqrt_axis_balanced":
        return (scale / np.sqrt(np.maximum(sin1, 1.0e-6))).astype(
            np.float64, copy=False
        )
    if residual_weighting == "cylindrical_axis_balanced":
        if tanh0 is None:
            raise ValueError(
                "tanh0 is required for cylindrical_axis_balanced weighting"
            )
        denom = np.sqrt(np.maximum(tanh0, 1.0e-4) * np.maximum(sin1, 1.0e-6))
        return (scale / denom).astype(np.float64, copy=False)
    if residual_weighting == "axis_balanced":
        return (scale / np.maximum(sin1, 1.0e-6)).astype(np.float64, copy=False)
    raise ValueError(f"unknown residual_weighting: {residual_weighting!r}")


def _outer_robin_weights(n_out: int, *, outer_robin_weight: float) -> np.ndarray:
    return np.full(
        (int(n_out),),
        math.sqrt(float(outer_robin_weight) / float(n_out)),
        dtype=np.float64,
    )


def _precompute_grid_system(
    xx0_1d: np.ndarray,
    xx1_1d: np.ndarray,
    *,
    xx0_max: float,
    geometry: Mapping[str, Any],
    physics: Mapping[str, float],
    loss_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    g0, g1 = np.meshgrid(xx0_1d, xx1_1d, indexing="ij")
    xx0_flat = g0.reshape(-1)
    xx1_flat = g1.reshape(-1)
    out_xx0 = np.full_like(xx1_1d, float(xx0_max), dtype=np.float64)
    out_xx1 = xx1_1d.astype(np.float64, copy=False)

    pde_ops = operator.precompute_pde_coefficients(
        xx0_flat,
        xx1_flat,
        AMAX=float(geometry["AMAX"]),
        bScale=float(geometry["bScale"]),
        SINHWAA=float(geometry["SINHWAA"]),
        physics=physics,
        xp=np,
    )
    rob_ops = operator.precompute_outer_robin_coefficients(
        out_xx0,
        out_xx1,
        AMAX=float(geometry["AMAX"]),
        bScale=float(geometry["bScale"]),
        SINHWAA=float(geometry["SINHWAA"]),
        xp=np,
    )
    w_int = _interior_weights(
        pde_ops["sin1"],
        interior_weight=float(loss_cfg["interior_weight"]),
        residual_weighting=str(loss_cfg["residual_weighting"]),
        tanh0=pde_ops["tanh0"],
    )
    w_bc = _outer_robin_weights(
        out_xx1.size, outer_robin_weight=float(loss_cfg["outer_robin_weight"])
    )
    return {
        "xx0_1d": xx0_1d,
        "xx1_1d": xx1_1d,
        "xx0_max": float(xx0_max),
        "pde": pde_ops,
        "rob": rob_ops,
        "w_int": w_int,
        "w_bc": w_bc,
    }


def _base_jets_for_grid(
    base_params: Mapping[str, Any], grid: Mapping[str, Any]
) -> dict[str, np.ndarray]:
    pde = grid["pde"]
    rob = grid["rob"]
    fb, fb0, fb00, fb1, fb11 = model.raw_and_xx_jets(
        base_params, pde["xx0"], pde["xx1"], xp=np
    )
    fbo, fbo0, _fbo00, fbo1, _fbo11 = model.raw_and_xx_jets(
        base_params, rob["xx0"], rob["xx1"], xp=np
    )
    lin_base = operator.linear_operator_from_raw_jets(fb, fb0, fb00, fb1, fb11, pde)
    u_base = fb * pde["inv_s"]
    bc_base = operator.outer_robin_from_raw_jets(fbo, fbo0, fbo1, rob)
    return {
        "fb": np.asarray(fb, dtype=np.float64),
        "fb0": np.asarray(fb0, dtype=np.float64),
        "fb00": np.asarray(fb00, dtype=np.float64),
        "fb1": np.asarray(fb1, dtype=np.float64),
        "fb11": np.asarray(fb11, dtype=np.float64),
        "fbo": np.asarray(fbo, dtype=np.float64),
        "fbo0": np.asarray(fbo0, dtype=np.float64),
        "fbo1": np.asarray(fbo1, dtype=np.float64),
        "lin_base": np.asarray(lin_base, dtype=np.float64),
        "u_base": np.asarray(u_base, dtype=np.float64),
        "bc_base": np.asarray(bc_base, dtype=np.float64),
    }


def _stage_residual_scale(
    base_params: Mapping[str, Any], solver_config: config.SolverConfig
) -> float:
    """Compute stage-k residual scale ``eps_k`` from frozen stages on the spectrum grid."""

    if not base_params["stages"]:
        return 1.0
    collocation = solver_config.collocation
    geometry = solver_config.geometry
    loss_cfg = solver_config.loss
    x0_spec = _cell_centers_1d(
        float(collocation["xx0_min"]),
        float(collocation["xx0_max"]),
        int(collocation["spectrum_Nxx0"]),
    )
    x1_spec = _cell_centers_1d(
        float(collocation["xx1_min"]),
        float(collocation["xx1_max"]),
        int(collocation["spectrum_Nxx1"]),
    )
    g0, g1 = np.meshgrid(x0_spec, x1_spec, indexing="ij")
    pde = operator.precompute_pde_coefficients(
        g0.reshape(-1),
        g1.reshape(-1),
        AMAX=float(geometry["AMAX"]),
        bScale=float(geometry["bScale"]),
        SINHWAA=float(geometry["SINHWAA"]),
        physics=solver_config.physics,
        xp=np,
    )
    f_s, f0_s, f00_s, f1_s, f11_s = model.raw_and_xx_jets(
        base_params, pde["xx0"], pde["xx1"], xp=np
    )
    jrh = operator.regularized_residual_from_raw_jets(
        f_s, f0_s, f00_s, f1_s, f11_s, pde
    )
    w_int = _interior_weights(
        pde["sin1"],
        interior_weight=float(loss_cfg["interior_weight"]),
        residual_weighting=str(loss_cfg["residual_weighting"]),
        tanh0=pde["tanh0"],
    )
    norm_val = float(np.linalg.norm(w_int * jrh))
    if not math.isfinite(norm_val):
        return 1.0
    return max(norm_val, 1.0e-16)


def _build_linear_readout_system(
    theta: np.ndarray,
    base_jets: Mapping[str, np.ndarray],
    grid: Mapping[str, Any],
    *,
    stage_spec: Mapping[str, Any],
    eps: float,
):
    """Build exact NumPy/BLAS residual and analytical Jacobian wrt linear readout ``W``."""

    pde = grid["pde"]
    rob = grid["rob"]
    w_int = grid["w_int"]
    w_bc = grid["w_bc"]

    p_mat, p0_mat, p00_mat, p1_mat, p11_mat = model.eval_stage_basis_and_jets(
        pde["xx0"], pde["xx1"], theta, stage_spec, xp=np
    )
    po_mat, po0_mat, _po00, po1_mat, _po11 = model.eval_stage_basis_and_jets(
        rob["xx0"], rob["xx1"], theta, stage_spec, xp=np
    )

    b_lin = (
        pde["k00"][None, :] * p00_mat
        + pde["k0"][None, :] * p0_mat
        + pde["k11"][None, :] * p11_mat
        + pde["k1"][None, :] * p1_mat
        + pde["k_f"][None, :] * p_mat
    )
    bu = pde["inv_s"][None, :] * p_mat
    b_bc = (
        rob["rob_c0"][None, :] * po0_mat
        + rob["rob_c1"][None, :] * po1_mat
        + rob["rob_cf"][None, :] * po_mat
    )
    j_bc = (w_bc * eps)[:, None] * b_bc.T

    lin_base = base_jets["lin_base"]
    u_base = base_jets["u_base"]
    bc_base = base_jets["bc_base"]
    psi_bg = pde["psi_background"]
    src_coeff = pde["src_coeff"]

    def eval_res(w_vec: np.ndarray) -> tuple[np.ndarray, bool]:
        u = u_base + eps * (w_vec @ bu)
        if np.any(psi_bg + u <= 0.0):
            return np.empty((0,), dtype=np.float64), False
        n_val = operator.nonlinear_source(u, psi_bg, src_coeff)
        jrh = lin_base + eps * (w_vec @ b_lin) + n_val
        res_i = w_int * jrh
        res_b = w_bc * (bc_base + eps * (w_vec @ b_bc))
        res = np.concatenate((res_i, res_b))
        ok = bool(np.all(np.isfinite(res)))
        return res, ok

    def eval_res_and_jac(w_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
        u = u_base + eps * (w_vec @ bu)
        if np.any(psi_bg + u <= 0.0):
            return (
                np.empty((0,), dtype=np.float64),
                np.empty((0, 0), dtype=np.float64),
                False,
            )
        n_val, dn_du = operator.nonlinear_source_and_du(u, psi_bg, src_coeff)
        jrh = lin_base + eps * (w_vec @ b_lin) + n_val
        res_i = w_int * jrh
        res_b = w_bc * (bc_base + eps * (w_vec @ b_bc))
        res = np.concatenate((res_i, res_b))
        j_i = (w_int * eps)[:, None] * (b_lin.T + dn_du[:, None] * bu.T)
        jac = np.vstack((j_i, j_bc))
        ok = bool(np.all(np.isfinite(res)) and np.all(np.isfinite(jac)))
        return res, jac, ok

    return eval_res, eval_res_and_jac


def _build_fast_midpoint_evaluator(
    theta: np.ndarray,
    base_jets_mid: Mapping[str, np.ndarray],
    grid_mid: Mapping[str, Any],
    *,
    stage_spec: Mapping[str, Any],
    eps: float,
):
    """Build a memory-free midpoint residual norm evaluator for anti-aliasing checks."""

    pde = grid_mid["pde"]
    rob = grid_mid["rob"]
    w_int = grid_mid["w_int"]
    w_bc = grid_mid["w_bc"]
    lin_bm = base_jets_mid["lin_base"]
    ubm = base_jets_mid["u_base"]
    bc_bm = base_jets_mid["bc_base"]
    psi_bg = pde["psi_background"]
    src_coeff = pde["src_coeff"]

    arch = str(stage_spec["arch"])
    if arch == "tapered_cosine_rf_tanh":
        n_core = int(stage_spec["n_core"])
        n_outer = int(stage_spec["n_outer"])
        m_full = int(stage_spec["m_full"])
        m_max = int(stage_spec["m_max"])
        n_rad = n_core + n_outer
        pf = n_rad + 1
        pc = n_core + 1
        nf_m = m_full + 1
        split = nf_m * pf

        w_rad = theta[:n_rad]
        b_rad = theta[n_rad : 2 * n_rad]
        x0_1d = grid_mid["xx0_1d"]
        x1_1d = grid_mid["xx1_1d"]

        rf0, rf1, rf2 = model._radial_even_basis_and_jets(x0_1d, w_rad, b_rad, xp=np)
        rfo0, rfo1, _ = model._radial_even_basis_and_jets(
            np.asarray([grid_mid["xx0_max"]], dtype=np.float64), w_rad, b_rad, xp=np
        )
        rfo0_v, rfo1_v = rfo0[:, 0], rfo1[:, 0]

        ms_f = np.arange(0, m_full + 1, dtype=np.float64)[:, None]
        mxf = ms_f * x1_1d[None, :]
        cf0 = np.cos(mxf)
        cf1 = -ms_f * np.sin(mxf)
        cf2 = -(ms_f * ms_f) * cf0

        has_core_tail = m_max > m_full
        if has_core_tail:
            rc0, rc1, rc2 = rf0[:pc], rf1[:pc], rf2[:pc]
            rco0_v, rco1_v = rfo0_v[:pc], rfo1_v[:pc]
            ms_c = np.arange(m_full + 1, m_max + 1, dtype=np.float64)[:, None]
            mxc = ms_c * x1_1d[None, :]
            cc0 = np.cos(mxc)
            cc1 = -ms_c * np.sin(mxc)
            cc2 = -(ms_c * ms_c) * cc0

        def eval_mid_norm(w_vec: np.ndarray) -> tuple[float, bool]:
            ew = eps * w_vec
            wf = ew[:split].reshape(nf_m, pf)
            wr0, wr1, wr2 = wf @ rf0, wf @ rf1, wf @ rf2
            df = (cf0.T @ wr0).T.reshape(-1)
            df0 = (cf0.T @ wr1).T.reshape(-1)
            df00 = (cf0.T @ wr2).T.reshape(-1)
            df1 = (cf1.T @ wr0).T.reshape(-1)
            df11 = (cf2.T @ wr0).T.reshape(-1)
            dfo = cf0.T @ (wf @ rfo0_v)
            dfo0 = cf0.T @ (wf @ rfo1_v)
            dfo1 = cf1.T @ (wf @ rfo0_v)

            if has_core_tail:
                wc = ew[split:].reshape(m_max - m_full, pc)
                wrc0, wrc1, wrc2 = wc @ rc0, wc @ rc1, wc @ rc2
                df = df + (cc0.T @ wrc0).T.reshape(-1)
                df0 = df0 + (cc0.T @ wrc1).T.reshape(-1)
                df00 = df00 + (cc0.T @ wrc2).T.reshape(-1)
                df1 = df1 + (cc1.T @ wrc0).T.reshape(-1)
                df11 = df11 + (cc2.T @ wrc0).T.reshape(-1)
                dfo = dfo + cc0.T @ (wc @ rco0_v)
                dfo0 = dfo0 + cc0.T @ (wc @ rco1_v)
                dfo1 = dfo1 + cc1.T @ (wc @ rco0_v)

            u = ubm + df * pde["inv_s"]
            if np.any(psi_bg + u <= 0.0):
                return float("inf"), False
            dlin = operator.linear_operator_from_raw_jets(
                df, df0, df00, df1, df11, pde
            )
            jrh = lin_bm + dlin + operator.nonlinear_source(u, psi_bg, src_coeff)
            dbc = operator.outer_robin_from_raw_jets(dfo, dfo0, dfo1, rob)
            res = np.concatenate((w_int * jrh, w_bc * (bc_bm + dbc)))
            if not np.all(np.isfinite(res)):
                return float("inf"), False
            return float(np.linalg.norm(res)), True

        return eval_mid_norm

    def eval_mid_norm_generic(w_vec: np.ndarray) -> tuple[float, bool]:
        ew = eps * w_vec
        df, df0, df00, df1, df11 = model.eval_stage_contracted_jets(
            pde["xx0"], pde["xx1"], ew, theta, stage_spec, xp=np
        )
        u = ubm + df * pde["inv_s"]
        if np.any(psi_bg + u <= 0.0):
            return float("inf"), False
        dlin = operator.linear_operator_from_raw_jets(df, df0, df00, df1, df11, pde)
        jrh = lin_bm + dlin + operator.nonlinear_source(u, psi_bg, src_coeff)
        dfo, dfo0, _, dfo1, _ = model.eval_stage_contracted_jets(
            rob["xx0"], rob["xx1"], ew, theta, stage_spec, xp=np
        )
        dbc = operator.outer_robin_from_raw_jets(dfo, dfo0, dfo1, rob)
        res = np.concatenate((w_int * jrh, w_bc * (bc_bm + dbc)))
        if not np.all(np.isfinite(res)):
            return float("inf"), False
        return float(np.linalg.norm(res)), True

    return eval_mid_norm_generic


def _stage_kernel_key(stage_spec: Mapping[str, Any], n_int: int, n_out: int) -> tuple[Any, ...]:
    arch = str(stage_spec["arch"])
    if arch == "tapered_cosine_rf_tanh":
        return (
            arch,
            int(stage_spec["n_core"]),
            int(stage_spec["n_outer"]),
            int(stage_spec["m_full"]),
            int(stage_spec["m_max"]),
            int(n_int),
            int(n_out),
        )
    return (arch, int(stage_spec["width"]), int(n_int), int(n_out))


def _get_stage_kernels(stage_spec: Mapping[str, Any], *, n_int: int, n_out: int):
    """Compile and cache JAX residual, Jacobian, and scalar objective kernels."""

    key = _stage_kernel_key(stage_spec, n_int, n_out)
    cached = _STAGE_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    config.enable_jax_x64()
    import jax
    import jax.numpy as jnp

    spec_frozen = dict(stage_spec)
    n_lin = model.readout_param_size(spec_frozen)

    def full_res(p, ctx):
        (
            xx0_j,
            xx1_j,
            out_xx0_j,
            out_xx1_j,
            lin_base,
            u_base,
            bc_base,
            inv_s,
            k00,
            k0,
            k11,
            k1,
            k_f,
            psi_bg,
            src_coeff,
            w_int,
            rob_c0,
            rob_c1,
            rob_cf,
            w_bc,
            eps_j,
        ) = ctx
        w_vec = p[:n_lin]
        theta = p[n_lin:]
        ew = eps_j * w_vec

        df, df0, df00, df1, df11 = model.eval_stage_contracted_jets(
            xx0_j, xx1_j, ew, theta, spec_frozen, xp=jnp
        )
        u = u_base + df * inv_s
        dlin = k00 * df00 + k0 * df0 + k11 * df11 + k1 * df1 + k_f * df
        jrh = lin_base + dlin + operator.nonlinear_source(u, psi_bg, src_coeff)
        res_i = w_int * jrh

        dfo, dfo0, _, dfo1, _ = model.eval_stage_contracted_jets(
            out_xx0_j, out_xx1_j, ew, theta, spec_frozen, xp=jnp
        )
        dbc = rob_c0 * dfo0 + rob_c1 * dfo1 + rob_cf * dfo
        res_b = w_bc * (bc_base + dbc)

        res = jnp.concatenate((res_i, res_b))
        ok = jnp.all(psi_bg + u > 0.0) & jnp.all(jnp.isfinite(res))
        return res, ok

    def scalar_objective(p, ctx):
        res, ok = full_res(p, ctx)
        return jnp.where(ok, 0.5 * jnp.sum(res * res), jnp.inf)

    kernels = (
        jax.jit(full_res),
        jax.jit(jax.jacfwd(lambda p, ctx: full_res(p, ctx)[0], argnums=0)),
        jax.jit(scalar_objective),
    )
    _STAGE_KERNEL_CACHE[key] = kernels
    return kernels


def _pack_jax_ctx(
    grid: Mapping[str, Any], base_jets: Mapping[str, np.ndarray], *, eps: float
):
    config.enable_jax_x64()
    import jax.numpy as jnp

    pde = grid["pde"]
    rob = grid["rob"]
    return (
        jnp.asarray(pde["xx0"], dtype=jnp.float64),
        jnp.asarray(pde["xx1"], dtype=jnp.float64),
        jnp.asarray(rob["xx0"], dtype=jnp.float64),
        jnp.asarray(rob["xx1"], dtype=jnp.float64),
        jnp.asarray(base_jets["lin_base"], dtype=jnp.float64),
        jnp.asarray(base_jets["u_base"], dtype=jnp.float64),
        jnp.asarray(base_jets["bc_base"], dtype=jnp.float64),
        jnp.asarray(pde["inv_s"], dtype=jnp.float64),
        jnp.asarray(pde["k00"], dtype=jnp.float64),
        jnp.asarray(pde["k0"], dtype=jnp.float64),
        jnp.asarray(pde["k11"], dtype=jnp.float64),
        jnp.asarray(pde["k1"], dtype=jnp.float64),
        jnp.asarray(pde["k_f"], dtype=jnp.float64),
        jnp.asarray(pde["psi_background"], dtype=jnp.float64),
        jnp.asarray(pde["src_coeff"], dtype=jnp.float64),
        jnp.asarray(grid["w_int"], dtype=jnp.float64),
        jnp.asarray(rob["rob_c0"], dtype=jnp.float64),
        jnp.asarray(rob["rob_c1"], dtype=jnp.float64),
        jnp.asarray(rob["rob_cf"], dtype=jnp.float64),
        jnp.asarray(grid["w_bc"], dtype=jnp.float64),
        jnp.asarray(float(eps), dtype=jnp.float64),
    )


def fit_single_stage(
    *,
    stage_index: int,
    base_stages: Sequence[Mapping[str, Any]],
    stage_spec: Mapping[str, Any],
    solver_config: config.SolverConfig,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train one new additive 2D stage on top of frozen ``base_stages``."""

    t_start = perf_counter()
    arch = str(stage_spec["arch"])
    nxx0 = int(stage_spec["Nxx0"])
    nxx1 = int(stage_spec["Nxx1"])
    optimizer = str(stage_spec["optimizer"])
    steps = int(stage_spec["steps"])
    freeze_trunk = bool(stage_spec["freeze_trunk"])
    max_stage_amplitude = float(stage_spec["max_stage_amplitude"])

    geometry = solver_config.geometry
    physics = solver_config.physics
    loss_cfg = solver_config.loss
    collocation = solver_config.collocation
    training = solver_config.training
    anti_alias_guard = bool(training["anti_alias_guard"])
    base_seed = int(training["seed"])

    base_params: dict[str, Any] = {"kind": "multistage", "stages": list(base_stages)}
    eps = _stage_residual_scale(base_params, solver_config)

    xx0_min = float(collocation["xx0_min"])
    xx0_max = float(collocation["xx0_max"])
    xx1_min = float(collocation["xx1_min"])
    xx1_max = float(collocation["xx1_max"])

    xx0_1d = _cell_centers_1d(xx0_min, xx0_max, nxx0)
    xx1_1d = _cell_centers_1d(xx1_min, xx1_max, nxx1)
    grid = _precompute_grid_system(
        xx0_1d,
        xx1_1d,
        xx0_max=xx0_max,
        geometry=geometry,
        physics=physics,
        loss_cfg=loss_cfg,
    )
    base_jets = _base_jets_for_grid(base_params, grid)

    xx0_mid_1d = _midpoint_1d(xx0_1d, xx0_min, xx0_max)
    xx1_mid_1d = _midpoint_1d(xx1_1d, xx1_min, xx1_max)
    grid_mid = _precompute_grid_system(
        xx0_mid_1d,
        xx1_mid_1d,
        xx0_max=xx0_max,
        geometry=geometry,
        physics=physics,
        loss_cfg=loss_cfg,
    )
    base_jets_mid = _base_jets_for_grid(base_params, grid_mid)

    theta = init_stage_trunk(stage_spec, base_seed + 1009 * stage_index)
    n_lin = model.readout_param_size(stage_spec)
    w_vec = np.zeros((n_lin,), dtype=np.float64)

    def _linear_readout_steps(
        w_init: np.ndarray,
        theta_fixed: np.ndarray,
        n_iters: int,
        mid_start_ref: float,
    ) -> tuple[np.ndarray, float, float, int]:
        eval_res, eval_res_and_jac = _build_linear_readout_system(
            theta_fixed, base_jets, grid, stage_spec=stage_spec, eps=eps
        )
        eval_mid_norm = _build_fast_midpoint_evaluator(
            theta_fixed, base_jets_mid, grid_mid, stage_spec=stage_spec, eps=eps
        )
        w_cur = w_init.copy()
        res_cur, jac_cur, ok_cur = eval_res_and_jac(w_cur)
        if not ok_cur:
            return w_cur, float("inf"), float("inf"), 0
        norm_cur = float(np.linalg.norm(res_cur))
        mid_cur, ok_m_cur = eval_mid_norm(w_cur)
        if not ok_m_cur:
            mid_cur = float("inf")
        accepted = 0

        for _ in range(n_iters):
            c_norms = np.linalg.norm(jac_cur, axis=0)
            max_col = float(np.max(c_norms)) if c_norms.size else 1.0
            col_scale = np.maximum(c_norms, max(1.0e-10 * max_col, 1.0e-15))
            j_scaled = jac_cur / col_scale[None, :]
            try:
                if j_scaled.shape[0] >= j_scaled.shape[1]:
                    q_mat, r_mat = np.linalg.qr(j_scaled, mode="reduced")
                    u_r, s_vals, vt_mat = np.linalg.svd(r_mat, full_matrices=False)
                    utr = u_r.T @ (q_mat.T @ res_cur)
                else:
                    u_mat, s_vals, vt_mat = np.linalg.svd(j_scaled, full_matrices=False)
                    utr = u_mat.T @ res_cur
            except np.linalg.LinAlgError:
                break
            smax = float(s_vals[0]) if s_vals.size else 1.0

            best_w = w_cur
            best_norm = norm_cur
            best_mid = mid_cur
            best_score = (
                math.hypot(norm_cur, mid_cur) if anti_alias_guard else norm_cur
            )
            step_improved = False

            for rel_ridge in _RIDGE_LADDER:
                lam = max(rel_ridge * smax, 1.0e-30)
                coeffs = -(s_vals / (s_vals * s_vals + lam * lam)) * utr
                dw = (vt_mat.T @ coeffs) / col_scale
                for alpha in (1.0, 0.5, 0.25):
                    w_try = w_cur + alpha * dw
                    if eps * float(np.max(np.abs(w_try))) > max_stage_amplitude:
                        continue
                    r_try, ok_try = eval_res(w_try)
                    if not ok_try:
                        continue
                    n_try = float(np.linalg.norm(r_try))
                    if n_try >= norm_cur:
                        continue
                    if anti_alias_guard:
                        nm_try, ok_m = eval_mid_norm(w_try)
                        if not ok_m:
                            continue
                        if stage_index > 0 and nm_try > max(
                            1.05 * mid_start_ref, 3.0 * max(n_try, 1.0e-15)
                        ):
                            continue
                        score_try = math.hypot(n_try, nm_try)
                    else:
                        nm_try = n_try
                        score_try = n_try
                    if score_try < best_score:
                        best_w = w_try
                        best_norm = n_try
                        best_mid = nm_try
                        best_score = score_try
                        step_improved = True
                        break

            if not step_improved:
                break
            rel_improv = (norm_cur - best_norm) / max(norm_cur, 1.0e-30)
            w_cur = best_w
            norm_cur = best_norm
            mid_cur = best_mid
            accepted += 1
            if rel_improv < 1.0e-12 or norm_cur <= 1.0e-15:
                break
            res_cur, jac_cur, ok_cur = eval_res_and_jac(w_cur)
            if not ok_cur:
                break

        return w_cur, norm_cur, mid_cur, accepted

    eval_init, _ = _build_linear_readout_system(
        theta, base_jets, grid, stage_spec=stage_spec, eps=eps
    )
    eval_init_mid = _build_fast_midpoint_evaluator(
        theta, base_jets_mid, grid_mid, stage_spec=stage_spec, eps=eps
    )
    r_start, _ = eval_init(w_vec)
    norm_start = float(np.linalg.norm(r_start))
    mid_norm_start, _ = eval_init_mid(w_vec)

    accepted_steps = 0
    stop_reason = "converged"
    norm_cur = norm_start
    mid_cur = mid_norm_start

    if freeze_trunk:
        w_vec, norm_cur, mid_cur, accepted_steps = _linear_readout_steps(
            w_vec, theta, steps, mid_norm_start
        )
        stop_reason = "freeze_trunk_varpro"
    else:
        w_vec, norm_cur, mid_cur, vp_steps = _linear_readout_steps(
            w_vec, theta, min(4, max(steps, 1)), mid_norm_start
        )
        accepted_steps += vp_steps
        full_eval, full_jac, scalar_obj = _get_stage_kernels(
            stage_spec, n_int=nxx0 * nxx1, n_out=nxx1
        )
        ctx = _pack_jax_ctx(grid, base_jets, eps=eps)
        ctx_mid = _pack_jax_ctx(grid_mid, base_jets_mid, eps=eps)
        p_cur = np.concatenate((w_vec, theta)).astype(np.float64, copy=False)
        best_guarded_p = p_cur.copy()
        best_guarded_mid = mid_cur

        if optimizer == "varpro_lm" and steps > 0:
            r_np = np.asarray(full_eval(p_cur, ctx)[0], dtype=np.float64)
            norm_cur = float(np.linalg.norm(r_np))
            lam = float(training["lm_init_damping"])
            stop_reason = "step_limit"
            for step in range(1, steps + 1):
                if norm_cur <= 1.0e-15:
                    stop_reason = "machine_floor"
                    break
                j_np = np.asarray(full_jac(p_cur, ctx), dtype=np.float64)
                if not np.all(np.isfinite(j_np)):
                    stop_reason = "nonfinite_jacobian"
                    break
                col_norm = np.maximum(np.linalg.norm(j_np, axis=0), 1.0e-10)
                j_scaled = j_np / col_norm[None, :]
                gram = j_scaled.T @ j_scaled
                grad = j_scaled.T @ r_np
                if float(np.linalg.norm(grad)) <= 1.0e-18:
                    stop_reason = "zero_gradient"
                    break

                step_accepted = False
                for _ in range(14):
                    mat = gram.copy()
                    mat.flat[:: len(p_cur) + 1] += lam
                    try:
                        ds = np.linalg.solve(mat, -grad)
                    except np.linalg.LinAlgError:
                        lam = min(lam * 10.0, 1.0e10)
                        continue
                    pred_red = float(-grad @ ds - 0.5 * (ds @ (gram @ ds)))
                    cand = p_cur + ds / col_norm
                    if eps * float(np.max(np.abs(cand[:n_lin]))) > max_stage_amplitude:
                        lam = min(lam * 4.0, 1.0e10)
                        continue
                    r_try, ok_try = full_eval(cand, ctx)
                    if bool(ok_try):
                        r_try_np = np.asarray(r_try, dtype=np.float64)
                        n_try = float(np.linalg.norm(r_try_np))
                        if n_try < norm_cur:
                            act_red = 0.5 * (norm_cur * norm_cur - n_try * n_try)
                            gain = act_red / max(pred_red, 1.0e-30)
                            rel_improv = (norm_cur - n_try) / max(norm_cur, 1.0e-30)
                            p_cur = cand
                            r_np = r_try_np
                            norm_cur = n_try
                            accepted_steps += 1
                            step_accepted = True
                            if gain > 0.75:
                                lam = max(lam / 3.0, 1.0e-14)
                            elif gain < 0.25:
                                lam = min(lam * 2.0, 1.0e8)
                            if anti_alias_guard and (step % 5 == 0 or step == steps):
                                rm_s, ok_m_s = full_eval(p_cur, ctx_mid)
                                if bool(ok_m_s):
                                    nm_s = float(
                                        np.linalg.norm(
                                            np.asarray(rm_s, dtype=np.float64)
                                        )
                                    )
                                    mid_cur = nm_s
                                    if nm_s < best_guarded_mid:
                                        best_guarded_mid = nm_s
                                        best_guarded_p = p_cur.copy()
                            if rel_improv < 1.0e-12 and lam <= 1.0e-12:
                                stop_reason = "converged"
                            break
                    lam = min(lam * 4.0, 1.0e10)
                    if lam >= 1.0e10:
                        break
                if not step_accepted:
                    stop_reason = "damping_limit"
                    break
                if stop_reason == "converged":
                    break
            w_vec = p_cur[:n_lin]
            theta = p_cur[n_lin:]

        elif optimizer == "ssbroyden" and steps > 0:
            config.enable_jax_x64()
            import jax.numpy as jnp

            SSBroyden, run_optimization = load_ssbroyden_api()
            best_state = {
                "p": p_cur.copy(),
                "loss": float(scalar_obj(jnp.asarray(p_cur), ctx)),
            }

            def obj_fn(curr_p):
                return scalar_obj(curr_p, ctx)

            def cb(_iteration, curr_p, _state, curr_loss):
                val = float(curr_loss)
                if math.isfinite(val) and val < best_state["loss"]:
                    cand_np = np.asarray(curr_p, dtype=np.float64)
                    if (
                        eps * float(np.max(np.abs(cand_np[:n_lin])))
                        <= max_stage_amplitude
                    ):
                        best_state["loss"] = val
                        best_state["p"] = cand_np.copy()
                return False

            result = run_optimization(
                SSBroyden(
                    rtol=float(training["ssbroyden_rtol"]),
                    atol=float(training["ssbroyden_atol"]),
                ),
                obj_fn,
                jnp.asarray(p_cur, dtype=jnp.float64),
                maxiter=steps,
                callback=cb,
                verbose=False,
            )
            accepted_steps += int(result.num_iters)
            stop_reason = f"ssbroyden:{result.result}"
            p_cur = best_state["p"]
            w_vec = p_cur[:n_lin]
            theta = p_cur[n_lin:]

        w_vec, norm_cur, mid_cur, pol_steps = _linear_readout_steps(
            w_vec, theta, 2, mid_norm_start
        )
        accepted_steps += pol_steps

        if anti_alias_guard and stage_index > 0 and mid_cur > best_guarded_mid:
            p_cur = best_guarded_p
            w_vec = p_cur[:n_lin]
            theta = p_cur[n_lin:]
            r_fin, _ = full_eval(p_cur, ctx)
            norm_cur = float(np.linalg.norm(np.asarray(r_fin, dtype=np.float64)))
            mid_cur = best_guarded_mid
            stop_reason = f"{stop_reason}_reverted_mid_guard"

    stage_accepted = True
    if anti_alias_guard and stage_index > 0 and mid_cur >= mid_norm_start:
        w_vec = np.zeros((n_lin,), dtype=np.float64)
        norm_cur = norm_start
        mid_cur = mid_norm_start
        stage_accepted = False
        stop_reason = f"{stop_reason}_zeroed_no_mid_gain"

    stage_record: dict[str, Any] = {
        "arch": arch,
        "omega": float(stage_spec["omega"]),
        "core_max": float(stage_spec["core_max"]),
        "eps": float(eps),
        "Nxx0": nxx0,
        "Nxx1": nxx1,
        "W": np.asarray(w_vec, dtype=np.float64),
        "theta": np.asarray(theta, dtype=np.float64),
    }
    if arch == "tapered_cosine_rf_tanh":
        stage_record["n_core"] = int(stage_spec["n_core"])
        stage_record["n_outer"] = int(stage_spec["n_outer"])
        stage_record["m_full"] = int(stage_spec["m_full"])
        stage_record["m_max"] = int(stage_spec["m_max"])
        radial_basis = str(stage_spec.get("radial_basis", "legacy"))
        if radial_basis != "legacy":
            stage_record["radial_basis"] = radial_basis
    else:
        stage_record["width"] = int(stage_spec["width"])
        stage_record["omega_ang"] = float(stage_spec["omega_ang"])

    stage_meta: dict[str, Any] = {
        "stage_index": int(stage_index),
        "arch": arch,
        "n_readout": int(n_lin),
        "n_trunk": int(theta.size),
        "omega": float(stage_spec["omega"]),
        "Nxx0": nxx0,
        "Nxx1": nxx1,
        "optimizer": optimizer,
        "freeze_trunk": freeze_trunk,
        "eps": float(eps),
        "norm_start": float(norm_start),
        "norm_final": float(norm_cur),
        "mid_norm_start": float(mid_norm_start),
        "mid_norm_final": float(mid_cur),
        "max_abs_W": float(np.max(np.abs(w_vec))),
        "max_abs_eps_W": float(eps * np.max(np.abs(w_vec))),
        "accepted": bool(stage_accepted),
        "accepted_steps": int(accepted_steps),
        "stop_reason": stop_reason,
        "elapsed_seconds": float(perf_counter() - t_start),
    }
    if arch == "tapered_cosine_rf_tanh":
        stage_meta["n_core"] = int(stage_spec["n_core"])
        stage_meta["n_outer"] = int(stage_spec["n_outer"])
        stage_meta["m_full"] = int(stage_spec["m_full"])
        stage_meta["m_max"] = int(stage_spec["m_max"])
        radial_basis = str(stage_spec.get("radial_basis", "legacy"))
        if radial_basis != "legacy":
            stage_meta["radial_basis"] = radial_basis
    else:
        stage_meta["width"] = int(stage_spec["width"])
        stage_meta["omega_ang"] = float(stage_spec["omega_ang"])
    return stage_record, stage_meta


def make_audit_grid_1d(lo: float, hi: float, count: int = 129) -> np.ndarray:
    """Return Chebyshev-interior off-grid coordinates avoiding cell-center alignment."""

    indices = np.arange(1, count + 1, dtype=np.float64)
    angles = math.pi * (indices - 0.5) / float(count)
    unit = 0.5 * (1.0 - np.cos(angles))
    return (lo + (hi - lo) * unit).astype(np.float64, copy=False)


def _theta_parity_mse_numpy(
    params: Mapping[str, Any],
    xx0: np.ndarray,
    delta: np.ndarray,
    geometry: Mapping[str, Any],
) -> float:
    gkw = {
        "amax": float(geometry["AMAX"]),
        "bscale": float(geometry["bScale"]),
        "sinhwaa": float(geometry["SINHWAA"]),
    }
    lo_in = model.forward_numpy(params, np.column_stack((xx0, delta)), **gkw)[:, 0]
    lo_out = model.forward_numpy(params, np.column_stack((xx0, -delta)), **gkw)[:, 0]
    hi_in = model.forward_numpy(
        params, np.column_stack((xx0, math.pi - delta)), **gkw
    )[:, 0]
    hi_out = model.forward_numpy(
        params, np.column_stack((xx0, math.pi + delta)), **gkw
    )[:, 0]
    return float(0.5 * (np.mean((lo_out - lo_in) ** 2) + np.mean((hi_out - hi_in) ** 2)))


def audit_physics_2d(
    params: Mapping[str, Any],
    solver_config: config.SolverConfig,
    *,
    count: int = 129,
) -> dict[str, Any]:
    """Equation-only off-grid 2D PDE, parity, and outer-Robin physics audit."""

    geometry = solver_config.geometry
    physics = solver_config.physics
    collocation = solver_config.collocation
    x0_a = make_audit_grid_1d(
        float(collocation["xx0_min"]), float(collocation["xx0_max"]), count=count
    )
    x1_a = make_audit_grid_1d(
        float(collocation["xx1_min"]), float(collocation["xx1_max"]), count=count
    )
    g0, g1 = np.meshgrid(x0_a, x1_a, indexing="ij")
    xx0_f = g0.reshape(-1)
    xx1_f = g1.reshape(-1)

    pde = operator.precompute_pde_coefficients(
        xx0_f,
        xx1_f,
        AMAX=float(geometry["AMAX"]),
        bScale=float(geometry["bScale"]),
        SINHWAA=float(geometry["SINHWAA"]),
        physics=physics,
        xp=np,
    )
    f, f0, f00, f1, f11 = model.raw_and_xx_jets(params, xx0_f, xx1_f, xp=np)
    jrh = operator.regularized_residual_from_raw_jets(f, f0, f00, f1, f11, pde)

    r_sph = coordinates.spherical_radius_from_xx(
        xx0_f,
        xx1_f,
        amax=float(geometry["AMAX"]),
        bscale=float(geometry["bScale"]),
        sinhwaa=float(geometry["SINHWAA"]),
        xp=np,
    )
    core_mask = r_sph < 7.5
    mid_mask = (r_sph >= 7.5) & (r_sph < 50.0)
    far_50_mask = r_sph >= 50.0
    far_mask = ~core_mask
    op_scale = (
        np.abs(pde["k00"]) + np.abs(pde["k11"]) + np.abs(pde["k_f"]) + 1.0e-15
    )
    norm_res = np.abs(jrh) / op_scale

    out_xx0 = np.full_like(x1_a, float(collocation["xx0_max"]), dtype=np.float64)
    rob = operator.precompute_outer_robin_coefficients(
        out_xx0,
        x1_a,
        AMAX=float(geometry["AMAX"]),
        bScale=float(geometry["bScale"]),
        SINHWAA=float(geometry["SINHWAA"]),
        xp=np,
    )
    fo, fo0, _, fo1, _ = model.raw_and_xx_jets(params, out_xx0, x1_a, xp=np)
    rob_res = operator.outer_robin_from_raw_jets(fo, fo0, fo1, rob)

    parity_xx0, parity_delta = coordinates.theta_inner_parity_samples(
        Nxx0=min(count, 64),
        Ndelta=min(count, 64),
        xx0_min=float(collocation["xx0_min"]),
        xx0_max=float(collocation["xx0_max"]),
        delta_min=0.0,
        delta_max=float(collocation["xx1_parity_delta_max"]),
        xp=np,
    )
    parity_mse = _theta_parity_mse_numpy(params, parity_xx0, parity_delta, geometry)

    return {
        "grid_shape": [int(count), int(count)],
        "n_points": int(xx0_f.size),
        "rms_JR_H": float(np.sqrt(np.mean(jrh * jrh))),
        "max_abs_JR_H": float(np.max(np.abs(jrh))),
        "core_r_lt_7p5_rms_JR_H": (
            float(np.sqrt(np.mean(jrh[core_mask] ** 2)))
            if np.any(core_mask)
            else 0.0
        ),
        "core_r_lt_7p5_max_abs_JR_H": (
            float(np.max(np.abs(jrh[core_mask]))) if np.any(core_mask) else 0.0
        ),
        "mid_r_7p5_to_50_rms_JR_H": (
            float(np.sqrt(np.mean(jrh[mid_mask] ** 2))) if np.any(mid_mask) else 0.0
        ),
        "far_r_ge_50_rms_JR_H": (
            float(np.sqrt(np.mean(jrh[far_50_mask] ** 2)))
            if np.any(far_50_mask)
            else 0.0
        ),
        "far_r_ge_7p5_rms_JR_H": (
            float(np.sqrt(np.mean(jrh[far_mask] ** 2))) if np.any(far_mask) else 0.0
        ),
        "rms_operator_normalized_JR_H": float(np.sqrt(np.mean(norm_res * norm_res))),
        "core_r_lt_7p5_rms_operator_normalized_JR_H": (
            float(np.sqrt(np.mean(norm_res[core_mask] ** 2)))
            if np.any(core_mask)
            else 0.0
        ),
        "theta_inner_parity_loss": float(parity_mse),
        "outer_robin_rms": float(np.sqrt(np.mean(rob_res * rob_res))),
        "outer_robin_max_abs": float(np.max(np.abs(rob_res))),
    }


def blind_self_convergence_2d(
    prev_params: Mapping[str, Any] | None,
    curr_params: Mapping[str, Any],
    solver_config: config.SolverConfig,
    *,
    nxx0: int = 256,
    nxx1: int = 128,
) -> dict[str, float]:
    """Equation-only stage-to-stage volume-weighted L2 self-convergence certificate."""

    geometry = solver_config.geometry
    collocation = solver_config.collocation
    x0_lo = float(collocation["xx0_min"])
    x0_hi = float(collocation["xx0_max"])
    x1_lo = float(collocation["xx1_min"])
    x1_hi = float(collocation["xx1_max"])
    x0_1d = make_audit_grid_1d(x0_lo, x0_hi, count=nxx0)
    x1_1d = make_audit_grid_1d(x1_lo, x1_hi, count=nxx1)
    g0, g1 = np.meshgrid(x0_1d, x1_1d, indexing="ij")
    xx0_f = g0.reshape(-1)
    xx1_f = g1.reshape(-1)
    native = np.column_stack((xx0_f, xx1_f))

    gkw = {
        "amax": float(geometry["AMAX"]),
        "bscale": float(geometry["bScale"]),
        "sinhwaa": float(geometry["SINHWAA"]),
    }
    u_curr = model.forward_numpy(curr_params, native, **gkw)[:, 0]
    if prev_params is None or (
        model.is_multistage_params(prev_params) and not prev_params["stages"]
    ):
        u_prev = np.zeros_like(u_curr)
    else:
        u_prev = model.forward_numpy(prev_params, native, **gkw)[:, 0]

    vol_j = coordinates.volume_element_from_xx(xx0_f, xx1_f, **gkw, xp=np)
    weights = vol_j * ((x0_hi - x0_lo) / float(nxx0)) * ((x1_hi - x1_lo) / float(nxx1))
    r_sph = coordinates.spherical_radius_from_xx(xx0_f, xx1_f, **gkw, xp=np)
    diff = u_curr - u_prev

    def _region_metrics(mask: np.ndarray) -> tuple[float, float]:
        if not np.any(mask):
            return 0.0, 0.0
        w_m = weights[mask]
        d_m = diff[mask]
        u_m = u_curr[mask]
        num = float(np.sum(w_m * (d_m * d_m)))
        den = float(np.sum(w_m * (u_m * u_m)))
        rel = math.sqrt(num / max(den, 1.0e-30))
        return rel, float(np.max(np.abs(d_m)))

    all_mask = np.ones_like(r_sph, dtype=bool)
    rel_7p5, max_7p5 = _region_metrics(r_sph < 7.5)
    rel_50, max_50 = _region_metrics(r_sph < 50.0)
    rel_all, max_all = _region_metrics(all_mask)
    return {
        "rel_l2_r_lt_7p5": rel_7p5,
        "max_abs_r_lt_7p5": max_7p5,
        "rel_l2_r_lt_50": rel_50,
        "max_abs_r_lt_50": max_50,
        "rel_l2_full": rel_all,
        "max_abs_full": max_all,
    }


def _standard_loss_diagnostics(
    params: Mapping[str, Any], solver_config: config.SolverConfig
) -> tuple[float, dict[str, float]]:
    """Evaluate canonical unweighted MSE loss terms on the configured collocation grid."""

    collocation = solver_config.collocation
    geometry = solver_config.geometry
    loss_cfg = solver_config.loss
    nxx0 = int(collocation["Nxx0"])
    nxx1 = int(collocation["Nxx1"])

    xx0, xx1 = coordinates.native_collocation_grid(
        Nxx0=nxx0,
        Nxx1=nxx1,
        xx0_min=float(collocation["xx0_min"]),
        xx0_max=float(collocation["xx0_max"]),
        xx1_min=float(collocation["xx1_min"]),
        xx1_max=float(collocation["xx1_max"]),
        xp=np,
    )
    pde = operator.precompute_pde_coefficients(
        xx0,
        xx1,
        AMAX=float(geometry["AMAX"]),
        bScale=float(geometry["bScale"]),
        SINHWAA=float(geometry["SINHWAA"]),
        physics=solver_config.physics,
        xp=np,
    )
    f, f0, f00, f1, f11 = model.raw_and_xx_jets(params, xx0, xx1, xp=np)
    jrh = operator.regularized_residual_from_raw_jets(f, f0, f00, f1, f11, pde)
    residual_mse = float(np.mean(jrh * jrh))

    parity_xx0, parity_delta = coordinates.theta_inner_parity_samples(
        Nxx0=nxx0,
        Ndelta=nxx1,
        xx0_min=float(collocation["xx0_min"]),
        xx0_max=float(collocation["xx0_max"]),
        delta_min=0.0,
        delta_max=float(collocation["xx1_parity_delta_max"]),
        xp=np,
    )
    parity_mse = _theta_parity_mse_numpy(params, parity_xx0, parity_delta, geometry)

    out_xx0, out_xx1 = coordinates.outer_robin_boundary_samples(
        Nxx1=nxx1,
        xx0_value=float(collocation["xx0_max"]),
        xx1_min=float(collocation["xx1_min"]),
        xx1_max=float(collocation["xx1_max"]),
        xp=np,
    )
    rob = operator.precompute_outer_robin_coefficients(
        out_xx0,
        out_xx1,
        AMAX=float(geometry["AMAX"]),
        bScale=float(geometry["bScale"]),
        SINHWAA=float(geometry["SINHWAA"]),
        xp=np,
    )
    fo, fo0, _, fo1, _ = model.raw_and_xx_jets(params, out_xx0, out_xx1, xp=np)
    rob_res = operator.outer_robin_from_raw_jets(fo, fo0, fo1, rob)
    outer_mse = float(np.mean(rob_res * rob_res))

    total = (
        float(loss_cfg["interior_weight"]) * residual_mse
        + float(loss_cfg["theta_parity_weight"]) * parity_mse
        + float(loss_cfg["outer_robin_weight"]) * outer_mse
    )
    return float(total), {
        "residual_loss": residual_mse,
        "theta_inner_parity_loss": parity_mse,
        "outer_robin_boundary_loss": outer_mse,
    }


def _stage_label(spec: Mapping[str, Any]) -> str:
    arch = str(spec["arch"])
    if arch == "tapered_cosine_rf_tanh":
        return (
            f"{arch} n={spec['n_core']}+{spec['n_outer']} "
            f"m=0..{spec['m_full']}/{spec['m_max']} "
            f"omega={spec['omega']:g} {spec['Nxx0']}x{spec['Nxx1']}"
        )
    return (
        f"{arch} w={spec['width']} omega={spec['omega']:g}/{spec['omega_ang']:g} "
        f"{spec['Nxx0']}x{spec['Nxx1']}"
    )


def run_multistage_training(
    solver_config: config.SolverConfig,
    output_dir: str | Path,
    *,
    resume_checkpoint: str | Path | None = None,
) -> Path:
    """Train a sequential multi-stage 2D PINN and save versioned atomic NPZ checkpoints."""

    t_all = perf_counter()
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)

    parent_hash: str | None = None
    stages: list[dict[str, Any]] = []
    stage_summaries: list[dict[str, Any]] = []
    if resume_checkpoint is not None:
        loaded_params, loaded_metadata = checkpoint.load_checkpoint(resume_checkpoint)
        checkpoint.validate_resume(loaded_metadata, solver_config)
        stages = [
            {
                **stage,
                "W": np.asarray(stage["W"], dtype=np.float64),
                "theta": np.asarray(stage["theta"], dtype=np.float64),
            }
            for stage in loaded_params["stages"]
        ]
        parent_hash = checkpoint.sha256_file(resume_checkpoint)
        loaded_diag = loaded_metadata.get("diagnostics", {})
        if isinstance(loaded_diag, Mapping) and isinstance(
            loaded_diag.get("stages"), list
        ):
            stage_summaries = list(loaded_diag["stages"])
        print(
            f"Continuing 2D multistage run from {resume_checkpoint} "
            f"({len(stages)} frozen stage(s), sha256={parent_hash})",
            flush=True,
        )

    stage_specs = solver_config.architecture["stages"]
    total_stages = len(stage_specs)
    save_stages = bool(solver_config.training["save_stage_checkpoints"])
    start_index = len(stages)

    last_self_conv: dict[str, float] | None = None
    for stage_index in range(start_index, total_stages):
        spec = stage_specs[stage_index]
        prev_params = {"kind": "multistage", "stages": list(stages)}
        stage_record, stage_meta = fit_single_stage(
            stage_index=stage_index,
            base_stages=stages,
            stage_spec=spec,
            solver_config=solver_config,
        )
        stages.append(stage_record)
        current_params = {"kind": "multistage", "stages": stages}
        offgrid = audit_physics_2d(current_params, solver_config)
        self_conv = blind_self_convergence_2d(prev_params, current_params, solver_config)
        last_self_conv = self_conv
        stage_meta["offgrid_rms_JR_H"] = offgrid["rms_JR_H"]
        stage_meta["offgrid_core_rms_JR_H"] = offgrid["core_r_lt_7p5_rms_JR_H"]
        stage_meta["blind_self_rel_l2_r_lt_7p5"] = self_conv["rel_l2_r_lt_7p5"]
        stage_meta["blind_self_rel_l2_r_lt_50"] = self_conv["rel_l2_r_lt_50"]
        stage_summaries.append(stage_meta)

        print(
            f"Stage {stage_index + 1}/{total_stages} ({_stage_label(spec)}) | "
            f"eps={stage_meta['eps']:.3e} | "
            f"weighted_norm={stage_meta['norm_start']:.3e}->{stage_meta['norm_final']:.3e} | "
            f"offgrid_JR_H={offgrid['rms_JR_H']:.3e} (r<7.5: {offgrid['core_r_lt_7p5_rms_JR_H']:.3e}) | "
            f"self_dL2(r<7.5)={self_conv['rel_l2_r_lt_7p5']:.3e} | "
            f"elapsed={stage_meta['elapsed_seconds']:.2f}s ({stage_meta['stop_reason']})",
            flush=True,
        )

        if save_stages:
            total_loss, components = _standard_loss_diagnostics(
                current_params, solver_config
            )
            stage_metadata = checkpoint.build_metadata(
                solver_config,
                stage=f"stage_{stage_index:02d}",
                step=stage_index + 1,
                parent_checkpoint_sha256=parent_hash,
                accepted_stages=stages,
                diagnostics={
                    "total_loss": total_loss,
                    "components": components,
                    "offgrid_audit": offgrid,
                    "blind_self_convergence": self_conv,
                    "stages": stage_summaries,
                },
            )
            checkpoint.save_checkpoint(
                destination / f"checkpoint_stage_{stage_index:02d}.npz",
                current_params,
                stage_metadata,
            )

    final_params = {"kind": "multistage", "stages": stages}
    total_loss, components = _standard_loss_diagnostics(final_params, solver_config)
    final_offgrid = audit_physics_2d(final_params, solver_config)
    if last_self_conv is None:
        prev_for_final = (
            {"kind": "multistage", "stages": stages[:-1]} if len(stages) > 1 else None
        )
        last_self_conv = blind_self_convergence_2d(
            prev_for_final, final_params, solver_config
        )
    total_elapsed = float(perf_counter() - t_all)
    final_metadata = checkpoint.build_metadata(
        solver_config,
        stage="complete",
        step=len(stages),
        parent_checkpoint_sha256=parent_hash,
        accepted_stages=stages,
        diagnostics={
            "total_loss": total_loss,
            "components": components,
            "offgrid_audit": final_offgrid,
            "blind_self_convergence": last_self_conv,
            "stages": stage_summaries,
            "total_elapsed_seconds": total_elapsed,
        },
    )
    final_path = destination / "checkpoint_final.npz"
    checkpoint.save_checkpoint(final_path, final_params, final_metadata)
    print(
        f"Multistage 2D training complete ({len(stages)} stages in {total_elapsed:.2f}s) | "
        f"loss={total_loss:.6e} | offgrid_JR_H={final_offgrid['rms_JR_H']:.3e} | "
        f"theta_parity={final_offgrid['theta_inner_parity_loss']:.3e} | "
        f"Saved {final_path}",
        flush=True,
    )
    return final_path
