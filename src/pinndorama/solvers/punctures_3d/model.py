"""Float64 native-coordinate single-stage MLP and multi-stage 3D SinhSymTP models."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from . import config, coordinates, operator

Params = list[dict[str, Any]] | dict[str, Any]


def is_multistage_params(params: Any) -> bool:
    """Return whether ``params`` represents a sequential 3D multi-stage cascade."""

    return isinstance(params, Mapping) and params.get("kind") == "multistage"


def azimuthal_mode_layout(
    stage_spec: Mapping[str, Any],
) -> list[tuple[int, str, int, int, int, int]]:
    """Return deterministic ``(m, trig, k_full_m, k_max_m, n_rad_full_m, n_rad_core_m)`` layout."""

    n_core = int(stage_spec["n_core"])
    n_outer = int(stage_spec["n_outer"])
    m_phi_max = int(stage_spec["m_phi_max"])
    k_full = int(stage_spec["k_full"])
    k_max = int(stage_spec["k_max"])
    if n_core < 1 or n_outer < 0 or m_phi_max < 0 or k_full < 0 or k_max < k_full:
        raise ValueError("invalid azimuthal_fourier_rf_tanh stage dimensions")

    n_rad_all = 1 + n_core + n_outer
    n_rad_core = 1 + n_core

    layout: list[tuple[int, str, int, int, int, int]] = []
    for m in range(0, m_phi_max + 1):
        if m == 0:
            layout.append((0, "cos", k_full, k_max, n_rad_all, n_rad_core))
        elif m <= 2:
            kf_m = max(2, k_full - 2 * m) if k_full >= 4 else k_full
            kf_m = min(kf_m, k_max)
            km_m = max(kf_m, k_max - 2 * m)
            layout.append((m, "cos", kf_m, km_m, n_rad_all, n_rad_core))
            layout.append((m, "sin", kf_m, km_m, n_rad_all, n_rad_core))
        elif m <= 4:
            kf_m = min(k_max, max(2 if k_full >= 2 else 0, (3 * k_full) // 4))
            km_m = max(kf_m, (4 * k_max) // 5)
            layout.append((m, "cos", kf_m, km_m, n_rad_all, n_rad_core))
            layout.append((m, "sin", kf_m, km_m, n_rad_all, n_rad_core))
        else:
            kf_m = min(k_max, max(2 if k_full >= 2 else 0, k_full // 2))
            km_m = max(kf_m, k_max // 2)
            layout.append((m, "cos", kf_m, km_m, n_rad_core, n_rad_core))
            layout.append((m, "sin", kf_m, km_m, n_rad_core, n_rad_core))
    return layout


def channel_param_size(
    k_full_m: int, k_max_m: int, n_rad_full_m: int, n_rad_core_m: int
) -> int:
    """Return readout weight count for one ``(m, trig)`` channel."""

    return (k_full_m + 1) * n_rad_full_m + (k_max_m - k_full_m) * n_rad_core_m


def stage_channel_slices(
    stage_spec: Mapping[str, Any],
) -> list[tuple[int, str, int, int, int, int, int, int]]:
    """Return ``(m, trig, kf, km, n_rf, n_rc, start, stop)`` slices into flat ``W``."""

    entries: list[tuple[int, str, int, int, int, int, int, int]] = []
    offset = 0
    for m, trig, kf_m, km_m, n_rf, n_rc in azimuthal_mode_layout(stage_spec):
        size = channel_param_size(kf_m, km_m, n_rf, n_rc)
        entries.append((m, trig, kf_m, km_m, n_rf, n_rc, offset, offset + size))
        offset += size
    return entries


def rf3d_mode_assignments(width: int, m_phi_max: int) -> tuple[np.ndarray, np.ndarray]:
    """Return deterministic ``(m_idx, is_sin)`` assignments for ``rf_tanh_3d`` neurons."""

    n_channels = 2 * int(m_phi_max) + 1
    slots = np.arange(int(width), dtype=np.int64) % n_channels
    m_idx = (slots + 1) // 2
    is_sin = (slots > 0) & ((slots % 2) == 0)
    return m_idx, is_sin


def readout_param_size(stage_spec: Mapping[str, Any]) -> int:
    """Return linear readout weight count ``len(W)`` for one 3D stage."""

    arch = str(stage_spec["arch"])
    if arch == "azimuthal_fourier_rf_tanh":
        slices = stage_channel_slices(stage_spec)
        return slices[-1][7] if slices else 0
    if arch == "rf_tanh_3d":
        width = int(stage_spec["width"])
        if width < 1:
            raise ValueError("rf_tanh_3d width must be positive")
        return width + 1
    raise ValueError(f"unsupported 3D stage architecture: {arch!r}")


def trunk_param_size(stage_spec: Mapping[str, Any]) -> int:
    """Return flat float64 trunk parameter count ``len(theta)`` for one 3D stage."""

    arch = str(stage_spec["arch"])
    if arch == "azimuthal_fourier_rf_tanh":
        n_core = int(stage_spec["n_core"])
        n_outer = int(stage_spec["n_outer"])
        if n_core < 1 or n_outer < 0:
            raise ValueError("invalid azimuthal_fourier_rf_tanh radial counts")
        return 2 * (n_core + n_outer)
    if arch == "rf_tanh_3d":
        width = int(stage_spec["width"])
        if width < 1:
            raise ValueError("rf_tanh_3d width must be positive")
        return 3 * width
    raise ValueError(f"unsupported 3D stage architecture: {arch!r}")


def _radial_even_basis(xx0: Any, w_rad: Any, b_rad: Any, *, xp=np) -> Any:
    """Return ``xx0``-even radial features ``[1, 0.5*(tanh(wx+b)+tanh(-wx+b))]``."""

    n_pts = xx0.shape[0]
    w_col = w_rad[:, None]
    b_col = b_rad[:, None]
    x_row = xx0[None, :]
    r_val = 0.5 * (
        xp.tanh(w_col * x_row + b_col) + xp.tanh(-w_col * x_row + b_col)
    )
    ones = xp.ones((1, n_pts), dtype=xp.float64)
    return xp.vstack((ones, r_val))


def _radial_even_basis_and_jets(
    xx0: Any, w_rad: Any, b_rad: Any, *, xp=np
) -> tuple[Any, Any, Any]:
    """Return ``xx0``-even radial basis and exact first/second ``xx0`` derivatives."""

    n_pts = xx0.shape[0]
    w_col = w_rad[:, None]
    b_col = b_rad[:, None]
    x_row = xx0[None, :]
    hp = xp.tanh(w_col * x_row + b_col)
    hm = xp.tanh(-w_col * x_row + b_col)
    sp = 1.0 - hp * hp
    sm = 1.0 - hm * hm
    r_val = 0.5 * (hp + hm)
    r_d0 = 0.5 * w_col * (sp - sm)
    r_d00 = -(w_col * w_col) * (hp * sp + hm * sm)
    ones = xp.ones((1, n_pts), dtype=xp.float64)
    zeros = xp.zeros((1, n_pts), dtype=xp.float64)
    return (
        xp.vstack((ones, r_val)),
        xp.vstack((zeros, r_d0)),
        xp.vstack((zeros, r_d00)),
    )


def eval_stage_contracted(
    xx0: Any,
    xx1: Any,
    xx2: Any,
    weights: Any,
    theta: Any,
    stage_spec: Mapping[str, Any],
    geometry: config.Geometry,
    *,
    xp=np,
) -> Any:
    """Evaluate one 3D multi-stage basis contraction on scattered points ``(N,)``."""

    x0 = xp.asarray(xx0, dtype=xp.float64).reshape(-1)
    x1 = xp.asarray(xx1, dtype=xp.float64).reshape(-1)
    x2 = xp.asarray(xx2, dtype=xp.float64).reshape(-1)
    w_arr = xp.asarray(weights, dtype=xp.float64).reshape(-1)
    theta_arr = xp.asarray(theta, dtype=xp.float64).reshape(-1)
    arch = str(stage_spec["arch"])

    aa = coordinates.aa_from_xx0(x0, geometry, xp=xp)
    ra = xp.sqrt(aa * aa + float(geometry.bScale) ** 2)
    rho_cos = (aa / ra) * xp.sin(x1)

    if arch == "azimuthal_fourier_rf_tanh":
        n_core = int(stage_spec["n_core"])
        n_outer = int(stage_spec["n_outer"])
        k_max = int(stage_spec["k_max"])
        m_phi_max = int(stage_spec["m_phi_max"])
        n_rad = n_core + n_outer
        w_rad = theta_arr[:n_rad]
        b_rad = theta_arr[n_rad : 2 * n_rad]
        rf0 = _radial_even_basis(x0, w_rad, b_rad, xp=xp)
        ks_all = xp.arange(0, k_max + 1, dtype=xp.float64)[:, None]
        cos_k = xp.cos(ks_all * x1[None, :])

        gamma_pows = (xp.ones_like(rho_cos), rho_cos, rho_cos * rho_cos)

        total = xp.zeros(x0.shape, dtype=xp.float64)
        for m, trig, kf_m, km_m, n_rf, n_rc, start, stop in stage_channel_slices(
            stage_spec
        ):
            w_ch = w_arr[start:stop]
            split = (kf_m + 1) * n_rf
            wf = w_ch[:split].reshape(kf_m + 1, n_rf)
            ch_val = xp.sum(cos_k[: kf_m + 1] * (wf @ rf0[:n_rf]), axis=0)
            if km_m > kf_m:
                wc = w_ch[split:].reshape(km_m - kf_m, n_rc)
                ch_val = ch_val + xp.sum(
                    cos_k[kf_m + 1 : km_m + 1] * (wc @ rf0[:n_rc]), axis=0
                )
            if m == 0:
                total = total + ch_val
            else:
                p = operator.parity_power(m)
                az = xp.cos(float(m) * x2) if trig == "cos" else xp.sin(float(m) * x2)
                total = total + (gamma_pows[p] * ch_val) * az
        return total

    if arch == "rf_tanh_3d":
        width = int(stage_spec["width"])
        m_phi_max = int(stage_spec["m_phi_max"])
        w0 = theta_arr[:width][:, None]
        w1 = theta_arr[width : 2 * width][:, None]
        b = theta_arr[2 * width : 3 * width][:, None]
        mu = xp.cos(x1)[None, :]
        mu_part = w1 * mu + b
        val = 0.5 * (
            xp.tanh(w0 * x0[None, :] + mu_part) + xp.tanh(-w0 * x0[None, :] + mu_part)
        )
        m_idx, is_sin = rf3d_mode_assignments(width, m_phi_max)
        p_idx = np.asarray(
            [operator.parity_power(int(m_v)) for m_v in m_idx], dtype=np.float64
        )
        m_float = xp.asarray(m_idx, dtype=xp.float64)[:, None]
        p_float = xp.asarray(p_idx, dtype=xp.float64)[:, None]
        is_sin_arr = xp.asarray(is_sin)[:, None]
        gamma_mat = xp.power(rho_cos[None, :], p_float)
        ang_mat = xp.where(
            is_sin_arr, xp.sin(m_float * x2[None, :]), xp.cos(m_float * x2[None, :])
        )
        return w_arr[0] + w_arr[1:] @ (val * gamma_mat * ang_mat)

    raise ValueError(f"unsupported 3D stage architecture: {arch!r}")


def eval_stage_dphi_numpy(
    xx0: np.ndarray,
    xx1: np.ndarray,
    xx2: np.ndarray,
    weights: np.ndarray,
    theta: np.ndarray,
    stage_spec: Mapping[str, Any],
    geometry: config.Geometry,
) -> np.ndarray:
    """Evaluate exact ``d/d(xx2)`` of one 3D stage raw field on scattered points."""

    x0 = np.asarray(xx0, dtype=np.float64).reshape(-1)
    x1 = np.asarray(xx1, dtype=np.float64).reshape(-1)
    x2 = np.asarray(xx2, dtype=np.float64).reshape(-1)
    w_arr = np.asarray(weights, dtype=np.float64).reshape(-1)
    theta_arr = np.asarray(theta, dtype=np.float64).reshape(-1)
    arch = str(stage_spec["arch"])

    aa = coordinates.aa_from_xx0(x0, geometry, xp=np)
    ra = np.sqrt(aa * aa + float(geometry.bScale) ** 2)
    rho_cos = (aa / ra) * np.sin(x1)

    if arch == "azimuthal_fourier_rf_tanh":
        n_core = int(stage_spec["n_core"])
        n_outer = int(stage_spec["n_outer"])
        k_max = int(stage_spec["k_max"])
        m_phi_max = int(stage_spec["m_phi_max"])
        n_rad = n_core + n_outer
        rf0 = _radial_even_basis(x0, theta_arr[:n_rad], theta_arr[n_rad : 2 * n_rad], xp=np)
        ks_all = np.arange(0, k_max + 1, dtype=np.float64)[:, None]
        cos_k = np.cos(ks_all * x1[None, :])

        gamma_pows = (np.ones_like(rho_cos), rho_cos, rho_cos * rho_cos)

        total = np.zeros(x0.shape, dtype=np.float64)
        for m, trig, kf_m, km_m, n_rf, n_rc, start, stop in stage_channel_slices(
            stage_spec
        ):
            if m == 0:
                continue
            w_ch = w_arr[start:stop]
            if not np.any(w_ch != 0.0):
                continue
            split = (kf_m + 1) * n_rf
            wf = w_ch[:split].reshape(kf_m + 1, n_rf)
            ch_val = np.sum(cos_k[: kf_m + 1] * (wf @ rf0[:n_rf]), axis=0)
            if km_m > kf_m:
                wc = w_ch[split:].reshape(km_m - kf_m, n_rc)
                ch_val = ch_val + np.sum(
                    cos_k[kf_m + 1 : km_m + 1] * (wc @ rf0[:n_rc]), axis=0
                )
            p = operator.parity_power(m)
            d_az = (
                -float(m) * np.sin(float(m) * x2)
                if trig == "cos"
                else float(m) * np.cos(float(m) * x2)
            )
            total = total + (gamma_pows[p] * ch_val) * d_az
        return total

    if arch == "rf_tanh_3d":
        width = int(stage_spec["width"])
        m_phi_max = int(stage_spec["m_phi_max"])
        w0 = theta_arr[:width][:, None]
        w1 = theta_arr[width : 2 * width][:, None]
        b = theta_arr[2 * width : 3 * width][:, None]
        mu_part = w1 * np.cos(x1)[None, :] + b
        val = 0.5 * (
            np.tanh(w0 * x0[None, :] + mu_part) + np.tanh(-w0 * x0[None, :] + mu_part)
        )
        m_idx, is_sin = rf3d_mode_assignments(width, m_phi_max)
        p_idx = np.asarray(
            [operator.parity_power(int(m_v)) for m_v in m_idx], dtype=np.float64
        )
        m_float = m_idx.astype(np.float64)[:, None]
        gamma_mat = np.power(rho_cos[None, :], p_idx[:, None])
        d_ang = np.where(
            is_sin[:, None],
            m_float * np.cos(m_float * x2[None, :]),
            -m_float * np.sin(m_float * x2[None, :]),
        )
        return w_arr[1:] @ (val * gamma_mat * d_ang)

    raise ValueError(f"unsupported 3D stage architecture: {arch!r}")


def eval_rf3d_basis_pde_and_robin(
    xx0: Any,
    xx1: Any,
    xx2: Any,
    theta: Any,
    stage_spec: Mapping[str, Any],
    ops: Mapping[str, Any],
    *,
    is_robin: bool = False,
    xp=np,
) -> tuple[Any, Any]:
    """Evaluate division-free ``rf_tanh_3d`` basis value and PDE/Robin operator rows.

    Returns ``(f_basis, op_basis)`` each of shape ``(width + 1, N)`` where row 0 is
    the constant ``m = 0`` mode and rows ``1..width`` are the axis-regularized ridge
    features carrying ``gamma_{m_j}(xx0, xx1) * {cos, sin}(m_j xx2)``.
    """

    x0 = xp.asarray(xx0, dtype=xp.float64).reshape(-1)
    x1 = xp.asarray(xx1, dtype=xp.float64).reshape(-1)
    x2 = xp.asarray(xx2, dtype=xp.float64).reshape(-1)
    theta_arr = xp.asarray(theta, dtype=xp.float64).reshape(-1)
    width = int(stage_spec["width"])
    m_phi_max = int(stage_spec["m_phi_max"])
    n_pts = x0.shape[0]

    w0 = theta_arr[:width][:, None]
    w1 = theta_arr[width : 2 * width][:, None]
    b = theta_arr[2 * width : 3 * width][:, None]
    mu = xp.cos(x1)[None, :]
    s1 = xp.sin(x1)[None, :]
    mu_part = w1 * mu + b
    hp = xp.tanh(w0 * x0[None, :] + mu_part)
    hm = xp.tanh(-w0 * x0[None, :] + mu_part)
    sp = 1.0 - hp * hp
    sm = 1.0 - hm * hm

    h_val = 0.5 * (hp + hm)
    h_d0 = 0.5 * w0 * (sp - sm)
    h_d00 = -(w0 * w0) * (hp * sp + hm * sm)
    d_mu = 0.5 * w1 * (sp + sm)
    d2_mu = -(w1 * w1) * (hp * sp + hm * sm)
    h_d1 = d_mu * (-s1)
    h_d11 = d2_mu * (s1 * s1) + d_mu * (-mu)

    m_idx, is_sin = rf3d_mode_assignments(width, m_phi_max)
    p_idx = np.asarray([operator.parity_power(int(m_v)) for m_v in m_idx], dtype=np.int64)
    p_idx_xp = xp.asarray(p_idx, dtype=xp.int64)
    m_float = xp.asarray(m_idx, dtype=xp.float64)[:, None]
    is_sin_xp = xp.asarray(is_sin)[:, None]
    ang = xp.where(
        is_sin_xp, xp.sin(m_float * x2[None, :]), xp.cos(m_float * x2[None, :])
    )

    ones_row = xp.ones((1, n_pts), dtype=xp.float64)

    if not is_robin:
        g_list, g0_list, g00_list, g1_list, g11_list, gp1_list = [], [], [], [], [], []
        for p in (0, 1, 2):
            gp, g0p, g00p, g1p, g11p, _ = operator.gamma_m_and_jets(p, ops, xp=xp)
            g_list.append(gp)
            g0_list.append(g0p)
            g00_list.append(g00p)
            g1_list.append(g1p)
            g11_list.append(g11p)
            if p == 0:
                gp1_list.append(xp.zeros_like(ops["eta"]))
            elif p == 1:
                gp1_list.append(xp.ones_like(ops["eta"]))
            else:
                gp1_list.append(ops["eta"] * ops["sin1"])
        g_tab = xp.stack(g_list, axis=0)[p_idx_xp]
        g0_tab = xp.stack(g0_list, axis=0)[p_idx_xp]
        g00_tab = xp.stack(g00_list, axis=0)[p_idx_xp]
        g1_tab = xp.stack(g1_list, axis=0)[p_idx_xp]
        g11_tab = xp.stack(g11_list, axis=0)[p_idx_xp]
        az_tab = -(m_float * m_float) * ops["c22_reg"][None, :] * xp.stack(gp1_list, axis=0)[p_idx_xp]

        f_m = g_tab * h_val
        f0_m = g0_tab * h_val + g_tab * h_d0
        f00_m = g00_tab * h_val + 2.0 * g0_tab * h_d0 + g_tab * h_d00
        f1_m = g1_tab * h_val + g_tab * h_d1
        f11_m = g11_tab * h_val + 2.0 * g1_tab * h_d1 + g_tab * h_d11

        lin_m = (
            ops["k00"][None, :] * f00_m
            + ops["k0"][None, :] * f0_m
            + ops["k11"][None, :] * f11_m
            + ops["k1"][None, :] * f1_m
            + ops["k_f"][None, :] * f_m
            + az_tab * h_val
        )
        f_basis = xp.vstack((ones_row, f_m * ang))
        op_basis = xp.vstack((ops["k_f"][None, :], lin_m * ang))
        return f_basis, op_basis

    eo = ops["eta"]
    eod0 = ops["eta_d0"]
    so1 = ops["sin1"]
    co1 = ops["cos1"]
    go_list, go0_list, go1_list = [], [], []
    for p in (0, 1, 2):
        if p == 0:
            go_list.append(xp.ones_like(eo))
            go0_list.append(xp.zeros_like(eo))
            go1_list.append(xp.zeros_like(eo))
        else:
            em = eo**p
            em1 = eo ** (p - 1)
            sm = so1**p
            sm1 = so1 ** (p - 1)
            go_list.append(em * sm)
            go0_list.append((float(p) * em1 * eod0) * sm)
            go1_list.append(em * (float(p) * sm1 * co1))
    go_tab = xp.stack(go_list, axis=0)[p_idx_xp]
    go0_tab = xp.stack(go0_list, axis=0)[p_idx_xp]
    go1_tab = xp.stack(go1_list, axis=0)[p_idx_xp]

    fo_m = go_tab * h_val
    fo0_m = go0_tab * h_val + go_tab * h_d0
    fo1_m = go1_tab * h_val + go_tab * h_d1
    bc_m = (
        ops["rob_c0"][None, :] * fo0_m
        + ops["rob_c1"][None, :] * fo1_m
        + ops["rob_cf"][None, :] * fo_m
    )
    f_basis = xp.vstack((ones_row, fo_m * ang))
    op_basis = xp.vstack((ops["rob_cf"][None, :], bc_m * ang))
    return f_basis, op_basis


def raw_forward(
    params: Any,
    xx0: Any,
    xx1: Any,
    xx2: Any,
    geometry: config.Geometry,
    *,
    xp=np,
) -> Any:
    """Evaluate raw network output ``f(xx0, xx1, xx2)`` for 1D arrays of shape ``(N,)``."""

    x0 = xp.asarray(xx0, dtype=xp.float64).reshape(-1)
    x1 = xp.asarray(xx1, dtype=xp.float64).reshape(-1)
    x2 = xp.asarray(xx2, dtype=xp.float64).reshape(-1)

    if is_multistage_params(params):
        total = xp.zeros(x0.shape, dtype=xp.float64)
        for stage in params["stages"]:
            scaled_w = float(stage["eps"]) * xp.asarray(stage["W"], dtype=xp.float64)
            total = total + eval_stage_contracted(
                x0, x1, x2, scaled_w, stage["theta"], stage, geometry, xp=xp
            )
        return total

    hidden = xp.stack((x0, x1, x2), axis=1)
    for layer in params[:-1]:
        weight = xp.asarray(layer["W"], dtype=xp.float64)
        bias = xp.asarray(layer["b"], dtype=xp.float64)
        hidden = xp.tanh(hidden @ weight.T + bias)
    final_weight = xp.asarray(params[-1]["W"], dtype=xp.float64)
    final_bias = xp.asarray(params[-1]["b"], dtype=xp.float64)
    return (hidden @ final_weight.T + final_bias)[:, 0]


def forward_numpy(
    params: Any,
    native_x: Any,
    geometry: config.Geometry,
) -> np.ndarray:
    """Evaluate a single-stage or multi-stage 3D model in pure float64 NumPy."""

    pts = np.asarray(native_x, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("native_x must have shape (N, 3)")
    raw = raw_forward(
        params, pts[:, 0], pts[:, 1], pts[:, 2], geometry, xp=np
    )[:, None]
    radius = coordinates.spherical_radius_from_xx(
        pts[:, 0:1], pts[:, 1:2], geometry, xp=np
    )
    return raw / np.sqrt(1.0 + radius * radius)


def forward_dphi_numpy(
    params: Any,
    xx0: np.ndarray,
    xx1: np.ndarray,
    xx2: np.ndarray,
    geometry: config.Geometry,
) -> np.ndarray:
    """Evaluate exact ``d/d(xx2) u(xx0, xx1, xx2)`` for a multi-stage 3D model."""

    if not is_multistage_params(params):
        raise ValueError("forward_dphi_numpy requires multistage parameters")
    x0 = np.asarray(xx0, dtype=np.float64).reshape(-1)
    x1 = np.asarray(xx1, dtype=np.float64).reshape(-1)
    x2 = np.asarray(xx2, dtype=np.float64).reshape(-1)
    raw_dphi = np.zeros(x0.shape, dtype=np.float64)
    for stage in params["stages"]:
        scaled_w = float(stage["eps"]) * np.asarray(stage["W"], dtype=np.float64)
        raw_dphi = raw_dphi + eval_stage_dphi_numpy(
            x0, x1, x2, scaled_w, stage["theta"], stage, geometry
        )
    radius = coordinates.spherical_radius_from_xx(x0, x1, geometry, xp=np)
    return raw_dphi / np.sqrt(1.0 + radius * radius)


def forward_tensor_grid_numpy(
    params: Any,
    xx0_1d: np.ndarray,
    xx1_1d: np.ndarray,
    xx2_1d: np.ndarray,
    geometry: config.Geometry,
) -> np.ndarray:
    """Fast separable float64 evaluation of ``u`` on a ``(N0, N1, N2)`` tensor grid."""

    x0 = np.asarray(xx0_1d, dtype=np.float64).reshape(-1)
    x1 = np.asarray(xx1_1d, dtype=np.float64).reshape(-1)
    x2 = np.asarray(xx2_1d, dtype=np.float64).reshape(-1)
    n0, n1, n2 = x0.size, x1.size, x2.size

    if not is_multistage_params(params):
        g0, g1, g2 = np.meshgrid(x0, x1, x2, indexing="ij")
        pts = np.column_stack((g0.reshape(-1), g1.reshape(-1), g2.reshape(-1)))
        return forward_numpy(params, pts, geometry)[:, 0].reshape(n0, n1, n2)

    aa = coordinates.aa_from_xx0(x0, geometry, xp=np)
    b2 = float(geometry.bScale) ** 2
    ra = np.sqrt(aa * aa + b2)
    eta = aa / ra
    sin1 = np.sin(x1)
    cos1 = np.cos(x1)
    inv_s = 1.0 / np.sqrt(1.0 + (aa * aa)[:, None] + b2 * (cos1 * cos1)[None, :])

    raw_3d = np.zeros((n0, n1, n2), dtype=np.float64)
    for stage in params["stages"]:
        arch = str(stage["arch"])
        scaled_w = float(stage["eps"]) * np.asarray(stage["W"], dtype=np.float64)
        theta = np.asarray(stage["theta"], dtype=np.float64)
        if arch == "azimuthal_fourier_rf_tanh":
            n_core = int(stage["n_core"])
            n_outer = int(stage["n_outer"])
            k_max = int(stage["k_max"])
            m_phi_max = int(stage["m_phi_max"])
            n_rad = n_core + n_outer
            rf0 = _radial_even_basis(x0, theta[:n_rad], theta[n_rad : 2 * n_rad], xp=np)
            ks_all = np.arange(0, k_max + 1, dtype=np.float64)[:, None]
            cos_k = np.cos(ks_all * x1[None, :])
            eta_pows = (np.ones(n0, dtype=np.float64), eta, eta * eta)
            sin_pows = (np.ones(n1, dtype=np.float64), sin1, sin1 * sin1)
            for m, trig, kf_m, km_m, n_rf, n_rc, start, stop in stage_channel_slices(
                stage
            ):
                w_ch = scaled_w[start:stop]
                if not np.any(w_ch != 0.0):
                    continue
                split = (kf_m + 1) * n_rf
                wf = w_ch[:split].reshape(kf_m + 1, n_rf)
                # (N0, N1) via (K_f+1, N0)^T @ (K_f+1, N1)
                field_2d = (wf @ rf0[:n_rf]).T @ cos_k[: kf_m + 1]
                if km_m > kf_m:
                    wc = w_ch[split:].reshape(km_m - kf_m, n_rc)
                    field_2d = (
                        field_2d + (wc @ rf0[:n_rc]).T @ cos_k[kf_m + 1 : km_m + 1]
                    )
                if m == 0:
                    raw_3d += field_2d[:, :, None]
                else:
                    p = operator.parity_power(m)
                    mode_2d = (
                        eta_pows[p][:, None] * field_2d * sin_pows[p][None, :]
                    )
                    az = (
                        np.cos(float(m) * x2)
                        if trig == "cos"
                        else np.sin(float(m) * x2)
                    )
                    raw_3d += mode_2d[:, :, None] * az[None, None, :]
        elif arch == "rf_tanh_3d" and int(stage["m_phi_max"]) == 0:
            g0, g1 = np.meshgrid(x0, x1, indexing="ij")
            field_2d = eval_stage_contracted(
                g0.ravel(), g1.ravel(), np.zeros(g0.size), scaled_w, theta, stage, geometry, xp=np
            )
            raw_3d += field_2d.reshape(n0, n1, 1)
        else:
            g0, g1, g2 = np.meshgrid(x0, x1, x2, indexing="ij")
            raw_3d += eval_stage_contracted(
                g0.reshape(-1),
                g1.reshape(-1),
                g2.reshape(-1),
                scaled_w,
                theta,
                stage,
                geometry,
                xp=np,
            ).reshape(n0, n1, n2)
    return raw_3d * inv_s[:, :, None]


def forward_meridian_phi_numpy(
    params: Any,
    xx0_2d: np.ndarray,
    xx1_2d: np.ndarray,
    xx2_1d: np.ndarray,
    geometry: config.Geometry,
) -> np.ndarray:
    """Fast evaluation of ``u`` on retained 2D meridian points ``(M,)`` x ``xx2_1d (N2,)``."""

    x0 = np.asarray(xx0_2d, dtype=np.float64).reshape(-1)
    x1 = np.asarray(xx1_2d, dtype=np.float64).reshape(-1)
    x2 = np.asarray(xx2_1d, dtype=np.float64).reshape(-1)
    m_pts, n2 = x0.size, x2.size

    if not is_multistage_params(params):
        out = np.empty((m_pts, n2), dtype=np.float64)
        for j, phi_val in enumerate(x2):
            pts = np.column_stack((x0, x1, np.full(m_pts, float(phi_val))))
            out[:, j] = forward_numpy(params, pts, geometry)[:, 0]
        return out

    return _multistage_meridian(params, x0, x1, x2, geometry, xp=np)


def _multistage_meridian(params, x0, x1, x2, geometry, *, xp):
    """Contract radial/polar features once per meridian for all azimuths."""
    m_pts, n2 = x0.size, x2.size
    aa = coordinates.aa_from_xx0(x0, geometry, xp=xp)
    b2 = float(geometry.bScale) ** 2
    ra = xp.sqrt(aa * aa + b2)
    rho_cos = (aa / ra) * xp.sin(x1)
    cos1 = xp.cos(x1)
    inv_s = 1.0 / xp.sqrt(1.0 + aa * aa + b2 * (cos1 * cos1))

    raw = xp.zeros((m_pts, n2), dtype=xp.float64)
    for stage in params["stages"]:
        arch = str(stage["arch"])
        scaled_w = stage["eps"] * xp.asarray(stage["W"], dtype=xp.float64)
        theta = xp.asarray(stage["theta"], dtype=xp.float64)
        if arch == "azimuthal_fourier_rf_tanh":
            n_core = int(stage["n_core"])
            n_outer = int(stage["n_outer"])
            k_max = int(stage["k_max"])
            m_phi_max = int(stage["m_phi_max"])
            n_rad = n_core + n_outer
            rf0 = _radial_even_basis(x0, theta[:n_rad], theta[n_rad : 2 * n_rad], xp=xp)
            ks_all = xp.arange(0, k_max + 1, dtype=xp.float64)[:, None]
            cos_k = xp.cos(ks_all * x1[None, :])
            gamma_pows = (xp.ones_like(rho_cos), rho_cos, rho_cos * rho_cos)
            for m, trig, kf_m, km_m, n_rf, n_rc, start, stop in stage_channel_slices(
                stage
            ):
                w_ch = scaled_w[start:stop]
                if xp is np and not np.any(w_ch != 0.0):
                    continue
                split = (kf_m + 1) * n_rf
                wf = w_ch[:split].reshape(kf_m + 1, n_rf)
                ch_val = xp.sum(cos_k[: kf_m + 1] * (wf @ rf0[:n_rf]), axis=0)
                if km_m > kf_m:
                    wc = w_ch[split:].reshape(km_m - kf_m, n_rc)
                    ch_val = ch_val + xp.sum(
                        cos_k[kf_m + 1 : km_m + 1] * (wc @ rf0[:n_rc]), axis=0
                    )
                if m == 0:
                    raw += ch_val[:, None]
                else:
                    p = operator.parity_power(m)
                    az = (
                        xp.cos(float(m) * x2)
                        if trig == "cos"
                        else xp.sin(float(m) * x2)
                    )
                    raw += (gamma_pows[p] * ch_val)[:, None] * az[None, :]
        elif arch == "rf_tanh_3d" and int(stage["m_phi_max"]) == 0:
            field_2d = eval_stage_contracted(
                x0, x1, xp.zeros_like(x0), scaled_w, theta, stage, geometry, xp=xp
            )
            raw += field_2d[:, None]
        else:
            for j, phi_val in enumerate(x2):
                raw[:, j] += eval_stage_contracted(
                    x0,
                    x1,
                    np.full(m_pts, float(phi_val)),
                    scaled_w,
                    theta,
                    stage,
                    geometry,
                    xp=np,
                )
    return raw * inv_s[:, None]


def init_mlp_params(key, layers: Sequence[int]) -> Params:
    """He-initialize dense layers in Equinox ``(out, in)`` storage order."""

    config.enable_jax_x64()
    import jax
    import jax.numpy as jnp

    layer_sizes = tuple(int(value) for value in layers)
    keys = jax.random.split(key, len(layer_sizes) - 1)
    params: Params = []
    for layer_key, in_dim, out_dim in zip(keys, layer_sizes[:-1], layer_sizes[1:]):
        std = math.sqrt(2.0 / in_dim)
        params.append(
            {
                "W": std
                * jax.random.normal(
                    layer_key,
                    (in_dim, out_dim),
                    dtype=jnp.float64,
                ).T,
                "b": jnp.zeros((out_dim,), dtype=jnp.float64),
            }
        )
    return params


def forward(params: Params, native_x, geometry: config.Geometry):
    """Evaluate ``raw(xx) / sqrt(1 + r(xx)^2)`` for MLP or multi-stage 3D models."""

    config.enable_jax_x64()
    import jax.numpy as jnp

    native_x = jnp.asarray(native_x, dtype=jnp.float64)
    if native_x.ndim != 2 or native_x.shape[1] != 3:
        raise ValueError("native_x must have shape (N, 3)")
    if is_multistage_params(params):
        raw = raw_forward(
            params, native_x[:, 0], native_x[:, 1], native_x[:, 2], geometry, xp=jnp
        )[:, None]
    else:
        hidden = native_x
        for layer in params[:-1]:
            hidden = jnp.tanh(hidden @ layer["W"].T + layer["b"])
        raw = hidden @ params[-1]["W"].T + params[-1]["b"]
    radius = coordinates.spherical_radius_from_xx(
        native_x[:, 0:1],
        native_x[:, 1:2],
        geometry,
        xp=jnp,
    )
    return raw / jnp.sqrt(1.0 + radius * radius)


def parameter_leaves(params: Params) -> list[Any]:
    """Return the stable checkpoint order ``W0,b0,W1,b1,...``."""

    return [leaf for layer in params for leaf in (layer["W"], layer["b"])]


def params_from_leaves(leaves: Sequence[Any], layers: Sequence[int]) -> Params:
    """Validate and rebuild model parameters from alternating checkpoint leaves."""

    config.enable_jax_x64()
    import jax.numpy as jnp
    import numpy as np

    layer_sizes = tuple(int(value) for value in layers)
    expected_count = 2 * (len(layer_sizes) - 1)
    if len(leaves) != expected_count:
        raise ValueError(
            f"checkpoint has {len(leaves)} leaves; expected {expected_count}"
        )
    params: Params = []
    for index, (in_dim, out_dim) in enumerate(zip(layer_sizes[:-1], layer_sizes[1:])):
        weights_np = np.asarray(leaves[2 * index])
        bias_np = np.asarray(leaves[2 * index + 1])
        if weights_np.dtype != np.float64 or bias_np.dtype != np.float64:
            raise ValueError("all checkpoint parameter leaves must have dtype float64")
        if weights_np.shape != (out_dim, in_dim):
            raise ValueError(
                f"leaf_{2 * index:03d} has shape {weights_np.shape}; "
                f"expected {(out_dim, in_dim)}"
            )
        if bias_np.shape != (out_dim,):
            raise ValueError(
                f"leaf_{2 * index + 1:03d} has shape {bias_np.shape}; "
                f"expected {(out_dim,)}"
            )
        params.append(
            {
                "W": jnp.asarray(weights_np, dtype=jnp.float64),
                "b": jnp.asarray(bias_np, dtype=jnp.float64),
            }
        )
    return params
