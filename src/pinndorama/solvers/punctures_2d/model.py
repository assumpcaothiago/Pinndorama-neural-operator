"""Native-coordinate float64 single-stage MLP and multi-stage 2D SinhSymTP models."""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from . import config, coordinates


def _require_jax():
    config.enable_jax_x64()
    import jax
    import jax.numpy as jnp

    return jax, jnp


def is_multistage_params(params: Any) -> bool:
    """Return whether ``params`` represents a sequential multi-stage cascade."""

    return isinstance(params, Mapping) and params.get("kind") == "multistage"


def readout_param_size(stage_spec: Mapping[str, Any]) -> int:
    """Return the linear readout weight count ``len(W)`` for one 2D stage."""

    arch = str(stage_spec["arch"])
    if arch == "tapered_cosine_rf_tanh":
        n_core = int(stage_spec["n_core"])
        n_outer = int(stage_spec["n_outer"])
        m_full = int(stage_spec["m_full"])
        m_max = int(stage_spec["m_max"])
        if n_core < 1 or n_outer < 0 or m_full < 0 or m_max < m_full:
            raise ValueError("invalid tapered_cosine_rf_tanh stage dimensions")
        return (m_full + 1) * (1 + n_core + n_outer) + (m_max - m_full) * (1 + n_core)
    if arch == "rf_tanh_2d":
        width = int(stage_spec["width"])
        if width < 1:
            raise ValueError("rf_tanh_2d width must be positive")
        return width + 1
    raise ValueError(f"unsupported stage architecture: {arch!r}")


def trunk_param_size(stage_spec: Mapping[str, Any]) -> int:
    """Return the flat float64 trunk-parameter count ``len(theta)`` for one 2D stage."""

    arch = str(stage_spec["arch"])
    if arch == "tapered_cosine_rf_tanh":
        n_core = int(stage_spec["n_core"])
        n_outer = int(stage_spec["n_outer"])
        if n_core < 1 or n_outer < 0:
            raise ValueError("invalid tapered_cosine_rf_tanh radial counts")
        return 2 * (n_core + n_outer)
    if arch == "rf_tanh_2d":
        width = int(stage_spec["width"])
        if width < 1:
            raise ValueError("rf_tanh_2d width must be positive")
        return 3 * width
    raise ValueError(f"unsupported stage architecture: {arch!r}")


def _init_layer_params(key, in_dim: int, out_dim: int, initialization: str):
    """Initialize one dense layer in Equinox ``(out, in)`` storage order."""

    jax, jnp = _require_jax()
    dtype = config.jax_dtype()
    init_type = initialization.lower()
    if init_type == "xavier":
        limit = math.sqrt(6.0 / (in_dim + out_dim))
        weights = jax.random.uniform(
            key,
            (in_dim, out_dim),
            minval=-limit,
            maxval=limit,
            dtype=dtype,
        ).T
    elif init_type == "he":
        std = math.sqrt(2.0 / in_dim)
        # Generate in the historical (in, out) shape, then store in Equinox
        # order. This preserves the seeded initial function across the cleanup.
        weights = std * jax.random.normal(key, (in_dim, out_dim), dtype=dtype).T
    else:
        raise ValueError(f"unsupported initialization: {initialization!r}")
    return {"W": weights, "b": jnp.zeros((out_dim,), dtype=dtype)}


def init_mlp_params(
    key,
    layers: list[int] | tuple[int, ...],
    *,
    initialization: str = "he",
):
    """Initialize MLP parameters for native ``[xx0, xx1]`` inputs."""

    jax, _jnp = _require_jax()
    keys = jax.random.split(key, len(layers) - 1)
    return [
        _init_layer_params(layer_key, in_dim, out_dim, initialization)
        for layer_key, in_dim, out_dim in zip(keys, layers[:-1], layers[1:])
    ]


def _radial_even_basis_and_jets(
    xx0: Any, w_rad: Any, b_rad: Any, *, xp=np
) -> tuple[Any, Any, Any]:
    """Return ``xx0``-even radial features ``[1, 0.5*(tanh(wx+b)+tanh(-wx+b))]`` and 2-jets."""

    n_pts = xx0.shape[0]
    w_col = w_rad[:, None]
    b_col = b_rad[:, None]
    x_row = xx0[None, :]
    arg_p = w_col * x_row + b_col
    arg_m = -w_col * x_row + b_col
    hp = xp.tanh(arg_p)
    hm = xp.tanh(arg_m)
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


def _radial_even_basis(xx0: Any, w_rad: Any, b_rad: Any, *, xp=np) -> Any:
    n_pts = xx0.shape[0]
    w_col = w_rad[:, None]
    b_col = b_rad[:, None]
    x_row = xx0[None, :]
    r_val = 0.5 * (xp.tanh(w_col * x_row + b_col) + xp.tanh(-w_col * x_row + b_col))
    ones = xp.ones((1, n_pts), dtype=xp.float64)
    return xp.vstack((ones, r_val))


def eval_stage_basis_and_jets(
    xx0: Any,
    xx1: Any,
    theta: Any,
    stage_spec: Mapping[str, Any],
    *,
    xp=np,
) -> tuple[Any, Any, Any, Any, Any]:
    """Return analytic ``(Phi, Phi_0, Phi_00, Phi_1, Phi_11)`` of shape ``(n_readout, N)``."""

    x0 = xp.asarray(xx0, dtype=xp.float64).reshape(-1)
    x1 = xp.asarray(xx1, dtype=xp.float64).reshape(-1)
    theta_arr = xp.asarray(theta, dtype=xp.float64).reshape(-1)
    n_pts = x0.shape[0]
    arch = str(stage_spec["arch"])

    if arch == "tapered_cosine_rf_tanh":
        n_core = int(stage_spec["n_core"])
        n_outer = int(stage_spec["n_outer"])
        m_full = int(stage_spec["m_full"])
        m_max = int(stage_spec["m_max"])
        n_rad = n_core + n_outer
        w_rad = theta_arr[:n_rad]
        b_rad = theta_arr[n_rad : 2 * n_rad]

        rf0, rf1, rf2 = _radial_even_basis_and_jets(x0, w_rad, b_rad, xp=xp)
        ms_f = xp.arange(0, m_full + 1, dtype=xp.float64)[:, None]
        mxf = ms_f * x1[None, :]
        cf0 = xp.cos(mxf)
        cf1 = -ms_f * xp.sin(mxf)
        cf2 = -(ms_f * ms_f) * cf0

        p_f = (cf0[:, None, :] * rf0[None, :, :]).reshape(-1, n_pts)
        p0_f = (cf0[:, None, :] * rf1[None, :, :]).reshape(-1, n_pts)
        p00_f = (cf0[:, None, :] * rf2[None, :, :]).reshape(-1, n_pts)
        p1_f = (cf1[:, None, :] * rf0[None, :, :]).reshape(-1, n_pts)
        p11_f = (cf2[:, None, :] * rf0[None, :, :]).reshape(-1, n_pts)

        if m_max <= m_full:
            return p_f, p0_f, p00_f, p1_f, p11_f

        pc = n_core + 1
        rc0, rc1, rc2 = rf0[:pc], rf1[:pc], rf2[:pc]
        ms_c = xp.arange(m_full + 1, m_max + 1, dtype=xp.float64)[:, None]
        mxc = ms_c * x1[None, :]
        cc0 = xp.cos(mxc)
        cc1 = -ms_c * xp.sin(mxc)
        cc2 = -(ms_c * ms_c) * cc0

        p_c = (cc0[:, None, :] * rc0[None, :, :]).reshape(-1, n_pts)
        p0_c = (cc0[:, None, :] * rc1[None, :, :]).reshape(-1, n_pts)
        p00_c = (cc0[:, None, :] * rc2[None, :, :]).reshape(-1, n_pts)
        p1_c = (cc1[:, None, :] * rc0[None, :, :]).reshape(-1, n_pts)
        p11_c = (cc2[:, None, :] * rc0[None, :, :]).reshape(-1, n_pts)

        return (
            xp.vstack((p_f, p_c)),
            xp.vstack((p0_f, p0_c)),
            xp.vstack((p00_f, p00_c)),
            xp.vstack((p1_f, p1_c)),
            xp.vstack((p11_f, p11_c)),
        )

    if arch == "rf_tanh_2d":
        width = int(stage_spec["width"])
        w0 = theta_arr[:width][:, None]
        w1 = theta_arr[width : 2 * width][:, None]
        b = theta_arr[2 * width : 3 * width][:, None]
        mu = xp.cos(x1)[None, :]
        s1 = xp.sin(x1)[None, :]
        mu_part = w1 * mu + b
        ap = w0 * x0[None, :] + mu_part
        am = -w0 * x0[None, :] + mu_part
        hp = xp.tanh(ap)
        hm = xp.tanh(am)
        sp = 1.0 - hp * hp
        sm = 1.0 - hm * hm

        val = 0.5 * (hp + hm)
        d0 = 0.5 * w0 * (sp - sm)
        d00 = -(w0 * w0) * (hp * sp + hm * sm)
        d_mu = 0.5 * w1 * (sp + sm)
        d2_mu = -(w1 * w1) * (hp * sp + hm * sm)
        d1 = d_mu * (-s1)
        d11 = d2_mu * (s1 * s1) + d_mu * (-mu)

        ones = xp.ones((1, n_pts), dtype=xp.float64)
        zeros = xp.zeros((1, n_pts), dtype=xp.float64)
        return (
            xp.vstack((ones, val)),
            xp.vstack((zeros, d0)),
            xp.vstack((zeros, d00)),
            xp.vstack((zeros, d1)),
            xp.vstack((zeros, d11)),
        )

    raise ValueError(f"unsupported stage architecture: {arch!r}")


def eval_stage_contracted(
    xx0: Any,
    xx1: Any,
    weights: Any,
    theta: Any,
    stage_spec: Mapping[str, Any],
    *,
    xp=np,
) -> Any:
    """Evaluate ``weights @ Phi(xx0, xx1)`` without materializing ``(n_readout, N)``."""

    x0 = xp.asarray(xx0, dtype=xp.float64).reshape(-1)
    x1 = xp.asarray(xx1, dtype=xp.float64).reshape(-1)
    w_arr = xp.asarray(weights, dtype=xp.float64).reshape(-1)
    theta_arr = xp.asarray(theta, dtype=xp.float64).reshape(-1)
    arch = str(stage_spec["arch"])

    if arch == "tapered_cosine_rf_tanh":
        n_core = int(stage_spec["n_core"])
        n_outer = int(stage_spec["n_outer"])
        m_full = int(stage_spec["m_full"])
        m_max = int(stage_spec["m_max"])
        n_rad = n_core + n_outer
        pf = n_rad + 1
        nf_m = m_full + 1
        split = nf_m * pf

        w_rad = theta_arr[:n_rad]
        b_rad = theta_arr[n_rad : 2 * n_rad]
        rf0 = _radial_even_basis(x0, w_rad, b_rad, xp=xp)
        ms_f = xp.arange(0, m_full + 1, dtype=xp.float64)[:, None]
        cf0 = xp.cos(ms_f * x1[None, :])
        wf_mat = w_arr[:split].reshape(nf_m, pf)
        total = xp.sum(cf0 * (wf_mat @ rf0), axis=0)

        if m_max > m_full:
            pc = n_core + 1
            rc0 = rf0[:pc]
            ms_c = xp.arange(m_full + 1, m_max + 1, dtype=xp.float64)[:, None]
            cc0 = xp.cos(ms_c * x1[None, :])
            wc_mat = w_arr[split:].reshape(m_max - m_full, pc)
            total = total + xp.sum(cc0 * (wc_mat @ rc0), axis=0)
        return total

    if arch == "rf_tanh_2d":
        width = int(stage_spec["width"])
        w0 = theta_arr[:width][:, None]
        w1 = theta_arr[width : 2 * width][:, None]
        b = theta_arr[2 * width : 3 * width][:, None]
        mu_part = w1 * xp.cos(x1)[None, :] + b
        val = 0.5 * (xp.tanh(w0 * x0[None, :] + mu_part) + xp.tanh(-w0 * x0[None, :] + mu_part))
        return w_arr[0] + w_arr[1:] @ val

    raise ValueError(f"unsupported stage architecture: {arch!r}")


def eval_stage_contracted_jets(
    xx0: Any,
    xx1: Any,
    weights: Any,
    theta: Any,
    stage_spec: Mapping[str, Any],
    *,
    xp=np,
) -> tuple[Any, Any, Any, Any, Any]:
    """Evaluate contracted 2-jets ``(f, f0, f00, f1, f11)`` for one stage."""

    x0 = xp.asarray(xx0, dtype=xp.float64).reshape(-1)
    x1 = xp.asarray(xx1, dtype=xp.float64).reshape(-1)
    w_arr = xp.asarray(weights, dtype=xp.float64).reshape(-1)
    theta_arr = xp.asarray(theta, dtype=xp.float64).reshape(-1)
    arch = str(stage_spec["arch"])

    if arch == "tapered_cosine_rf_tanh":
        n_core = int(stage_spec["n_core"])
        n_outer = int(stage_spec["n_outer"])
        m_full = int(stage_spec["m_full"])
        m_max = int(stage_spec["m_max"])
        n_rad = n_core + n_outer
        pf = n_rad + 1
        nf_m = m_full + 1
        split = nf_m * pf

        w_rad = theta_arr[:n_rad]
        b_rad = theta_arr[n_rad : 2 * n_rad]
        rf0, rf1, rf2 = _radial_even_basis_and_jets(x0, w_rad, b_rad, xp=xp)
        ms_f = xp.arange(0, m_full + 1, dtype=xp.float64)[:, None]
        mxf = ms_f * x1[None, :]
        cf0 = xp.cos(mxf)
        cf1 = -ms_f * xp.sin(mxf)
        cf2 = -(ms_f * ms_f) * cf0

        wf_mat = w_arr[:split].reshape(nf_m, pf)
        wrf0 = wf_mat @ rf0
        wrf1 = wf_mat @ rf1
        wrf2 = wf_mat @ rf2

        f = xp.sum(cf0 * wrf0, axis=0)
        f0 = xp.sum(cf0 * wrf1, axis=0)
        f00 = xp.sum(cf0 * wrf2, axis=0)
        f1 = xp.sum(cf1 * wrf0, axis=0)
        f11 = xp.sum(cf2 * wrf0, axis=0)

        if m_max > m_full:
            pc = n_core + 1
            rc0, rc1, rc2 = rf0[:pc], rf1[:pc], rf2[:pc]
            ms_c = xp.arange(m_full + 1, m_max + 1, dtype=xp.float64)[:, None]
            mxc = ms_c * x1[None, :]
            cc0 = xp.cos(mxc)
            cc1 = -ms_c * xp.sin(mxc)
            cc2 = -(ms_c * ms_c) * cc0

            wc_mat = w_arr[split:].reshape(m_max - m_full, pc)
            wrc0 = wc_mat @ rc0
            wrc1 = wc_mat @ rc1
            wrc2 = wc_mat @ rc2

            f = f + xp.sum(cc0 * wrc0, axis=0)
            f0 = f0 + xp.sum(cc0 * wrc1, axis=0)
            f00 = f00 + xp.sum(cc0 * wrc2, axis=0)
            f1 = f1 + xp.sum(cc1 * wrc0, axis=0)
            f11 = f11 + xp.sum(cc2 * wrc0, axis=0)

        return f, f0, f00, f1, f11

    if arch == "rf_tanh_2d":
        phi, phi0, phi00, phi1, phi11 = eval_stage_basis_and_jets(
            x0, x1, theta_arr, stage_spec, xp=xp
        )
        return (
            w_arr @ phi,
            w_arr @ phi0,
            w_arr @ phi00,
            w_arr @ phi1,
            w_arr @ phi11,
        )

    raise ValueError(f"unsupported stage architecture: {arch!r}")


def raw_forward(params: Any, xx0: Any, xx1: Any, *, xp=np) -> Any:
    """Evaluate raw network output ``f(xx0, xx1)`` for 1D arrays of shape ``(N,)``."""

    x0 = xp.asarray(xx0, dtype=xp.float64).reshape(-1)
    x1 = xp.asarray(xx1, dtype=xp.float64).reshape(-1)

    if is_multistage_params(params):
        total = xp.zeros(x0.shape, dtype=xp.float64)
        for stage in params["stages"]:
            scaled_w = float(stage["eps"]) * xp.asarray(stage["W"], dtype=xp.float64)
            total = total + eval_stage_contracted(
                x0, x1, scaled_w, stage["theta"], stage, xp=xp
            )
        return total

    hidden = xp.stack((x0, x1), axis=1)
    for layer in params[:-1]:
        weight = xp.asarray(layer["W"], dtype=xp.float64)
        bias = xp.asarray(layer["b"], dtype=xp.float64)
        hidden = xp.tanh(hidden @ weight.T + bias)
    final_weight = xp.asarray(params[-1]["W"], dtype=xp.float64)
    final_bias = xp.asarray(params[-1]["b"], dtype=xp.float64)
    return (hidden @ final_weight.T + final_bias)[:, 0]


def raw_and_xx_jets(
    params: Any, xx0: Any, xx1: Any, *, xp=np
) -> tuple[Any, Any, Any, Any, Any]:
    """Return analytic ``(f, f_0, f_00, f_1, f_11)`` of shape ``(N,)``."""

    x0 = xp.asarray(xx0, dtype=xp.float64).reshape(-1)
    x1 = xp.asarray(xx1, dtype=xp.float64).reshape(-1)

    if is_multistage_params(params):
        f = xp.zeros(x0.shape, dtype=xp.float64)
        f0 = xp.zeros(x0.shape, dtype=xp.float64)
        f00 = xp.zeros(x0.shape, dtype=xp.float64)
        f1 = xp.zeros(x0.shape, dtype=xp.float64)
        f11 = xp.zeros(x0.shape, dtype=xp.float64)
        for stage in params["stages"]:
            scaled_w = float(stage["eps"]) * xp.asarray(stage["W"], dtype=xp.float64)
            df, df0, df00, df1, df11 = eval_stage_contracted_jets(
                x0, x1, scaled_w, stage["theta"], stage, xp=xp
            )
            f = f + df
            f0 = f0 + df0
            f00 = f00 + df00
            f1 = f1 + df1
            f11 = f11 + df11
        return f, f0, f00, f1, f11

    ones = xp.ones_like(x0)
    zeros = xp.zeros_like(x0)
    h = xp.stack((x0, x1), axis=1)
    h0 = xp.stack((ones, zeros), axis=1)
    h00 = xp.zeros_like(h)
    h1 = xp.stack((zeros, ones), axis=1)
    h11 = xp.zeros_like(h)

    for layer in params[:-1]:
        weight = xp.asarray(layer["W"], dtype=xp.float64)
        bias = xp.asarray(layer["b"], dtype=xp.float64)
        z = h @ weight.T + bias
        z0 = h0 @ weight.T
        z00 = h00 @ weight.T
        z1 = h1 @ weight.T
        z11 = h11 @ weight.T
        h = xp.tanh(z)
        sech2 = 1.0 - h * h
        h0 = sech2 * z0
        h00 = sech2 * (z00 - 2.0 * h * (z0 * z0))
        h1 = sech2 * z1
        h11 = sech2 * (z11 - 2.0 * h * (z1 * z1))

    final_weight = xp.asarray(params[-1]["W"], dtype=xp.float64)
    final_bias = xp.asarray(params[-1]["b"], dtype=xp.float64)
    f = (h @ final_weight.T + final_bias)[:, 0]
    f0 = (h0 @ final_weight.T)[:, 0]
    f00 = (h00 @ final_weight.T)[:, 0]
    f1 = (h1 @ final_weight.T)[:, 0]
    f11 = (h11 @ final_weight.T)[:, 0]
    return f, f0, f00, f1, f11


def forward(
    params,
    x,
    *,
    amax: float = config.AMAX,
    bscale: float = config.bScale,
    sinhwaa: float = config.SINHWAA,
):
    """Evaluate the model on native-coordinate inputs of shape ``(N, 2)``."""

    _jax, jnp = _require_jax()
    native_x = jnp.asarray(x, dtype=config.jax_dtype())
    if native_x.ndim != 2 or native_x.shape[1] != 2:
        raise ValueError("model input must have shape (N, 2)")
    xx0 = native_x[:, 0]
    xx1 = native_x[:, 1]
    raw_out = raw_forward(params, xx0, xx1, xp=jnp)[:, None]
    r_sph = coordinates.spherical_radius_from_xx(
        native_x[:, 0:1],
        native_x[:, 1:2],
        amax=amax,
        bscale=bscale,
        sinhwaa=sinhwaa,
        xp=jnp,
    )
    return raw_out / jnp.sqrt(1.0 + r_sph * r_sph)


def forward_numpy(
    params,
    x,
    *,
    amax: float = config.AMAX,
    bscale: float = config.bScale,
    sinhwaa: float = config.SINHWAA,
) -> np.ndarray:
    """Evaluate a trained checkpoint without initializing the JAX runtime."""

    native_x = np.asarray(x, dtype=np.float64)
    if native_x.ndim != 2 or native_x.shape[1] != 2:
        raise ValueError("model input must have shape (N, 2)")
    raw_out = raw_forward(params, native_x[:, 0], native_x[:, 1], xp=np)[:, None]
    radius = coordinates.spherical_radius_from_xx(
        native_x[:, 0:1],
        native_x[:, 1:2],
        amax=amax,
        bscale=bscale,
        sinhwaa=sinhwaa,
        xp=np,
    )
    return raw_out / np.sqrt(1.0 + radius * radius)
