"""Float64 single-stage MLP and multi-stage additive models with physical inverse-radius falloff."""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from . import config, coordinates


def is_multistage_params(params: Any) -> bool:
    """Return whether ``params`` represents a sequential multi-stage cascade."""

    return isinstance(params, Mapping) and params.get("kind") == "multistage"


def trunk_param_size(arch: str, width: int) -> int:
    """Return the flat float64 trunk-parameter count for one stage."""

    if arch == "rf_tanh":
        return 2 * width
    if arch == "tanh":
        return 2 * width + width * width + width
    raise ValueError(f"unsupported stage architecture: {arch!r}")


def _init_layer_params(key, in_dim: int, out_dim: int, initialization: str):
    config.enable_jax_x64()
    import jax
    import jax.numpy as jnp

    if initialization == "xavier":
        limit = math.sqrt(6.0 / (in_dim + out_dim))
        weights = jax.random.uniform(
            key,
            (in_dim, out_dim),
            minval=-limit,
            maxval=limit,
            dtype=jnp.float64,
        ).T
    elif initialization == "he":
        weights = (
            math.sqrt(2.0 / in_dim)
            * jax.random.normal(key, (in_dim, out_dim), dtype=jnp.float64).T
        )
    else:
        raise ValueError(f"unsupported initialization: {initialization!r}")
    return {"W": weights, "b": jnp.zeros((out_dim,), dtype=jnp.float64)}


def init_mlp_params(key, layers, *, initialization: str = "he"):
    config.enable_jax_x64()
    import jax

    keys = jax.random.split(key, len(layers) - 1)
    return [
        _init_layer_params(layer_key, in_dim, out_dim, initialization)
        for layer_key, in_dim, out_dim in zip(keys, layers[:-1], layers[1:])
    ]


def eval_stage_basis(
    xx0: Any,
    theta: Any,
    *,
    arch: str,
    width: int,
    omega: float,
    xp=np,
):
    """Evaluate one stage basis ``Phi(xx0)`` with leading intercept ``1.0``; shape ``(width + 1, N)``."""

    points = xp.asarray(xx0, dtype=xp.float64).reshape(-1)
    theta_arr = xp.asarray(theta, dtype=xp.float64).reshape(-1)
    z = 2.0 * points - 1.0
    ones = xp.ones((1, points.shape[0]), dtype=xp.float64)
    if arch == "rf_tanh":
        w1 = theta_arr[:width]
        b1 = theta_arr[width:]
        feats = xp.tanh(omega * (w1[:, None] * z[None, :] + b1[:, None]))
        return xp.vstack((ones, feats))
    if arch == "tanh":
        i1 = width
        i2 = i1 + width
        i3 = i2 + width * width
        w1 = theta_arr[:i1]
        b1 = theta_arr[i1:i2]
        w2 = theta_arr[i2:i3].reshape(width, width)
        b2 = theta_arr[i3:]
        h1 = xp.tanh(omega * (w1[:, None] * z[None, :] + b1[:, None]))
        h2 = xp.tanh(w2 @ h1 + b2[:, None])
        return xp.vstack((ones, h2))
    raise ValueError(f"unsupported stage architecture: {arch!r}")


def eval_stage_basis_and_jets(
    xx0: Any,
    theta: Any,
    *,
    arch: str,
    width: int,
    omega: float,
    xp=np,
) -> tuple[Any, Any, Any]:
    """Return analytic ``(Phi, dPhi/dxx0, d2Phi/dxx0^2)`` of shape ``(width + 1, N)``."""

    points = xp.asarray(xx0, dtype=xp.float64).reshape(-1)
    theta_arr = xp.asarray(theta, dtype=xp.float64).reshape(-1)
    z = 2.0 * points - 1.0
    n_pts = points.shape[0]
    ones = xp.ones((1, n_pts), dtype=xp.float64)
    zeros = xp.zeros((1, n_pts), dtype=xp.float64)

    if arch == "rf_tanh":
        w1 = theta_arr[:width]
        b1 = theta_arr[width:]
        a = 2.0 * omega * w1[:, None]
        arg = omega * (w1[:, None] * z[None, :] + b1[:, None])
        h = xp.tanh(arg)
        sech2 = 1.0 - h * h
        dh = a * sech2
        ddh = -2.0 * (a * a) * h * sech2
        return (
            xp.vstack((ones, h)),
            xp.vstack((zeros, dh)),
            xp.vstack((zeros, ddh)),
        )

    if arch == "tanh":
        i1 = width
        i2 = i1 + width
        i3 = i2 + width * width
        w1 = theta_arr[:i1]
        b1 = theta_arr[i1:i2]
        w2 = theta_arr[i2:i3].reshape(width, width)
        b2 = theta_arr[i3:]
        a1 = 2.0 * omega * w1[:, None]
        arg1 = omega * (w1[:, None] * z[None, :] + b1[:, None])
        h1 = xp.tanh(arg1)
        s1 = 1.0 - h1 * h1
        dh1 = a1 * s1
        ddh1 = -2.0 * (a1 * a1) * h1 * s1

        arg2 = w2 @ h1 + b2[:, None]
        darg2 = w2 @ dh1
        ddarg2 = w2 @ ddh1
        h2 = xp.tanh(arg2)
        s2 = 1.0 - h2 * h2
        dh2 = s2 * darg2
        ddh2 = s2 * (ddarg2 - 2.0 * h2 * (darg2 * darg2))
        return (
            xp.vstack((ones, h2)),
            xp.vstack((zeros, dh2)),
            xp.vstack((zeros, ddh2)),
        )

    raise ValueError(f"unsupported stage architecture: {arch!r}")


def raw_forward(params: Any, xx0: Any, *, xp=np):
    """Evaluate raw network output ``f(xx0)`` for shape ``(N,)`` inputs."""

    points = xp.asarray(xx0, dtype=xp.float64).reshape(-1)
    if is_multistage_params(params):
        total = xp.zeros(points.shape, dtype=xp.float64)
        for stage in params["stages"]:
            basis = eval_stage_basis(
                points,
                stage["theta"],
                arch=str(stage["arch"]),
                width=int(stage["width"]),
                omega=float(stage["omega"]),
                xp=xp,
            )
            weights = xp.asarray(stage["W"], dtype=xp.float64)
            total = total + float(stage["eps"]) * (weights @ basis)
        return total

    hidden = points[:, None]
    for layer in params[:-1]:
        weight = xp.asarray(layer["W"], dtype=xp.float64)
        bias = xp.asarray(layer["b"], dtype=xp.float64)
        hidden = xp.tanh(hidden @ weight.T + bias)
    final_weight = xp.asarray(params[-1]["W"], dtype=xp.float64)
    final_bias = xp.asarray(params[-1]["b"], dtype=xp.float64)
    return (hidden @ final_weight.T + final_bias)[:, 0]


def raw_and_xx0_jets(params: Any, xx0: Any, *, xp=np) -> tuple[Any, Any, Any]:
    """Return analytic ``(f, df/dxx0, d2f/dxx0^2)`` of shape ``(N,)``."""

    points = xp.asarray(xx0, dtype=xp.float64).reshape(-1)
    if is_multistage_params(params):
        f = xp.zeros(points.shape, dtype=xp.float64)
        df = xp.zeros(points.shape, dtype=xp.float64)
        ddf = xp.zeros(points.shape, dtype=xp.float64)
        for stage in params["stages"]:
            basis, dbasis, ddbasis = eval_stage_basis_and_jets(
                points,
                stage["theta"],
                arch=str(stage["arch"]),
                width=int(stage["width"]),
                omega=float(stage["omega"]),
                xp=xp,
            )
            weights = xp.asarray(stage["W"], dtype=xp.float64)
            eps = float(stage["eps"])
            f = f + eps * (weights @ basis)
            df = df + eps * (weights @ dbasis)
            ddf = ddf + eps * (weights @ ddbasis)
        return f, df, ddf

    hidden = points[:, None]
    dhidden = xp.ones_like(hidden)
    ddhidden = xp.zeros_like(hidden)
    for layer in params[:-1]:
        weight = xp.asarray(layer["W"], dtype=xp.float64)
        bias = xp.asarray(layer["b"], dtype=xp.float64)
        z = hidden @ weight.T + bias
        dz = dhidden @ weight.T
        ddz = ddhidden @ weight.T
        hidden = xp.tanh(z)
        sech2 = 1.0 - hidden * hidden
        dhidden = sech2 * dz
        ddhidden = sech2 * (ddz - 2.0 * hidden * (dz * dz))
    final_weight = xp.asarray(params[-1]["W"], dtype=xp.float64)
    final_bias = xp.asarray(params[-1]["b"], dtype=xp.float64)
    f = (hidden @ final_weight.T + final_bias)[:, 0]
    df = (dhidden @ final_weight.T)[:, 0]
    ddf = (ddhidden @ final_weight.T)[:, 0]
    return f, df, ddf


def forward(params, x, *, ampl: float, sinhw: float):
    """Evaluate ``u = raw / sqrt(1+r^2)`` for shape ``(N, 1)`` inputs."""

    config.enable_jax_x64()
    import jax.numpy as jnp

    native = jnp.asarray(x, dtype=jnp.float64)
    if native.ndim != 2 or native.shape[1] != 1:
        raise ValueError("model input must have shape (N, 1)")
    raw = raw_forward(params, native[:, 0], xp=jnp)[:, None]
    radius = coordinates.radius_from_xx0(native[:, 0:1], ampl=ampl, sinhw=sinhw, xp=jnp)
    return raw / jnp.sqrt(1.0 + radius * radius)


def forward_numpy(params, x, *, ampl: float, sinhw: float) -> np.ndarray:
    """Evaluate the trained model with NumPy for lightweight postprocessing."""

    native = np.asarray(x, dtype=np.float64)
    if native.ndim != 2 or native.shape[1] != 1:
        raise ValueError("model input must have shape (N, 1)")
    raw = raw_forward(params, native[:, 0], xp=np)[:, None]
    radius = coordinates.radius_from_xx0(native[:, 0:1], ampl=ampl, sinhw=sinhw, xp=np)
    return raw / np.sqrt(1.0 + radius * radius)
