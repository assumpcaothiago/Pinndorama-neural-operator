"""Regularized PDE, origin, and outer-boundary losses for the 1D toy problem."""

from __future__ import annotations

import numpy as np

from . import config, coordinates, equation, model


def first_order_robin_residual_from_radial_values(radius, u, u_r):
    """Return the scaled first-order Robin residual."""

    return (1.0 + radius) * (radius * u_r + u)


def second_order_robin_residual_from_radial_values(radius, u, u_r, m):
    """Return the second-order Robin residual."""

    return radius**3 * (u_r + u / radius) - 2.0 * m


def first_order_robin_from_raw_radial_jets(radius, f, f_r, *, xp=np):
    """Return cancellation-free ``(1+r)(r u_r + u)`` for ``u = f / sqrt(1 + r^2)``."""

    radius = xp.asarray(radius)
    f = xp.asarray(f)
    f_r = xp.asarray(f_r)
    s2 = 1.0 + radius * radius
    inv_s = 1.0 / xp.sqrt(s2)
    inv_s3 = inv_s / s2
    return (1.0 + radius) * ((radius * inv_s) * f_r + inv_s3 * f)


def second_order_robin_from_raw_radial_jets(radius, f, f_r, m, *, xp=np):
    """Return cancellation-free ``r^3(u_r + u/r) - 2m`` for ``u = f / sqrt(1 + r^2)``."""

    radius = xp.asarray(radius)
    f = xp.asarray(f)
    f_r = xp.asarray(f_r)
    s2 = 1.0 + radius * radius
    inv_s = 1.0 / xp.sqrt(s2)
    inv_s3 = inv_s / s2
    return (radius**3 * inv_s) * f_r + (radius * radius * inv_s3) * f - 2.0 * m


def outer_boundary_residual_from_radial_values(radius, u, u_r, m, *, condition: str):
    if condition == "first_order_robin":
        return first_order_robin_residual_from_radial_values(radius, u, u_r)
    if condition == "second_order_robin":
        return second_order_robin_residual_from_radial_values(radius, u, u_r, m)
    raise ValueError(f"unknown outer boundary condition: {condition!r}")


def outer_boundary_residual_from_raw_radial_jets(
    radius, f, f_r, m, *, condition: str, xp=np
):
    if condition == "first_order_robin":
        return first_order_robin_from_raw_radial_jets(radius, f, f_r, xp=xp)
    if condition == "second_order_robin":
        return second_order_robin_from_raw_radial_jets(radius, f, f_r, m, xp=xp)
    raise ValueError(f"unknown outer boundary condition: {condition!r}")


def regularized_residual(params, xx0, *, ampl: float, sinhw: float, m: float):
    config.enable_jax_x64()
    import jax.numpy as jnp

    points = jnp.asarray(xx0, dtype=jnp.float64).reshape(-1)
    f, f_xx0, f_xx0xx0 = model.raw_and_xx0_jets(params, points, xp=jnp)
    radius = coordinates.radius_from_xx0(points, ampl=ampl, sinhw=sinhw, xp=jnp)
    f_r, f_rr = coordinates.radial_derivatives_from_xx0(
        points,
        f_xx0,
        f_xx0xx0,
        ampl=ampl,
        sinhw=sinhw,
        xp=jnp,
    )
    return equation.regularized_residual_from_raw_radial_jets(
        radius, f, f_r, f_rr, m, xp=jnp
    )


def residual_loss(params, xx0, *, ampl: float, sinhw: float, m: float):
    config.enable_jax_x64()
    import jax.numpy as jnp

    residual = regularized_residual(params, xx0, ampl=ampl, sinhw=sinhw, m=m)
    return jnp.mean(residual * residual)


def origin_regularity_residual(params, *, ampl: float, sinhw: float):
    config.enable_jax_x64()
    import jax.numpy as jnp

    origin = jnp.asarray([0.0], dtype=jnp.float64)
    _f, f_xx0, _f_xx0xx0 = model.raw_and_xx0_jets(params, origin, xp=jnp)
    first_map = coordinates.dr_dxx0(
        jnp.asarray(0.0, dtype=jnp.float64), ampl=ampl, sinhw=sinhw, xp=jnp
    )
    return f_xx0[0] / first_map


def origin_regularity_loss(params, *, ampl: float, sinhw: float):
    residual = origin_regularity_residual(params, ampl=ampl, sinhw=sinhw)
    return residual * residual


def outer_boundary_residual(
    params,
    outer_xx0,
    *,
    ampl: float,
    sinhw: float,
    m: float,
    outer_boundary_condition: str,
):
    config.enable_jax_x64()
    import jax.numpy as jnp

    points = jnp.asarray(outer_xx0, dtype=jnp.float64).reshape(-1)
    f, f_xx0, f_xx0xx0 = model.raw_and_xx0_jets(params, points, xp=jnp)
    radius = coordinates.radius_from_xx0(points, ampl=ampl, sinhw=sinhw, xp=jnp)
    f_r, _f_rr = coordinates.radial_derivatives_from_xx0(
        points,
        f_xx0,
        f_xx0xx0,
        ampl=ampl,
        sinhw=sinhw,
        xp=jnp,
    )
    return outer_boundary_residual_from_raw_radial_jets(
        radius,
        f,
        f_r,
        m,
        condition=outer_boundary_condition,
        xp=jnp,
    )


def outer_boundary_loss(
    params,
    outer_xx0,
    *,
    ampl: float,
    sinhw: float,
    m: float,
    outer_boundary_condition: str,
):
    config.enable_jax_x64()
    import jax.numpy as jnp

    residual = outer_boundary_residual(
        params,
        outer_xx0,
        ampl=ampl,
        sinhw=sinhw,
        m=m,
        outer_boundary_condition=outer_boundary_condition,
    )
    return jnp.mean(residual * residual)


def compute_loss(
    params,
    xx0,
    outer_xx0,
    *,
    ampl: float,
    sinhw: float,
    m: float,
    interior_weight: float = 1.0,
    origin_regularity_weight: float = 1.0,
    outer_boundary_condition: str,
    outer_boundary_weight: float = 1.0,
):
    residual = residual_loss(params, xx0, ampl=ampl, sinhw=sinhw, m=m)
    origin = origin_regularity_loss(params, ampl=ampl, sinhw=sinhw)
    outer = outer_boundary_loss(
        params,
        outer_xx0,
        ampl=ampl,
        sinhw=sinhw,
        m=m,
        outer_boundary_condition=outer_boundary_condition,
    )
    total = (
        interior_weight * residual
        + origin_regularity_weight * origin
        + outer_boundary_weight * outer
    )
    return total, {
        "residual_loss": residual,
        "origin_regularity_loss": origin,
        "outer_boundary_loss": outer,
    }
