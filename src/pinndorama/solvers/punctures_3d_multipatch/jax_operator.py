"""Float64 Cartesian derivatives of a smoothly blended three-patch raw field."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import jax
import jax.numpy as jnp

from . import config


def _ball_window(distance_squared, inner, outer):
    # The window is constant everywhere inside the core. Evaluating the norm
    # there at the positive inner radius gives finite Cartesian jets at r=0.
    radius = jnp.sqrt(jnp.maximum(distance_squared, inner * inner))
    width = outer - inner
    t = jnp.clip((radius - inner) / width, 0.0, 1.0)
    tc = jnp.clip((outer - radius) / width, 0.0, 1.0)
    # Evaluate the smaller tail of I_t(7,7), as in partition_window_and_derivs.
    s = jnp.where(t <= tc, t, tc)
    coefficients = (924, -6006, 16380, -24024, 20020, -9009, 1716)
    tail = s**7 * jnp.polyval(jnp.asarray(coefficients, dtype=s.dtype), s, unroll=7)
    return jnp.where(t <= tc, 1 - tail, tail), jnp.where(t <= tc, tail, 1 - tail)


def partition_weights(
    xyz: jax.Array, geometry: config.Geometry, z_punc: float
) -> jax.Array:
    """Return the C6 coverage in (positive-z ball, negative-z ball, exterior) order."""
    x, y, z = xyz
    rho2 = x * x + y * y
    d0 = rho2 + (z - z_punc) ** 2
    d1 = rho2 + (z + z_punc) ** 2
    ball0, outside0 = _ball_window(d0, geometry.R1_0, geometry.R2_0)
    ball1, outside1 = _ball_window(d1, geometry.R1_1, geometry.R2_1)
    exterior = jnp.where(d0 < geometry.R2_0**2, outside0, outside1)
    return jnp.stack((ball0, ball1, exterior))


def field_jets(raw: Callable, xyz: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return u and its physical Laplacian from one globally blended scalar raw field.

    The exact identities for E=(1+r²)^(-1/2) are grad E = -x E³ and
    Laplacian E = -3 E⁵. This avoids subtracting terms of order r⁻³ to
    obtain the r⁻⁵ term at the outer boundary. JAX differentiates the entire
    raw field, including coordinate features and partition weights.
    """
    (value, grad), linearize_jet = jax.linearize(jax.value_and_grad(raw), xyz)
    _, hessian = jax.vmap(linearize_jet)(jnp.eye(3, dtype=xyz.dtype))
    envelope = jax.lax.rsqrt(1.0 + jnp.dot(xyz, xyz))
    lap = (
        envelope * jnp.trace(hessian)
        - 2 * envelope**3 * jnp.dot(xyz, grad)
        - 3 * envelope**5 * value
    )
    return envelope * value, lap


def robin(raw: Callable, xyz: jax.Array) -> jax.Array:
    """Return the first-order outer operator (1+r)(r u_r + u) without cancellation."""
    value, radial_derivative = jax.jvp(raw, (xyz,), (xyz,))
    radius_squared = jnp.dot(xyz, xyz)
    envelope = jax.lax.rsqrt(1.0 + radius_squared)
    return (
        (1 + jnp.sqrt(radius_squared))
        * envelope
        * (radial_derivative + envelope**2 * value)
    )


def weighted_hamiltonian(
    u: jax.Array, lap: jax.Array, rows: Mapping[str, jax.Array]
) -> jax.Array:
    """Apply the existing quadrature to J R_H for the total accumulated field.

    weight_on_rh already includes J from the divergence-form residual.
    Ball rows use r_local*psi and r_local^7*A²/8, exterior rows use psi and A²/8.
    """
    scaled_psi = rows["psi_bg_scaled"] + rows["u_scale"] * u
    source = rows["source_prefactor"] / scaled_psi**7
    return jnp.where(scaled_psi > 0.0, rows["weight_on_rh"] * (lap + source), jnp.nan)
