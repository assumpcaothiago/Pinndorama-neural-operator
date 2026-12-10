"""Learned singleton-operator stages on the three MP01 spherical charts."""

from __future__ import annotations

from functools import lru_cache
import math

import jax
import jax.numpy as jnp
import numpy as np

from . import config, jax_c06_basis, jax_operator


def init_stage(
    seed: int,
    width: int,
    rank: int,
    *,
    depth: int = 2,
    zero_readout: bool = False,
    feature_map: str = "local",
    m_max: int = 0,
    zero_trunk_head: bool = False,
    n_core: int = 0,
    n_outer: int = 0,
    k_full: int = 0,
    k_max: int = 0,
    core_max: float = 0.14,
    omega: float = 36.0,
) -> dict:
    """Initialize tanh trunks and a branch that emits one readout per chart."""
    config.enable_jax_x64()
    if min(width, depth, rank) < 1:
        raise ValueError("width, depth and rank must be positive")
    feature_widths = {"local": 4, "two_center": 6, "fourier_output": 5}
    c06 = feature_map == "c06_tensor"
    if not c06 and feature_map not in feature_widths:
        raise ValueError(f"unknown neural trunk feature_map {feature_map!r}")
    fourier = feature_map == "fourier_output"
    slots = 2 * m_max + 1
    if fourier and (m_max < 1 or width < slots):
        raise ValueError("fourier_output requires 1 <= m_max and width >= 2*m_max+1")
    if not (fourier or c06) and m_max != 0:
        raise ValueError("m_max requires an explicit azimuthal trunk")
    zero_trunk_head = zero_trunk_head or ((fourier or c06) and zero_readout)
    rng = np.random.default_rng(seed)
    params = {}
    networks = [("branch", 15, 3 * rank)]
    if not c06:
        networks.append(("trunk", feature_widths[feature_map], rank))
    for name, inputs, outputs in networks:
        chart_shape = (3,) if name == "trunk" else ()
        dimensions = [inputs] + [width] * depth + [outputs]
        for layer, (n_in, n_out) in enumerate(zip(dimensions, dimensions[1:])):
            shape = chart_shape + (n_in, n_out)
            weights = rng.normal(size=shape) / math.sqrt(n_in)
            bias_shape = chart_shape + (n_out,)
            if fourier and name == "trunk" and layer == depth:
                # One learned constant per real mode and branch rank on every chart.
                bias_shape = (3, slots, n_out)
            bias = rng.uniform(-0.1, 0.1, size=bias_shape)
            if name == "branch" and layer == depth:
                weights *= 0.0 if zero_readout and not zero_trunk_head else 0.05
                bias *= 0.0
            if name == "trunk" and layer == depth and zero_trunk_head:
                weights.fill(0.0)
                bias.fill(0.0)
            params[f"{name}_{layer}_w"] = jnp.asarray(weights)
            params[f"{name}_{layer}_b"] = jnp.asarray(bias)
    if c06:
        params.update(
            jax_c06_basis.init_trunk(
                seed,
                rank,
                n_core=n_core,
                n_outer=n_outer,
                m_max=m_max,
                k_full=k_full,
                k_max=k_max,
                core_max=core_max,
                omega=omega,
                zero_head=zero_trunk_head,
            )
        )
    return params


def _physical_input(physics):
    """Raw code half-separation plus masses/momenta divided by b and spins by b²."""
    b = physics.zPunc
    scalars = [b, physics.bare_mass_0 / b, physics.bare_mass_1 / b]
    for symbol, unit in (("P", b), ("S", b * b)):
        for puncture in (0, 1):
            for axis in "xyz":
                scalars.append(getattr(physics, f"{symbol}{puncture}_{axis}") / unit)
    return jnp.asarray(scalars, dtype=jnp.float64)


def _branch(params, mu):
    hidden = mu
    depth = sum(k.startswith("branch_") and k.endswith("_w") for k in params) - 1
    for layer in range(depth + 1):
        hidden = hidden @ params[f"branch_{layer}_w"] + params[f"branch_{layer}_b"]
        if layer < depth:
            hidden = jnp.tanh(hidden)
    return hidden.reshape(3, -1)


def _fourier_carriers(local, inv, reciprocal_radius, m_max):
    """Real shared-azimuth carriers 1, cos(φ), sin(φ), ..., each with its radial factor.

    Re and Im powers of (x+iy)/sqrt(L²+r_local²) vanish as rho^m at the axis.
    For m>0 a further L/sqrt(L²+r_local²) preserves an isotropic leading tail.
    Algebraic powers avoid a chart seam and have Cartesian jets at rho=0.
    """
    inv_radius = jnp.sqrt(inv)
    x = local[:, 0] * inv_radius
    y = local[:, 1] * inv_radius
    real, imag = jnp.ones_like(x), jnp.zeros_like(x)
    columns = [real]
    for _ in range(m_max):
        real, imag = real * x - imag * y, imag * x + real * y
        columns.extend((reciprocal_radius * real, reciprocal_radius * imag))
    return jnp.stack(columns, axis=1)


@lru_cache(maxsize=32)
def make_stage_functions(geometry, physics, scale: float = 1.0):
    """Return compiled batched value, (value, Laplacian), and outer Robin functions."""
    config.enable_jax_x64()
    mu = _physical_input(physics)
    b = physics.zPunc
    centers = jnp.array([[0.0, 0.0, b], [0.0, 0.0, -b], [0.0, 0.0, 0.0]])
    lengths = jnp.array([geometry.R0_0, geometry.R0_1, geometry.R0_ext])
    lengths2 = lengths * lengths

    def coefficients(params):
        if "c06_w" in params:
            return jax_c06_basis.effective_coefficients(params, physics)
        return _branch(params, mu)

    def raw(params, coefficients, xyz):
        if "c06_w" in params:
            return jax_c06_basis.raw_field(
                params, coefficients, xyz, geometry, physics, scale
            )
        # The four smooth chart inputs resolve the center and approach a single
        # limit at infinity, allowing an isotropic leading u~1/r exterior tail.
        local = xyz - centers
        inv = 1.0 / (lengths2 + jnp.sum(local * local, axis=1))
        directions = (lengths * inv)[:, None] * local
        reciprocal_radius = lengths * jnp.sqrt(inv)
        # Static parameter shapes distinguish the historical local/two-center
        # inputs and the axisymmetric trunk even when scoring frozen mixed stages.
        input_width = params["trunk_0_w"].shape[1]
        if input_width == 5:
            rho2 = xyz[0] ** 2 + xyz[1] ** 2
            hidden = jnp.column_stack(
                (directions[:, 2], reciprocal_radius, rho2 * inv * reciprocal_radius)
            )
        else:
            hidden = jnp.column_stack((directions, reciprocal_radius))
        if input_width in (5, 6):
            lifts = reciprocal_radius[:2] * jnp.sqrt((1.0 + xyz @ xyz) / (1.0 + b * b))
            hidden = jnp.concatenate((hidden, jnp.broadcast_to(lifts, (3, 2))), axis=1)
        elif input_width != 4:
            raise ValueError(f"unsupported neural trunk input width {input_width}")
        depth = len(params) // 4 - 1
        for layer in range(depth):
            hidden = jnp.tanh(
                jnp.einsum("pi,pij->pj", hidden, params[f"trunk_{layer}_w"])
                + params[f"trunk_{layer}_b"]
            )
        output_bias = params[f"trunk_{depth}_b"]
        if input_width == 5:
            slots = output_bias.shape[1]
            carriers = _fourier_carriers(
                local, inv, reciprocal_radius, (slots - 1) // 2
            )
            width = hidden.shape[1]
            # Allocate an equal number of final hidden units to each angular
            # channel. Assign the remaining units to the monopole.
            assignment = jnp.asarray(
                list(range(slots)) * (width // slots) + [0] * (width % slots)
            )
            hidden = hidden * carriers[:, assignment]
            output_bias = jnp.einsum("pk,pki->pi", carriers, output_bias)
        features = (
            jnp.einsum("pi,pij->pj", hidden, params[f"trunk_{depth}_w"]) + output_bias
        )
        patch_raw = jnp.sum(coefficients * features, axis=1) / math.sqrt(
            features.shape[1]
        )
        if input_width in (5, 6):
            patch_raw = jnp.mean(lifts) * patch_raw
        weights = jax_operator.partition_weights(xyz, geometry, b)
        return scale * jnp.dot(weights, patch_raw)

    def values(params, xyz):
        c = coefficients(params)
        return jax.vmap(lambda x: raw(params, c, x) * jax.lax.rsqrt(1.0 + x @ x))(xyz)

    def jets(params, xyz):
        c = coefficients(params)
        return jax.vmap(
            lambda x: jax_operator.field_jets(lambda y: raw(params, c, y), x)
        )(xyz)

    def boundary(params, xyz):
        c = coefficients(params)
        return jax.vmap(lambda x: jax_operator.robin(lambda y: raw(params, c, y), x))(
            xyz
        )

    return jax.jit(values), jax.jit(jets), jax.jit(boundary)
