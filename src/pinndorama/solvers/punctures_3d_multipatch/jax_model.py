"""Learned singleton-operator stages on the three MP01 spherical charts."""

from __future__ import annotations

from functools import lru_cache
import math

import jax
import jax.numpy as jnp
import numpy as np

from . import config, jax_operator


def init_stage(
    seed: int,
    width: int,
    rank: int,
    *,
    depth: int = 2,
    zero_readout: bool = False,
    feature_map: str = "local",
) -> dict:
    """Initialize tanh trunks and a branch that emits one readout per chart."""
    config.enable_jax_x64()
    if min(width, depth, rank) < 1:
        raise ValueError("width, depth and rank must be positive")
    feature_widths = {"local": 4, "two_center": 6}
    if feature_map not in feature_widths:
        raise ValueError(f"unknown neural trunk feature_map {feature_map!r}")
    rng = np.random.default_rng(seed)
    params = {}
    for name, inputs, outputs in (
        ("branch", 15, 3 * rank),
        ("trunk", feature_widths[feature_map], rank),
    ):
        chart_shape = (3,) if name == "trunk" else ()
        dimensions = [inputs] + [width] * depth + [outputs]
        for layer, (n_in, n_out) in enumerate(zip(dimensions, dimensions[1:])):
            shape = chart_shape + (n_in, n_out)
            weights = rng.normal(size=shape) / math.sqrt(n_in)
            bias = rng.uniform(-0.1, 0.1, size=chart_shape + (n_out,))
            if name == "branch" and layer == depth:
                weights *= 0.0 if zero_readout else 0.05
                bias *= 0.0
            params[f"{name}_{layer}_w"] = jnp.asarray(weights)
            params[f"{name}_{layer}_b"] = jnp.asarray(bias)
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
    depth = len(params) // 4 - 1
    for layer in range(depth + 1):
        hidden = hidden @ params[f"branch_{layer}_w"] + params[f"branch_{layer}_b"]
        if layer < depth:
            hidden = jnp.tanh(hidden)
    return hidden.reshape(3, -1)


@lru_cache(maxsize=32)
def make_stage_functions(geometry, physics, scale: float = 1.0):
    """Return compiled batched value, (value, Laplacian), and outer Robin functions."""
    config.enable_jax_x64()
    mu = _physical_input(physics)
    b = physics.zPunc
    centers = jnp.array([[0.0, 0.0, b], [0.0, 0.0, -b], [0.0, 0.0, 0.0]])
    lengths = jnp.array([geometry.R0_0, geometry.R0_1, geometry.R0_ext])
    lengths2 = lengths * lengths

    def raw(params, coefficients, xyz):
        # The four smooth chart inputs resolve the center and approach a single
        # limit at infinity, allowing an isotropic leading u~1/r exterior tail.
        local = xyz - centers
        inv = 1.0 / (lengths2 + jnp.sum(local * local, axis=1))
        directions = (lengths * inv)[:, None] * local
        reciprocal_radius = lengths * jnp.sqrt(inv)
        hidden = jnp.column_stack((directions, reciprocal_radius))
        # The input width is a static part of the stage architecture. Deriving
        # the dispatch here also covers frozen prefixes and mixed-stage audits.
        input_width = params["trunk_0_w"].shape[1]
        if input_width == 6:
            lifts = reciprocal_radius[:2] * jnp.sqrt((1.0 + xyz @ xyz) / (1.0 + b * b))
            hidden = jnp.concatenate((hidden, jnp.broadcast_to(lifts, (3, 2))), axis=1)
        elif input_width != 4:
            raise ValueError(f"unsupported neural trunk input width {input_width}")
        depth = len(params) // 4 - 1
        for layer in range(depth + 1):
            hidden = (
                jnp.einsum("pi,pij->pj", hidden, params[f"trunk_{layer}_w"])
                + params[f"trunk_{layer}_b"]
            )
            if layer < depth:
                hidden = jnp.tanh(hidden)
        patch_raw = jnp.sum(coefficients * hidden, axis=1) / math.sqrt(hidden.shape[1])
        if input_width == 6:
            # A constant trainable patch readout can now represent the softened
            # two-puncture monopole after division by the global envelope.
            patch_raw = jnp.mean(lifts) * patch_raw
        weights = jax_operator.partition_weights(xyz, geometry, b)
        return scale * jnp.dot(weights, patch_raw)

    def values(params, xyz):
        c = _branch(params, mu)
        return jax.vmap(lambda x: raw(params, c, x) * jax.lax.rsqrt(1.0 + x @ x))(xyz)

    def jets(params, xyz):
        c = _branch(params, mu)
        return jax.vmap(
            lambda x: jax_operator.field_jets(lambda y: raw(params, c, y), x)
        )(xyz)

    def boundary(params, xyz):
        c = _branch(params, mu)
        return jax.vmap(lambda x: jax_operator.robin(lambda y: raw(params, c, y), x))(
            xyz
        )

    return jax.jit(values), jax.jit(jets), jax.jit(boundary)
