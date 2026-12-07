"""Native ``xx``-coordinate loss for the SinhSymTP 2D experiment."""

from __future__ import annotations

from typing import Mapping

from . import config, coordinates, generated_expressions, model, operator

SourceTerms = tuple[object, object]


def _require_jax():
    config.enable_jax_x64()
    import jax
    import jax.numpy as jnp

    return jax, jnp


def precompute_source_terms(
    xx0,
    xx1,
    *,
    AMAX: float = config.AMAX,
    bScale: float = config.bScale,
    SINHWAA: float = config.SINHWAA,
    physics: Mapping[str, float] | None = None,
) -> SourceTerms:
    """Return fixed-grid NRPy source terms for residual collocation points."""

    _jax, jnp = _require_jax()
    xx0_flat = jnp.asarray(xx0, dtype=config.jax_dtype()).reshape(-1)
    xx1_flat = jnp.asarray(xx1, dtype=config.jax_dtype()).reshape(-1)
    source_parameters = config.DEFAULT_PHYSICS if physics is None else dict(physics)
    psi_background, add_times_auu = generated_expressions.source_terms_jax(
        xx0_flat,
        xx1_flat,
        0.0,
        AMAX=AMAX,
        bScale=bScale,
        SINHWAA=SINHWAA,
        **source_parameters,
    )
    return (
        jnp.asarray(psi_background, dtype=config.jax_dtype()).reshape(-1),
        jnp.asarray(add_times_auu, dtype=config.jax_dtype()).reshape(-1),
    )


def regularized_residual(
    params,
    xx0,
    xx1,
    *,
    source_terms: SourceTerms | None = None,
    AMAX: float = config.AMAX,
    bScale: float = config.bScale,
    SINHWAA: float = config.SINHWAA,
    physics: Mapping[str, float] | None = None,
):
    """Vectorized cancellation-free divergence-form ``J R_H`` on native points."""

    _jax, jnp = _require_jax()
    xx0_flat = jnp.asarray(xx0, dtype=config.jax_dtype()).reshape(-1)
    xx1_flat = jnp.asarray(xx1, dtype=config.jax_dtype()).reshape(-1)
    if source_terms is None:
        source_terms = precompute_source_terms(
            xx0_flat,
            xx1_flat,
            AMAX=AMAX,
            bScale=bScale,
            SINHWAA=SINHWAA,
            physics=physics,
        )
    ops = operator.precompute_pde_coefficients(
        xx0_flat,
        xx1_flat,
        AMAX=AMAX,
        bScale=bScale,
        SINHWAA=SINHWAA,
        physics=physics,
        source_terms=source_terms,
        xp=jnp,
    )
    f, f0, f00, f1, f11 = model.raw_and_xx_jets(params, xx0_flat, xx1_flat, xp=jnp)
    return operator.regularized_residual_from_raw_jets(f, f0, f00, f1, f11, ops)


def residual_loss(
    params,
    xx0,
    xx1,
    *,
    source_terms: SourceTerms | None = None,
    AMAX: float = config.AMAX,
    bScale: float = config.bScale,
    SINHWAA: float = config.SINHWAA,
    physics: Mapping[str, float] | None = None,
):
    """Mean-square divergence-form ``J R_H`` on native collocation points."""

    _jax, jnp = _require_jax()
    residual = regularized_residual(
        params,
        xx0,
        xx1,
        source_terms=source_terms,
        AMAX=AMAX,
        bScale=bScale,
        SINHWAA=SINHWAA,
        physics=physics,
    )
    return jnp.mean(residual * residual)


def outer_robin_boundary_residual(
    params,
    xx0,
    xx1,
    *,
    AMAX: float = config.AMAX,
    bScale: float = config.bScale,
    SINHWAA: float = config.SINHWAA,
):
    """Vectorized cancellation-free scaled outer Robin residual over boundary samples."""

    _jax, jnp = _require_jax()
    xx0_flat = jnp.asarray(xx0, dtype=config.jax_dtype()).reshape(-1)
    xx1_flat = jnp.asarray(xx1, dtype=config.jax_dtype()).reshape(-1)
    rob_ops = operator.precompute_outer_robin_coefficients(
        xx0_flat,
        xx1_flat,
        AMAX=AMAX,
        bScale=bScale,
        SINHWAA=SINHWAA,
        xp=jnp,
    )
    f, f0, _f00, f1, _f11 = model.raw_and_xx_jets(params, xx0_flat, xx1_flat, xp=jnp)
    return operator.outer_robin_from_raw_jets(f, f0, f1, rob_ops)


def outer_robin_boundary_loss(
    params,
    xx0_samples=None,
    xx1_samples=None,
    *,
    AMAX: float = config.AMAX,
    bScale: float = config.bScale,
    SINHWAA: float = config.SINHWAA,
):
    """Mean-square scaled outer Robin falloff condition."""

    _jax, jnp = _require_jax()
    if xx0_samples is None or xx1_samples is None:
        xx0_samples, xx1_samples = coordinates.outer_robin_boundary_samples(xp=jnp)
    residual = outer_robin_boundary_residual(
        params,
        xx0_samples,
        xx1_samples,
        AMAX=AMAX,
        bScale=bScale,
        SINHWAA=SINHWAA,
    )
    return jnp.mean(residual * residual)


def jax_vmap_model(
    params,
    xx0,
    xx1,
    *,
    AMAX: float = config.AMAX,
    bScale: float = config.bScale,
    SINHWAA: float = config.SINHWAA,
):
    """Vectorized scalar model helper."""

    _jax, jnp = _require_jax()
    xx0_flat = jnp.asarray(xx0, dtype=config.jax_dtype()).reshape(-1)
    xx1_flat = jnp.asarray(xx1, dtype=config.jax_dtype()).reshape(-1)
    native = jnp.stack((xx0_flat, xx1_flat), axis=1)
    return model.forward(
        params,
        native,
        amax=AMAX,
        bscale=bScale,
        sinhwaa=SINHWAA,
    )[:, 0]


def theta_inner_parity_loss(
    params,
    xx0_samples=None,
    delta_samples=None,
    *,
    AMAX: float = config.AMAX,
    bScale: float = config.bScale,
    SINHWAA: float = config.SINHWAA,
):
    """Scalar parity loss at the lower and upper theta inner boundaries."""

    _jax, jnp = _require_jax()
    if xx0_samples is None or delta_samples is None:
        xx0_samples, delta_samples = coordinates.theta_inner_parity_samples(xp=jnp)
    xx0 = jnp.asarray(xx0_samples, dtype=config.jax_dtype()).reshape(-1)
    delta = jnp.asarray(delta_samples, dtype=config.jax_dtype()).reshape(-1)

    lower_inside = jax_vmap_model(
        params, xx0, delta, AMAX=AMAX, bScale=bScale, SINHWAA=SINHWAA
    )
    lower_outside = jax_vmap_model(
        params, xx0, -delta, AMAX=AMAX, bScale=bScale, SINHWAA=SINHWAA
    )
    upper_inside = jax_vmap_model(
        params, xx0, jnp.pi - delta, AMAX=AMAX, bScale=bScale, SINHWAA=SINHWAA
    )
    upper_outside = jax_vmap_model(
        params, xx0, jnp.pi + delta, AMAX=AMAX, bScale=bScale, SINHWAA=SINHWAA
    )
    return 0.5 * (
        jnp.mean((lower_outside - lower_inside) ** 2)
        + jnp.mean((upper_outside - upper_inside) ** 2)
    )


def compute_loss(
    params,
    xx0,
    xx1,
    *,
    parity_xx0=None,
    parity_delta=None,
    outer_xx0=None,
    outer_xx1=None,
    source_terms: SourceTerms | None = None,
    AMAX: float = config.AMAX,
    bScale: float = config.bScale,
    SINHWAA: float = config.SINHWAA,
    physics: Mapping[str, float] | None = None,
    interior_weight: float = 1.0,
    theta_parity_weight: float = 1.0,
    outer_robin_weight: float = 1.0,
):
    """Return total native loss and named components."""

    residual = residual_loss(
        params,
        xx0,
        xx1,
        source_terms=source_terms,
        AMAX=AMAX,
        bScale=bScale,
        SINHWAA=SINHWAA,
        physics=physics,
    )
    parity = theta_inner_parity_loss(
        params,
        parity_xx0,
        parity_delta,
        AMAX=AMAX,
        bScale=bScale,
        SINHWAA=SINHWAA,
    )
    outer = outer_robin_boundary_loss(
        params,
        outer_xx0,
        outer_xx1,
        AMAX=AMAX,
        bScale=bScale,
        SINHWAA=SINHWAA,
    )
    total = (
        interior_weight * residual
        + theta_parity_weight * parity
        + outer_robin_weight * outer
    )
    return total, {
        "residual_loss": residual,
        "theta_inner_parity_loss": parity,
        "outer_robin_boundary_loss": outer,
    }
