"""Cancellation-free 2D SinhSymTP Hamiltonian residual and outer Robin operators."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from . import config, coordinates, generated_expressions

SourceTerms = tuple[Any, Any]


def precompute_pde_coefficients(
    xx0: Any,
    xx1: Any,
    *,
    AMAX: float = config.AMAX,
    bScale: float = config.bScale,
    SINHWAA: float = config.SINHWAA,
    physics: Mapping[str, float] | None = None,
    source_terms: SourceTerms | None = None,
    xp=np,
) -> dict[str, Any]:
    """Precompute overflow- and cancellation-free coefficients for ``J R_H``.

    Under the ``smooth_inverse_radius`` ansatz ``u = f / sqrt(1 + r^2)``,
    expanding the divergence-form Laplace operator in flat Euclidean space
    satisfies ``div(J g^ij d_j (1 + r^2)^(-1/2)) == -3 J (1 + r^2)^(-5/2)``
    identically, eliminating 12-digit large-radius floating-point cancellation.
    """

    dtype = xp.float64
    xx0_flat = xp.asarray(xx0, dtype=dtype).reshape(-1)
    xx1_flat = xp.asarray(xx1, dtype=dtype).reshape(-1)

    amax = float(AMAX)
    bscale = float(bScale)
    sinhwaa = float(SINHWAA)
    b2 = bscale * bscale

    aa = coordinates.aa_from_xx0(xx0_flat, amax=amax, sinhwaa=sinhwaa, xp=xp)
    aa_d0 = coordinates.daa_dxx0(xx0_flat, amax=amax, sinhwaa=sinhwaa, xp=xp)
    ra = xp.sqrt(aa * aa + b2)
    sin1 = xp.sin(xx1_flat)
    cos1 = xp.cos(xx1_flat)

    s2 = 1.0 + aa * aa + b2 * (cos1 * cos1)
    inv_s = 1.0 / xp.sqrt(s2)
    inv_s3 = inv_s / s2
    inv_s5 = inv_s3 / s2

    arg0 = xx0_flat / sinhwaa
    cosh0 = xp.cosh(arg0)
    tanh0 = xp.tanh(arg0)
    c00 = sinhwaa * ra * tanh0 * sin1
    c0 = (aa * aa / ra + ra / (cosh0 * cosh0)) * sin1
    g1 = aa * aa_d0 / ra
    c11 = g1 * sin1
    c1 = g1 * cos1
    vol_j = g1 * (aa * aa + b2 * (sin1 * sin1)) * sin1

    k00 = c00 * inv_s
    k0 = c0 * inv_s - 2.0 * c00 * aa * aa_d0 * inv_s3
    k11 = c11 * inv_s
    k1 = c1 * inv_s + 2.0 * c11 * b2 * cos1 * sin1 * inv_s3
    k_f = -3.0 * vol_j * inv_s5

    if source_terms is None:
        source_parameters = (
            config.DEFAULT_PHYSICS if physics is None else dict(physics)
        )
        if xp is np:
            psi_bg, add_auu = generated_expressions.source_terms_numpy(
                xx0_flat,
                xx1_flat,
                0.0,
                AMAX=amax,
                bScale=bscale,
                SINHWAA=sinhwaa,
                **source_parameters,
            )
        else:
            psi_bg, add_auu = generated_expressions.source_terms_jax(
                xx0_flat,
                xx1_flat,
                0.0,
                AMAX=amax,
                bScale=bscale,
                SINHWAA=sinhwaa,
                **source_parameters,
            )
    else:
        psi_bg, add_auu = source_terms

    psi_background = xp.asarray(psi_bg, dtype=dtype).reshape(-1)
    add_times_auu = xp.asarray(add_auu, dtype=dtype).reshape(-1)
    src_coeff = 0.125 * vol_j * add_times_auu

    return {
        "xx0": xx0_flat,
        "xx1": xx1_flat,
        "sin1": sin1,
        "tanh0": tanh0,
        "inv_s": inv_s,
        "k00": k00,
        "k0": k0,
        "k11": k11,
        "k1": k1,
        "k_f": k_f,
        "J": vol_j,
        "psi_background": psi_background,
        "add_times_auu": add_times_auu,
        "src_coeff": src_coeff,
    }


def nonlinear_source(u: Any, psi_background: Any, src_coeff: Any) -> Any:
    """Evaluate ``(J / 8) * ADD_times_AUU * (psi_background + u)^(-7)``."""

    return src_coeff * ((psi_background + u) ** -7)


def nonlinear_source_and_du(
    u: Any, psi_background: Any, src_coeff: Any
) -> tuple[Any, Any]:
    """Evaluate nonlinear source term and exact derivative with respect to ``u``."""

    total_psi = psi_background + u
    inv_psi = 1.0 / total_psi
    inv_psi7 = inv_psi**7
    val = src_coeff * inv_psi7
    dval_du = -7.0 * val * inv_psi
    return val, dval_du


def linear_operator_from_raw_jets(
    f: Any,
    f0: Any,
    f00: Any,
    f1: Any,
    f11: Any,
    ops: Mapping[str, Any],
) -> Any:
    """Evaluate the linear divergence-form Laplacian part of ``J R_H`` from raw 2-jets."""

    return (
        ops["k00"] * f00
        + ops["k0"] * f0
        + ops["k11"] * f11
        + ops["k1"] * f1
        + ops["k_f"] * f
    )


def regularized_residual_from_raw_jets(
    f: Any,
    f0: Any,
    f00: Any,
    f1: Any,
    f11: Any,
    ops: Mapping[str, Any],
) -> Any:
    """Evaluate cancellation-free ``J R_H`` from raw field 2-jets ``(f, f0, f00, f1, f11)``."""

    u = f * ops["inv_s"]
    return linear_operator_from_raw_jets(f, f0, f00, f1, f11, ops) + nonlinear_source(
        u, ops["psi_background"], ops["src_coeff"]
    )


def precompute_outer_robin_coefficients(
    outer_xx0: Any,
    outer_xx1: Any,
    *,
    AMAX: float = config.AMAX,
    bScale: float = config.bScale,
    SINHWAA: float = config.SINHWAA,
    xp=np,
) -> dict[str, Any]:
    """Precompute cancellation-free coefficients for ``(1 + r)(r u_r + u)``.

    For ``u = f / sqrt(1 + r^2)`` at fixed spherical polar angle,
    ``r u_r + u = (r / sqrt(1 + r^2)) f_r + f / (1 + r^2)^(3/2)``,
    avoiding 12-digit cancellation between ``r u_r`` and ``u`` at ``r = AMAX``.
    """

    dtype = xp.float64
    xx0_flat = xp.asarray(outer_xx0, dtype=dtype).reshape(-1)
    xx1_flat = xp.asarray(outer_xx1, dtype=dtype).reshape(-1)

    amax = float(AMAX)
    bscale = float(bScale)
    sinhwaa = float(SINHWAA)

    r_out = coordinates.spherical_radius_from_xx(
        xx0_flat, xx1_flat, amax=amax, bscale=bscale, sinhwaa=sinhwaa, xp=xp
    )
    dr0, dr1, dt0, dt1 = coordinates.spherical_jacobian_from_xx(
        xx0_flat, xx1_flat, amax=amax, bscale=bscale, sinhwaa=sinhwaa, xp=xp
    )
    det = dr0 * dt1 - dt0 * dr1
    s2_o = 1.0 + r_out * r_out
    inv_so = 1.0 / xp.sqrt(s2_o)
    inv_so3 = inv_so / s2_o

    radial_scale = (1.0 + r_out) * r_out * inv_so
    rob_c0 = radial_scale * (dt1 / det)
    rob_c1 = -radial_scale * (dt0 / det)
    rob_cf = (1.0 + r_out) * inv_so3

    return {
        "xx0": xx0_flat,
        "xx1": xx1_flat,
        "r_out": r_out,
        "rob_c0": rob_c0,
        "rob_c1": rob_c1,
        "rob_cf": rob_cf,
    }


def outer_robin_from_raw_jets(
    f: Any,
    f0: Any,
    f1: Any,
    rob_ops: Mapping[str, Any],
) -> Any:
    """Evaluate cancellation-free ``(1 + r)(r u_r + u)`` from raw field 1-jets."""

    return rob_ops["rob_c0"] * f0 + rob_ops["rob_c1"] * f1 + rob_ops["rob_cf"] * f
