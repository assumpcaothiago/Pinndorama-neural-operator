"""Cancellation-free and algebraically axis-regularized 3D SinhSymTP operators."""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Any, Mapping

import numpy as np

from . import config, coordinates, generated_expressions


def _align_1d(arr: Any, ndim: int) -> Any:
    """Broadcast a 1D spatial coefficient array against ``(..., N)`` tensors."""

    if ndim <= 1:
        return arr
    return arr.reshape((1,) * (ndim - 1) + (-1,))


def precompute_2d_meridian_coefficients(
    xx0: Any,
    xx1: Any,
    geometry: config.Geometry,
    physics: config.Physics | None = None,
    *,
    compute_source: bool = True,
    xp=np,
) -> dict[str, Any]:
    """Precompute overflow-, cancellation-, and axis-singularity-free 3D coefficients.

    Under ``u = f / sqrt(1 + r^2)``, the flat-space divergence-form 3D SinhSymTP
    Laplacian satisfies ``div(J g^ij d_j (1 + r^2)^(-1/2)) == -3 J (1 + r^2)^(-5/2)``.
    Because ``SinhSymTP`` metric factors and ``r(xx0, xx1)`` are independent of
    ``xx2``, all operator coefficients live on the 2D meridian ``(xx0, xx1)``.

    For azimuthal harmonics ``m >= 1`` carrying the prolate cylindrical direction-cosine
    factor ``gamma_m = (eta(xx0) * sin(xx1))^m`` with ``eta = A / sqrt(A^2 + b^2)``,
    the singular azimuthal factor ``1 / (A * sin(xx1))`` cancels algebraically into
    ``c22_reg = (A' / (A^2 + b^2)) * (A^2 + b^2 sin^2(xx1)) * inv_s``, remaining finite
    and smooth even on ``xx0 = 0`` and ``xx1 in {0, pi}``.

    When ``compute_source=True`` and ``physics`` is provided, the z-axis Bowen--York
    source is decomposed exactly via 5 uniform azimuthal angles: ``psi_background`` is
    ``xx2``-independent and ``ADD_times_AUU`` is an exact degree-2 trigonometric
    polynomial in ``xx2`` for arbitrary 3D puncture momenta and spins.
    """

    parameters = config.source_parameter_dict(physics) if compute_source and physics is not None else None
    if xp is np:
        return _meridian_coefficients(xx0, xx1, geometry, parameters, xp=xp)
    config.enable_jax_x64()
    return _compiled_meridian(geometry)(xx0, xx1, parameters)


@lru_cache(maxsize=16)
def _compiled_meridian(geometry):
    """Reuse the same five-angle source kernel across physical cases on this geometry."""
    import jax
    import jax.numpy as jnp

    @jax.jit
    def coefficients(xx0, xx1, parameters):
        return _meridian_coefficients(xx0, xx1, geometry, parameters, xp=jnp)

    return coefficients


def _meridian_coefficients(xx0, xx1, geometry, parameters, *, xp):
    dtype = xp.float64
    xx0_flat = xp.asarray(xx0, dtype=dtype).reshape(-1)
    xx1_flat = xp.asarray(xx1, dtype=dtype).reshape(-1)

    bscale = float(geometry.bScale)
    sinhwaa = float(geometry.SINHWAA)
    b2 = bscale * bscale

    aa = coordinates.aa_from_xx0(xx0_flat, geometry, xp=xp)
    aa_d0 = coordinates.daa_dxx0(xx0_flat, geometry, xp=xp)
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
    h1_sq = aa * aa + b2 * (sin1 * sin1)
    vol_j = g1 * h1_sq * sin1

    k00 = c00 * inv_s
    k0 = c0 * inv_s - 2.0 * c00 * aa * aa_d0 * inv_s3
    k11 = c11 * inv_s
    k1 = c1 * inv_s + 2.0 * c11 * b2 * cos1 * sin1 * inv_s3
    k_f = -3.0 * vol_j * inv_s5

    ra2 = aa * aa + b2
    ra3 = ra2 * ra
    ra5 = ra3 * ra2
    eta = aa / ra
    eta_d0 = (aa_d0 / ra) * (b2 / ra2)
    eta_d00 = (aa / (sinhwaa * sinhwaa)) * (b2 / ra3) - (
        3.0 * aa * (aa_d0 * aa_d0) * b2 / ra5
    )

    c22_reg = (aa_d0 / ra2) * h1_sq * inv_s
    k22 = (aa_d0 * h1_sq / xp.maximum(aa * ra * sin1, 1.0e-300)) * inv_s

    result: dict[str, Any] = {
        "xx0": xx0_flat,
        "xx1": xx1_flat,
        "sin1": sin1,
        "cos1": cos1,
        "tanh0": tanh0,
        "inv_s": inv_s,
        "J": vol_j,
        "k00": k00,
        "k0": k0,
        "k11": k11,
        "k1": k1,
        "k22": k22,
        "k_f": k_f,
        "eta": eta,
        "eta_d0": eta_d0,
        "eta_d00": eta_d00,
        "c22_reg": c22_reg,
    }

    if parameters is not None:
        config.enable_jax_x64()
        import jax.numpy as jnp

        import jax

        phi5 = xp.asarray(np.linspace(-math.pi, math.pi, 5, endpoint=False, dtype=np.float64))
        if xp is np:
            # Legacy NumPy solvers and independent host audits use the pinned
            # symbolic JAX source, then explicitly retrieve its sampled values.
            x0, x1 = jnp.asarray(xx0_flat), jnp.asarray(xx1_flat)
            auu_slices = []
            for idx, phi_val in enumerate(phi5):
                psi, auu = generated_expressions.source_terms_with_parameters(
                    x0, x1, jnp.full_like(x0, phi_val), geometry, parameters)
                if idx == 0:
                    psi_background = jax.device_get(psi).reshape(-1)
                auu_slices.append(jax.device_get(auu).reshape(-1))
            auu_mat = np.stack(auu_slices, axis=-1)
        else:
            def at_angle(phi):
                return generated_expressions.source_terms_with_parameters(
                    xx0_flat, xx1_flat, jnp.full_like(xx0_flat, phi), geometry, parameters)

            psi, auu_mat = jax.vmap(at_angle, out_axes=-1)(phi5)
            psi_background = psi[:, 0]

        scale_j = 0.125 * vol_j
        result["psi_background"] = psi_background
        result["src_modes"] = (
            scale_j * xp.mean(auu_mat, axis=-1),
            scale_j * (0.4 * (auu_mat @ xp.cos(phi5))),
            scale_j * (0.4 * (auu_mat @ xp.sin(phi5))),
            scale_j * (0.4 * (auu_mat @ xp.cos(2.0 * phi5))),
            scale_j * (0.4 * (auu_mat @ xp.sin(2.0 * phi5))),
        )

    return result


def evaluate_source_coeff_on_phi_grid(
    src_modes: tuple[Any, Any, Any, Any, Any],
    xx2_1d: Any,
    *,
    xp=np,
) -> Any:
    """Reconstruct ``(J / 8) * ADD_times_AUU`` on a ``(N01, N2)`` tensor grid."""

    a0, a1c, a1s, a2c, a2s = src_modes
    phi = xp.asarray(xx2_1d, dtype=xp.float64).reshape(-1)
    c1 = xp.cos(phi)[None, :]
    s1 = xp.sin(phi)[None, :]
    c2 = xp.cos(2.0 * phi)[None, :]
    s2 = xp.sin(2.0 * phi)[None, :]
    return (
        a0[:, None]
        + a1c[:, None] * c1
        + a1s[:, None] * s1
        + a2c[:, None] * c2
        + a2s[:, None] * s2
    )


def evaluate_source_coeff_pointwise(
    src_modes: tuple[Any, Any, Any, Any, Any],
    xx2_flat: Any,
    *,
    xp=np,
) -> Any:
    """Reconstruct ``(J / 8) * ADD_times_AUU`` at scattered 3D points of shape ``(N,)``."""

    a0, a1c, a1s, a2c, a2s = src_modes
    phi = xp.asarray(xx2_flat, dtype=xp.float64).reshape(-1)
    return (
        a0
        + a1c * xp.cos(phi)
        + a1s * xp.sin(phi)
        + a2c * xp.cos(2.0 * phi)
        + a2s * xp.sin(2.0 * phi)
    )


def parity_power(m: int) -> int:
    """Return minimal parity/regularity power ``p(m) in {0, 1, 2}`` for azimuthal mode ``m``."""

    if m == 0:
        return 0
    return 1 if (m % 2 == 1) else 2


def gamma_m_and_jets(
    m: int, ops: Mapping[str, Any], *, xp=np
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Return ``(g, g0, g00, g1, g11, azim_coeff)`` for ``gamma_m = (eta * sin1)^m``."""

    eta = ops["eta"]
    if m == 0:
        ones = xp.ones_like(eta)
        zeros = xp.zeros_like(eta)
        return ones, zeros, zeros, zeros, zeros, zeros

    ed0 = ops["eta_d0"]
    ed00 = ops["eta_d00"]
    s1 = ops["sin1"]
    c1 = ops["cos1"]

    em = eta**m
    em1 = eta ** (m - 1)
    em2 = eta ** (m - 2) if m >= 2 else xp.zeros_like(eta)
    sm = s1**m
    sm1 = s1 ** (m - 1)
    sm2 = s1 ** (m - 2) if m >= 2 else xp.zeros_like(s1)

    dem = float(m) * em1 * ed0
    ddem = float(m * (m - 1)) * em2 * (ed0 * ed0) + float(m) * em1 * ed00
    dsm = float(m) * sm1 * c1
    ddsm = float(m * (m - 1)) * sm2 * (c1 * c1) - float(m) * sm

    g = em * sm
    g0 = dem * sm
    g00 = ddem * sm
    g1 = em * dsm
    g11 = em * ddsm
    azim_coeff = -float(m * m) * ops["c22_reg"] * (em1 * sm1)
    return g, g0, g00, g1, g11, azim_coeff


def apply_azimuthal_mode_operator(
    m: int,
    f_rad: Any,
    f_rad_0: Any,
    f_rad_00: Any,
    f_rad_1: Any,
    f_rad_11: Any,
    ops: Mapping[str, Any],
    *,
    xp=np,
) -> tuple[Any, Any]:
    """Apply the exact 3D linear operator to ``gamma_{p(m)} * F * {cos, sin}(m xx2)``.

    Uses the minimal parity/regularity exponent ``p(m) in {0, 1, 2}`` (``0`` for
    ``m = 0``, ``1`` for odd ``m``, ``2`` for even ``m >= 2``), satisfying all five
    ``SinhSymTP`` coordinate identifications while canceling ``1 / (A * sin(xx1))``
    algebraically without high-``m`` underflow near the punctures.
    """

    ndim = f_rad.ndim
    k00 = _align_1d(ops["k00"], ndim)
    k0 = _align_1d(ops["k0"], ndim)
    k11 = _align_1d(ops["k11"], ndim)
    k1 = _align_1d(ops["k1"], ndim)
    k_f = _align_1d(ops["k_f"], ndim)

    p = parity_power(m)
    if p == 0:
        lin = k00 * f_rad_00 + k0 * f_rad_0 + k11 * f_rad_11 + k1 * f_rad_1 + k_f * f_rad
        return f_rad, lin

    g, g0, g00, g1, g11, _az_p = gamma_m_and_jets(p, ops, xp=xp)
    gp1 = xp.ones_like(ops["eta"]) if p == 1 else (ops["eta"] * ops["sin1"])
    az = -float(m * m) * ops["c22_reg"] * gp1

    g = _align_1d(g, ndim)
    g0 = _align_1d(g0, ndim)
    g00 = _align_1d(g00, ndim)
    g1 = _align_1d(g1, ndim)
    g11 = _align_1d(g11, ndim)
    az = _align_1d(az, ndim)

    f_mode = g * f_rad
    f0_mode = g0 * f_rad + g * f_rad_0
    f00_mode = g00 * f_rad + 2.0 * g0 * f_rad_0 + g * f_rad_00
    f1_mode = g1 * f_rad + g * f_rad_1
    f11_mode = g11 * f_rad + 2.0 * g1 * f_rad_1 + g * f_rad_11

    lin = (
        k00 * f00_mode
        + k0 * f0_mode
        + k11 * f11_mode
        + k1 * f1_mode
        + k_f * f_mode
        + az * f_rad
    )
    return f_mode, lin


def precompute_outer_robin_2d_coefficients(
    outer_xx0: Any,
    outer_xx1: Any,
    geometry: config.Geometry,
    *,
    xp=np,
) -> dict[str, Any]:
    """Precompute cancellation-free 3D outer Robin coefficients ``(1 + r)(r u_r + u)``."""

    dtype = xp.float64
    xx0_flat = xp.asarray(outer_xx0, dtype=dtype).reshape(-1)
    xx1_flat = xp.asarray(outer_xx1, dtype=dtype).reshape(-1)

    r_out = coordinates.spherical_radius_from_xx(xx0_flat, xx1_flat, geometry, xp=xp)
    dr0, dr1, dt0, dt1 = coordinates.spherical_jacobian_from_xx(
        xx0_flat, xx1_flat, geometry, xp=xp
    )
    det = dr0 * dt1 - dt0 * dr1
    s2_o = 1.0 + r_out * r_out
    inv_so = 1.0 / xp.sqrt(s2_o)
    inv_so3 = inv_so / s2_o

    radial_scale = (1.0 + r_out) * r_out * inv_so
    rob_c0 = radial_scale * (dt1 / det)
    rob_c1 = -radial_scale * (dt0 / det)
    rob_cf = (1.0 + r_out) * inv_so3

    aa = coordinates.aa_from_xx0(xx0_flat, geometry, xp=xp)
    aa_d0 = coordinates.daa_dxx0(xx0_flat, geometry, xp=xp)
    b2 = float(geometry.bScale) ** 2
    ra2 = aa * aa + b2
    ra = xp.sqrt(ra2)
    eta = aa / ra
    eta_d0 = (aa_d0 / ra) * (b2 / ra2)

    return {
        "xx0": xx0_flat,
        "xx1": xx1_flat,
        "r_out": r_out,
        "sin1": xp.sin(xx1_flat),
        "cos1": xp.cos(xx1_flat),
        "eta": eta,
        "eta_d0": eta_d0,
        "rob_c0": rob_c0,
        "rob_c1": rob_c1,
        "rob_cf": rob_cf,
    }


def apply_azimuthal_mode_outer_robin(
    m: int,
    fo_rad: Any,
    fo_rad_0: Any,
    fo_rad_1: Any,
    rob_ops: Mapping[str, Any],
    *,
    xp=np,
) -> Any:
    """Apply the cancellation-free outer Robin operator to ``gamma_{p(m)} * F``."""

    ndim = fo_rad.ndim
    rob_c0 = _align_1d(rob_ops["rob_c0"], ndim)
    rob_c1 = _align_1d(rob_ops["rob_c1"], ndim)
    rob_cf = _align_1d(rob_ops["rob_cf"], ndim)

    p = parity_power(m)
    if p == 0:
        return rob_c0 * fo_rad_0 + rob_c1 * fo_rad_1 + rob_cf * fo_rad

    eo = rob_ops["eta"]
    eod0 = rob_ops["eta_d0"]
    so1 = rob_ops["sin1"]
    co1 = rob_ops["cos1"]
    em = eo**p
    em1 = eo ** (p - 1)
    sm = so1**p
    sm1 = so1 ** (p - 1)

    go = _align_1d(em * sm, ndim)
    go0 = _align_1d((float(p) * em1 * eod0) * sm, ndim)
    go1 = _align_1d(em * (float(p) * sm1 * co1), ndim)

    fo_mode = go * fo_rad
    fo0_mode = go0 * fo_rad + go * fo_rad_0
    fo1_mode = go1 * fo_rad + go * fo_rad_1
    return rob_c0 * fo0_mode + rob_c1 * fo1_mode + rob_cf * fo_mode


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
