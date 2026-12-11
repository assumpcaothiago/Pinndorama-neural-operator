"""Three-patch all-spherical ``SinhSpherical`` maps, C^6 smoothsteps, and grids."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import config


def sinh_map_r_and_derivs(
    s: np.ndarray, *, length: float, width: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(r, dr_ds, d2r_ds2, s_over_r_dr)`` for ``r(s) = L sinh(s/h)/sinh(1/h)``.

    Uses exact hyperbolic identities so ``s_over_r_dr = s / (r * r'(s))`` evaluates
    smoothly to its exact finite center limit ``[h sinh(1/h) / L]^2`` at ``s = 0``.
    """

    s_arr = np.asarray(s, dtype=np.float64)
    h = float(width)
    L = float(length)
    inv_h = 1.0 / h

    if inv_h < 300.0:
        sinh_inv_h = math.sinh(inv_h)
        scale = L / sinh_inv_h
        u = s_arr * inv_h
        sinh_u = np.sinh(u)
        cosh_u = np.cosh(u)
        r = scale * sinh_u
        dr_ds = (scale * inv_h) * cosh_u
        d2r_ds2 = (scale * inv_h * inv_h) * sinh_u
        r0p = scale * inv_h
    else:
        # Overflow-safe branch for ultra-small sinhw.
        u = s_arr * inv_h
        e_shift = np.exp((s_arr - 1.0) * inv_h)
        e_neg2u = np.exp(-2.0 * u)
        denom = -math.expm1(-2.0 * inv_h)
        r = L * e_shift * (1.0 - e_neg2u) / denom
        dr_ds = (L * inv_h) * e_shift * (1.0 + e_neg2u) / denom
        d2r_ds2 = (L * inv_h * inv_h) * e_shift * (1.0 - e_neg2u) / denom
        r0p = (2.0 * L * inv_h) * math.exp(-inv_h) / denom

    # Exact identity: s / (r(s) * r'(s)) = (1 / r'(0)^2) * (2u / sinh(2u)).
    two_u = 2.0 * u
    small = np.abs(two_u) < 1.0e-3
    safe_two_u = np.where(small, 1.0, two_u)
    ratio = np.where(
        small,
        1.0 - (two_u * two_u) / 6.0 + 7.0 * (two_u**4) / 360.0,
        safe_two_u / np.sinh(np.minimum(safe_two_u, 700.0)),
    )
    # Guard large 2u where 2u / sinh(2u) underflows smoothly to 0.
    ratio = np.where(two_u > 700.0, 0.0, ratio)
    s_over_r_dr = (1.0 / (r0p * r0p)) * ratio
    return r, dr_ds, d2r_ds2, s_over_r_dr


def sinh_map_s_from_r(r: np.ndarray, *, length: float, width: float) -> np.ndarray:
    """Inverse of ``r(s) = L sinh(s/h)/sinh(1/h)`` for ``r >= 0``."""

    r_arr = np.maximum(np.asarray(r, dtype=np.float64), 0.0)
    h = float(width)
    L = float(length)
    inv_h = 1.0 / h
    if inv_h < 300.0:
        return h * np.arcsinh((r_arr / L) * math.sinh(inv_h))
    # For large 1/h: arcsinh(y) = log(y + sqrt(y^2 + 1)) with log(sinh(1/h)) = 1/h - log(2).
    y_over_exp = 0.5 * (r_arr / L) * (-math.expm1(-2.0 * inv_h))
    positive = y_over_exp > 0.0
    out = np.zeros_like(r_arr, dtype=np.float64)
    if np.any(positive):
        yp = y_over_exp[positive]
        # log(2 * y) = 1/h + log(2 * y_over_exp)
        out[positive] = h * (inv_h + np.log(2.0 * yp))
    return out


def smoothstep_c6_poly(t: np.ndarray) -> np.ndarray:
    """Degree-13 regularized beta polynomial ``S_6(t) = I_t(7, 7)`` on ``[0, 1]``."""

    t_arr = np.asarray(t, dtype=np.float64)
    t2 = t_arr * t_arr
    t3 = t2 * t_arr
    t4 = t2 * t2
    t5 = t4 * t_arr
    t6 = t3 * t3
    t7 = t6 * t_arr
    return t7 * (
        1716.0
        - 9009.0 * t_arr
        + 20020.0 * t2
        - 24024.0 * t3
        + 16380.0 * t4
        - 6006.0 * t5
        + 924.0 * t6
    )


def partition_window_and_derivs(
    r_local: np.ndarray, r1: float, r2: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(chi, one_minus_chi, dchi_dr, d2chi_dr2, lap_chi)`` with exact C^6 endpoints.

    Evaluates ``chi`` and ``1 - chi`` from the nearer endpoint using exact symmetry
    ``chi(t) = S_6(1 - t)`` and ``1 - chi(t) = S_6(t)`` so neither suffers float64
    cancellation near ``r = r1`` or ``r = r2``.
    """

    r_arr = np.asarray(r_local, dtype=np.float64)
    width = float(r2 - r1)
    if not (width > 0.0 and r1 > 0.0):
        raise ValueError("partition window requires 0 < r1 < r2")

    chi = np.zeros_like(r_arr, dtype=np.float64)
    one_minus_chi = np.ones_like(r_arr, dtype=np.float64)
    dchi_dr = np.zeros_like(r_arr, dtype=np.float64)
    d2chi_dr2 = np.zeros_like(r_arr, dtype=np.float64)
    lap_chi = np.zeros_like(r_arr, dtype=np.float64)

    core = r_arr <= r1
    chi[core] = 1.0
    one_minus_chi[core] = 0.0

    ann = (r_arr > r1) & (r_arr < r2)
    if np.any(ann):
        ra = r_arr[ann]
        t = (ra - r1) / width
        omt = (r2 - ra) / width

        lo = t <= 0.5
        chi_a = np.empty_like(ra)
        omc_a = np.empty_like(ra)
        if np.any(lo):
            s_lo = smoothstep_c6_poly(t[lo])
            omc_a[lo] = s_lo
            chi_a[lo] = 1.0 - s_lo
        if np.any(~lo):
            s_hi = smoothstep_c6_poly(omt[~lo])
            chi_a[~lo] = s_hi
            omc_a[~lo] = 1.0 - s_hi

        prod = t * omt
        prod5 = prod**5
        prod6 = prod5 * prod
        s_prime = 12012.0 * prod6
        s_dprime = 72072.0 * prod5 * (1.0 - 2.0 * t)

        inv_w = 1.0 / width
        dc = -s_prime * inv_w
        d2c = -s_dprime * (inv_w * inv_w)
        lap_c = d2c + (2.0 / ra) * dc

        chi[ann] = chi_a
        one_minus_chi[ann] = omc_a
        dchi_dr[ann] = dc
        d2chi_dr2[ann] = d2c
        lap_chi[ann] = lap_c

    return chi, one_minus_chi, dchi_dr, d2chi_dr2, lap_chi


def partition_of_unity_meridian(
    rho: np.ndarray,
    z: np.ndarray,
    geometry: config.Geometry,
    z_punc: float,
) -> dict[str, np.ndarray]:
    """Evaluate local radii, angles, and C^6 Partition of Unity on ``(rho, z)``."""

    rho_a = np.asarray(rho, dtype=np.float64)
    z_a = np.asarray(z, dtype=np.float64)
    b = float(z_punc)

    r_glob = np.hypot(rho_a, z_a)
    r0 = np.hypot(rho_a, z_a - b)
    r1 = np.hypot(rho_a, z_a + b)

    # Smooth unit-circle fallback (cos=1, sin=0) when a chart radius vanishes.
    cos_ext = np.where(r_glob > 0.0, z_a / np.where(r_glob > 0.0, r_glob, 1.0), 1.0)
    sin_ext = np.where(r_glob > 0.0, rho_a / np.where(r_glob > 0.0, r_glob, 1.0), 0.0)
    cos_0 = np.where(r0 > 0.0, (z_a - b) / np.where(r0 > 0.0, r0, 1.0), 1.0)
    sin_0 = np.where(r0 > 0.0, rho_a / np.where(r0 > 0.0, r0, 1.0), 0.0)
    cos_1 = np.where(r1 > 0.0, (z_a + b) / np.where(r1 > 0.0, r1, 1.0), 1.0)
    sin_1 = np.where(r1 > 0.0, rho_a / np.where(r1 > 0.0, r1, 1.0), 0.0)

    chi_0, omc_0, dchi_0, d2chi_0, lap_0 = partition_window_and_derivs(
        r0, geometry.R1_0, geometry.R2_0
    )
    chi_1, omc_1, dchi_1, d2chi_1, lap_1 = partition_window_and_derivs(
        r1, geometry.R1_1, geometry.R2_1
    )

    # Disjoint balls => inside ball 0, chi_1 == 0 so chi_ext == 1 - chi_0 == omc_0!
    # Inside ball 1, chi_0 == 0 so chi_ext == 1 - chi_1 == omc_1!
    in_b0 = r0 < geometry.R2_0
    in_b1 = r1 < geometry.R2_1
    chi_ext = np.ones_like(r_glob, dtype=np.float64)
    chi_ext[in_b0] = omc_0[in_b0]
    chi_ext[in_b1] = omc_1[in_b1]

    return {
        "rho": rho_a,
        "z": z_a,
        "r_ext": r_glob,
        "cos_ext": cos_ext,
        "sin_ext": sin_ext,
        "r_0": r0,
        "cos_0": cos_0,
        "sin_0": sin_0,
        "r_1": r1,
        "cos_1": cos_1,
        "sin_1": sin_1,
        "chi_0": chi_0,
        "dchi_0": dchi_0,
        "d2chi_0": d2chi_0,
        "lap_chi_0": lap_0,
        "chi_1": chi_1,
        "dchi_1": dchi_1,
        "d2chi_1": d2chi_1,
        "lap_chi_1": lap_1,
        "chi_ext": chi_ext,
    }


def physical_weight_q(
    r_glob: np.ndarray,
    geometry: config.Geometry,
    loss_cfg: config.LossConfig,
) -> np.ndarray:
    """Evaluate the chart-independent physical scalar weight ``q(r)`` from §4.1.

    ``q(r) == 1.0`` throughout both ball supports (including overlap annuli),
    transitioning smoothly in ``log(r)`` over ``[q_transition_r_start, q_transition_r_end]``
    to ``q_far(r) = r^2 * r'_ext(s_ext(r))``.
    """

    r_arr = np.asarray(r_glob, dtype=np.float64)
    r_start = float(loss_cfg.q_transition_r_start)
    r_end = float(loss_cfg.q_transition_r_end)

    q = np.ones_like(r_arr, dtype=np.float64)
    outer_mask = r_arr > r_start
    if np.any(outer_mask):
        ro = r_arr[outer_mask]
        so = sinh_map_s_from_r(ro, length=geometry.AMAX, width=geometry.sinhw_ext)
        _, dro_ds, _, _ = sinh_map_r_and_derivs(
            so, length=geometry.AMAX, width=geometry.sinhw_ext
        )
        q_far = (ro * ro) * dro_ds

        blend = np.ones_like(ro, dtype=np.float64)
        trans = ro < r_end
        if np.any(trans):
            tau = (np.log(ro[trans]) - math.log(r_start)) / (
                math.log(r_end) - math.log(r_start)
            )
            blend[trans] = smoothstep_c6_poly(tau)
        q[outer_mask] = 1.0 + blend * (q_far - 1.0)
    return q


def cell_centers_1d(lo: float, hi: float, count: int) -> np.ndarray:
    spacing = (float(hi) - float(lo)) / float(count)
    return (float(lo) + (np.arange(count, dtype=np.float64) + 0.5) * spacing).astype(
        np.float64, copy=False
    )


def midpoint_1d(centers: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Half-cell shifted disjoint 1D grid for anti-alias guard evaluation."""

    count = int(centers.size)
    spacing = (float(hi) - float(lo)) / float(count)
    shift = 0.5 * spacing * np.where(np.arange(count) < count - 1, 1.0, -1.0)
    return np.clip(centers + shift, float(lo) + 1.0e-10, float(hi) - 1.0e-10).astype(
        np.float64, copy=False
    )


def midpoint_periodic_1d(centers: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Half-cell shifted periodic azimuthal grid on ``[lo, hi)``."""

    count = int(centers.size)
    period = float(hi) - float(lo)
    spacing = period / float(count)
    return (float(lo) + np.mod(centers - float(lo) + 0.5 * spacing, period)).astype(
        np.float64, copy=False
    )


def focus_inner_shells(radial, mass, horizon_radius):
    """Move M/2 to the estimated horizon and join the original map smoothly at M."""
    if not 0 < horizon_radius <= mass/2 or not math.isfinite(mass):
        raise ValueError("expected a positive finite mass and a horizon radius up to half that mass")
    r, dr, d2r, center_factor = radial
    k = 2*horizon_radius/mass
    if k == 1:
        return radial
    # Quintic smoothstep gives zero first and second derivatives at both joins.
    t = np.clip(2*r/mass - 1, 0., 1.)
    scale = np.where(r >= mass, 1., k + (1-k)*t**3*(10 - 15*t + 6*t*t))
    ds = (1-k)*(2/mass)*30*t**2*(1-t)**2
    d2s = (1-k)*(2/mass)**2*60*t*(1-t)*(1-2*t)
    first = scale + r*ds
    second = 2*ds + r*d2s
    return r*scale, dr*first, d2r*first + dr**2*second, center_factor/(scale*first)


def build_patch_meridian_grid(
    patch: str,
    n_s: int,
    n_theta: int,
    n_phi: int,
    geometry: config.Geometry,
    z_punc: float,
    loss_cfg: config.LossConfig,
    *,
    shifted: bool = False,
    sampling_width: float | None = None,
    inner_horizon: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Build 2D meridian coordinates, Jacobians, and chart-independent row weights."""

    s_1d = cell_centers_1d(0.0, 1.0, n_s)
    th_1d = cell_centers_1d(0.0, math.pi, n_theta)
    if shifted:
        s_1d = midpoint_1d(s_1d, 0.0, 1.0)
        th_1d = midpoint_1d(th_1d, 0.0, math.pi)

    ds = 1.0 / float(n_s)
    dth = math.pi / float(n_theta)
    dphi = (2.0 * math.pi) / float(n_phi)
    dxi = ds * dth * dphi

    if patch == "ball_0":
        length, width, z_center = geometry.R2_0, geometry.sinhw_0, float(z_punc)
    elif patch == "ball_1":
        length, width, z_center = geometry.R2_1, geometry.sinhw_1, -float(z_punc)
    elif patch == "ext":
        length, width, z_center = geometry.AMAX, geometry.sinhw_ext, 0.0
    else:
        raise ValueError(f"unknown patch name: {patch!r}")

    radial = sinh_map_r_and_derivs(
        s_1d, length=length, width=width if sampling_width is None else sampling_width
    )
    if inner_horizon is not None:
        if patch == "ext" or inner_horizon[0] >= length:
            raise ValueError("inner horizon sampling requires a puncture ball extending beyond one mass")
        radial = focus_inner_shells(radial, *inner_horizon)
    r_1d, dr_1d, d2r_1d, s_over_r_dr_1d = radial
    sin_1d = np.sin(th_1d)
    cos_1d = np.cos(th_1d)

    ss, tt = np.meshgrid(s_1d, th_1d, indexing="ij")
    rr, sth = np.meshgrid(r_1d, sin_1d, indexing="ij")
    dr_g, cth = np.meshgrid(dr_1d, cos_1d, indexing="ij")
    d2r_g, _ = np.meshgrid(d2r_1d, sin_1d, indexing="ij")
    srd_g, _ = np.meshgrid(s_over_r_dr_1d, sin_1d, indexing="ij")

    rho_all = (rr * sth).reshape(-1)
    z_all = (z_center + rr * cth).reshape(-1)
    s_all = ss.reshape(-1)
    th_all = tt.reshape(-1)
    r_all = rr.reshape(-1)
    dr_all = dr_g.reshape(-1)
    d2r_all = d2r_g.reshape(-1)
    srd_all = srd_g.reshape(-1)
    sin_all = sth.reshape(-1)
    cos_all = cth.reshape(-1)

    pu = partition_of_unity_meridian(rho_all, z_all, geometry, z_punc)

    if patch == "ext":
        # Skip exterior points strictly inside masked puncture cores before computing intermediates.
        keep = pu["chi_ext"] > 0.0
    elif patch == "ball_0":
        keep = pu["chi_0"] > 0.0
    else:
        keep = pu["chi_1"] > 0.0

    pu_kept = {k: v[keep] for k, v in pu.items()}
    s_k = s_all[keep]
    th_k = th_all[keep]
    r_k = r_all[keep]
    dr_k = dr_all[keep]
    d2r_k = d2r_all[keep]
    srd_k = srd_all[keep]
    sin_k = sin_all[keep]
    cos_k = cos_all[keep]

    jac_k = (r_k * r_k) * dr_k * sin_k
    p_cov = (
        pu_kept["chi_0"]
        if patch == "ball_0"
        else pu_kept["chi_1"]
        if patch == "ball_1"
        else pu_kept["chi_ext"]
    )
    q_k = physical_weight_q(pu_kept["r_ext"], geometry, loss_cfg)

    # Exact identity from §4.1:
    #   W_alpha * (J_alpha * R_H) = sqrt(p_alpha * q * dxi / J_alpha) * (J_alpha * R_H)
    #                             = sqrt(p_alpha * q * J_alpha * dxi) * R_H
    # Evaluating the factor multiplying R_H directly avoids any 0/0 division by J_alpha.
    row_weight_on_rh = np.sqrt(np.maximum(p_cov * q_k * jac_k * dxi, 0.0))

    return {
        "patch": patch,
        "n_s": int(n_s),
        "n_theta": int(n_theta),
        "n_phi": int(n_phi),
        "ds": ds,
        "dtheta": dth,
        "dphi": dphi,
        "dxi": dxi,
        "s": s_k,
        "theta": th_k,
        "r_local": r_k,
        "dr_ds": dr_k,
        "d2r_ds2": d2r_k,
        "s_over_r_dr": srd_k,
        "sin_local": sin_k,
        "cos_local": cos_k,
        "J": jac_k,
        "p_coverage": p_cov,
        "q": q_k,
        "row_weight_on_rh": row_weight_on_rh,
        "pu": pu_kept,
    }


def build_outer_robin_meridian(
    n_theta: int,
    n_phi: int,
    geometry: config.Geometry,
    loss_cfg: config.LossConfig,
    *,
    shifted: bool = False,
) -> dict[str, Any]:
    """Build 1D polar meridian points at ``s_ext = 1.0`` (``r = AMAX``) for outer Robin."""

    th_1d = cell_centers_1d(0.0, math.pi, n_theta)
    if shifted:
        th_1d = midpoint_1d(th_1d, 0.0, math.pi)
    sin_1d = np.sin(th_1d)
    cos_1d = np.cos(th_1d)
    dth = math.pi / float(n_theta)
    dphi = (2.0 * math.pi) / float(n_phi)
    # Surface-area-weighted solid-angle quadrature on the outer sphere S^2 (normalized by 4 pi).
    domega = sin_1d * (dth * dphi) / (4.0 * math.pi)
    row_weight = np.sqrt(float(loss_cfg.outer_robin_weight) * domega)

    s_one = np.ones_like(th_1d, dtype=np.float64)
    r_one, dr_one, d2r_one, srd_one = sinh_map_r_and_derivs(
        s_one, length=geometry.AMAX, width=geometry.sinhw_ext
    )
    return {
        "s": s_one,
        "theta": th_1d,
        "sin_theta": sin_1d,
        "cos_theta": cos_1d,
        "r": r_one,
        "dr_ds": dr_one,
        "d2r_ds2": d2r_one,
        "s_over_r_dr": srd_one,
        "row_weight": row_weight,
    }
