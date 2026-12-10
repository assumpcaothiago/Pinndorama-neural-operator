"""Singularity-free 3-patch blended Laplacian, outer Robin, and locally factored source."""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from . import config, coordinates, model


def _single_puncture_r3_Abar_cartesian(
    nx: np.ndarray,
    ny: np.ndarray,
    nz: np.ndarray,
    r: np.ndarray,
    p_vec: tuple[float, float, float],
    s_vec: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return bounded ``r^3 Abar_{ij}`` symmetric components ``(xx, xy, xz, yy, yz, zz)``.

    Matches upstream NRPy ``ConformallyFlat_SourceTerms.py`` identically:
      ``r^3 Abar_{ij} = (3/2) r [P_i n_j + P_j n_i - (delta_ij - n_i n_j)(n.P)]
                        + 3 [(S x n)_i n_j + (S x n)_j n_i]``.
    Takes unit vector ``(nx, ny, nz)`` directly so evaluation is bounded even at ``r = 0``.
    """

    px, py, pz = float(p_vec[0]), float(p_vec[1]), float(p_vec[2])
    sx, sy, sz = float(s_vec[0]), float(s_vec[1]), float(s_vec[2])

    ndotp = nx * px + ny * py + nz * pz
    # S x n
    c_x = sy * nz - sz * ny
    c_y = sz * nx - sx * nz
    c_z = sx * ny - sy * nx

    c_p = 1.5 * r
    axx = c_p * (2.0 * px * nx - (1.0 - nx * nx) * ndotp) + 6.0 * c_x * nx
    ayy = c_p * (2.0 * py * ny - (1.0 - ny * ny) * ndotp) + 6.0 * c_y * ny
    azz = c_p * (2.0 * pz * nz - (1.0 - nz * nz) * ndotp) + 6.0 * c_z * nz
    axy = c_p * (px * ny + py * nx + nx * ny * ndotp) + 3.0 * (c_x * ny + c_y * nx)
    axz = c_p * (px * nz + pz * nx + nx * nz * ndotp) + 3.0 * (c_x * nz + c_z * nx)
    ayz = c_p * (py * nz + pz * ny + ny * nz * ndotp) + 3.0 * (c_y * nz + c_z * ny)
    return axx, axy, axz, ayy, ayz, azz


def evaluate_bowen_york_source_at_cartesian(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    physics: config.Physics,
    *,
    factor_puncture: int | None = None,
    unit_vec_override: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact Bowen--York background and contraction at Cartesian ``(x, y, z)``.

    When ``factor_puncture is None``, returns ``(psi_bg, Abar_ij Abar^ij)``.
    When ``factor_puncture in (0, 1)``, returns bounded
    ``(r_alpha * psi_bg, hat_A_ij hat_A^ij)`` where
    ``hat_A_ij = r_alpha^3 (Abar_0 + Abar_1)_ij`` preserves both self and companion
    contributions plus the cross term without forming ``r_alpha^-6`` intermediates.
    """

    x_a = np.asarray(x, dtype=np.float64)
    y_a = np.asarray(y, dtype=np.float64)
    z_a = np.asarray(z, dtype=np.float64)
    b = float(physics.zPunc)
    m0 = float(physics.bare_mass_0)
    m1 = float(physics.bare_mass_1)
    p0 = (physics.P0_x, physics.P0_y, physics.P0_z)
    p1 = (physics.P1_x, physics.P1_y, physics.P1_z)
    s0 = (physics.S0_x, physics.S0_y, physics.S0_z)
    s1 = (physics.S1_x, physics.S1_y, physics.S1_z)

    dx0, dy0, dz0 = x_a, y_a, z_a - b
    dx1, dy1, dz1 = x_a, y_a, z_a + b
    r0 = np.sqrt(dx0 * dx0 + dy0 * dy0 + dz0 * dz0)
    r1 = np.sqrt(dx1 * dx1 + dy1 * dy1 + dz1 * dz1)

    if factor_puncture == 0:
        if unit_vec_override is not None:
            nx0, ny0, nz0 = unit_vec_override
        else:
            safe0 = np.where(r0 > 0.0, r0, 1.0)
            nx0 = np.where(r0 > 0.0, dx0 / safe0, 0.0)
            ny0 = np.where(r0 > 0.0, dy0 / safe0, 0.0)
            nz0 = np.where(r0 > 0.0, dz0 / safe0, 1.0)
        nx1, ny1, nz1 = dx1 / r1, dy1 / r1, dz1 / r1
        a0 = _single_puncture_r3_Abar_cartesian(nx0, ny0, nz0, r0, p0, s0)
        a1 = _single_puncture_r3_Abar_cartesian(nx1, ny1, nz1, r1, p1, s1)
        scale1 = (r0 / r1) ** 3
        tot = tuple(v0 + scale1 * v1 for v0, v1 in zip(a0, a1))
        a2_hat = (
            tot[0] * tot[0]
            + tot[3] * tot[3]
            + tot[5] * tot[5]
            + 2.0 * (tot[1] * tot[1] + tot[2] * tot[2] + tot[4] * tot[4])
        )
        psi_hat = 0.5 * m0 + r0 * (1.0 + 0.5 * m1 / r1)
        return psi_hat, a2_hat

    if factor_puncture == 1:
        if unit_vec_override is not None:
            nx1, ny1, nz1 = unit_vec_override
        else:
            safe1 = np.where(r1 > 0.0, r1, 1.0)
            nx1 = np.where(r1 > 0.0, dx1 / safe1, 0.0)
            ny1 = np.where(r1 > 0.0, dy1 / safe1, 0.0)
            nz1 = np.where(r1 > 0.0, dz1 / safe1, 1.0)
        nx0, ny0, nz0 = dx0 / r0, dy0 / r0, dz0 / r0
        a0 = _single_puncture_r3_Abar_cartesian(nx0, ny0, nz0, r0, p0, s0)
        a1 = _single_puncture_r3_Abar_cartesian(nx1, ny1, nz1, r1, p1, s1)
        scale0 = (r1 / r0) ** 3
        tot = tuple(scale0 * v0 + v1 for v0, v1 in zip(a0, a1))
        a2_hat = (
            tot[0] * tot[0]
            + tot[3] * tot[3]
            + tot[5] * tot[5]
            + 2.0 * (tot[1] * tot[1] + tot[2] * tot[2] + tot[4] * tot[4])
        )
        psi_hat = 0.5 * m1 + r1 * (1.0 + 0.5 * m0 / r0)
        return psi_hat, a2_hat

    if factor_puncture is not None:
        raise ValueError(f"factor_puncture must be None, 0, or 1; got {factor_puncture!r}")

    nx0, ny0, nz0 = dx0 / r0, dy0 / r0, dz0 / r0
    nx1, ny1, nz1 = dx1 / r1, dy1 / r1, dz1 / r1
    a0 = _single_puncture_r3_Abar_cartesian(nx0, ny0, nz0, r0, p0, s0)
    a1 = _single_puncture_r3_Abar_cartesian(nx1, ny1, nz1, r1, p1, s1)
    inv_r0_3 = 1.0 / (r0 * r0 * r0)
    inv_r1_3 = 1.0 / (r1 * r1 * r1)
    tot = tuple(inv_r0_3 * v0 + inv_r1_3 * v1 for v0, v1 in zip(a0, a1))
    a2 = (
        tot[0] * tot[0]
        + tot[3] * tot[3]
        + tot[5] * tot[5]
        + 2.0 * (tot[1] * tot[1] + tot[2] * tot[2] + tot[4] * tot[4])
    )
    psi_bg = 1.0 + 0.5 * m0 / r0 + 0.5 * m1 / r1
    return psi_bg, a2


def precompute_patch_source_5angle(
    patch_grid: Mapping[str, Any],
    physics: config.Physics,
    phi_1d: np.ndarray,
) -> dict[str, np.ndarray]:
    """Decompose Bowen--York source exactly from 5 uniform azimuths onto ``phi_1d``."""

    patch = str(patch_grid["patch"])
    pu = patch_grid["pu"]
    rho = pu["rho"]
    z = pu["z"]
    phi5 = np.linspace(-math.pi, math.pi, 5, endpoint=False, dtype=np.float64)

    factor_punc = 0 if patch == "ball_0" else 1 if patch == "ball_1" else None
    sin_loc = patch_grid["sin_local"]
    cos_loc = patch_grid["cos_local"]

    slices: list[np.ndarray] = []
    psi_ref: np.ndarray | None = None
    for phi_val in phi5:
        cp = math.cos(float(phi_val))
        sp = math.sin(float(phi_val))
        x = rho * cp
        y = rho * sp
        uvec = (
            (sin_loc * cp, sin_loc * sp, cos_loc) if factor_punc is not None else None
        )
        psi_s, a2_s = evaluate_bowen_york_source_at_cartesian(
            x, y, z, physics, factor_puncture=factor_punc, unit_vec_override=uvec
        )
        if psi_ref is None:
            psi_ref = psi_s
        slices.append(a2_s)

    assert psi_ref is not None
    # Exact 5-point DFT for degree-2 real trigonometric polynomial in phi.
    vals = np.stack(slices, axis=0)  # (5, N_mer)
    a0 = np.mean(vals, axis=0)
    c1 = (2.0 / 5.0) * (np.cos(phi5) @ vals)
    s1 = (2.0 / 5.0) * (np.sin(phi5) @ vals)
    c2 = (2.0 / 5.0) * (np.cos(2.0 * phi5) @ vals)
    s2 = (2.0 / 5.0) * (np.sin(2.0 * phi5) @ vals)

    phi_a = np.asarray(phi_1d, dtype=np.float64)
    a2_3d = (
        a0[:, None]
        + c1[:, None] * np.cos(phi_a)[None, :]
        + s1[:, None] * np.sin(phi_a)[None, :]
        + c2[:, None] * np.cos(2.0 * phi_a)[None, :]
        + s2[:, None] * np.sin(2.0 * phi_a)[None, :]
    )

    if factor_punc is not None:
        return {
            "factored": np.asarray(True),
            "r_local": patch_grid["r_local"],
            "psi_hat_bg": psi_ref,
            "a2_hat_3d": a2_3d,
            "modes": np.stack((a0, c1, s1, c2, s2), axis=0),
        }
    return {
        "factored": np.asarray(False),
        "r_local": patch_grid["r_local"],
        "psi_bg": psi_ref,
        "a2_3d": a2_3d,
        "modes": np.stack((a0, c1, s1, c2, s2), axis=0),
    }


def evaluate_nonlinear_source_and_du(
    u_3d: np.ndarray,
    source_data: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, bool, float]:
    """Return ``(N_3d, dN_du_3d, all_positive, min_psi_sample)`` for physical ``R_H``.

    Physical Hamiltonian residual is ``R_H = Delta u + N(u)`` where
    ``N(u) = (1/8) Abar_ij Abar^ij (psi_bg + u)^(-7)``.
    On Balls 0 and 1, uses bounded pre-contraction factoring
    ``N = (1/8) hat_A^2 * r_alpha / (hat_psi_bg + r_alpha * u)^7``.
    """

    if bool(source_data["factored"]):
        r_loc = source_data["r_local"][:, None]
        psi_hat = source_data["psi_hat_bg"][:, None] + r_loc * u_3d
        min_psi_hat = float(np.min(psi_hat))
        # Physical psi = psi_hat / r_loc; check strict positivity on psi_hat (r_loc > 0 at cell centers).
        if not math.isfinite(min_psi_hat) or min_psi_hat <= 0.0:
            return np.empty(0), np.empty(0), False, min_psi_hat
        min_psi = float(np.min(psi_hat / np.maximum(r_loc, 1.0e-300)))
        inv_ph = 1.0 / psi_hat
        inv_ph7 = inv_ph**7
        a2_hat = source_data["a2_hat_3d"]
        n_val = 0.125 * a2_hat * r_loc * inv_ph7
        dn_du = -0.875 * a2_hat * (r_loc * r_loc) * (inv_ph7 * inv_ph)
        return n_val, dn_du, True, min_psi

    psi = source_data["psi_bg"][:, None] + u_3d
    min_psi = float(np.min(psi))
    if not math.isfinite(min_psi) or min_psi <= 0.0:
        return np.empty(0), np.empty(0), False, min_psi
    inv_p = 1.0 / psi
    inv_p7 = inv_p**7
    a2 = source_data["a2_3d"]
    n_val = 0.125 * a2 * inv_p7
    dn_du = -0.875 * a2 * (inv_p7 * inv_p)
    return n_val, dn_du, True, min_psi


def _radial_solid_harmonic_jets(
    r: np.ndarray,
    dr_ds: np.ndarray,
    d2r_ds2: np.ndarray,
    s_over_r_dr: np.ndarray,
    g: np.ndarray,
    g_ds: np.ndarray,
    g_d2s: np.ndarray,
    g_ds_over_s: np.ndarray,
    l_val: int,
    r0_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(R, dR_dr, R_over_r, lap_R_radial)`` for ``R = sigma^l * g_n(s)``.

    Every term is algebraically free of ``1/r`` and ``1/r^2`` singularities at ``r = 0``.
    Shapes: ``(n_rad, N_pts)``.
    """

    r0_sq = float(r0_scale * r0_scale)
    r2 = r * r
    denom = r2 + r0_sq
    inv_denom = 1.0 / denom
    sqrt_denom = np.sqrt(denom)
    sigma = r / sqrt_denom

    inv_dr = 1.0 / dr_ds
    inv_dr2 = inv_dr * inv_dr
    g_dr = g_ds * inv_dr[None, :]
    g_d2r = g_d2s * inv_dr2[None, :] - g_ds * (d2r_ds2 * inv_dr2 * inv_dr)[None, :]
    g_dr_over_r = g_ds_over_s * s_over_r_dr[None, :]

    if l_val == 0:
        r_val = g
        dr_val = g_dr
        r_over_r = np.zeros_like(g)
        lap_val = g_d2r + 2.0 * g_dr_over_r
        return r_val, dr_val, r_over_r, lap_val

    sig_l = sigma**l_val
    sig_lm1 = sigma ** (l_val - 1) if l_val > 1 else np.ones_like(sigma)
    r_val = sig_l[None, :] * g
    # R / r = sigma^{l-1} / sqrt(r^2 + R0^2) * g — strictly bounded at r = 0!
    r_over_r = (sig_lm1 / sqrt_denom)[None, :] * g
    # d(sigma^l)/dr = l * sigma^{l-1} * R0^2 / (r^2 + R0^2)^{3/2}
    dsig_l_dr = float(l_val) * sig_lm1 * r0_sq / (denom * sqrt_denom)
    dr_val = dsig_l_dr[None, :] * g + sig_l[None, :] * g_dr

    # Exact singularity-free spherical Laplacian identity from §3.2:
    # Delta(sigma^l g Y_lm) / Y_lm = sigma^l * [ g'' + 2*(r^2 + (l+1)R0^2)/(r^2+R0^2) * (g'/r)
    #                                           - (l(2l+3)R0^2 + l(l+1)r^2)/(r^2+R0^2)^2 * g ]
    c_first = 2.0 * (r2 + float(l_val + 1) * r0_sq) * inv_denom
    c_zero = (
        float(l_val * (2 * l_val + 3)) * r0_sq + float(l_val * (l_val + 1)) * r2
    ) * (inv_denom * inv_denom)
    lap_val = sig_l[None, :] * (
        g_d2r + c_first[None, :] * g_dr_over_r - c_zero[None, :] * g
    )
    return r_val, dr_val, r_over_r, lap_val


def _radial_tail_jets(
    r: np.ndarray, l_val: int, r0_scale: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(R, dR_dr, R_over_r, lap_R_radial)`` for ``R = sigma^l * (1 + r^2)^(-1/2)``."""

    r2 = r * r
    s2 = 1.0 + r2
    inv_s = 1.0 / np.sqrt(s2)
    inv_s3 = inv_s / s2
    inv_s5 = inv_s3 / s2
    # g(r) = (1 + r^2)^(-1/2) => g'(r)/r = -inv_s^3, g''(r) = (2 r^2 - 1) inv_s^5
    g = inv_s[None, :]
    g_dr = (-r * inv_s3)[None, :]
    g_dr_over_r = (-inv_s3)[None, :]
    g_d2r = ((2.0 * r2 - 1.0) * inv_s5)[None, :]

    r0_sq = float(r0_scale * r0_scale)
    denom = r2 + r0_sq
    inv_denom = 1.0 / denom
    sqrt_denom = np.sqrt(denom)
    sigma = r / sqrt_denom

    if l_val == 0:
        return g, g_dr, np.zeros_like(g), (-3.0 * inv_s5)[None, :]

    sig_l = sigma**l_val
    sig_lm1 = sigma ** (l_val - 1) if l_val > 1 else np.ones_like(sigma)
    r_val = sig_l[None, :] * g
    r_over_r = (sig_lm1 / sqrt_denom)[None, :] * g
    dsig_l_dr = float(l_val) * sig_lm1 * r0_sq / (denom * sqrt_denom)
    dr_val = dsig_l_dr[None, :] * g + sig_l[None, :] * g_dr

    c_first = 2.0 * (r2 + float(l_val + 1) * r0_sq) * inv_denom
    c_zero = (
        float(l_val * (2 * l_val + 3)) * r0_sq + float(l_val * (l_val + 1)) * r2
    ) * (inv_denom * inv_denom)
    lap_val = sig_l[None, :] * (
        g_d2r + c_first[None, :] * g_dr_over_r - c_zero[None, :] * g
    )
    return r_val, dr_val, r_over_r, lap_val


def _radial_cusp_jets(
    r: np.ndarray, l_val: int, powers: tuple[int, ...], r0_scale: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(R, dR_dr, R_over_r, lap_R_radial)`` for ``(r / R0)^n`` (``n >= 3``)."""

    inv_r0 = 1.0 / float(r0_scale)
    inv_r0_2 = inv_r0 * inv_r0
    rho = r * inv_r0
    n_p = len(powers)
    n_pts = r.size
    r_val = np.empty((n_p, n_pts), dtype=np.float64)
    dr_val = np.empty((n_p, n_pts), dtype=np.float64)
    r_over_r = np.empty((n_p, n_pts), dtype=np.float64)
    lap_val = np.empty((n_p, n_pts), dtype=np.float64)

    for idx, n in enumerate(powers):
        r_val[idx] = rho**n
        dr_val[idx] = (float(n) * inv_r0) * (rho ** (n - 1))
        r_over_r[idx] = inv_r0 * (rho ** (n - 1))
        coeff = float(n * (n + 1) - l_val * (l_val + 1)) * inv_r0_2
        lap_val[idx] = coeff * (rho ** (n - 2))
    return r_val, dr_val, r_over_r, lap_val


def build_mode_blended_basis_on_meridian(
    m: int,
    stage_spec: Mapping[str, Any],
    pu: Mapping[str, np.ndarray],
    geometry: config.Geometry,
    z_punc: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact blended physical ``(U_basis, LapU_basis)`` of shape ``(n_cols, N_pts)``.

    Evaluates ``u = w * sum_alpha chi_alpha f_alpha`` and
    ``Delta u = w Delta F + 2 grad(w).grad(F) + F Delta w`` for every column in
    ``mode_patch_descriptors(stage_spec, m)`` at arbitrary meridian points ``(rho, z)``
    with zero ``0/0`` divisions at punctures, poles, or global origin ``r = 0``.
    """

    n_pts = pu["r_ext"].size
    blocks = model.mode_patch_descriptors(stage_spec, m)
    n_cols = int(blocks[-1]["stop"]) if blocks else 0
    u_mat = np.zeros((n_cols, n_pts), dtype=np.float64)
    lap_mat = np.zeros((n_cols, n_pts), dtype=np.float64)
    if n_cols == 0 or n_pts == 0:
        return u_mat, lap_mat

    r_ext = pu["r_ext"]
    cos_ext = pu["cos_ext"]
    sin_ext = pu["sin_ext"]
    s2 = 1.0 + r_ext * r_ext
    w_env = 1.0 / np.sqrt(s2)
    w3 = w_env / s2
    w5 = w3 / s2
    b = float(z_punc)

    for patch in ("ball_0", "ball_1", "ext"):
        patch_blocks = [blk for blk in blocks if blk["patch"] == patch]
        if not patch_blocks:
            continue

        if patch == "ball_0":
            chi = pu["chi_0"]
            dchi = pu["dchi_0"]
            lap_chi = pu["lap_chi_0"]
            r_loc = pu["r_0"]
            cos_loc = pu["cos_0"]
            sin_loc = pu["sin_0"]
            length, width, r0_scale, z_c = (
                geometry.R2_0,
                geometry.sinhw_0,
                geometry.R0_0,
                b,
            )
        elif patch == "ball_1":
            chi = pu["chi_1"]
            dchi = pu["dchi_1"]
            lap_chi = pu["lap_chi_1"]
            r_loc = pu["r_1"]
            cos_loc = pu["cos_1"]
            sin_loc = pu["sin_1"]
            length, width, r0_scale, z_c = (
                geometry.R2_1,
                geometry.sinhw_1,
                geometry.R0_1,
                -b,
            )
        else:
            chi = pu["chi_ext"]
            dchi = None
            lap_chi = None
            r_loc = r_ext
            cos_loc = cos_ext
            sin_loc = sin_ext
            length, width, r0_scale, z_c = (
                geometry.AMAX,
                geometry.sinhw_ext,
                geometry.R0_ext,
                0.0,
            )

        active = chi > 0.0
        if not np.any(active):
            continue

        ra = r_loc[active]
        ca = cos_loc[active]
        sa_th = sin_loc[active]
        chi_a = chi[active]
        wa = w_env[active]
        w3a = w3[active]
        w5a = w5[active]

        s_a = coordinates.sinh_map_s_from_r(ra, length=length, width=width)
        _, dr_ds_a, d2r_ds2_a, srd_a = coordinates.sinh_map_r_and_derivs(
            s_a, length=length, width=width
        )
        max_n_rad = max(
            (blk["n_rad"] for blk in patch_blocks if blk["kind"] == "smooth"),
            default=1,
        )
        l_max_p = max(blk["l"] for blk in patch_blocks)
        g_rad, g_ds, g_d2s, g_ds_over_s = model.even_legendre_basis_and_jets(
            s_a, max_n_rad
        )
        plm, sin_dplm = model.normalized_associated_legendre_and_sin_dtheta(
            ca, sa_th, l_max_p, m
        )

        if patch in ("ball_0", "ball_1"):
            assert dchi is not None and lap_chi is not None
            dchi_a = dchi[active]
            lap_chi_a = lap_chi[active]
            # x . r_hat_alpha = r_alpha + z_c * cos(theta_alpha)
            x_dot_rhat = ra + z_c * ca
            x_dot_grad_chi = x_dot_rhat * dchi_a
        else:
            # Exterior patch: inside annulus beta in {0, 1}, chi_ext = 1 - chi_beta.
            r0_a = pu["r_0"][active]
            r1_a = pu["r_1"][active]
            dchi0_a = pu["dchi_0"][active]
            dchi1_a = pu["dchi_1"][active]
            lap0_a = pu["lap_chi_0"][active]
            lap1_a = pu["lap_chi_1"][active]
            re_a = r_ext[active]
            ce_a = cos_ext[active]

            ann0 = (r0_a > geometry.R1_0) & (r0_a < geometry.R2_0)
            ann1 = (r1_a > geometry.R1_1) & (r1_a < geometry.R2_1)
            lap_chi_ext_a = np.zeros_like(ra)
            c_rad_ann = np.zeros_like(ra)  # coeff of d_r f_ext in grad(chi_ext).grad(f_ext)
            c_ang_ann = np.zeros_like(ra)  # coeff of (R/r)*(sin(th) d_th P_lm) in grad(chi_ext).grad(f_ext)
            x_dot_grad_chi_ext = np.zeros_like(ra)

            if np.any(ann0):
                r0_sub = r0_a[ann0]
                re_sub = re_a[ann0]
                ce_sub = ce_a[ann0]
                dc_sub = dchi0_a[ann0]
                lap_chi_ext_a[ann0] = -lap0_a[ann0]
                c_rad_ann[ann0] = -dc_sub * ((re_sub - b * ce_sub) / r0_sub)
                c_ang_ann[ann0] = -dc_sub * (b / r0_sub)
                x_dot_grad_chi_ext[ann0] = -dc_sub * (
                    (re_sub * re_sub - b * re_sub * ce_sub) / r0_sub
                )
            if np.any(ann1):
                r1_sub = r1_a[ann1]
                re_sub = re_a[ann1]
                ce_sub = ce_a[ann1]
                dc_sub = dchi1_a[ann1]
                lap_chi_ext_a[ann1] = -lap1_a[ann1]
                c_rad_ann[ann1] = -dc_sub * ((re_sub + b * ce_sub) / r1_sub)
                c_ang_ann[ann1] = -dc_sub * (-b / r1_sub)
                x_dot_grad_chi_ext[ann1] = -dc_sub * (
                    (re_sub * re_sub + b * re_sub * ce_sub) / r1_sub
                )

        for blk in patch_blocks:
            l_val = blk["l"]
            y_mer = plm[l_val - m]
            sd_y = sin_dplm[l_val - m]

            if blk["kind"] == "smooth":
                n_r = blk["n_rad"]
                r_f, dr_f, r_over_r_f, lap_r_f = _radial_solid_harmonic_jets(
                    ra,
                    dr_ds_a,
                    d2r_ds2_a,
                    srd_a,
                    g_rad[:n_r],
                    g_ds[:n_r],
                    g_d2s[:n_r],
                    g_ds_over_s[:n_r],
                    l_val,
                    r0_scale,
                )
            elif blk["kind"] == "cusp":
                r_f, dr_f, r_over_r_f, lap_r_f = _radial_cusp_jets(
                    ra, l_val, blk["powers"], r0_scale
                )
            elif blk["kind"] == "tail":
                r_f, dr_f, r_over_r_f, lap_r_f = _radial_tail_jets(
                    ra, l_val, r0_scale
                )
            else:
                raise ValueError(f"unknown block kind: {blk['kind']!r}")

            psi_f = r_f * y_mer[None, :]
            lap_psi = lap_r_f * y_mer[None, :]
            h_f = chi_a[None, :] * psi_f

            if patch in ("ball_0", "ball_1"):
                grad_chi_dot_grad_psi = (dchi_a * y_mer)[None, :] * dr_f
                lap_h = (
                    chi_a[None, :] * lap_psi
                    + 2.0 * grad_chi_dot_grad_psi
                    + lap_chi_a[None, :] * psi_f
                )
                x_dot_grad_psi = (
                    (x_dot_rhat * y_mer)[None, :] * dr_f
                    - (z_c * sd_y)[None, :] * r_over_r_f
                )
                x_dot_grad_h = (
                    chi_a[None, :] * x_dot_grad_psi
                    + x_dot_grad_chi[None, :] * psi_f
                )
            else:
                grad_chi_dot_grad_psi = (
                    (c_rad_ann * y_mer)[None, :] * dr_f
                    + (c_ang_ann * sd_y)[None, :] * r_over_r_f
                )
                lap_h = (
                    chi_a[None, :] * lap_psi
                    + 2.0 * grad_chi_dot_grad_psi
                    + lap_chi_ext_a[None, :] * psi_f
                )
                x_dot_grad_psi = (ra * y_mer)[None, :] * dr_f
                x_dot_grad_h = (
                    chi_a[None, :] * x_dot_grad_psi
                    + x_dot_grad_chi_ext[None, :] * psi_f
                )

            u_blk = wa[None, :] * h_f
            lap_u_blk = (
                wa[None, :] * lap_h
                - 2.0 * w3a[None, :] * x_dot_grad_h
                - 3.0 * w5a[None, :] * h_f
            )

            s0_idx, s1_idx = blk["start"], blk["stop"]
            u_mat[s0_idx:s1_idx, active] = u_blk
            lap_mat[s0_idx:s1_idx, active] = lap_u_blk

    return u_mat, lap_mat


def build_mode_outer_robin_basis(
    m: int,
    stage_spec: Mapping[str, Any],
    rob_meridian: Mapping[str, Any],
    geometry: config.Geometry,
    loss_cfg: config.LossConfig,
) -> np.ndarray:
    """Build outer Robin operator matrix ``(n_cols, N_theta)`` at ``s_ext = 1.0``.

    Only Exterior patch columns are non-zero on ``r = AMAX`` since
    ``zPunc + max(R2_0, R2_1) < AMAX``. Supports both:
    - ``"monopole_first_order"``: ``(1 + r) * (r d_r u + u)``,
    - ``"multipole_consistent"``: ``(1 + r) * (r d_r u_lm + (l + 1) u_lm)``.
    """

    blocks = model.mode_patch_descriptors(stage_spec, m)
    n_cols = int(blocks[-1]["stop"]) if blocks else 0
    r = rob_meridian["r"]
    n_th = r.size
    bc_mat = np.zeros((n_cols, n_th), dtype=np.float64)
    if n_cols == 0 or n_th == 0:
        return bc_mat

    ext_blocks = [blk for blk in blocks if blk["patch"] == "ext"]
    if not ext_blocks:
        return bc_mat

    s_one = rob_meridian["s"]
    dr_ds = rob_meridian["dr_ds"]
    d2r_ds2 = rob_meridian["d2r_ds2"]
    srd = rob_meridian["s_over_r_dr"]
    cos_th = rob_meridian["cos_theta"]
    sin_th = rob_meridian["sin_theta"]

    max_n_rad = max(
        (blk["n_rad"] for blk in ext_blocks if blk["kind"] == "smooth"),
        default=1,
    )
    l_max_e = max(blk["l"] for blk in ext_blocks)
    g_rad, g_ds, g_d2s, g_ds_over_s = model.even_legendre_basis_and_jets(
        s_one, max_n_rad
    )
    plm, _ = model.normalized_associated_legendre_and_sin_dtheta(
        cos_th, sin_th, l_max_e, m
    )

    s2 = 1.0 + r * r
    inv_s = 1.0 / np.sqrt(s2)
    inv_s3 = inv_s / s2
    # Cancellation-free Robin identity for u = f / sqrt(1 + r^2):
    #   r d_r u + u = r * f_r / sqrt(1+r^2) + f / (1+r^2)^(3/2)
    #   r d_r u + (l+1) u = r * f_r / sqrt(1+r^2) + (1 / (1+r^2)^(3/2) + l / sqrt(1+r^2)) * f
    scale_1pr = 1.0 + r
    is_multipole = loss_cfg.outer_robin_mode == "multipole_consistent"

    for blk in ext_blocks:
        l_val = blk["l"]
        y_mer = plm[l_val - m]
        if blk["kind"] == "smooth":
            n_r = blk["n_rad"]
            r_f, dr_f, _, _ = _radial_solid_harmonic_jets(
                r,
                dr_ds,
                d2r_ds2,
                srd,
                g_rad[:n_r],
                g_ds[:n_r],
                g_d2s[:n_r],
                g_ds_over_s[:n_r],
                l_val,
                geometry.R0_ext,
            )
        elif blk["kind"] == "tail":
            r_f, dr_f, _, _ = _radial_tail_jets(r, l_val, geometry.R0_ext)
        else:
            raise ValueError(f"unexpected exterior block kind: {blk['kind']!r}")

        l_extra = float(l_val) * inv_s if is_multipole else 0.0
        rob_rad = scale_1pr[None, :] * (
            (r * inv_s)[None, :] * dr_f + (inv_s3 + l_extra)[None, :] * r_f
        )
        bc_mat[blk["start"] : blk["stop"], :] = rob_rad * y_mer[None, :]

    return bc_mat
