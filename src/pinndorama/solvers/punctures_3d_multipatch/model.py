"""Even-Legendre solid-harmonic radial trunks, orthonormal Y_lm, and 3-patch evaluation."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from . import config, coordinates

HARMONIC_CONVENTION = "real_orthonormal_no_condon_shortley"
COEFF_LAYOUT_VERSION = 1


def even_legendre_basis_and_jets(
    s: np.ndarray, n_rad: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(g, g_ds, g_d2s, g_ds_over_s)`` for ``g_n(s) = sqrt(4n+1) P_{2n}(s)``.

    All arrays have shape ``(n_rad, len(s))``. ``g_ds_over_s = g_n'(s) / s`` is
    computed via exact polynomial recurrence with zero division by ``s`` at ``s = 0``.
    """

    s_arr = np.asarray(s, dtype=np.float64).reshape(-1)
    n_pts = s_arr.size
    n_rad = int(n_rad)
    if n_rad < 1:
        raise ValueError("n_rad must be >= 1")

    max_k = 2 * (n_rad - 1)
    p_cur = np.ones(n_pts, dtype=np.float64)
    dp_cur = np.zeros(n_pts, dtype=np.float64)
    d2p_cur = np.zeros(n_pts, dtype=np.float64)

    g = np.empty((n_rad, n_pts), dtype=np.float64)
    g_ds = np.empty((n_rad, n_pts), dtype=np.float64)
    g_d2s = np.empty((n_rad, n_pts), dtype=np.float64)
    g_ds_over_s = np.empty((n_rad, n_pts), dtype=np.float64)

    g[0] = p_cur
    g_ds[0] = dp_cur
    g_d2s[0] = d2p_cur
    g_ds_over_s[0] = 0.0

    if n_rad == 1:
        return g, g_ds, g_d2s, g_ds_over_s

    p_prev = p_cur
    dp_prev = dp_cur
    d2p_prev = d2p_cur

    p_cur = s_arr.copy()
    dp_cur = np.ones(n_pts, dtype=np.float64)
    d2p_cur = np.zeros(n_pts, dtype=np.float64)

    # Q_m(s) = P_{2m-1}(s) / s, starting at Q_1(s) = P_1(s)/s = 1.
    q_odd = np.ones(n_pts, dtype=np.float64)
    d_even_over_s = np.zeros(n_pts, dtype=np.float64)

    for k in range(1, max_k):
        p_next = ((2 * k + 1) * s_arr * p_cur - k * p_prev) / float(k + 1)
        dp_next = (2 * k + 1) * p_cur + dp_prev
        d2p_next = (2 * k + 1) * dp_cur + d2p_prev

        p_prev, p_cur = p_cur, p_next
        dp_prev, dp_cur = dp_cur, dp_next
        d2p_prev, d2p_cur = d2p_cur, d2p_next

        idx_k = k + 1
        if idx_k % 2 == 0:
            n = idx_k // 2
            # P_{2n}'(s) / s = (4n - 1) Q_n(s) + P_{2n-2}'(s) / s
            d_even_over_s = (4 * n - 1) * q_odd + d_even_over_s
            norm = math.sqrt(float(4 * n + 1))
            g[n] = norm * p_cur
            g_ds[n] = norm * dp_cur
            g_d2s[n] = norm * d2p_cur
            g_ds_over_s[n] = norm * d_even_over_s
        else:
            # idx_k = 2m + 1 -> Q_{m+1}(s) = ((4m+1) P_{2m}(s) - 2m Q_m(s)) / (2m+1)
            m_half = idx_k // 2
            q_odd = ((4 * m_half + 1) * p_prev - (2 * m_half) * q_odd) / float(
                2 * m_half + 1
            )

    return g, g_ds, g_d2s, g_ds_over_s


def shifted_legendre_basis_and_jets(
    t: np.ndarray, n_rad: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(g, g_dt, g_d2t)`` for ``g_k(t) = sqrt(2k+1) P_k(2t - 1)`` on ``t in [0, 1]``."""

    t_arr = np.asarray(t, dtype=np.float64).reshape(-1)
    n_pts = t_arr.size
    n_rad = int(n_rad)
    if n_rad < 1:
        raise ValueError("n_rad must be >= 1")

    x = 2.0 * t_arr - 1.0
    g = np.empty((n_rad, n_pts), dtype=np.float64)
    g_dt = np.empty((n_rad, n_pts), dtype=np.float64)
    g_d2t = np.empty((n_rad, n_pts), dtype=np.float64)

    p_prev = np.ones(n_pts, dtype=np.float64)
    dp_prev = np.zeros(n_pts, dtype=np.float64)
    d2p_prev = np.zeros(n_pts, dtype=np.float64)
    g[0] = p_prev
    g_dt[0] = dp_prev
    g_d2t[0] = d2p_prev
    if n_rad == 1:
        return g, g_dt, g_d2t

    p_cur = x.copy()
    dp_cur = np.ones(n_pts, dtype=np.float64)
    d2p_cur = np.zeros(n_pts, dtype=np.float64)
    s3 = math.sqrt(3.0)
    g[1] = s3 * p_cur
    g_dt[1] = 2.0 * s3 * dp_cur
    g_d2t[1] = 0.0

    for k in range(1, n_rad - 1):
        p_next = ((2 * k + 1) * x * p_cur - k * p_prev) / float(k + 1)
        dp_next = (2 * k + 1) * p_cur + dp_prev
        d2p_next = (2 * k + 1) * dp_cur + d2p_prev
        p_prev, p_cur = p_cur, p_next
        dp_prev, dp_cur = dp_cur, dp_next
        d2p_prev, d2p_cur = d2p_cur, d2p_next
        norm = math.sqrt(float(2 * (k + 1) + 1))
        g[k + 1] = norm * p_cur
        g_dt[k + 1] = 2.0 * norm * dp_cur
        g_d2t[k + 1] = 4.0 * norm * d2p_cur

    return g, g_dt, g_d2t


def normalized_associated_legendre_and_sin_dtheta(
    cos_theta: np.ndarray, sin_theta: np.ndarray, l_max: int, m: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(P_tilde, sin_theta * dP_tilde/dtheta)`` for fixed ``m`` and ``l = m..l_max``.

    Normalization satisfies ``int_{-1}^1 P_tilde_l^m(x)^2 dx = 1`` without Condon-Shortley
    phase. Both outputs have shape ``(l_max - m + 1, N)`` and are free of ``1/sin(theta)``.
    """

    x = np.asarray(cos_theta, dtype=np.float64).reshape(-1)
    st = np.asarray(sin_theta, dtype=np.float64).reshape(-1)
    n_pts = x.size
    m = int(m)
    l_max = int(l_max)
    if m < 0 or l_max < m:
        raise ValueError(f"invalid (l_max={l_max}, m={m})")

    n_l = l_max - m + 1
    plm = np.empty((n_l, n_pts), dtype=np.float64)
    sin_dplm = np.empty((n_l, n_pts), dtype=np.float64)

    # Seed P_tilde_m^m(x) = sqrt((2m+1)! / (2 * (2^m m!)^2)) * sin^m(theta) via stable product.
    coeff = 1.0 / math.sqrt(2.0)
    pmm = np.full(n_pts, coeff, dtype=np.float64)
    for k in range(1, m + 1):
        pmm = pmm * (math.sqrt(float(2 * k + 1) / float(2 * k)) * st)
    plm[0] = pmm
    sin_dplm[0] = float(m) * x * pmm

    if l_max == m:
        return plm, sin_dplm

    pm1 = math.sqrt(float(2 * m + 3)) * x * pmm
    plm[1] = pm1
    sin_dplm[1] = float(m + 1) * x * pm1 - math.sqrt(float(2 * m + 3)) * pmm

    for l_val in range(m + 2, l_max + 1):
        idx = l_val - m
        a_lm = math.sqrt(
            float((2 * l_val + 1) * (2 * l_val - 1))
            / float((l_val - m) * (l_val + m))
        )
        b_lm = math.sqrt(
            float((l_val - 1 - m) * (l_val - 1 + m))
            / float((2 * l_val - 1) * (2 * l_val - 3))
        )
        p_cur = a_lm * (x * plm[idx - 1] - b_lm * plm[idx - 2])
        plm[idx] = p_cur
        c_lm = math.sqrt(
            float((2 * l_val + 1) * (l_val - m) * (l_val + m))
            / float(2 * l_val - 1)
        )
        sin_dplm[idx] = float(l_val) * x * p_cur - c_lm * plm[idx - 1]

    return plm, sin_dplm


def azimuthal_trig_value(m: int, trig: str, phi: np.ndarray) -> np.ndarray:
    """Return orthonormal azimuthal harmonic ``h_{m,trig}(phi)``."""

    phi_arr = np.asarray(phi, dtype=np.float64)
    if m == 0:
        return np.full_like(phi_arr, 1.0 / math.sqrt(2.0 * math.pi), dtype=np.float64)
    if trig == "cos":
        return np.cos(float(m) * phi_arr) / math.sqrt(math.pi)
    if trig == "sin":
        return np.sin(float(m) * phi_arr) / math.sqrt(math.pi)
    raise ValueError(f"unknown trig label: {trig!r}")


def ball_cusp_powers_for_l(l_val: int, stage_spec: Mapping[str, Any]) -> tuple[int, ...]:
    """Return polynomial cusp powers ``n = l + 1 + 2j >= 3`` for a ball harmonic ``l``."""

    if not bool(stage_spec["cusp_enrichment"]):
        return ()
    if str(stage_spec.get("cusp_kind", "polynomial")) != "polynomial":
        return ()
    cusp_l_max = int(stage_spec["cusp_l_max"])
    cusp_n_max = int(stage_spec["cusp_n_max"])
    if l_val > cusp_l_max:
        return ()
    start = l_val + 1
    while start < 3:
        start += 2
    if start > cusp_n_max:
        return ()
    return tuple(range(start, cusp_n_max + 1, 2))


def _taper_radial_for_m(n_val: int, m: int, *, min_val: int = 4) -> int:
    """Smoothly taper radial basis counts with azimuthal wavenumber ``m``."""

    if n_val <= 0:
        return 0
    if m == 0:
        return int(n_val)
    if m <= 2:
        return min(int(n_val), max(min_val, (7 * int(n_val) + 5) // 10))
    if m <= 4:
        return min(int(n_val), max(min_val, (3 * int(n_val) + 2) // 5))
    return min(int(n_val), max(min_val, (int(n_val) + 1) // 2))


def _taper_lmax_for_m(l_max: int, m: int) -> int:
    """Smoothly taper angular harmonic ceiling with azimuthal wavenumber ``m``."""

    l_max = int(l_max)
    m = int(m)
    if l_max < m or m == 0:
        return l_max
    if m <= 2:
        return max(m, min(l_max, (4 * l_max + 3) // 5))
    if m <= 4:
        return max(m, min(l_max, (3 * l_max + 2) // 4))
    return max(m, min(l_max, (2 * l_max + 1) // 3))


def ball_spectral_cusp_n_rad_for_l(
    l_val: int, m: int, stage_spec: Mapping[str, Any]
) -> int:
    """Return spectral odd-parity cusp radial count for ball harmonic ``(l, m)``."""

    if not bool(stage_spec["cusp_enrichment"]):
        return 0
    if str(stage_spec.get("cusp_kind", "polynomial")) != "spectral":
        return 0
    cusp_l_max = int(stage_spec["cusp_l_max"])
    if l_val > cusp_l_max:
        return 0
    base_n = int(stage_spec.get("cusp_n_rad", 0))
    if base_n <= 0:
        return 0
    return _taper_radial_for_m(base_n, m, min_val=min(4, base_n))


def mode_patch_descriptors(
    stage_spec: Mapping[str, Any], m: int
) -> list[dict[str, Any]]:
    """Return deterministic ordered column blocks for azimuthal wavenumber ``m``.

    Each descriptor specifies a contiguous block of real basis columns belonging to one
    ``(patch, l, kind)`` entry shared identically by ``(m, cos)`` and ``(m, sin)``.
    """

    m = int(m)
    ball_n_rad = int(stage_spec["ball_n_rad"])
    ball_l_max = int(stage_spec["ball_l_max"])
    ext_n_rad_inner = int(stage_spec["ext_n_rad_inner"])
    ext_n_rad_outer = int(stage_spec["ext_n_rad_outer"])
    ext_l_full = int(stage_spec["ext_l_full"])
    ext_l_max = int(stage_spec["ext_l_max"])
    ext_tail = bool(stage_spec["ext_tail_feature"])
    ext_mp_n_rad = int(stage_spec.get("ext_mp_n_rad", 0))
    ext_mp_l_max = int(stage_spec.get("ext_mp_l_max", 0))

    # Smooth radial and angular tapering with azimuthal wavenumber m (keeping m=0 at 100%,
    # m=1..2 at ~67% rad / ~75% l_max, m=3..4 at ~50% rad / ~67% l_max, m>=5 at ~40% rad / ~67% l_max)
    # to focus bandwidth on the dominant axisymmetric annulus multipoles while keeping coupled
    # 2*n_cols memory and SVD cost strictly below 1 GB RSS across all stages.
    b_n = _taper_radial_for_m(ball_n_rad, m, min_val=min(4, ball_n_rad))
    e_in = _taper_radial_for_m(ext_n_rad_inner, m, min_val=min(4, ext_n_rad_inner))
    e_out = min(e_in, _taper_radial_for_m(ext_n_rad_outer, m, min_val=min(4, ext_n_rad_outer)))
    emp_n = (
        _taper_radial_for_m(ext_mp_n_rad, m, min_val=min(4, ext_mp_n_rad))
        if ext_mp_n_rad > 0
        else 0
    )
    b_lmax = _taper_lmax_for_m(ball_l_max, m)
    e_lmax = _taper_lmax_for_m(ext_l_max, m)
    e_lfull = min(ext_l_full, e_lmax)
    emp_lmax = _taper_lmax_for_m(ext_mp_l_max, m)

    blocks: list[dict[str, Any]] = []
    offset = 0

    for patch in ("ball_0", "ball_1"):
        for l_val in range(m, b_lmax + 1):
            blocks.append(
                {
                    "patch": patch,
                    "l": l_val,
                    "kind": "smooth",
                    "n_rad": b_n,
                    "start": offset,
                    "stop": offset + b_n,
                }
            )
            offset += b_n
            cusp_ns = ball_cusp_powers_for_l(l_val, stage_spec)
            if cusp_ns:
                blocks.append(
                    {
                        "patch": patch,
                        "l": l_val,
                        "kind": "cusp",
                        "powers": cusp_ns,
                        "start": offset,
                        "stop": offset + len(cusp_ns),
                    }
                )
                offset += len(cusp_ns)
            cusp_spec_n = ball_spectral_cusp_n_rad_for_l(l_val, m, stage_spec)
            if cusp_spec_n > 0:
                blocks.append(
                    {
                        "patch": patch,
                        "l": l_val,
                        "kind": "cusp_spectral",
                        "n_rad": cusp_spec_n,
                        "start": offset,
                        "stop": offset + cusp_spec_n,
                    }
                )
                offset += cusp_spec_n

    for l_val in range(m, e_lmax + 1):
        n_r = e_in if l_val <= e_lfull else e_out
        blocks.append(
            {
                "patch": "ext",
                "l": l_val,
                "kind": "smooth",
                "n_rad": n_r,
                "start": offset,
                "stop": offset + n_r,
            }
        )
        offset += n_r
        if ext_tail and l_val <= min(4, e_lfull):
            blocks.append(
                {
                    "patch": "ext",
                    "l": l_val,
                    "kind": "tail",
                    "start": offset,
                    "stop": offset + 1,
                }
            )
            offset += 1

    if emp_n > 0 and emp_lmax >= m:
        for patch in ("ext_p0", "ext_p1"):
            for l_val in range(m, emp_lmax + 1):
                blocks.append(
                    {
                        "patch": patch,
                        "l": l_val,
                        "kind": "ext_mp",
                        "n_rad": emp_n,
                        "start": offset,
                        "stop": offset + emp_n,
                    }
                )
                offset += emp_n

    return blocks


def mode_channel_param_size(stage_spec: Mapping[str, Any], m: int) -> int:
    """Return number of real basis functions in one ``(m, trig)`` channel."""

    blocks = mode_patch_descriptors(stage_spec, m)
    return int(blocks[-1]["stop"]) if blocks else 0


def stage_channel_slices(
    stage_spec: Mapping[str, Any],
) -> list[tuple[int, str, int, int]]:
    """Return deterministic ``(m, trig, start, stop)`` slices into flat stage ``W``."""

    m_max = int(stage_spec["m_phi_max"])
    entries: list[tuple[int, str, int, int]] = []
    offset = 0
    for m in range(0, m_max + 1):
        size = mode_channel_param_size(stage_spec, m)
        entries.append((m, "cos", offset, offset + size))
        offset += size
        if m > 0:
            entries.append((m, "sin", offset, offset + size))
            offset += size
    return entries


def stage_param_size(stage_spec: Mapping[str, Any]) -> int:
    slices = stage_channel_slices(stage_spec)
    return int(slices[-1][3]) if slices else 0


def eval_stage_values_meridian_channel(
    w_ch: np.ndarray,
    m: int,
    stage_spec: Mapping[str, Any],
    pu: Mapping[str, np.ndarray],
    geometry: config.Geometry,
) -> np.ndarray:
    """Evaluate blended physical ``u_m(rho, z)`` (without ``h_{m,trig}(phi)``) on a meridian."""

    n_pts = pu["r_ext"].size
    blocks = mode_patch_descriptors(stage_spec, m)
    if not blocks or not np.any(w_ch != 0.0):
        return np.zeros(n_pts, dtype=np.float64)

    f_tot = np.zeros(n_pts, dtype=np.float64)
    u_direct = np.zeros(n_pts, dtype=np.float64)

    for patch in ("ball_0", "ball_1", "ext"):
        patch_blocks = [b for b in blocks if b["patch"] == patch]
        if not patch_blocks:
            continue
        if not any(np.any(w_ch[b["start"] : b["stop"]] != 0.0) for b in patch_blocks):
            continue

        if patch == "ball_0":
            chi = pu["chi_0"]
            r_loc = pu["r_0"]
            cos_loc = pu["cos_0"]
            sin_loc = pu["sin_0"]
            length, width, r0_scale = geometry.R2_0, geometry.sinhw_0, geometry.R0_0
        elif patch == "ball_1":
            chi = pu["chi_1"]
            r_loc = pu["r_1"]
            cos_loc = pu["cos_1"]
            sin_loc = pu["sin_1"]
            length, width, r0_scale = geometry.R2_1, geometry.sinhw_1, geometry.R0_1
        else:
            chi = pu["chi_ext"]
            r_loc = pu["r_ext"]
            cos_loc = pu["cos_ext"]
            sin_loc = pu["sin_ext"]
            length, width, r0_scale = geometry.AMAX, geometry.sinhw_ext, geometry.R0_ext

        active = chi > 0.0
        if not np.any(active):
            continue

        ra = r_loc[active]
        ca = cos_loc[active]
        sa_th = sin_loc[active]
        s_a = coordinates.sinh_map_s_from_r(ra, length=length, width=width)

        max_n_rad = max(
            (b["n_rad"] for b in patch_blocks if b["kind"] in ("smooth", "cusp_spectral")),
            default=1,
        )
        l_max_p = max(b["l"] for b in patch_blocks)
        g_rad, _, _, _ = even_legendre_basis_and_jets(s_a, max_n_rad)
        plm, _ = normalized_associated_legendre_and_sin_dtheta(ca, sa_th, l_max_p, m)

        sigma = ra / np.sqrt(ra * ra + r0_scale * r0_scale)
        inv_s_glob = 1.0 / np.sqrt(1.0 + ra * ra) if patch == "ext" else None

        f_patch = np.zeros(ra.size, dtype=np.float64)
        for b in patch_blocks:
            w_b = w_ch[b["start"] : b["stop"]]
            if not np.any(w_b != 0.0):
                continue
            l_val = b["l"]
            y_mer = plm[l_val - m]
            if b["kind"] == "smooth":
                rad_val = (sigma**l_val) * (w_b @ g_rad[: b["n_rad"]])
            elif b["kind"] == "cusp":
                rho_dim = ra / r0_scale
                rad_val = np.zeros_like(ra)
                for coef, pwr in zip(w_b, b["powers"]):
                    if coef != 0.0:
                        rad_val += float(coef) * (rho_dim**pwr)
            elif b["kind"] == "cusp_spectral":
                p_exp = 3 if l_val <= 1 else 1
                s_pow = (s_a * s_a * s_a) if p_exp == 3 else s_a
                rad_val = (sigma**l_val) * s_pow * (w_b @ g_rad[: b["n_rad"]])
            elif b["kind"] == "tail":
                assert inv_s_glob is not None
                rad_val = float(w_b[0]) * (sigma**l_val) * inv_s_glob
            else:
                raise ValueError(f"unknown block kind: {b['kind']!r}")
            f_patch += rad_val * y_mer

        f_tot[active] += chi[active] * f_patch

    # Puncture-centered exterior inverse-radius multipoles active on chi_ext > 0.
    chi_ext = pu["chi_ext"]
    active_ext = chi_ext > 0.0
    if np.any(active_ext):
        for patch in ("ext_p0", "ext_p1"):
            patch_blocks = [b for b in blocks if b["patch"] == patch]
            if not patch_blocks:
                continue
            if not any(np.any(w_ch[b["start"] : b["stop"]] != 0.0) for b in patch_blocks):
                continue
            if patch == "ext_p0":
                ra = pu["r_0"][active_ext]
                ca = pu["cos_0"][active_ext]
                sa_th = pu["sin_0"][active_ext]
                r1_scale = geometry.R1_0
            else:
                ra = pu["r_1"][active_ext]
                ca = pu["cos_1"][active_ext]
                sa_th = pu["sin_1"][active_ext]
                r1_scale = geometry.R1_1
            t_a = r1_scale / ra
            max_n_t = max(b["n_rad"] for b in patch_blocks)
            l_max_mp = max(b["l"] for b in patch_blocks)
            g_t, _, _ = shifted_legendre_basis_and_jets(t_a, max_n_t)
            plm, _ = normalized_associated_legendre_and_sin_dtheta(ca, sa_th, l_max_mp, m)
            u_mp = np.zeros(ra.size, dtype=np.float64)
            for b in patch_blocks:
                w_b = w_ch[b["start"] : b["stop"]]
                if not np.any(w_b != 0.0):
                    continue
                l_val = b["l"]
                u_mp += ((t_a ** (l_val + 1)) * (w_b @ g_t[: b["n_rad"]])) * plm[l_val - m]
            u_direct[active_ext] += chi_ext[active_ext] * u_mp

    w_env = 1.0 / np.sqrt(1.0 + pu["r_ext"] * pu["r_ext"])
    return w_env * f_tot + u_direct


def forward_cartesian_numpy(
    params: Mapping[str, Any],
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    geometry: config.Geometry,
    z_punc: float,
) -> np.ndarray:
    """Evaluate a multi-stage 3-patch solution ``u(x, y, z)`` at arbitrary Cartesian points."""

    x_a = np.asarray(x, dtype=np.float64).reshape(-1)
    y_a = np.asarray(y, dtype=np.float64).reshape(-1)
    z_a = np.asarray(z, dtype=np.float64).reshape(-1)
    if not (x_a.size == y_a.size == z_a.size):
        raise ValueError("x, y, z must have identical lengths")

    rho = np.hypot(x_a, y_a)
    phi = np.arctan2(y_a, x_a)
    pu = coordinates.partition_of_unity_meridian(rho, z_a, geometry, z_punc)

    u_tot = np.zeros(x_a.size, dtype=np.float64)
    for stage in params["stages"]:
        spec = stage["spec"]
        w_vec = np.asarray(stage["W"], dtype=np.float64)
        for m, trig, start, stop in stage_channel_slices(spec):
            w_ch = w_vec[start:stop]
            if not np.any(w_ch != 0.0):
                continue
            u_mer = eval_stage_values_meridian_channel(w_ch, m, spec, pu, geometry)
            u_tot += u_mer * azimuthal_trig_value(m, trig, phi)
    return u_tot


def forward_meridian_phi_numpy(
    params: Mapping[str, Any],
    rho: np.ndarray,
    z: np.ndarray,
    phi_1d: np.ndarray,
    geometry: config.Geometry,
    z_punc: float,
) -> np.ndarray:
    """Evaluate ``u(rho_i, z_i, phi_j)`` with shape ``(len(rho), len(phi_1d))``."""

    rho_a = np.asarray(rho, dtype=np.float64).reshape(-1)
    z_a = np.asarray(z, dtype=np.float64).reshape(-1)
    phi_a = np.asarray(phi_1d, dtype=np.float64).reshape(-1)
    pu = coordinates.partition_of_unity_meridian(rho_a, z_a, geometry, z_punc)

    u_tot = np.zeros((rho_a.size, phi_a.size), dtype=np.float64)
    for stage in params["stages"]:
        spec = stage["spec"]
        w_vec = np.asarray(stage["W"], dtype=np.float64)
        for m, trig, start, stop in stage_channel_slices(spec):
            w_ch = w_vec[start:stop]
            if not np.any(w_ch != 0.0):
                continue
            u_mer = eval_stage_values_meridian_channel(w_ch, m, spec, pu, geometry)
            az = azimuthal_trig_value(m, trig, phi_a)
            u_tot += u_mer[:, None] * az[None, :]
    return u_tot


def forward_dphi_meridian_phi_numpy(
    params: Mapping[str, Any],
    rho: np.ndarray,
    z: np.ndarray,
    phi_1d: np.ndarray,
    geometry: config.Geometry,
    z_punc: float,
) -> np.ndarray:
    """Evaluate exact azimuthal derivative ``d u / d phi`` on ``(rho_i, z_i, phi_j)``."""

    rho_a = np.asarray(rho, dtype=np.float64).reshape(-1)
    z_a = np.asarray(z, dtype=np.float64).reshape(-1)
    phi_a = np.asarray(phi_1d, dtype=np.float64).reshape(-1)
    pu = coordinates.partition_of_unity_meridian(rho_a, z_a, geometry, z_punc)

    du_dphi = np.zeros((rho_a.size, phi_a.size), dtype=np.float64)
    for stage in params["stages"]:
        spec = stage["spec"]
        w_vec = np.asarray(stage["W"], dtype=np.float64)
        for m, trig, start, stop in stage_channel_slices(spec):
            if m == 0:
                continue
            w_ch = w_vec[start:stop]
            if not np.any(w_ch != 0.0):
                continue
            u_mer = eval_stage_values_meridian_channel(w_ch, m, spec, pu, geometry)
            if trig == "cos":
                daz = -float(m) * np.sin(float(m) * phi_a) / math.sqrt(math.pi)
            else:
                daz = float(m) * np.cos(float(m) * phi_a) / math.sqrt(math.pi)
            du_dphi += u_mer[:, None] * daz[None, :]
    return du_dphi
