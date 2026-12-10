"""Three-patch multi-stage azimuthal-Fourier VarPro engine with streamed QR+SVD.

Implements:
- Geometry-keyed meridian/basis caching with a strict byte-budget cap (`< 200 MiB`)
  so peak process RSS stays well below `1 GB` across both fast prefixes and high-accuracy
  continuations.
- Two-pass row-block-streamed incremental Householder QR (`mode="r"`) + SVD.
- Exact coupled 2x2 `(cos m phi, sin m phi)` projected Newton blocks for `m > 0`.
- Symmetric azimuthal Gauss--Seidel V-cycles (`even` + `odd`) with damped,
  anti-alias-guarded, positivity-preserving (`psi > 0`) line search.
- Three-grid blind self-certification (training cell centers, half-cell shifted
  guard grid, and disjoint 1/3-cell-offset frozen third blind audit grid).
"""

from __future__ import annotations

from collections import OrderedDict
import gc
import math
from pathlib import Path
import platform
import resource
from time import perf_counter
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from . import checkpoint, config, coordinates, model, operator

_RIDGE_LADDER = (
    0.0,
    1.0e-13,
    1.0e-12,
    1.0e-11,
    1.0e-10,
    1.0e-9,
    1.0e-8,
    1.0e-6,
    1.0e-4,
    1.0e-2,
)
_ALPHA_LADDER = (1.0, 0.5, 0.25, 0.1)

_MERIDIAN_GRID_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_MODE_BASIS_CACHE: OrderedDict[tuple[Any, ...], tuple[int, dict[str, Any]]] = OrderedDict()
_MODE_BASIS_CACHE_BYTES = 0
_MAX_BASIS_CACHE_BYTES = 64 * 1024 * 1024  # 64 MiB hard cap for < 1 GB RSS


def peak_rss_mib() -> float:
    """Return process peak resident set size in MiB (bytes on macOS, KiB on Linux)."""

    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if platform.system() == "Darwin":
        return raw / (1024.0 * 1024.0)
    return raw / 1024.0


def clear_caches() -> None:
    """Release geometry and mode-basis caches."""

    global _MODE_BASIS_CACHE_BYTES
    _MERIDIAN_GRID_CACHE.clear()
    _MODE_BASIS_CACHE.clear()
    _MODE_BASIS_CACHE_BYTES = 0


def _geometry_cache_key(geometry: config.Geometry, z_punc: float) -> tuple[Any, ...]:
    return (
        float(z_punc),
        float(geometry.AMAX),
        float(geometry.sinhw_ext),
        float(geometry.R0_ext),
        float(geometry.R1_0),
        float(geometry.R2_0),
        float(geometry.sinhw_0),
        float(geometry.R0_0),
        float(geometry.R1_1),
        float(geometry.R2_1),
        float(geometry.sinhw_1),
        float(geometry.R0_1),
    )


def _loss_cache_key(loss_cfg: config.LossConfig) -> tuple[Any, ...]:
    return (
        str(loss_cfg.outer_robin_mode),
        float(loss_cfg.outer_robin_weight),
        float(loss_cfg.q_transition_r_start),
        float(loss_cfg.q_transition_r_end),
    )


def _stage_basis_cache_key(stage_spec: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        int(stage_spec["ball_n_rad"]),
        int(stage_spec["ball_l_max"]),
        int(stage_spec["ext_n_rad_inner"]),
        int(stage_spec["ext_n_rad_outer"]),
        int(stage_spec["ext_l_full"]),
        int(stage_spec["ext_l_max"]),
        bool(stage_spec["cusp_enrichment"]),
        str(stage_spec.get("cusp_kind", "polynomial")),
        int(stage_spec["cusp_l_max"]),
        int(stage_spec["cusp_n_max"]),
        int(stage_spec.get("cusp_n_rad", 0)),
        bool(stage_spec["ext_tail_feature"]),
        int(stage_spec.get("ext_mp_n_rad", 0)),
        int(stage_spec.get("ext_mp_l_max", 0)),
    )


def _build_offset_patch_meridian_grid(
    patch: str,
    n_s: int,
    n_theta: int,
    n_phi: int,
    geometry: config.Geometry,
    z_punc: float,
    loss_cfg: config.LossConfig,
    *,
    cell_offset: float,
) -> dict[str, Any]:
    """Build patch meridian grid at fractional cell offset ``cell_offset in (0, 1)``."""

    ds = 1.0 / float(n_s)
    dth = math.pi / float(n_theta)
    dphi = (2.0 * math.pi) / float(n_phi)
    dxi = ds * dth * dphi

    s_1d = (np.arange(n_s, dtype=np.float64) + float(cell_offset)) * ds
    th_1d = (np.arange(n_theta, dtype=np.float64) + float(cell_offset)) * dth

    if patch == "ball_0":
        length, width, z_center = geometry.R2_0, geometry.sinhw_0, float(z_punc)
    elif patch == "ball_1":
        length, width, z_center = geometry.R2_1, geometry.sinhw_1, -float(z_punc)
    elif patch == "ext":
        length, width, z_center = geometry.AMAX, geometry.sinhw_ext, 0.0
    else:
        raise ValueError(f"unknown patch name: {patch!r}")

    r_1d, dr_1d, d2r_1d, srd_1d = coordinates.sinh_map_r_and_derivs(
        s_1d, length=length, width=width
    )
    sin_1d = np.sin(th_1d)
    cos_1d = np.cos(th_1d)

    ss, tt = np.meshgrid(s_1d, th_1d, indexing="ij")
    rr, sth = np.meshgrid(r_1d, sin_1d, indexing="ij")
    dr_g, cth = np.meshgrid(dr_1d, cos_1d, indexing="ij")
    d2r_g, _ = np.meshgrid(d2r_1d, sin_1d, indexing="ij")
    srd_g, _ = np.meshgrid(srd_1d, sin_1d, indexing="ij")

    rho_all = (rr * sth).reshape(-1)
    z_all = (z_center + rr * cth).reshape(-1)
    pu = coordinates.partition_of_unity_meridian(rho_all, z_all, geometry, z_punc)
    keep = (
        pu["chi_0"] > 0.0
        if patch == "ball_0"
        else pu["chi_1"] > 0.0
        if patch == "ball_1"
        else pu["chi_ext"] > 0.0
    )
    pu_k = {k: v[keep] for k, v in pu.items()}
    r_k = rr.reshape(-1)[keep]
    dr_k = dr_g.reshape(-1)[keep]
    sin_k = sth.reshape(-1)[keep]
    cos_k = cth.reshape(-1)[keep]
    jac_k = (r_k * r_k) * dr_k * sin_k
    p_cov = (
        pu_k["chi_0"]
        if patch == "ball_0"
        else pu_k["chi_1"]
        if patch == "ball_1"
        else pu_k["chi_ext"]
    )
    q_k = coordinates.physical_weight_q(pu_k["r_ext"], geometry, loss_cfg)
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
        "s": ss.reshape(-1)[keep],
        "theta": tt.reshape(-1)[keep],
        "r_local": r_k,
        "dr_ds": dr_k,
        "d2r_ds2": d2r_g.reshape(-1)[keep],
        "s_over_r_dr": srd_g.reshape(-1)[keep],
        "sin_local": sin_k,
        "cos_local": cos_k,
        "J": jac_k,
        "p_coverage": p_cov,
        "q": q_k,
        "row_weight_on_rh": row_weight_on_rh,
        "pu": pu_k,
    }


def _build_offset_robin_meridian(
    n_theta: int,
    n_phi: int,
    geometry: config.Geometry,
    loss_cfg: config.LossConfig,
    *,
    cell_offset: float,
) -> dict[str, Any]:
    dth = math.pi / float(n_theta)
    dphi = (2.0 * math.pi) / float(n_phi)
    th_1d = (np.arange(n_theta, dtype=np.float64) + float(cell_offset)) * dth
    sin_1d = np.sin(th_1d)
    cos_1d = np.cos(th_1d)
    domega = sin_1d * (dth * dphi) / (4.0 * math.pi)
    row_weight = np.sqrt(float(loss_cfg.outer_robin_weight) * domega)
    s_one = np.ones_like(th_1d, dtype=np.float64)
    r_one, dr_one, d2r_one, srd_one = coordinates.sinh_map_r_and_derivs(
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


def get_grid_system(
    ball_n0: int,
    ball_n1: int,
    ext_n0: int,
    ext_n1: int,
    n_phi: int,
    geometry: config.Geometry,
    physics: config.Physics,
    loss_cfg: config.LossConfig,
    *,
    kind: str = "train",
) -> dict[str, Any]:
    """Build or reuse cached 3-patch meridian grids plus precomputed 5-angle source."""

    gkey = (
        _geometry_cache_key(geometry, physics.zPunc),
        _loss_cache_key(loss_cfg),
        int(ball_n0),
        int(ball_n1),
        int(ext_n0),
        int(ext_n1),
        int(n_phi),
        str(kind),
    )
    cached_geom = _MERIDIAN_GRID_CACHE.get(gkey)
    if cached_geom is None:
        if kind == "train":
            patches = (
                coordinates.build_patch_meridian_grid(
                    "ball_0", ball_n0, ball_n1, n_phi, geometry, physics.zPunc, loss_cfg, shifted=False
                ),
                coordinates.build_patch_meridian_grid(
                    "ball_1", ball_n0, ball_n1, n_phi, geometry, physics.zPunc, loss_cfg, shifted=False
                ),
                coordinates.build_patch_meridian_grid(
                    "ext", ext_n0, ext_n1, n_phi, geometry, physics.zPunc, loss_cfg, shifted=False
                ),
            )
            rob = coordinates.build_outer_robin_meridian(
                ext_n1, n_phi, geometry, loss_cfg, shifted=False
            )
            phi_1d = coordinates.cell_centers_1d(-math.pi, math.pi, n_phi)
        elif kind == "guard":
            patches = (
                coordinates.build_patch_meridian_grid(
                    "ball_0", ball_n0, ball_n1, n_phi, geometry, physics.zPunc, loss_cfg, shifted=True
                ),
                coordinates.build_patch_meridian_grid(
                    "ball_1", ball_n0, ball_n1, n_phi, geometry, physics.zPunc, loss_cfg, shifted=True
                ),
                coordinates.build_patch_meridian_grid(
                    "ext", ext_n0, ext_n1, n_phi, geometry, physics.zPunc, loss_cfg, shifted=True
                ),
            )
            rob = coordinates.build_outer_robin_meridian(
                ext_n1, n_phi, geometry, loss_cfg, shifted=True
            )
            phi_1d = coordinates.midpoint_periodic_1d(
                coordinates.cell_centers_1d(-math.pi, math.pi, n_phi), -math.pi, math.pi
            )
        elif kind == "audit":
            # Disjoint 1/3-cell offset: strictly disjoint from both 1/2-cell train and 0/1-cell guard!
            off = 1.0 / 3.0
            patches = (
                _build_offset_patch_meridian_grid(
                    "ball_0", ball_n0, ball_n1, n_phi, geometry, physics.zPunc, loss_cfg, cell_offset=off
                ),
                _build_offset_patch_meridian_grid(
                    "ball_1", ball_n0, ball_n1, n_phi, geometry, physics.zPunc, loss_cfg, cell_offset=off
                ),
                _build_offset_patch_meridian_grid(
                    "ext", ext_n0, ext_n1, n_phi, geometry, physics.zPunc, loss_cfg, cell_offset=off
                ),
            )
            rob = _build_offset_robin_meridian(
                ext_n1, n_phi, geometry, loss_cfg, cell_offset=off
            )
            dphi = (2.0 * math.pi) / float(n_phi)
            phi_1d = (-math.pi + (np.arange(n_phi, dtype=np.float64) + off) * dphi).astype(
                np.float64, copy=False
            )
        else:
            raise ValueError(f"unknown grid kind: {kind!r}")

        cached_geom = {
            "grid_key": gkey,
            "patches": patches,
            "rob": rob,
            "phi_1d": phi_1d,
            "dphi": (2.0 * math.pi) / float(n_phi),
        }
        _MERIDIAN_GRID_CACHE[gkey] = cached_geom

    # Recompute physics-dependent Bowen--York source (cheap 5-angle DFT) so geometry cache
    # is safely reusable across arbitrary physics parameters.
    sources = tuple(
        operator.precompute_patch_source_5angle(pg, physics, cached_geom["phi_1d"])
        for pg in cached_geom["patches"]
    )
    return {
        **cached_geom,
        "sources": sources,
    }


def _get_mode_basis_blocks(
    m: int,
    stage_spec: Mapping[str, Any],
    grid: Mapping[str, Any],
    geometry: config.Geometry,
    loss_cfg: config.LossConfig,
    z_punc: float,
) -> dict[str, Any]:
    """Build or fetch byte-capped cached ``(U_patches, L_patches, BC_rob)`` for mode ``m``."""

    global _MODE_BASIS_CACHE_BYTES
    key = (
        grid["grid_key"],
        _stage_basis_cache_key(stage_spec),
        int(m),
    )
    hit = _MODE_BASIS_CACHE.get(key)
    if hit is not None:
        _MODE_BASIS_CACHE.move_to_end(key)
        return hit[1]

    u_patches: list[np.ndarray] = []
    l_patches: list[np.ndarray] = []
    nbytes = 0
    for pg in grid["patches"]:
        u_b, l_b = operator.build_mode_blended_basis_on_meridian(
            m, stage_spec, pg["pu"], geometry, z_punc
        )
        u_patches.append(u_b)
        l_patches.append(l_b)
        nbytes += u_b.nbytes + l_b.nbytes
    bc_rob = operator.build_mode_outer_robin_basis(
        m, stage_spec, grid["rob"], geometry, loss_cfg, z_punc=z_punc
    )
    nbytes += bc_rob.nbytes
    payload = {
        "u_patches": tuple(u_patches),
        "l_patches": tuple(l_patches),
        "bc_rob": bc_rob,
    }

    if nbytes <= _MAX_BASIS_CACHE_BYTES:
        while _MODE_BASIS_CACHE and (_MODE_BASIS_CACHE_BYTES + nbytes > _MAX_BASIS_CACHE_BYTES):
            _, (old_bytes, _) = _MODE_BASIS_CACHE.popitem(last=False)
            _MODE_BASIS_CACHE_BYTES -= old_bytes
        _MODE_BASIS_CACHE[key] = (nbytes, payload)
        _MODE_BASIS_CACHE_BYTES += nbytes
    return payload


def streamed_qr_svd_factor(
    chunk_factory: Callable[[], Iterable[tuple[np.ndarray, np.ndarray]]],
    n_cols: int,
    *,
    qr_chunk_rows: int = 1024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Two-pass row-block-streamed incremental Householder QR (``mode="r"``) + SVD.

    Pass 1 accumulates exact column Euclidean norms across row chunks without
    materializing the full dense Jacobian. Pass 2 fills a single pre-allocated
    ``(n_cols + 1 + chunk_cap, n_cols + 1)`` buffer in-place (zero ``vstack``
    allocations) and frees it before calling ``np.linalg.svd`` on ``R``.
    """

    n_cols = int(n_cols)
    if n_cols == 0:
        empty = np.zeros((0, 0), dtype=np.float64)
        empty1 = np.zeros(0, dtype=np.float64)
        return empty, empty1, empty, empty1, empty1

    # Pass 1: exact column l2 norms across chunks.
    col_sq = np.zeros(n_cols, dtype=np.float64)
    total_rows = 0
    for j_chunk, _b_chunk in chunk_factory():
        if j_chunk.size == 0:
            continue
        col_sq += np.einsum("ij,ij->j", j_chunk, j_chunk)
        total_rows += int(j_chunk.shape[0])

    c_norms = np.sqrt(col_sq)
    max_col = float(np.max(c_norms)) if c_norms.size else 1.0
    floor = max(1.0e-30 * max_col, 1.0e-300)
    zero_mask = c_norms <= floor
    col_scale = np.where(zero_mask, 1.0, c_norms)
    inv_scale = np.where(zero_mask, 0.0, 1.0 / col_scale)

    if total_rows == 0:
        empty = np.zeros((0, 0), dtype=np.float64)
        empty1 = np.zeros(0, dtype=np.float64)
        return empty, empty1, empty, empty1, col_scale

    # Pass 2: pre-allocated in-place incremental Householder QR (`mode="r"`).
    chunk_cap = max(int(qr_chunk_rows), 64)
    work_rows = n_cols + 1 + chunk_cap
    work = np.empty((work_rows, n_cols + 1), dtype=np.float64)
    n_cur = 0
    for j_chunk, b_chunk in chunk_factory():
        n_r = int(j_chunk.shape[0])
        if n_r == 0:
            continue
        pos = 0
        while pos < n_r:
            take = min(work_rows - n_cur, n_r - pos)
            np.multiply(
                j_chunk[pos : pos + take],
                inv_scale[None, :],
                out=work[n_cur : n_cur + take, :n_cols],
            )
            work[n_cur : n_cur + take, n_cols] = b_chunk[pos : pos + take]
            n_cur += take
            pos += take
            if n_cur == work_rows:
                r_out = np.linalg.qr(work, mode="r")
                n_cur = int(r_out.shape[0])
                work[:n_cur, :] = r_out
                del r_out

    if n_cur > n_cols + 1:
        r_out = np.linalg.qr(work[:n_cur, :], mode="r")
        n_cur = int(r_out.shape[0])
        work[:n_cur, :] = r_out
        del r_out

    n_k = min(n_cur, n_cols)
    r_mat = work[:n_k, :n_cols].copy()
    qtr = work[:n_k, n_cols].copy()
    del work
    gc.collect()
    u_r, s_vals, vt_mat = np.linalg.svd(r_mat, full_matrices=False)
    del r_mat
    return u_r, s_vals, vt_mat, qtr, col_scale


def solve_from_svd(
    u_r: np.ndarray,
    s_vals: np.ndarray,
    vt_mat: np.ndarray,
    qtr: np.ndarray,
    col_scale: np.ndarray,
    *,
    rel_ridge: float = 0.0,
    svd_rel_cutoff: float = 1.0e-14,
) -> np.ndarray:
    """Recover un-equilibrated physical solution ``x`` from streamed QR+SVD factors."""

    if s_vals.size == 0:
        return np.zeros(col_scale.size, dtype=np.float64)
    smax = float(s_vals[0])
    if smax <= 0.0:
        return np.zeros(col_scale.size, dtype=np.float64)
    ut_q = u_r.T @ qtr
    cutoff = max(float(svd_rel_cutoff) * smax, 1.0e-30)
    keep = s_vals > cutoff
    if rel_ridge > 0.0:
        lam = max(float(rel_ridge) * smax, 1.0e-30)
        filt = np.where(keep, s_vals / (s_vals * s_vals + lam * lam), 0.0)
    else:
        filt = np.where(keep, 1.0 / np.where(keep, s_vals, 1.0), 0.0)
    x_eq = vt_mat.T @ (filt * ut_q)
    return x_eq / col_scale


def projected_mode_potentials_and_rhs(
    m: int,
    res_3d: np.ndarray,
    dn_du_3d: np.ndarray,
    row_weight: np.ndarray,
    phi_1d: np.ndarray,
) -> dict[str, np.ndarray]:
    """Exact discrete orthonormal azimuthal projections of residual and Newton potential."""

    n_phi = int(phi_1d.size)
    inv_sqrt_dphi = math.sqrt(float(n_phi) / (2.0 * math.pi))
    w_tilde = row_weight * inv_sqrt_dphi

    if m == 0:
        v_mean = np.mean(dn_du_3d, axis=1)
        r_cos = (math.sqrt(float(n_phi)) * row_weight) * np.mean(res_3d, axis=1)
        return {
            "w_tilde": w_tilde,
            "d_cc": v_mean,
            "r_cos": r_cos,
        }

    cm = np.cos(float(m) * phi_1d)
    sm = np.sin(float(m) * phi_1d)
    c2m = np.cos(2.0 * float(m) * phi_1d)
    s2m = np.sin(2.0 * float(m) * phi_1d)
    scale_r = math.sqrt(2.0 / float(n_phi))

    r_cos = (scale_r * row_weight) * (res_3d @ cm)
    r_sin = (scale_r * row_weight) * (res_3d @ sm)

    v_mean = np.mean(dn_du_3d, axis=1)
    v_c2m = (2.0 / float(n_phi)) * (dn_du_3d @ c2m)
    v_s2m = (2.0 / float(n_phi)) * (dn_du_3d @ s2m)
    return {
        "w_tilde": w_tilde,
        "d_cc": v_mean + 0.5 * v_c2m,
        "d_ss": v_mean - 0.5 * v_c2m,
        "d_cs": 0.5 * v_s2m,
        "r_cos": r_cos,
        "r_sin": r_sin,
    }


def projected_robin_rhs(
    m: int,
    bc_3d: np.ndarray,
    rob_weight: np.ndarray,
    phi_1d: np.ndarray,
) -> dict[str, np.ndarray]:
    """Exact discrete orthonormal azimuthal projection of outer Robin residual."""

    n_phi = int(phi_1d.size)
    inv_sqrt_dphi = math.sqrt(float(n_phi) / (2.0 * math.pi))
    wb_tilde = rob_weight * inv_sqrt_dphi
    if m == 0:
        return {
            "wb_tilde": wb_tilde,
            "rb_cos": (math.sqrt(float(n_phi)) * rob_weight) * np.mean(bc_3d, axis=1),
        }
    cm = np.cos(float(m) * phi_1d)
    sm = np.sin(float(m) * phi_1d)
    scale_r = math.sqrt(2.0 / float(n_phi))
    return {
        "wb_tilde": wb_tilde,
        "rb_cos": (scale_r * rob_weight) * (bc_3d @ cm),
        "rb_sin": (scale_r * rob_weight) * (bc_3d @ sm),
    }


def iter_coupled_mode_chunks(
    m: int,
    basis_blocks: Mapping[str, Any],
    patch_projs: Sequence[Mapping[str, np.ndarray]],
    rob_proj: Mapping[str, np.ndarray],
    *,
    qr_chunk_rows: int,
) -> Iterable[tuple[np.ndarray, np.ndarray]]:
    """Yield ``(J_chunk, rhs_chunk)`` for exact projected Newton solve ``J dx = -r``."""

    u_patches = basis_blocks["u_patches"]
    l_patches = basis_blocks["l_patches"]
    bc_rob = basis_blocks["bc_rob"]
    n_c = int(bc_rob.shape[0])

    if m == 0:
        step = max(1, int(qr_chunk_rows))
        for u_b, l_b, proj in zip(u_patches, l_patches, patch_projs):
            n_pts = int(u_b.shape[1])
            w_t = proj["w_tilde"]
            d_cc = proj["d_cc"]
            rhs_all = -proj["r_cos"]
            for s0 in range(0, n_pts, step):
                s1 = min(s0 + step, n_pts)
                j_blk = w_t[s0:s1, None] * (
                    l_b[:, s0:s1].T + d_cc[s0:s1, None] * u_b[:, s0:s1].T
                )
                yield j_blk, rhs_all[s0:s1]
        wb_t = rob_proj["wb_tilde"]
        yield wb_t[:, None] * bc_rob.T, -rob_proj["rb_cos"]
        return

    # Coupled 2x2 (cos m phi, sin m phi) block of width 2 * n_c.
    step = max(1, int(qr_chunk_rows) // 2)
    for u_b, l_b, proj in zip(u_patches, l_patches, patch_projs):
        n_pts = int(u_b.shape[1])
        w_t = proj["w_tilde"]
        d_cc = proj["d_cc"]
        d_ss = proj["d_ss"]
        d_cs = proj["d_cs"]
        rc_all = -proj["r_cos"]
        rs_all = -proj["r_sin"]
        for s0 in range(0, n_pts, step):
            s1 = min(s0 + step, n_pts)
            k = s1 - s0
            u_sub = u_b[:, s0:s1].T
            l_sub = l_b[:, s0:s1].T
            wt_sub = w_t[s0:s1, None]
            j_blk = np.empty((2 * k, 2 * n_c), dtype=np.float64)
            rhs_blk = np.empty(2 * k, dtype=np.float64)
            # Cos-projected rows
            j_blk[:k, :n_c] = wt_sub * (l_sub + d_cc[s0:s1, None] * u_sub)
            j_blk[:k, n_c:] = wt_sub * (d_cs[s0:s1, None] * u_sub)
            rhs_blk[:k] = rc_all[s0:s1]
            # Sin-projected rows
            j_blk[k:, :n_c] = wt_sub * (d_cs[s0:s1, None] * u_sub)
            j_blk[k:, n_c:] = wt_sub * (l_sub + d_ss[s0:s1, None] * u_sub)
            rhs_blk[k:] = rs_all[s0:s1]
            yield j_blk, rhs_blk

    n_th = int(bc_rob.shape[1])
    wb_t = rob_proj["wb_tilde"]
    bc_t = wb_t[:, None] * bc_rob.T
    j_rob = np.zeros((2 * n_th, 2 * n_c), dtype=np.float64)
    j_rob[:n_th, :n_c] = bc_t
    j_rob[n_th:, n_c:] = bc_t
    rhs_rob = np.concatenate((-rob_proj["rb_cos"], -rob_proj["rb_sin"]))
    yield j_rob, rhs_rob


def _slice_pu(pu: Mapping[str, np.ndarray], s0: int, s1: int) -> dict[str, np.ndarray]:
    """Return a zero-copy meridian sub-slice view of a partition-of-unity dict."""

    return {k: v[s0:s1] for k, v in pu.items()}


def iter_coupled_mode_chunks_patch_streamed(
    m: int,
    stage_spec: Mapping[str, Any],
    grid: Mapping[str, Any],
    geometry: config.Geometry,
    loss_cfg: config.LossConfig,
    z_punc: float,
    patch_projs: Sequence[Mapping[str, np.ndarray]],
    rob_proj: Mapping[str, np.ndarray],
    *,
    qr_chunk_rows: int,
) -> Iterable[tuple[np.ndarray, np.ndarray]]:
    """Build and stream ``(J_chunk, rhs_chunk)`` in bounded meridian subchunks with zero basis retention."""

    n_c = model.mode_channel_param_size(stage_spec, m)
    if m == 0:
        step = min(max(1, int(qr_chunk_rows)), 512)
        for pg, proj in zip(grid["patches"], patch_projs):
            n_pts = int(pg["r_local"].size)
            w_t = proj["w_tilde"]
            d_cc = proj["d_cc"]
            rhs_all = -proj["r_cos"]
            for s0 in range(0, n_pts, step):
                s1 = min(s0 + step, n_pts)
                u_b, l_b = operator.build_mode_blended_basis_on_meridian(
                    m, stage_spec, _slice_pu(pg["pu"], s0, s1), geometry, z_punc
                )
                j_blk = w_t[s0:s1, None] * (l_b.T + d_cc[s0:s1, None] * u_b.T)
                del u_b, l_b
                yield j_blk, rhs_all[s0:s1]
        bc_rob = operator.build_mode_outer_robin_basis(
            m, stage_spec, grid["rob"], geometry, loss_cfg, z_punc=z_punc
        )
        j_rob = rob_proj["wb_tilde"][:, None] * bc_rob.T
        del bc_rob
        yield j_rob, -rob_proj["rb_cos"]
        return

    # Coupled 2x2 (cos m phi, sin m phi) block of width 2 * n_c.
    step = min(max(1, int(qr_chunk_rows) // 2), 256)
    for pg, proj in zip(grid["patches"], patch_projs):
        n_pts = int(pg["r_local"].size)
        w_t = proj["w_tilde"]
        d_cc = proj["d_cc"]
        d_ss = proj["d_ss"]
        d_cs = proj["d_cs"]
        rc_all = -proj["r_cos"]
        rs_all = -proj["r_sin"]
        for s0 in range(0, n_pts, step):
            s1 = min(s0 + step, n_pts)
            k = s1 - s0
            u_b, l_b = operator.build_mode_blended_basis_on_meridian(
                m, stage_spec, _slice_pu(pg["pu"], s0, s1), geometry, z_punc
            )
            u_sub = u_b.T
            l_sub = l_b.T
            wt_sub = w_t[s0:s1, None]
            j_blk = np.empty((2 * k, 2 * n_c), dtype=np.float64)
            rhs_blk = np.empty(2 * k, dtype=np.float64)
            # Cos-projected rows
            j_blk[:k, :n_c] = wt_sub * (l_sub + d_cc[s0:s1, None] * u_sub)
            j_blk[:k, n_c:] = wt_sub * (d_cs[s0:s1, None] * u_sub)
            rhs_blk[:k] = rc_all[s0:s1]
            # Sin-projected rows
            j_blk[k:, :n_c] = wt_sub * (d_cs[s0:s1, None] * u_sub)
            j_blk[k:, n_c:] = wt_sub * (l_sub + d_ss[s0:s1, None] * u_sub)
            rhs_blk[k:] = rs_all[s0:s1]
            del u_b, l_b, u_sub, l_sub
            yield j_blk, rhs_blk

    bc_rob = operator.build_mode_outer_robin_basis(
        m, stage_spec, grid["rob"], geometry, loss_cfg, z_punc=z_punc
    )
    n_th = int(bc_rob.shape[1])
    wb_t = rob_proj["wb_tilde"]
    bc_t = wb_t[:, None] * bc_rob.T
    j_rob = np.zeros((2 * n_th, 2 * n_c), dtype=np.float64)
    j_rob[:n_th, :n_c] = bc_t
    j_rob[n_th:, n_c:] = bc_t
    rhs_rob = np.concatenate((-rob_proj["rb_cos"], -rob_proj["rb_sin"]))
    del bc_rob
    yield j_rob, rhs_rob


def evaluate_fields_on_grid(
    stages: Sequence[Mapping[str, Any]],
    grid: Mapping[str, Any],
    geometry: config.Geometry,
    loss_cfg: config.LossConfig,
    z_punc: float,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """Memory-free evaluation of ``(u_patches_3d, lap_patches_3d, bc_3d)`` for all stages."""

    phi_1d = grid["phi_1d"]
    n_phi = int(phi_1d.size)
    u_list = [np.zeros((pg["r_local"].size, n_phi), dtype=np.float64) for pg in grid["patches"]]
    lap_list = [np.zeros((pg["r_local"].size, n_phi), dtype=np.float64) for pg in grid["patches"]]
    bc_3d = np.zeros((grid["rob"]["r"].size, n_phi), dtype=np.float64)

    for stage in stages:
        spec = stage["spec"]
        w_vec = np.asarray(stage["W"], dtype=np.float64)
        for m, trig, start, stop in model.stage_channel_slices(spec):
            w_ch = w_vec[start:stop]
            if not np.any(w_ch != 0.0):
                continue
            az = model.azimuthal_trig_value(m, trig, phi_1d)
            for idx, pg in enumerate(grid["patches"]):
                u_mer, lap_mer = operator.eval_stage_value_and_lap_meridian_channel(
                    w_ch, m, spec, pg["pu"], geometry, z_punc
                )
                u_list[idx] += u_mer[:, None] * az[None, :]
                lap_list[idx] += lap_mer[:, None] * az[None, :]
            bc_mer = operator.eval_stage_outer_robin_meridian_channel(
                w_ch, m, spec, grid["rob"], geometry, loss_cfg, z_punc=z_punc
            )
            bc_3d += bc_mer[:, None] * az[None, :]

    return u_list, lap_list, bc_3d


def evaluate_residual_state(
    u_list: Sequence[np.ndarray],
    lap_list: Sequence[np.ndarray],
    bc_3d: np.ndarray,
    grid: Mapping[str, Any],
    *,
    need_derivs: bool = False,
) -> dict[str, Any]:
    """Evaluate full 3D weighted nonlinear Hamiltonian + Robin residual norm & positivity."""

    res_list: list[np.ndarray] = []
    dn_list: list[np.ndarray] = []
    norm_sq = 0.0
    min_psi = math.inf
    for u_3d, lap_3d, pg, src in zip(u_list, lap_list, grid["patches"], grid["sources"]):
        n_3d, dn_3d, ok, mpsi = operator.evaluate_nonlinear_source_and_du(u_3d, src)
        if not ok:
            return {"ok": False, "norm": math.inf, "min_psi": mpsi}
        min_psi = min(min_psi, mpsi)
        res = lap_3d + n_3d
        w_res = pg["row_weight_on_rh"][:, None] * res
        val_sq = float(np.sum(w_res * w_res))
        if not math.isfinite(val_sq):
            return {"ok": False, "norm": math.inf, "min_psi": min_psi}
        norm_sq += val_sq
        res_list.append(res)
        if need_derivs:
            dn_list.append(dn_3d)

    w_bc = grid["rob"]["row_weight"][:, None] * bc_3d
    bc_sq = float(np.sum(w_bc * w_bc))
    if not math.isfinite(bc_sq):
        return {"ok": False, "norm": math.inf, "min_psi": min_psi}
    norm_sq += bc_sq
    return {
        "ok": True,
        "norm": math.sqrt(norm_sq),
        "bc_norm": math.sqrt(bc_sq),
        "min_psi": min_psi,
        "res_list": res_list,
        "dn_list": dn_list,
    }


def fit_single_stage(
    *,
    stage_index: int,
    base_stages: Sequence[Mapping[str, Any]],
    stage_spec: Mapping[str, Any],
    run: config.RunConfig,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit one additive 3-patch stage using streamed QR+SVD azimuthal Gauss--Seidel V-cycles."""

    t_start = perf_counter()
    geom = run.geometry
    phys = run.physics
    loss_cfg = run.loss
    qr_chunk_rows = int(run.training.qr_chunk_rows)
    anti_alias_guard = bool(run.training.anti_alias_guard)

    b0 = int(stage_spec["ball_Nxx0"])
    b1 = int(stage_spec["ball_Nxx1"])
    e0 = int(stage_spec["ext_Nxx0"])
    e1 = int(stage_spec["ext_Nxx1"])
    n2 = int(stage_spec["Nxx2"])
    v_cycles = int(stage_spec["v_cycles"])
    even_polish = int(stage_spec.get("even_polish_sweeps", 0))
    max_amp = float(stage_spec.get("max_stage_amplitude", 10.0))
    svd_cutoff = float(stage_spec.get("svd_rel_cutoff", 1.0e-14))

    train_grid = get_grid_system(b0, b1, e0, e1, n2, geom, phys, loss_cfg, kind="train")
    guard_grid = get_grid_system(b0, b1, e0, e1, n2, geom, phys, loss_cfg, kind="guard")

    u_cur, lap_cur, bc_cur = evaluate_fields_on_grid(
        base_stages, train_grid, geom, loss_cfg, phys.zPunc
    )
    ug_cur, lapg_cur, bcg_cur = evaluate_fields_on_grid(
        base_stages, guard_grid, geom, loss_cfg, phys.zPunc
    )

    state_tr = evaluate_residual_state(u_cur, lap_cur, bc_cur, train_grid, need_derivs=True)
    state_gd = evaluate_residual_state(ug_cur, lapg_cur, bcg_cur, guard_grid, need_derivs=False)
    if not state_tr["ok"] or not state_gd["ok"]:
        raise RuntimeError(f"stage {stage_index} initial base state has non-positive psi or NaN")

    norm_start = float(state_tr["norm"])
    guard_start = float(state_gd["norm"])
    norm_cur = norm_start
    guard_cur = guard_start

    n_params = model.stage_param_size(stage_spec)
    w_vec = np.zeros(n_params, dtype=np.float64)
    u_stage_tr = [np.zeros_like(arr) for arr in u_cur]

    # Exact zero-source fast path (e.g. P = 0, S = 0 => exact u == 0!).
    if norm_cur == 0.0:
        entry = {"spec": checkpoint._serialize_stage_descriptor(stage_spec), "W": w_vec}
        diag = {
            "stage_index": stage_index,
            "n_params": n_params,
            "train_norm_start": 0.0,
            "train_norm_end": 0.0,
            "guard_norm_start": 0.0,
            "guard_norm_end": 0.0,
            "odd_mode_norm_before_polish": 0.0,
            "accepted_updates": 0,
            "elapsed_s": perf_counter() - t_start,
            "peak_rss_mib": peak_rss_mib(),
        }
        return entry, diag

    # Group channels by azimuthal wavenumber m.
    by_m: dict[int, dict[str, tuple[int, int] | None]] = {}
    for m, trig, start, stop in model.stage_channel_slices(stage_spec):
        slot = by_m.setdefault(m, {"cos": None, "sin": None})
        slot[trig] = (start, stop)

    even_ms = sorted(m for m in by_m if m % 2 == 0)
    odd_ms = sorted(m for m in by_m if m % 2 == 1)

    def _v_cycle_order(ms: list[int]) -> list[int]:
        if len(ms) <= 1:
            return list(ms)
        return list(ms) + list(reversed(ms[:-1]))

    phi_tr = train_grid["phi_1d"]
    phi_gd = guard_grid["phi_1d"]
    accepted_updates = 0

    def _projected_mode_rhs_norm(m_val: int, st: Mapping[str, Any]) -> float:
        sq = 0.0
        for res_p, dn_p, pg in zip(st["res_list"], st["dn_list"], train_grid["patches"]):
            pr = projected_mode_potentials_and_rhs(
                m_val, res_p, dn_p, pg["row_weight_on_rh"], phi_tr
            )
            sq += float(np.sum(pr["r_cos"] ** 2))
            if m_val > 0:
                sq += float(np.sum(pr["r_sin"] ** 2))
        rp = projected_robin_rhs(m_val, bc_cur, train_grid["rob"]["row_weight"], phi_tr)
        sq += float(np.sum(rp["rb_cos"] ** 2))
        if m_val > 0:
            sq += float(np.sum(rp["rb_sin"] ** 2))
        return math.sqrt(sq)

    def _solve_mode(m_val: int, *, rel_rhs_tol: float = 1.0e-5) -> bool:
        nonlocal norm_cur, guard_cur, state_tr, state_gd, accepted_updates

        patch_projs = [
            projected_mode_potentials_and_rhs(
                m_val, res_p, dn_p, pg["row_weight_on_rh"], phi_tr
            )
            for res_p, dn_p, pg in zip(
                state_tr["res_list"], state_tr["dn_list"], train_grid["patches"]
            )
        ]
        rob_proj = projected_robin_rhs(
            m_val, bc_cur, train_grid["rob"]["row_weight"], phi_tr
        )
        rhs_sq = sum(
            float(np.sum(pr["r_cos"] ** 2))
            + (float(np.sum(pr["r_sin"] ** 2)) if m_val > 0 else 0.0)
            for pr in patch_projs
        )
        rhs_sq += float(np.sum(rob_proj["rb_cos"] ** 2)) + (
            float(np.sum(rob_proj["rb_sin"] ** 2)) if m_val > 0 else 0.0
        )
        if math.sqrt(rhs_sq) <= rel_rhs_tol * max(norm_cur, 1.0e-30):
            return False

        n_c = model.mode_channel_param_size(stage_spec, m_val)
        n_coupled = n_c if m_val == 0 else 2 * n_c
        chunk_eff = max(qr_chunk_rows, 64)

        state_tr["res_list"].clear()
        state_tr["dn_list"].clear()
        try:
            u_r, s_vals, vt_mat, qtr, col_scale = streamed_qr_svd_factor(
                lambda: iter_coupled_mode_chunks_patch_streamed(
                    m_val,
                    stage_spec,
                    train_grid,
                    geom,
                    loss_cfg,
                    phys.zPunc,
                    patch_projs,
                    rob_proj,
                    qr_chunk_rows=chunk_eff,
                ),
                n_coupled,
                qr_chunk_rows=chunk_eff,
            )
        except np.linalg.LinAlgError:
            state_tr = evaluate_residual_state(u_cur, lap_cur, bc_cur, train_grid, need_derivs=True)
            return False

        az_c_tr = model.azimuthal_trig_value(m_val, "cos", phi_tr)
        az_s_tr = model.azimuthal_trig_value(m_val, "sin", phi_tr) if m_val > 0 else None
        az_c_gd = model.azimuthal_trig_value(m_val, "cos", phi_gd)
        az_s_gd = model.azimuthal_trig_value(m_val, "sin", phi_gd) if m_val > 0 else None

        best_score = math.hypot(norm_cur, guard_cur) if anti_alias_guard else norm_cur
        best_choice: dict[str, Any] | None = None

        for rel_ridge in _RIDGE_LADDER:
            dx = solve_from_svd(
                u_r,
                s_vals,
                vt_mat,
                qtr,
                col_scale,
                rel_ridge=rel_ridge,
                svd_rel_cutoff=svd_cutoff,
            )
            if not np.all(np.isfinite(dx)) or not np.any(dx != 0.0):
                continue

            dwc = dx[:n_c]
            dws = dx[n_c:] if m_val > 0 else None

            # Compute training delta via memory-free O(N_mer) contraction (zero dense basis retention).
            du_tr_list: list[np.ndarray] = []
            dl_tr_list: list[np.ndarray] = []
            for pg_t in train_grid["patches"]:
                uc_t, lc_t = operator.eval_stage_value_and_lap_meridian_channel(
                    dwc, m_val, stage_spec, pg_t["pu"], geom, phys.zPunc
                )
                du_p = uc_t[:, None] * az_c_tr[None, :]
                dl_p = lc_t[:, None] * az_c_tr[None, :]
                if dws is not None and az_s_tr is not None:
                    us_t, ls_t = operator.eval_stage_value_and_lap_meridian_channel(
                        dws, m_val, stage_spec, pg_t["pu"], geom, phys.zPunc
                    )
                    du_p = du_p + us_t[:, None] * az_s_tr[None, :]
                    dl_p = dl_p + ls_t[:, None] * az_s_tr[None, :]
                du_tr_list.append(du_p)
                dl_tr_list.append(dl_p)
            bcc_t = operator.eval_stage_outer_robin_meridian_channel(
                dwc, m_val, stage_spec, train_grid["rob"], geom, loss_cfg, z_punc=phys.zPunc
            )
            dbc_tr = bcc_t[:, None] * az_c_tr[None, :]
            if dws is not None and az_s_tr is not None:
                bcs_t = operator.eval_stage_outer_robin_meridian_channel(
                    dws, m_val, stage_spec, train_grid["rob"], geom, loss_cfg, z_punc=phys.zPunc
                )
                dbc_tr = dbc_tr + bcs_t[:, None] * az_s_tr[None, :]

            # Guard delta via memory-free O(N_mer) contraction (only computed if training passes).
            du_gd_list: list[np.ndarray] | None = None
            dl_gd_list: list[np.ndarray] | None = None
            dbc_gd: np.ndarray | None = None

            ridge_accepted = False
            for alpha in _ALPHA_LADDER:
                u_try = [uc + alpha * du for uc, du in zip(u_cur, du_tr_list)]
                if max(float(np.max(np.abs(us + alpha * du))) for us, du in zip(u_stage_tr, du_tr_list)) > max_amp:
                    continue
                lap_try = [lc + alpha * dl for lc, dl in zip(lap_cur, dl_tr_list)]
                bc_try = bc_cur + alpha * dbc_tr
                st_try = evaluate_residual_state(u_try, lap_try, bc_try, train_grid, need_derivs=False)
                if not st_try["ok"] or st_try["norm"] >= norm_cur:
                    continue

                if du_gd_list is None:
                    du_gd_list = []
                    dl_gd_list = []
                    for pg_g in guard_grid["patches"]:
                        uc_g, lc_g = operator.eval_stage_value_and_lap_meridian_channel(
                            dwc, m_val, stage_spec, pg_g["pu"], geom, phys.zPunc
                        )
                        du_g = uc_g[:, None] * az_c_gd[None, :]
                        dl_g = lc_g[:, None] * az_c_gd[None, :]
                        if dws is not None and az_s_gd is not None:
                            us_g, ls_g = operator.eval_stage_value_and_lap_meridian_channel(
                                dws, m_val, stage_spec, pg_g["pu"], geom, phys.zPunc
                            )
                            du_g = du_g + us_g[:, None] * az_s_gd[None, :]
                            dl_g = dl_g + ls_g[:, None] * az_s_gd[None, :]
                        du_gd_list.append(du_g)
                        dl_gd_list.append(dl_g)
                    bcc_g = operator.eval_stage_outer_robin_meridian_channel(
                        dwc, m_val, stage_spec, guard_grid["rob"], geom, loss_cfg, z_punc=phys.zPunc
                    )
                    dbc_gd = bcc_g[:, None] * az_c_gd[None, :]
                    if dws is not None and az_s_gd is not None:
                        bcs_g = operator.eval_stage_outer_robin_meridian_channel(
                            dws, m_val, stage_spec, guard_grid["rob"], geom, loss_cfg, z_punc=phys.zPunc
                        )
                        dbc_gd = dbc_gd + bcs_g[:, None] * az_s_gd[None, :]

                assert dl_gd_list is not None and dbc_gd is not None
                ug_try = [uc + alpha * du for uc, du in zip(ug_cur, du_gd_list)]
                lapg_try = [lc + alpha * dl for lc, dl in zip(lapg_cur, dl_gd_list)]
                bcg_try = bcg_cur + alpha * dbc_gd
                stg_try = evaluate_residual_state(ug_try, lapg_try, bcg_try, guard_grid, need_derivs=False)
                if not stg_try["ok"]:
                    continue

                score = math.hypot(st_try["norm"], stg_try["norm"]) if anti_alias_guard else st_try["norm"]
                if score < best_score:
                    best_score = score
                    best_choice = {
                        "alpha": alpha,
                        "dwc": dwc,
                        "dws": dws,
                        "u_try": u_try,
                        "lap_try": lap_try,
                        "bc_try": bc_try,
                        "ug_try": ug_try,
                        "lapg_try": lapg_try,
                        "bcg_try": bcg_try,
                        "norm": st_try["norm"],
                        "guard_norm": stg_try["norm"],
                        "du_tr_list": du_tr_list,
                    }
                    ridge_accepted = True
                    break
            # Fast exit on the first (smallest) ridge candidate that achieves a valid guarded decrease.
            if ridge_accepted and best_choice is not None:
                if (not anti_alias_guard) or (
                    best_choice["guard_norm"] <= max(1.02 * guard_cur, 1.5 * best_choice["norm"])
                ):
                    break

        del u_r, s_vals, vt_mat, qtr, col_scale
        if best_choice is None:
            state_tr = evaluate_residual_state(u_cur, lap_cur, bc_cur, train_grid, need_derivs=True)
            return False

        alpha = float(best_choice["alpha"])
        c_slice = by_m[m_val]["cos"]
        assert c_slice is not None
        w_vec[c_slice[0] : c_slice[1]] += alpha * best_choice["dwc"]
        if m_val > 0 and best_choice["dws"] is not None:
            s_slice = by_m[m_val]["sin"]
            assert s_slice is not None
            w_vec[s_slice[0] : s_slice[1]] += alpha * best_choice["dws"]

        for idx in range(len(u_cur)):
            u_cur[idx] = best_choice["u_try"][idx]
            lap_cur[idx] = best_choice["lap_try"][idx]
            u_stage_tr[idx] += alpha * best_choice["du_tr_list"][idx]
            ug_cur[idx] = best_choice["ug_try"][idx]
            lapg_cur[idx] = best_choice["lapg_try"][idx]
        bc_cur[:] = best_choice["bc_try"]
        bcg_cur[:] = best_choice["bcg_try"]

        state_tr = evaluate_residual_state(u_cur, lap_cur, bc_cur, train_grid, need_derivs=True)
        state_gd = evaluate_residual_state(ug_cur, lapg_cur, bcg_cur, guard_grid, need_derivs=False)
        norm_cur = float(state_tr["norm"])
        guard_cur = float(state_gd["norm"])
        accepted_updates += 1
        return True

    even_seq = _v_cycle_order(even_ms)
    odd_seq = _v_cycle_order(odd_ms)
    inv_sqrt_nm = 1.0 / math.sqrt(float(max(len(by_m), 1)))

    for vc_idx in range(v_cycles):
        cycle_improved = False
        # Skip negligible modes on early V-cycles; polish all active modes down to 1e-5 on final cycle.
        rel_tol = (1.0e-5 if vc_idx == v_cycles - 1 else 5.0e-3) * inv_sqrt_nm
        for m_val in even_seq:
            if _solve_mode(m_val, rel_rhs_tol=rel_tol):
                cycle_improved = True
        if odd_seq:
            odd_norm = math.sqrt(sum(_projected_mode_rhs_norm(m_val, state_tr) ** 2 for m_val in odd_ms))
            if odd_norm > rel_tol * max(norm_cur, 1.0e-30):
                for m_val in odd_seq:
                    if _solve_mode(m_val, rel_rhs_tol=rel_tol):
                        cycle_improved = True
        if not cycle_improved:
            break

    odd_norm_before_polish = (
        math.sqrt(sum(_projected_mode_rhs_norm(m_val, state_tr) ** 2 for m_val in odd_ms))
        if odd_ms
        else 0.0
    )
    # Only run optional even-only polish sweeps after verifying odd modes are converged/subdominant.
    if even_polish > 0 and odd_norm_before_polish <= 0.25 * max(norm_cur, 1.0e-30):
        polish_tol = 1.0e-5 * inv_sqrt_nm
        for _ep in range(even_polish):
            improved = False
            for m_val in even_seq:
                if _solve_mode(m_val, rel_rhs_tol=polish_tol):
                    improved = True
            if not improved:
                break

    gc.collect()
    entry = {"spec": checkpoint._serialize_stage_descriptor(stage_spec), "W": w_vec}
    diag = {
        "stage_index": int(stage_index),
        "n_params": int(n_params),
        "train_norm_start": float(norm_start),
        "train_norm_end": float(norm_cur),
        "guard_norm_start": float(guard_start),
        "guard_norm_end": float(guard_cur),
        "odd_mode_norm_before_polish": float(odd_norm_before_polish),
        "accepted_updates": int(accepted_updates),
        "min_psi_train": float(state_tr["min_psi"]),
        "min_psi_guard": float(state_gd["min_psi"]),
        "elapsed_s": float(perf_counter() - t_start),
        "peak_rss_mib": float(peak_rss_mib()),
    }
    return entry, diag


def audit_solution(
    params: Mapping[str, Any],
    run: config.RunConfig,
    *,
    previous_params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Independent blind self-certification on the frozen third (1/3-offset) audit grid."""

    t0 = perf_counter()
    col = run.collocation
    geom = run.geometry
    phys = run.physics
    loss_cfg = run.loss

    audit_grid = get_grid_system(
        col.audit_ball_Nxx0,
        col.audit_ball_Nxx1,
        col.audit_ext_Nxx0,
        col.audit_ext_Nxx1,
        col.audit_Nxx2,
        geom,
        phys,
        loss_cfg,
        kind="audit",
    )
    u_list, lap_list, bc_3d = evaluate_fields_on_grid(
        params["stages"], audit_grid, geom, loss_cfg, phys.zPunc
    )
    state = evaluate_residual_state(u_list, lap_list, bc_3d, audit_grid, need_derivs=False)
    if not state["ok"]:
        raise RuntimeError("audit evaluation encountered non-positive psi or non-finite residual")

    # Regional breakdown (weighted L2 integral & pointwise max|R_H|).
    regions: dict[str, dict[str, float]] = {}
    region_sq: dict[str, float] = {
        "core_0": 0.0,
        "annulus_0": 0.0,
        "core_1": 0.0,
        "annulus_1": 0.0,
        "r_lt_15": 0.0,
        "r_lt_50": 0.0,
        "full": 0.0,
    }
    region_max_rh: dict[str, float] = {k: 0.0 for k in region_sq}
    region_max_jrh: dict[str, float] = {k: 0.0 for k in region_sq}
    region_count: dict[str, int] = {k: 0 for k in region_sq}
    patch_summary: dict[str, dict[str, float]] = {}

    for pg, res in zip(audit_grid["patches"], state["res_list"]):
        pu = pg["pu"]
        rw = pg["row_weight_on_rh"][:, None]
        wres = rw * res
        jrh = pg["J"][:, None] * res
        abs_res = np.abs(res)
        abs_jrh = np.abs(jrh)
        patch_summary[pg["patch"]] = {
            "weighted_l2": float(math.sqrt(float(np.sum(wres * wres)))),
            "weighted_rms": float(math.sqrt(float(np.mean(wres * wres)))),
            "max_abs_rh": float(np.max(abs_res)),
            "max_abs_jrh": float(np.max(abs_jrh)),
        }
        r0 = pu["r_0"]
        r1 = pu["r_1"]
        re = pu["r_ext"]
        masks = {
            "core_0": r0 <= geom.R1_0,
            "annulus_0": (r0 > geom.R1_0) & (r0 < geom.R2_0),
            "core_1": r1 <= geom.R1_1,
            "annulus_1": (r1 > geom.R1_1) & (r1 < geom.R2_1),
            "r_lt_15": re < 15.0,
            "r_lt_50": re < 50.0,
            "full": np.ones(re.size, dtype=bool),
        }
        for name, mask in masks.items():
            if not np.any(mask):
                continue
            region_sq[name] += float(np.sum(wres[mask] ** 2))
            region_max_rh[name] = max(region_max_rh[name], float(np.max(abs_res[mask])))
            region_max_jrh[name] = max(region_max_jrh[name], float(np.max(abs_jrh[mask])))
            region_count[name] += int(np.sum(mask)) * int(audit_grid["phi_1d"].size)

    for name in region_sq:
        cnt = max(region_count[name], 1)
        regions[name] = {
            "weighted_l2": float(math.sqrt(region_sq[name])),
            "weighted_rms": float(math.sqrt(region_sq[name] / float(cnt))),
            "max_abs_rh": float(region_max_rh[name]),
            "max_abs_jrh": float(region_max_jrh[name]),
            "sample_count": int(region_count[name]),
        }

    self_conv: dict[str, float] | None = None
    if previous_params is not None and len(previous_params.get("stages", ())) > 0:
        u_prev, _, _ = evaluate_fields_on_grid(
            previous_params["stages"], audit_grid, geom, loss_cfg, phys.zPunc
        )
        num_15 = 0.0
        den_15 = 0.0
        num_full = 0.0
        den_full = 0.0
        for pg, u_now, u_old in zip(audit_grid["patches"], u_list, u_prev):
            vol = (pg["p_coverage"] * pg["J"] * pg["dxi"])[:, None]
            diff2 = (u_now - u_old) ** 2
            ref2 = u_now * u_now
            num_full += float(np.sum(vol * diff2))
            den_full += float(np.sum(vol * ref2))
            m15 = pg["pu"]["r_ext"] < 15.0
            if np.any(m15):
                num_15 += float(np.sum(vol[m15] * diff2[m15]))
                den_15 += float(np.sum(vol[m15] * ref2[m15]))
        self_conv = {
            "rel_l2_r_lt_15": float(math.sqrt(num_15 / max(den_15, 1.0e-300))),
            "rel_l2_full": float(math.sqrt(num_full / max(den_full, 1.0e-300))),
        }

    return {
        "audit_total_weighted_l2": float(state["norm"]),
        "audit_outer_robin_weighted_l2": float(state["bc_norm"]),
        "audit_outer_robin_max_abs": float(np.max(np.abs(bc_3d))),
        "min_psi_audit": float(state["min_psi"]),
        "patches": patch_summary,
        "regions": regions,
        "self_convergence_vs_prev_stage": self_conv,
        "audit_elapsed_s": float(perf_counter() - t0),
        "peak_rss_mib": float(peak_rss_mib()),
    }


def train_multistage(
    run: config.RunConfig,
    output_dir: str | Path,
    *,
    resume_checkpoint: str | Path | None = None,
) -> dict[str, Any]:
    """Run all configured (or remaining resumed) multi-stage refinements and blind audit."""

    t_total_start = perf_counter()
    out_path = Path(output_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    parent_sha256: str | None = None
    accepted_stages: list[dict[str, Any]] = []
    stage_diagnostics: list[dict[str, Any]] = []

    if resume_checkpoint is not None:
        loaded_params, loaded_meta, parent_sha256 = checkpoint.load_for_run(
            run, resume_checkpoint
        )
        accepted_stages = list(loaded_params["stages"])
        prev_diags = loaded_meta.get("diagnostics", {}).get("stages", [])
        if isinstance(prev_diags, list):
            stage_diagnostics = list(prev_diags)

    start_idx = len(accepted_stages)
    prev_params_for_conv = (
        {"kind": "multipatch", "stages": list(accepted_stages)} if accepted_stages else None
    )

    for idx in range(start_idx, len(run.architecture.stages)):
        clear_caches()
        gc.collect()
        st_spec = run.architecture.stages[idx].to_dict()
        prev_params_for_conv = (
            {"kind": "multipatch", "stages": list(accepted_stages)} if accepted_stages else None
        )
        st_entry, st_diag = fit_single_stage(
            stage_index=idx,
            base_stages=accepted_stages,
            stage_spec=st_spec,
            run=run,
        )
        accepted_stages.append(st_entry)
        st_diag["cumulative_elapsed_s"] = float(perf_counter() - t_total_start)
        stage_diagnostics.append(st_diag)

        if run.training.save_stage_checkpoints:
            stage_params = {"kind": "multipatch", "stages": list(accepted_stages)}
            stage_meta = checkpoint.build_metadata(
                run,
                stage=f"stage_{idx + 1:02d}",
                step=idx + 1,
                parent_sha256=parent_sha256,
                accepted_stages=[s["spec"] for s in accepted_stages],
                diagnostics={"stages": stage_diagnostics},
            )
            checkpoint.save(
                out_path / f"checkpoint_stage_{idx + 1:02d}.npz", stage_params, stage_meta
            )

    clear_caches()
    gc.collect()
    final_params = {"kind": "multipatch", "stages": accepted_stages}
    audit = audit_solution(final_params, run, previous_params=prev_params_for_conv)
    total_elapsed = float(perf_counter() - t_total_start)
    diagnostics = {
        "stages": stage_diagnostics,
        "audit": audit,
        "total_elapsed_s": total_elapsed,
        "peak_rss_mib": float(peak_rss_mib()),
    }
    final_meta = checkpoint.build_metadata(
        run,
        stage="final",
        step=len(accepted_stages),
        parent_sha256=parent_sha256,
        accepted_stages=[s["spec"] for s in accepted_stages],
        diagnostics=diagnostics,
    )
    final_ckpt_path = out_path / "checkpoint_final.npz"
    final_sha = checkpoint.save(final_ckpt_path, final_params, final_meta)

    return {
        "checkpoint_path": final_ckpt_path,
        "checkpoint_sha256": final_sha,
        "params": final_params,
        "metadata": final_meta,
        "diagnostics": diagnostics,
    }
