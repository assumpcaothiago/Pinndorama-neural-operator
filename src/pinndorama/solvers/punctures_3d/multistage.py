"""Multi-stage sequential 3D SinhSymTP PINN engine with azimuthal-Fourier VarPro.

Trains a sequence of frozen additive 3D neural stages directly from the governing
divergence-form Hamiltonian constraint ``J R_H = 0`` and scaled outer Robin falloff
``(1 + r)(r u_r + u) = 0`` while satisfying all five ``SinhSymTP`` coordinate
identifications (focal-segment reflection ``xx0 -> -xx0``, polar-axis reflections
across ``xx1 = 0, pi``, and C-infinity periodicity at ``xx2 = +-pi``) identically to
machine zero. No external reference solution is ever used during training.
"""

from __future__ import annotations

import math
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ..._ssbroyden import load_ssbroyden_api
from . import axisymmetric_readout, checkpoint, config, coordinates, model, operator

_STAGE_KERNEL_CACHE: dict[tuple[Any, ...], tuple[Any, ...]] = {}
_RIDGE_LADDER = (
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


def init_stage_trunk(stage_spec: Mapping[str, Any], seed: int) -> np.ndarray:
    """Initialize flat float64 trunk parameters ``theta`` for one 3D stage."""

    rng = np.random.default_rng(int(seed))
    arch = str(stage_spec["arch"])
    omega = float(stage_spec["omega"])
    core_max = float(stage_spec["core_max"])

    if arch == "azimuthal_fourier_rf_tanh":
        n_core = int(stage_spec["n_core"])
        n_outer = int(stage_spec["n_outer"])
        radial_basis = str(stage_spec.get("radial_basis", "overlap"))

        nc1 = max(1, int(round(0.60 * n_core)))
        nc2 = n_core - nc1
        if radial_basis == "overlap":
            c_c1 = np.linspace(0.0, core_max, nc1) + rng.uniform(-0.001, 0.001, nc1)
            dc1 = core_max / float(max(nc1 - 1, 1))
            s_c1 = np.minimum(
                omega * np.linspace(0.55, 1.0, nc1),
                1.35 / max(dc1, 1.0e-4),
            ) * (1.0 + rng.uniform(-0.03, 0.03, nc1))
            w_parts = [s_c1]
            c_parts = [c_c1]
            if nc2 > 0:
                hi2 = max(0.18, 2.4 * core_max)
                c_c2 = np.linspace(0.0, hi2, nc2) + rng.uniform(-0.002, 0.002, nc2)
                dc2 = hi2 / float(max(nc2 - 1, 1))
                s_c2 = np.minimum(
                    (0.45 * omega) * np.linspace(0.45, 1.0, nc2),
                    1.35 / max(dc2, 1.0e-4),
                ) * (1.0 + rng.uniform(-0.03, 0.03, nc2))
                w_parts.append(s_c2)
                c_parts.append(c_c2)
            if n_outer > 0:
                no1 = n_outer // 2
                no2 = n_outer - no1
                if no1 > 0:
                    c_o1 = np.linspace(0.04, 0.38, no1) + rng.uniform(
                        -0.003, 0.003, no1
                    )
                    dco1 = 0.34 / float(max(no1 - 1, 1))
                    s_o1 = np.minimum(
                        max(10.0, 0.30 * omega) * np.linspace(0.55, 1.0, no1),
                        1.35 / max(dco1, 1.0e-4),
                    ) * (1.0 + rng.uniform(-0.03, 0.03, no1))
                    w_parts.append(s_o1)
                    c_parts.append(c_o1)
                if no2 > 0:
                    c_o2 = np.linspace(0.08, 0.76, no2) + rng.uniform(
                        -0.006, 0.006, no2
                    )
                    dco2 = 0.68 / float(max(no2 - 1, 1))
                    s_o2 = np.minimum(
                        max(6.0, 0.14 * omega) * np.linspace(0.55, 1.0, no2),
                        1.30 / max(dco2, 1.0e-4),
                    ) * (1.0 + rng.uniform(-0.03, 0.03, no2))
                    w_parts.append(s_o2)
                    c_parts.append(c_o2)
        else:
            c_c1 = np.linspace(0.0, core_max, nc1) + rng.uniform(-0.001, 0.001, nc1)
            s_c1 = (
                omega
                * np.linspace(0.55, 1.0, nc1)
                * (1.0 + rng.uniform(-0.03, 0.03, nc1))
            )
            w_parts = [s_c1]
            c_parts = [c_c1]
            if nc2 > 0:
                c_c2 = np.linspace(0.0, max(0.16, 2.2 * core_max), nc2) + rng.uniform(
                    -0.002, 0.002, nc2
                )
                s_c2 = (
                    (0.45 * omega)
                    * np.linspace(0.45, 1.0, nc2)
                    * (1.0 + rng.uniform(-0.03, 0.03, nc2))
                )
                w_parts.append(s_c2)
                c_parts.append(c_c2)
            if n_outer > 0:
                no1 = n_outer // 2
                no2 = n_outer - no1
                if no1 > 0:
                    c_o1 = np.linspace(0.04, 0.36, no1) + rng.uniform(
                        -0.003, 0.003, no1
                    )
                    s_o1 = (
                        max(10.0, 0.30 * omega)
                        * np.linspace(0.50, 1.0, no1)
                        * (1.0 + rng.uniform(-0.03, 0.03, no1))
                    )
                    w_parts.append(s_o1)
                    c_parts.append(c_o1)
                if no2 > 0:
                    c_o2 = np.linspace(0.08, 0.68, no2) + rng.uniform(
                        -0.008, 0.008, no2
                    )
                    s_o2 = (
                        max(6.0, 0.14 * omega)
                        * np.linspace(0.50, 1.0, no2)
                        * (1.0 + rng.uniform(-0.03, 0.03, no2))
                    )
                    w_parts.append(s_o2)
                    c_parts.append(c_o2)

        w_full = np.concatenate(w_parts)
        c_full = np.concatenate(c_parts)
        b_full = -w_full * c_full
        return np.concatenate((w_full, b_full)).astype(np.float64, copy=False)

    if arch == "rf_tanh_3d":
        width = int(stage_spec["width"])
        omega_ang = float(stage_spec["omega_ang"])
        n_p0 = int(round(0.38 * width))
        n_p1 = int(round(0.38 * width))
        n_gl = width - n_p0 - n_p1
        c0_parts: list[np.ndarray] = []
        cmu_parts: list[np.ndarray] = []
        w0_parts: list[np.ndarray] = []
        w1_parts: list[np.ndarray] = []
        if n_p0 > 0:
            d_mu0 = np.exp(rng.uniform(math.log(0.002), math.log(0.45), n_p0))
            c0_parts.append(rng.uniform(0.0, core_max, n_p0))
            cmu_parts.append(1.0 - d_mu0)
            w0_parts.append(omega * rng.uniform(0.6, 1.4, n_p0))
            w1_parts.append(
                omega_ang / np.sqrt(d_mu0 + 0.005) * rng.uniform(0.7, 1.4, n_p0)
            )
        if n_p1 > 0:
            d_mu1 = np.exp(rng.uniform(math.log(0.002), math.log(0.45), n_p1))
            c0_parts.append(rng.uniform(0.0, core_max, n_p1))
            cmu_parts.append(-1.0 + d_mu1)
            w0_parts.append(omega * rng.uniform(0.6, 1.4, n_p1))
            w1_parts.append(
                omega_ang / np.sqrt(d_mu1 + 0.005) * rng.uniform(0.7, 1.4, n_p1)
            )
        if n_gl > 0:
            c0_parts.append(
                rng.uniform(0.0, min(0.65, max(0.30, 3.0 * core_max)), n_gl)
            )
            cmu_parts.append(rng.uniform(-1.0, 1.0, n_gl))
            w0_parts.append(0.35 * omega * rng.uniform(0.4, 1.4, n_gl))
            w1_parts.append(omega_ang * rng.uniform(0.5, 2.0, n_gl))
        c0 = np.concatenate(c0_parts)
        cmu = np.concatenate(cmu_parts)
        w0 = np.concatenate(w0_parts) * rng.choice([-1.0, 1.0], width)
        w1 = np.concatenate(w1_parts) * rng.choice([-1.0, 1.0], width)
        b = -(w0 * c0 + w1 * cmu)
        return np.concatenate((w0, w1, b)).astype(np.float64, copy=False)

    raise ValueError(f"unsupported 3D stage architecture: {arch!r}")


def _cell_centers_1d(lo: float, hi: float, count: int) -> np.ndarray:
    spacing = (hi - lo) / float(count)
    return (lo + (np.arange(count, dtype=np.float64) + 0.5) * spacing).astype(
        np.float64, copy=False
    )


def _midpoint_1d(centers: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Return a disjoint midpoint grid of identical length for anti-aliasing checks."""

    count = int(centers.size)
    spacing = (hi - lo) / float(count)
    shift = 0.5 * spacing * np.where(np.arange(count) < count - 1, 1.0, -1.0)
    return np.clip(centers + shift, lo + 1.0e-8, hi - 1.0e-8).astype(
        np.float64, copy=False
    )


def _midpoint_periodic_1d(centers: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Return a half-cell shifted periodic azimuthal grid on ``[lo, hi)``."""

    count = int(centers.size)
    period = hi - lo
    spacing = period / float(count)
    shifted = lo + np.mod(centers - lo + 0.5 * spacing, period)
    return shifted.astype(np.float64, copy=False)


def _sample_meridian_cells(mass, count, rng):
    """Stratify both quantiles, then sample the radial marginal and conditional polar CDF."""
    if not count:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    radial_quantiles = (rng.permutation(count) + rng.random(count)) / count
    polar_quantiles = (rng.permutation(count) + rng.random(count)) / count
    polar_cdf = np.cumsum(mass, axis=1)
    radial_cdf = np.cumsum(polar_cdf[:, -1])
    ii = np.searchsorted(radial_cdf / radial_cdf[-1], radial_quantiles, side="right")
    jj = np.array([
        np.searchsorted(polar_cdf[i] / polar_cdf[i, -1], q, side="right")
        for i, q in zip(ii, polar_quantiles)
    ])
    return ii, jj


def _feature_placement_pilot(run, stage_spec, base_stages):
    from .defect_pilot import estimate_correction

    col = run.collocation
    factor = stage_spec.get("placement_pilot_refinement", 1)
    dims = (col.spectrum_Nxx0 * factor, col.spectrum_Nxx1 * factor, col.spectrum_Nxx2)
    start = perf_counter()
    pilot = estimate_correction(run, base_stages, grid_shape=dims)
    return pilot, perf_counter() - start


def _place_axisymmetric_features(theta, stage_spec, run, base_stages, seed, *, pilot_result=None):
    """Place existing parity-paired ridges at native meridian cells, changing only their biases."""
    col = run.collocation
    dims = (col.spectrum_Nxx0, col.spectrum_Nxx1, col.spectrum_Nxx2)
    mode = stage_spec["feature_placement"]
    radius = stage_spec["placement_radius"]
    x0 = _cell_centers_1d(col.xx0_min, col.xx0_max, dims[0])
    x1 = _cell_centers_1d(col.xx1_min, col.xx1_max, dims[1])
    r = coordinates.spherical_radius_from_xx(x0[:, None], x1[None, :], run.geometry)
    uniform = np.ones(dims[:2], dtype=np.float64)
    mass = uniform
    info = {"mode": mode, "spectrum_grid": list(dims)}
    if mode == "defect":
        if pilot_result is None:
            pilot_result = _feature_placement_pilot(run, stage_spec, base_stages)
        pilot, elapsed = pilot_result
        _, _, correction, volume, pilot_r = pilot
        factor = stage_spec.get("placement_pilot_refinement", 1)
        pilot_dims = (dims[0] * factor, dims[1] * factor, dims[2])
        mass = np.where(pilot_r < radius, correction**2 * volume, 0.0)
        if mass.shape != pilot_dims[:2] or not np.all(np.isfinite(mass)) or np.any(mass < 0):
            raise ValueError("invalid predicted field-error contribution on placement grid")
        if factor > 1:
            mass = mass.reshape(dims[0], factor, dims[1], factor).sum(axis=(1, 3))
            info["pilot_grid"] = list(pilot_dims)
        total = float(np.sum(mass))
        info["estimated_inner_squared_error_integral"] = total
        info["pilot_seconds"] = elapsed
        if total > 0:
            info["effective_indicator_cells"] = float(1.0 / np.sum((mass / total) ** 2))
        else:
            mass = uniform

    width = stage_spec["width"]
    rng = np.random.default_rng(seed)
    n_global = math.ceil(width * stage_spec["placement_uniform_fraction"])
    global_i, global_j = _sample_meridian_cells(uniform, n_global, rng)
    extra_i, extra_j = _sample_meridian_cells(mass, width - n_global, rng)
    # Match both the globally reserved neurons and their original slopes between arms.
    order = rng.permutation(width)
    ii = np.concatenate((global_i, extra_i))[order]
    jj = np.concatenate((global_j, extra_j))[order]
    w0, w1, _ = np.split(theta, 3)
    biases = -(w0 * x0[ii] + w1 * np.cos(x1[jj]))
    info["global_coverage_neurons"] = n_global
    info["unique_center_cells"] = int(np.unique(ii * dims[1] + jj).size)
    info["centers_inside_radius"] = int(np.count_nonzero(r[ii, jj] < radius))
    return np.concatenate((w0, w1, biases)), info


def _interior_row_weights_2d(
    sin1: np.ndarray,
    tanh0: np.ndarray,
    *,
    n_phi: int,
    interior_weight: float,
    residual_weighting: str,
    xp=np,
) -> np.ndarray:
    """Return 2D meridian residual row weights normalized by total 3D sample count."""

    scale = math.sqrt(float(interior_weight) / float(sin1.size * int(n_phi)))
    if residual_weighting == "unweighted":
        return xp.full_like(sin1, scale, dtype=np.float64)
    if residual_weighting == "sqrt_axis_balanced":
        return (scale / xp.sqrt(xp.maximum(sin1, 1.0e-6))).astype(
            np.float64, copy=False
        )
    if residual_weighting == "cylindrical_axis_balanced":
        denom = xp.sqrt(xp.maximum(tanh0, 1.0e-4) * xp.maximum(sin1, 1.0e-6))
        return (scale / denom).astype(np.float64, copy=False)
    if residual_weighting == "axis_balanced":
        return (scale / xp.maximum(sin1, 1.0e-6)).astype(np.float64, copy=False)
    raise ValueError(f"unknown residual_weighting: {residual_weighting!r}")


def _outer_robin_weights_1d(
    n_xx1: int, n_phi: int, *, outer_robin_weight: float
) -> np.ndarray:
    return np.full(
        (int(n_xx1),),
        math.sqrt(float(outer_robin_weight) / float(int(n_xx1) * int(n_phi))),
        dtype=np.float64,
    )


def _precompute_3d_grid_system(
    xx0_1d: np.ndarray,
    xx1_1d: np.ndarray,
    xx2_1d: np.ndarray,
    *,
    xx0_max: float,
    geometry: config.Geometry,
    physics: config.Physics,
    loss_cfg: config.MultistageLoss,
    xp=np,
) -> dict[str, Any]:
    g0, g1 = np.meshgrid(xx0_1d, xx1_1d, indexing="ij")
    xx0_flat = g0.reshape(-1)
    xx1_flat = g1.reshape(-1)
    out_xx0 = np.full_like(xx1_1d, float(xx0_max), dtype=np.float64)
    out_xx1 = xx1_1d.astype(np.float64, copy=False)

    pde = operator.precompute_2d_meridian_coefficients(
        xx0_flat, xx1_flat, geometry, physics, compute_source=True, xp=xp
    )
    rob = operator.precompute_outer_robin_2d_coefficients(
        out_xx0, out_xx1, geometry, xp=xp
    )
    src_3d = operator.evaluate_source_coeff_on_phi_grid(
        pde["src_modes"], xx2_1d, xp=xp
    )
    w_int_2d = _interior_row_weights_2d(
        pde["sin1"],
        pde["tanh0"],
        n_phi=xx2_1d.size,
        interior_weight=loss_cfg.interior_weight,
        residual_weighting=loss_cfg.residual_weighting,
        xp=xp,
    )
    w_bc_1d = _outer_robin_weights_1d(
        out_xx1.size, xx2_1d.size, outer_robin_weight=loss_cfg.outer_robin_weight
    )
    return {
        "xx0_1d": xx0_1d,
        "xx1_1d": xx1_1d,
        "xx2_1d": xx2_1d,
        "xx0_max": float(xx0_max),
        "pde": pde,
        "rob": rob,
        "src_3d": src_3d,
        "w_int_2d": w_int_2d,
        "w_bc_1d": w_bc_1d,
    }


def _eval_single_mode_1d(
    w_ch_scaled: np.ndarray,
    m: int,
    kf_m: int,
    km_m: int,
    n_rf: int,
    n_rc: int,
    rf_cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    cf_cache: tuple[np.ndarray, np.ndarray, np.ndarray],
    pde: Mapping[str, Any],
    rob: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Separable contraction of one azimuthal channel ``(m, trig)`` on a 2D meridian."""

    rf0, rf1, rf2, rfo0_v, rfo1_v = rf_cache
    cf0, cf1, cf2 = cf_cache
    split = (kf_m + 1) * n_rf
    wf = w_ch_scaled[:split].reshape(kf_m + 1, n_rf)
    wr0 = wf @ rf0[:n_rf]
    wr1 = wf @ rf1[:n_rf]
    wr2 = wf @ rf2[:n_rf]
    c0_f = cf0[: kf_m + 1]
    c1_f = cf1[: kf_m + 1]
    c2_f = cf2[: kf_m + 1]

    f_2d = (wr0.T @ c0_f).reshape(-1)
    f0_2d = (wr1.T @ c0_f).reshape(-1)
    f00_2d = (wr2.T @ c0_f).reshape(-1)
    f1_2d = (wr0.T @ c1_f).reshape(-1)
    f11_2d = (wr0.T @ c2_f).reshape(-1)

    wro0 = wf @ rfo0_v[:n_rf]
    wro1 = wf @ rfo1_v[:n_rf]
    fo_1d = c0_f.T @ wro0
    fo0_1d = c0_f.T @ wro1
    fo1_1d = c1_f.T @ wro0

    if km_m > kf_m:
        wc = w_ch_scaled[split:].reshape(km_m - kf_m, n_rc)
        wrc0 = wc @ rf0[:n_rc]
        wrc1 = wc @ rf1[:n_rc]
        wrc2 = wc @ rf2[:n_rc]
        c0_c = cf0[kf_m + 1 : km_m + 1]
        c1_c = cf1[kf_m + 1 : km_m + 1]
        c2_c = cf2[kf_m + 1 : km_m + 1]

        f_2d = f_2d + (wrc0.T @ c0_c).reshape(-1)
        f0_2d = f0_2d + (wrc1.T @ c0_c).reshape(-1)
        f00_2d = f00_2d + (wrc2.T @ c0_c).reshape(-1)
        f1_2d = f1_2d + (wrc0.T @ c1_c).reshape(-1)
        f11_2d = f11_2d + (wrc0.T @ c2_c).reshape(-1)

        wrco0 = wc @ rfo0_v[:n_rc]
        wrco1 = wc @ rfo1_v[:n_rc]
        fo_1d = fo_1d + c0_c.T @ wrco0
        fo0_1d = fo0_1d + c0_c.T @ wrco1
        fo1_1d = fo1_1d + c1_c.T @ wrco0

    f_m, lin_m = operator.apply_azimuthal_mode_operator(
        m, f_2d, f0_2d, f00_2d, f1_2d, f11_2d, pde, xp=np
    )
    bc_m = operator.apply_azimuthal_mode_outer_robin(
        m, fo_1d, fo0_1d, fo1_1d, rob, xp=np
    )
    return f_m * pde["inv_s"], lin_m, bc_m


def _eval_azimuthal_stage_on_tensor_grid(
    w_vec: np.ndarray,
    theta: np.ndarray,
    stage_spec: Mapping[str, Any],
    grid: Mapping[str, Any],
    *,
    eps: float,
    rf_cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    | None = None,
    cf_cache: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    phi_trig_cache: tuple[dict[int, np.ndarray], dict[int, np.ndarray]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Memory-free separable contraction of one ``azimuthal_fourier_rf_tanh`` stage.

    Returns ``(u_delta (N01, N2), lin_delta (N01, N2), bc_delta (N1, N2))``.
    """

    pde = grid["pde"]
    rob = grid["rob"]
    x0_1d = grid["xx0_1d"]
    x1_1d = grid["xx1_1d"]
    x2_1d = grid["xx2_1d"]
    n01 = pde["xx0"].size
    n1 = x1_1d.size
    n2 = x2_1d.size

    n_core = int(stage_spec["n_core"])
    n_outer = int(stage_spec["n_outer"])
    k_max = int(stage_spec["k_max"])
    m_phi_max = int(stage_spec["m_phi_max"])
    n_rad = n_core + n_outer

    if rf_cache is None:
        w_rad = theta[:n_rad]
        b_rad = theta[n_rad : 2 * n_rad]
        rf0, rf1, rf2 = model._radial_even_basis_and_jets(x0_1d, w_rad, b_rad, xp=np)
        rfo0, rfo1, _ = model._radial_even_basis_and_jets(
            np.asarray([grid["xx0_max"]], dtype=np.float64), w_rad, b_rad, xp=np
        )
        rfo0_v, rfo1_v = rfo0[:, 0], rfo1[:, 0]
    else:
        rf0, rf1, rf2, rfo0_v, rfo1_v = rf_cache

    if cf_cache is None:
        ks = np.arange(0, k_max + 1, dtype=np.float64)[:, None]
        kx1 = ks * x1_1d[None, :]
        cf0 = np.cos(kx1)
        cf1 = -ks * np.sin(kx1)
        cf2 = -(ks * ks) * cf0
    else:
        cf0, cf1, cf2 = cf_cache

    if phi_trig_cache is None:
        cos_phi = {m: np.cos(float(m) * x2_1d) for m in range(1, m_phi_max + 1)}
        sin_phi = {m: np.sin(float(m) * x2_1d) for m in range(1, m_phi_max + 1)}
    else:
        cos_phi, sin_phi = phi_trig_cache

    u_tot = np.zeros((n01, n2), dtype=np.float64)
    lin_tot = np.zeros((n01, n2), dtype=np.float64)
    bc_tot = np.zeros((n1, n2), dtype=np.float64)

    ew = float(eps) * w_vec
    inv_s = pde["inv_s"]
    for m, trig, kf_m, km_m, n_rf, n_rc, start, stop in model.stage_channel_slices(
        stage_spec
    ):
        w_ch = ew[start:stop]
        if not np.any(w_ch != 0.0):
            continue
        split = (kf_m + 1) * n_rf
        wf = w_ch[:split].reshape(kf_m + 1, n_rf)
        wr0 = wf @ rf0[:n_rf]
        wr1 = wf @ rf1[:n_rf]
        wr2 = wf @ rf2[:n_rf]
        c0_f = cf0[: kf_m + 1]
        c1_f = cf1[: kf_m + 1]
        c2_f = cf2[: kf_m + 1]

        f_2d = (wr0.T @ c0_f).reshape(-1)
        f0_2d = (wr1.T @ c0_f).reshape(-1)
        f00_2d = (wr2.T @ c0_f).reshape(-1)
        f1_2d = (wr0.T @ c1_f).reshape(-1)
        f11_2d = (wr0.T @ c2_f).reshape(-1)

        wro0 = wf @ rfo0_v[:n_rf]
        wro1 = wf @ rfo1_v[:n_rf]
        fo_1d = c0_f.T @ wro0
        fo0_1d = c0_f.T @ wro1
        fo1_1d = c1_f.T @ wro0

        if km_m > kf_m:
            wc = w_ch[split:].reshape(km_m - kf_m, n_rc)
            wrc0 = wc @ rf0[:n_rc]
            wrc1 = wc @ rf1[:n_rc]
            wrc2 = wc @ rf2[:n_rc]
            c0_c = cf0[kf_m + 1 : km_m + 1]
            c1_c = cf1[kf_m + 1 : km_m + 1]
            c2_c = cf2[kf_m + 1 : km_m + 1]

            f_2d = f_2d + (wrc0.T @ c0_c).reshape(-1)
            f0_2d = f0_2d + (wrc1.T @ c0_c).reshape(-1)
            f00_2d = f00_2d + (wrc2.T @ c0_c).reshape(-1)
            f1_2d = f1_2d + (wrc0.T @ c1_c).reshape(-1)
            f11_2d = f11_2d + (wrc0.T @ c2_c).reshape(-1)

            wrco0 = wc @ rfo0_v[:n_rc]
            wrco1 = wc @ rfo1_v[:n_rc]
            fo_1d = fo_1d + c0_c.T @ wrco0
            fo0_1d = fo0_1d + c0_c.T @ wrco1
            fo1_1d = fo1_1d + c1_c.T @ wrco0

        f_m, lin_m = operator.apply_azimuthal_mode_operator(
            m, f_2d, f0_2d, f00_2d, f1_2d, f11_2d, pde, xp=np
        )
        u_m = f_m * inv_s
        bc_m = operator.apply_azimuthal_mode_outer_robin(
            m, fo_1d, fo0_1d, fo1_1d, rob, xp=np
        )

        if m == 0:
            u_tot += u_m[:, None]
            lin_tot += lin_m[:, None]
            bc_tot += bc_m[:, None]
        else:
            az = cos_phi[m] if trig == "cos" else sin_phi[m]
            u_tot += u_m[:, None] * az[None, :]
            lin_tot += lin_m[:, None] * az[None, :]
            bc_tot += bc_m[:, None] * az[None, :]

    return u_tot, lin_tot, bc_tot


def _eval_rf3d_stage_on_tensor_grid(
    w_vec: np.ndarray,
    theta: np.ndarray,
    stage_spec: Mapping[str, Any],
    grid: Mapping[str, Any],
    *,
    eps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate one ``rf_tanh_3d`` stage on a 3D tensor grid without aliasing."""

    pde = grid["pde"]
    rob = grid["rob"]
    x2_1d = grid["xx2_1d"]
    n01 = pde["xx0"].size
    n1 = rob["xx1"].size
    n2 = x2_1d.size
    ew = float(eps) * w_vec

    u_tot = np.empty((n01, n2), dtype=np.float64)
    lin_tot = np.empty((n01, n2), dtype=np.float64)
    bc_tot = np.empty((n1, n2), dtype=np.float64)
    inv_s = pde["inv_s"]

    for j, phi_val in enumerate(x2_1d):
        f_b, lin_b = model.eval_rf3d_basis_pde_and_robin(
            pde["xx0"],
            pde["xx1"],
            np.full(n01, float(phi_val), dtype=np.float64),
            theta,
            stage_spec,
            pde,
            is_robin=False,
            xp=np,
        )
        u_tot[:, j] = (ew @ f_b) * inv_s
        lin_tot[:, j] = ew @ lin_b

        _fo_b, bc_b = model.eval_rf3d_basis_pde_and_robin(
            rob["xx0"],
            rob["xx1"],
            np.full(n1, float(phi_val), dtype=np.float64),
            theta,
            stage_spec,
            rob,
            is_robin=True,
            xp=np,
        )
        bc_tot[:, j] = ew @ bc_b

    return u_tot, lin_tot, bc_tot


def _base_state_for_grid(
    base_stages: Sequence[Mapping[str, Any]], grid: Mapping[str, Any]
) -> dict[str, np.ndarray]:
    """Accumulate ``(u_base, lin_base, bc_base)`` over all frozen stages."""

    n01 = grid["pde"]["xx0"].size
    n1 = grid["rob"]["xx1"].size
    n2 = grid["xx2_1d"].size
    u_base = np.zeros((n01, n2), dtype=np.float64)
    lin_base = np.zeros((n01, n2), dtype=np.float64)
    bc_base = np.zeros((n1, n2), dtype=np.float64)

    for stage in base_stages:
        arch = str(stage["arch"])
        w_vec = np.asarray(stage["W"], dtype=np.float64)
        theta = np.asarray(stage["theta"], dtype=np.float64)
        eps_s = float(stage["eps"])
        if arch == "azimuthal_fourier_rf_tanh":
            du, dlin, dbc = _eval_azimuthal_stage_on_tensor_grid(
                w_vec, theta, stage, grid, eps=eps_s
            )
        elif arch == "rf_tanh_3d" and stage["m_phi_max"] == 0:
            # Every azimuth has the same frozen field, PDE jet and Robin trace.
            field, linear, robin = axisymmetric_readout.meridian_basis(theta, stage, grid)
            amplitudes = eps_s * w_vec
            du, dlin, dbc = ((amplitudes @ basis)[:, None] for basis in (field, linear, robin))
        else:
            du, dlin, dbc = _eval_rf3d_stage_on_tensor_grid(
                w_vec, theta, stage, grid, eps=eps_s
            )
        u_base += du
        lin_base += dlin
        bc_base += dbc

    return {"u_base": u_base, "lin_base": lin_base, "bc_base": bc_base}


def _stage_residual_scale(
    base_stages: Sequence[Mapping[str, Any]], run: config.RunConfig
) -> float:
    """Compute stage-k residual scale ``eps_k`` on the configured 3D spectrum grid."""

    if not base_stages:
        return 1.0
    assert isinstance(run.collocation, config.MultistageCollocation)
    assert run.loss is not None
    col = run.collocation
    x0_s = _cell_centers_1d(col.xx0_min, col.xx0_max, col.spectrum_Nxx0)
    x1_s = _cell_centers_1d(col.xx1_min, col.xx1_max, col.spectrum_Nxx1)
    x2_s = _cell_centers_1d(col.xx2_min, col.xx2_max, col.spectrum_Nxx2)
    grid_s = _precompute_3d_grid_system(
        x0_s,
        x1_s,
        x2_s,
        xx0_max=col.xx0_max,
        geometry=run.geometry,
        physics=run.physics,
        loss_cfg=run.loss,
    )
    base_s = _base_state_for_grid(base_stages, grid_s)
    psi = grid_s["pde"]["psi_background"][:, None] + base_s["u_base"]
    if np.any(psi <= 0.0):
        return 1.0
    jrh = base_s["lin_base"] + operator.nonlinear_source(
        base_s["u_base"], grid_s["pde"]["psi_background"][:, None], grid_s["src_3d"]
    )
    norm_val = float(np.linalg.norm(grid_s["w_int_2d"][:, None] * jrh))
    if not math.isfinite(norm_val):
        return 1.0
    return max(norm_val, 1.0e-16)


def _build_mode_2d_basis(
    m: int,
    kf_m: int,
    km_m: int,
    n_rf: int,
    n_rc: int,
    rf0_flat: np.ndarray,
    rf1_flat: np.ndarray,
    rf2_flat: np.ndarray,
    rfo0_v: np.ndarray,
    rfo1_v: np.ndarray,
    x1_flat: np.ndarray,
    out_x1: np.ndarray,
    pde: Mapping[str, Any],
    rob: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 2D basis matrices ``(bu, blin, bbc)`` for azimuthal wavenumber ``m``."""

    n_pts = x1_flat.size
    n_out = out_x1.size

    ks_f = np.arange(0, kf_m + 1, dtype=np.float64)[:, None]
    mxf = ks_f * x1_flat[None, :]
    cf0 = np.cos(mxf)
    cf1 = -ks_f * np.sin(mxf)
    cf2 = -(ks_f * ks_f) * cf0

    p_mat = (cf0[:, None, :] * rf0_flat[:n_rf][None, :, :]).reshape(-1, n_pts)
    p0_mat = (cf0[:, None, :] * rf1_flat[:n_rf][None, :, :]).reshape(-1, n_pts)
    p00_mat = (cf0[:, None, :] * rf2_flat[:n_rf][None, :, :]).reshape(-1, n_pts)
    p1_mat = (cf1[:, None, :] * rf0_flat[:n_rf][None, :, :]).reshape(-1, n_pts)
    p11_mat = (cf2[:, None, :] * rf0_flat[:n_rf][None, :, :]).reshape(-1, n_pts)

    mxfo = ks_f * out_x1[None, :]
    cfo0 = np.cos(mxfo)
    cfo1 = -ks_f * np.sin(mxfo)
    po_mat = (cfo0[:, None, :] * rfo0_v[:n_rf][None, :, None]).reshape(-1, n_out)
    po0_mat = (cfo0[:, None, :] * rfo1_v[:n_rf][None, :, None]).reshape(-1, n_out)
    po1_mat = (cfo1[:, None, :] * rfo0_v[:n_rf][None, :, None]).reshape(-1, n_out)

    if km_m > kf_m:
        ks_c = np.arange(kf_m + 1, km_m + 1, dtype=np.float64)[:, None]
        mxc = ks_c * x1_flat[None, :]
        cc0 = np.cos(mxc)
        cc1 = -ks_c * np.sin(mxc)
        cc2 = -(ks_c * ks_c) * cc0

        p_mat = np.vstack(
            (p_mat, (cc0[:, None, :] * rf0_flat[:n_rc][None, :, :]).reshape(-1, n_pts))
        )
        p0_mat = np.vstack(
            (p0_mat, (cc0[:, None, :] * rf1_flat[:n_rc][None, :, :]).reshape(-1, n_pts))
        )
        p00_mat = np.vstack(
            (
                p00_mat,
                (cc0[:, None, :] * rf2_flat[:n_rc][None, :, :]).reshape(-1, n_pts),
            )
        )
        p1_mat = np.vstack(
            (p1_mat, (cc1[:, None, :] * rf0_flat[:n_rc][None, :, :]).reshape(-1, n_pts))
        )
        p11_mat = np.vstack(
            (
                p11_mat,
                (cc2[:, None, :] * rf0_flat[:n_rc][None, :, :]).reshape(-1, n_pts),
            )
        )

        mxco = ks_c * out_x1[None, :]
        cco0 = np.cos(mxco)
        cco1 = -ks_c * np.sin(mxco)
        po_mat = np.vstack(
            (
                po_mat,
                (cco0[:, None, :] * rfo0_v[:n_rc][None, :, None]).reshape(-1, n_out),
            )
        )
        po0_mat = np.vstack(
            (
                po0_mat,
                (cco0[:, None, :] * rfo1_v[:n_rc][None, :, None]).reshape(-1, n_out),
            )
        )
        po1_mat = np.vstack(
            (
                po1_mat,
                (cco1[:, None, :] * rfo0_v[:n_rc][None, :, None]).reshape(-1, n_out),
            )
        )

    f_mode, lin_mode = operator.apply_azimuthal_mode_operator(
        m, p_mat, p0_mat, p00_mat, p1_mat, p11_mat, pde, xp=np
    )
    bu_mode = f_mode * pde["inv_s"][None, :]
    bc_mode = operator.apply_azimuthal_mode_outer_robin(
        m, po_mat, po0_mat, po1_mat, rob, xp=np
    )
    return bu_mode, lin_mode, bc_mode


def _blocked_qr_r_and_qtr(
    j_scaled: np.ndarray, rhs_cols: list[np.ndarray]
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Compute exact reduced QR ``(R, [Q^T r_1, ...])`` without materializing ``Q``.

    Uses tall-skinny row-blocked Householder QR (`mode="r"`) on the augmented matrix
    ``[j_scaled, r_1, ...]``, keeping full 16-digit float64 orthogonality with much
    lower memory footprint and wall-clock time than full ``dorgqr`` on tall matrices.
    """

    n_rows, n_cols = j_scaled.shape
    n_rhs = len(rhs_cols)
    if n_rows < n_cols:
        u_mat, s_vals, vt_mat = np.linalg.svd(j_scaled, full_matrices=False)
        # Re-encode in R/Q^T r equivalent form using (diag(s) @ Vt, U^T r).
        r_equiv = s_vals[:, None] * vt_mat
        return r_equiv, [u_mat.T @ r_col for r_col in rhs_cols]

    aug = np.empty((n_rows, n_cols + n_rhs), dtype=np.float64)
    aug[:, :n_cols] = j_scaled
    for idx, r_col in enumerate(rhs_cols):
        aug[:, n_cols + idx] = r_col

    chunk = max(2 * (n_cols + n_rhs), 4096)
    if n_rows > 2 * chunk:
        r_blocks = [
            np.linalg.qr(aug[start : start + chunk], mode="r")
            for start in range(0, n_rows, chunk)
        ]
        r_aug = np.linalg.qr(np.vstack(r_blocks), mode="r")
    else:
        r_aug = np.linalg.qr(aug, mode="r")

    r_mat = r_aug[:n_cols, :n_cols]
    qtr_list = [r_aug[:n_cols, n_cols + idx].copy() for idx in range(n_rhs)]
    return r_mat, qtr_list


def _stage_rf3d_kernel_key(
    stage_spec: Mapping[str, Any], n_int: int, n_out: int
) -> tuple[Any, ...]:
    return (
        "rf_tanh_3d",
        int(stage_spec["width"]),
        int(stage_spec["m_phi_max"]),
        int(n_int),
        int(n_out),
    )


def _get_rf3d_stage_kernels(
    stage_spec: Mapping[str, Any], *, n_int: int, n_out: int
):
    """Compile and cache JAX residual, Jacobian, and scalar objective for ``rf_tanh_3d``."""

    key = _stage_rf3d_kernel_key(stage_spec, n_int, n_out)
    cached = _STAGE_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    config.enable_jax_x64()
    import jax
    import jax.numpy as jnp

    spec_frozen = dict(stage_spec)
    n_lin = model.readout_param_size(spec_frozen)

    def full_res(p, ctx):
        (
            xx0_j,
            xx1_j,
            xx2_j,
            out_xx0_j,
            out_xx1_j,
            out_xx2_j,
            lin_base,
            u_base,
            bc_base,
            pde_ops_j,
            rob_ops_j,
            psi_bg,
            src_coeff,
            w_int,
            w_bc,
            eps_j,
        ) = ctx
        w_vec = p[:n_lin]
        theta = p[n_lin:]
        ew = eps_j * w_vec

        f_b, lin_b = model.eval_rf3d_basis_pde_and_robin(
            xx0_j, xx1_j, xx2_j, theta, spec_frozen, pde_ops_j, is_robin=False, xp=jnp
        )
        u = u_base + (ew @ f_b) * pde_ops_j["inv_s"]
        jrh = lin_base + (ew @ lin_b) + operator.nonlinear_source(u, psi_bg, src_coeff)
        res_i = w_int * jrh

        _fo_b, bc_b = model.eval_rf3d_basis_pde_and_robin(
            out_xx0_j,
            out_xx1_j,
            out_xx2_j,
            theta,
            spec_frozen,
            rob_ops_j,
            is_robin=True,
            xp=jnp,
        )
        res_b = w_bc * (bc_base + (ew @ bc_b))

        res = jnp.concatenate((res_i, res_b))
        ok = jnp.all(psi_bg + u > 0.0) & jnp.all(jnp.isfinite(res))
        return res, ok

    def scalar_objective(p, ctx):
        res, ok = full_res(p, ctx)
        return jnp.where(ok, 0.5 * jnp.sum(res * res), jnp.inf)

    kernels = (
        jax.jit(full_res),
        jax.jit(jax.jacfwd(lambda p, ctx: full_res(p, ctx)[0], argnums=0)),
        jax.jit(scalar_objective),
    )
    _STAGE_KERNEL_CACHE[key] = kernels
    return kernels


def _pack_rf3d_jax_ctx(
    grid: Mapping[str, Any], base_state: Mapping[str, np.ndarray], *, eps: float
):
    config.enable_jax_x64()
    import jax.numpy as jnp

    pde = grid["pde"]
    rob = grid["rob"]
    x2_1d = grid["xx2_1d"]
    n01 = pde["xx0"].size
    n1 = rob["xx1"].size
    n2 = x2_1d.size

    xx0_3d = np.repeat(pde["xx0"], n2)
    xx1_3d = np.repeat(pde["xx1"], n2)
    xx2_3d = np.tile(x2_1d, n01)
    out_xx0_3d = np.repeat(rob["xx0"], n2)
    out_xx1_3d = np.repeat(rob["xx1"], n2)
    out_xx2_3d = np.tile(x2_1d, n1)

    pde_keys = (
        "sin1",
        "cos1",
        "inv_s",
        "k00",
        "k0",
        "k11",
        "k1",
        "k_f",
        "eta",
        "eta_d0",
        "eta_d00",
        "c22_reg",
    )
    pde_ops_j = {
        k: jnp.asarray(np.repeat(pde[k], n2), dtype=jnp.float64) for k in pde_keys
    }
    rob_keys = ("sin1", "cos1", "eta", "eta_d0", "rob_c0", "rob_c1", "rob_cf")
    rob_ops_j = {
        k: jnp.asarray(np.repeat(rob[k], n2), dtype=jnp.float64) for k in rob_keys
    }
    psi_bg_3d = np.repeat(pde["psi_background"], n2)
    src_3d = grid["src_3d"].reshape(-1)
    w_int_3d = np.repeat(grid["w_int_2d"], n2)
    w_bc_3d = np.repeat(grid["w_bc_1d"], n2)

    return (
        jnp.asarray(xx0_3d, dtype=jnp.float64),
        jnp.asarray(xx1_3d, dtype=jnp.float64),
        jnp.asarray(xx2_3d, dtype=jnp.float64),
        jnp.asarray(out_xx0_3d, dtype=jnp.float64),
        jnp.asarray(out_xx1_3d, dtype=jnp.float64),
        jnp.asarray(out_xx2_3d, dtype=jnp.float64),
        jnp.asarray(base_state["lin_base"].reshape(-1), dtype=jnp.float64),
        jnp.asarray(base_state["u_base"].reshape(-1), dtype=jnp.float64),
        jnp.asarray(base_state["bc_base"].reshape(-1), dtype=jnp.float64),
        pde_ops_j,
        rob_ops_j,
        jnp.asarray(psi_bg_3d, dtype=jnp.float64),
        jnp.asarray(src_3d, dtype=jnp.float64),
        jnp.asarray(w_int_3d, dtype=jnp.float64),
        jnp.asarray(w_bc_3d, dtype=jnp.float64),
        jnp.asarray(float(eps), dtype=jnp.float64),
    )


def _rf3d_readout_directions(jac, res_cur):
    c_norms = np.linalg.norm(jac, axis=0)
    max_col = float(np.max(c_norms)) if c_norms.size else 1.0
    col_scale = np.maximum(c_norms, max(1.0e-10 * max_col, 1.0e-15))
    r_mat, [qtr] = _blocked_qr_r_and_qtr(
        jac / col_scale[None, :], [res_cur]
    )
    u_r, s_vals, vt_mat = np.linalg.svd(r_mat, full_matrices=False)
    smax = float(s_vals[0]) if s_vals.size else 1.0
    ut_q = u_r.T @ qtr
    for rel_ridge in _RIDGE_LADDER:
        lam = max(rel_ridge * smax, 1.0e-30)
        dw = (
            vt_mat.T @ (-(s_vals / (s_vals * s_vals + lam * lam)) * ut_q)
        ) / col_scale
        yield dw


def _readout_trials(jac, residual, signed_rows, current):
    if signed_rows is None:
        for dw in _rf3d_readout_directions(jac, residual):
            yield dw, None
        return
    joint_jac = np.vstack((jac, signed_rows.jacobian))
    joint_residual = np.concatenate((residual, signed_rows.residual(current)))
    first = None
    for dw in _rf3d_readout_directions(joint_jac, joint_residual):
        if first is None:
            first = dw
        yield dw, 1.0
    # A joint minimizer can sacrifice physics merit. Try the segment between
    # the original physics step and joint step, with both built at the same state.
    physics = next(_rf3d_readout_directions(jac, residual))
    for fraction in (0.5, 0.25, 0.125):
        yield (1.0 - fraction) * physics + fraction * first, fraction


def fit_single_stage(
    *,
    stage_index: int,
    base_stages: Sequence[Mapping[str, Any]],
    stage_spec: Mapping[str, Any],
    run: config.RunConfig,
    on_accepted_sweep: Callable[[dict[str, Any], dict[str, Any]], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train one new additive 3D stage on top of frozen ``base_stages``."""

    assert isinstance(run.collocation, config.MultistageCollocation)
    assert isinstance(run.training, config.MultistageTraining)
    assert run.loss is not None

    t_start = perf_counter()
    arch = str(stage_spec["arch"])
    nxx0 = int(stage_spec["Nxx0"])
    nxx1 = int(stage_spec["Nxx1"])
    nxx2 = int(stage_spec["Nxx2"])
    optimizer = str(stage_spec["optimizer"])
    steps = int(stage_spec["steps"])
    freeze_trunk = bool(stage_spec["freeze_trunk"])
    max_stage_amplitude = float(stage_spec["max_stage_amplitude"])

    col = run.collocation
    training = run.training
    anti_alias_guard = bool(training.anti_alias_guard)
    base_seed = int(training.seed)

    eps = _stage_residual_scale(base_stages, run)

    xx0_1d = _cell_centers_1d(col.xx0_min, col.xx0_max, nxx0)
    xx1_1d = _cell_centers_1d(col.xx1_min, col.xx1_max, nxx1)
    xx2_1d = _cell_centers_1d(col.xx2_min, col.xx2_max, nxx2)
    grid = _precompute_3d_grid_system(
        xx0_1d,
        xx1_1d,
        xx2_1d,
        xx0_max=col.xx0_max,
        geometry=run.geometry,
        physics=run.physics,
        loss_cfg=run.loss,
    )
    base_state = _base_state_for_grid(base_stages, grid)

    xx0_mid_1d = _midpoint_1d(xx0_1d, col.xx0_min, col.xx0_max)
    xx1_mid_1d = _midpoint_1d(xx1_1d, col.xx1_min, col.xx1_max)
    xx2_mid_1d = _midpoint_periodic_1d(xx2_1d, col.xx2_min, col.xx2_max)
    grid_mid = _precompute_3d_grid_system(
        xx0_mid_1d,
        xx1_mid_1d,
        xx2_mid_1d,
        xx0_max=col.xx0_max,
        geometry=run.geometry,
        physics=run.physics,
        loss_cfg=run.loss,
    )
    base_state_mid = _base_state_for_grid(base_stages, grid_mid)

    stage_seed = base_seed + 1009 * stage_index
    theta = init_stage_trunk(stage_spec, stage_seed)
    placement = None
    signed_pilot = None
    signed_rows = None
    signed_diagnostics = {}
    if "signed_pilot_weight" in stage_spec:
        signed_pilot = _feature_placement_pilot(run, stage_spec, base_stages)
    if "feature_placement" in stage_spec:
        theta, placement = _place_axisymmetric_features(
            theta, stage_spec, run, base_stages, stage_seed, pilot_result=signed_pilot
        )
    n_lin = model.readout_param_size(stage_spec)
    w_vec = np.zeros((n_lin,), dtype=np.float64)

    meridian_bases = {}
    if arch == "rf_tanh_3d" and int(stage_spec["m_phi_max"]) == 0 and freeze_trunk:
        for target in (grid, grid_mid):
            meridian_bases[id(target)] = axisymmetric_readout.meridian_basis(theta, stage_spec, target)

    def _eval_3d_norm(
        w_cand: np.ndarray,
        theta_cand: np.ndarray,
        target_grid: Mapping[str, Any],
        target_base: Mapping[str, np.ndarray],
        *,
        want_state: bool = False,
        rf_cache=None,
        cf_cache=None,
        phi_trig_cache=None,
    ):
        if arch == "azimuthal_fourier_rf_tanh":
            du, dlin, dbc = _eval_azimuthal_stage_on_tensor_grid(
                w_cand,
                theta_cand,
                stage_spec,
                target_grid,
                eps=eps,
                rf_cache=rf_cache,
                cf_cache=cf_cache,
                phi_trig_cache=phi_trig_cache,
            )
        elif meridian_bases:
            du, dlin, dbc = ((eps * w_cand @ matrix)[:, None]
                             for matrix in meridian_bases[id(target_grid)])
        else:
            du, dlin, dbc = _eval_rf3d_stage_on_tensor_grid(
                w_cand, theta_cand, stage_spec, target_grid, eps=eps
            )
        u = target_base["u_base"] + du
        psi_bg = target_grid["pde"]["psi_background"][:, None]
        if np.any(psi_bg + u <= 0.0):
            return (None, float("inf"), False) if want_state else (float("inf"), False)
        if want_state:
            n_val, dn_du = operator.nonlinear_source_and_du(
                u, psi_bg, target_grid["src_3d"]
            )
        else:
            n_val = operator.nonlinear_source(u, psi_bg, target_grid["src_3d"])
            dn_du = None
        jrh = target_base["lin_base"] + dlin + n_val
        bc = target_base["bc_base"] + dbc
        ri = target_grid["w_int_2d"][:, None] * jrh
        rb = target_grid["w_bc_1d"][:, None] * bc
        if not (np.all(np.isfinite(ri)) and np.all(np.isfinite(rb))):
            return (None, float("inf"), False) if want_state else (float("inf"), False)
        norm = math.hypot(float(np.linalg.norm(ri)), float(np.linalg.norm(rb)))
        if want_state:
            return (jrh, bc, dn_du), norm, True
        return norm, True

    accepted_steps = 0
    stop_reason = "converged"

    if arch == "azimuthal_fourier_rf_tanh":
        n_core = int(stage_spec["n_core"])
        n_outer = int(stage_spec["n_outer"])
        k_max = int(stage_spec["k_max"])
        m_phi_max = int(stage_spec["m_phi_max"])
        n_rad = n_core + n_outer
        w_rad = theta[:n_rad]
        b_rad = theta[n_rad : 2 * n_rad]

        # Precompute 1D radial & polar caches for train & midpoint grids.
        rf0, rf1, rf2 = model._radial_even_basis_and_jets(xx0_1d, w_rad, b_rad, xp=np)
        rfo0, rfo1, _ = model._radial_even_basis_and_jets(
            np.asarray([col.xx0_max], dtype=np.float64), w_rad, b_rad, xp=np
        )
        rf_train_cache = (rf0, rf1, rf2, rfo0[:, 0], rfo1[:, 0])
        ks = np.arange(0, k_max + 1, dtype=np.float64)[:, None]
        kx1 = ks * xx1_1d[None, :]
        cf_train_cache = (np.cos(kx1), -ks * np.sin(kx1), -(ks * ks) * np.cos(kx1))
        phi_train_cache = (
            {m: np.cos(float(m) * xx2_1d) for m in range(1, m_phi_max + 1)},
            {m: np.sin(float(m) * xx2_1d) for m in range(1, m_phi_max + 1)},
        )

        rfm0, rfm1, rfm2 = model._radial_even_basis_and_jets(
            xx0_mid_1d, w_rad, b_rad, xp=np
        )
        rf_mid_cache = (rfm0, rfm1, rfm2, rfo0[:, 0], rfo1[:, 0])
        kx1m = ks * xx1_mid_1d[None, :]
        cf_mid_cache = (np.cos(kx1m), -ks * np.sin(kx1m), -(ks * ks) * np.cos(kx1m))
        phi_mid_cache = (
            {m: np.cos(float(m) * xx2_mid_1d) for m in range(1, m_phi_max + 1)},
            {m: np.sin(float(m) * xx2_mid_1d) for m in range(1, m_phi_max + 1)},
        )

        # Flat 2D radial jets for building each mode's 2D Jacobian on demand.
        rf0_flat = np.repeat(rf0, nxx1, axis=1)
        rf1_flat = np.repeat(rf1, nxx1, axis=1)
        rf2_flat = np.repeat(rf2, nxx1, axis=1)

        state, norm_start, _ = _eval_3d_norm(
            w_vec,
            theta,
            grid,
            base_state,
            want_state=True,
            rf_cache=rf_train_cache,
            cf_cache=cf_train_cache,
            phi_trig_cache=phi_train_cache,
        )
        mid_norm_start, _ = _eval_3d_norm(
            w_vec,
            theta,
            grid_mid,
            base_state_mid,
            want_state=False,
            rf_cache=rf_mid_cache,
            cf_cache=cf_mid_cache,
            phi_trig_cache=phi_mid_cache,
        )
        norm_cur = norm_start
        mid_cur = mid_norm_start

        # Group channels by azimuthal wavenumber m so (m, cos) and (m, sin) share one QR+SVD!
        slices = model.stage_channel_slices(stage_spec)
        by_m: dict[int, dict[str, Any]] = {}
        for m, trig, kf_m, km_m, n_rf, n_rc, start, stop in slices:
            entry = by_m.setdefault(
                m,
                {
                    "kf_m": kf_m,
                    "km_m": km_m,
                    "n_rf": n_rf,
                    "n_rc": n_rc,
                    "cos": None,
                    "sin": None,
                },
            )
            entry[trig] = (start, stop)

        pde = grid["pde"]
        rob = grid["rob"]
        pde_m = grid_mid["pde"]
        rob_m = grid_mid["rob"]
        w_int_2d = grid["w_int_2d"]
        w_bc_1d = grid["w_bc_1d"]
        w_int_mid = grid_mid["w_int_2d"]
        w_bc_mid = grid_mid["w_bc_1d"]
        pbg = pde["psi_background"][:, None]
        src3 = grid["src_3d"]
        pbg_m = pde_m["psi_background"][:, None]
        src3_m = grid_mid["src_3d"]

        u_cur = base_state["u_base"].copy()
        lin_cur = base_state["lin_base"].copy()
        bc_cur = base_state["bc_base"].copy()
        um_cur = base_state_mid["u_base"].copy()
        lm_cur = base_state_mid["lin_base"].copy()
        bm_cur = base_state_mid["bc_base"].copy()

        assert state is not None
        jrh, bc, dn_du = state
        assert dn_du is not None

        # Azimuthal Gauss-Seidel order: primary even harmonics 0, 2, 4, ... first,
        # then odd harmonics 1, 3, 5, ..., immediately updating the 3D residual so
        # V_2 cos(2 phi) cross-mode coupling resolves within 1-2 sweeps.
        gs_order = sorted(by_m.keys(), key=lambda m_val: (m_val % 2, m_val))
        ones_phi = np.ones(nxx2, dtype=np.float64)

        for _it in range(steps):
            sweep_improved = False
            for m in gs_order:
                info = by_m[m]
                phi_weight = math.sqrt(float(nxx2) if m == 0 else 0.5 * float(nxx2))
                wi_m = w_int_2d * phi_weight
                wb_m = w_bc_1d * phi_weight
                if m == 0:
                    rc = np.concatenate(
                        (wi_m * np.mean(jrh, axis=1), wb_m * np.mean(bc, axis=1))
                    )
                    rs = None
                else:
                    cm = phi_train_cache[0][m]
                    sm = phi_train_cache[1][m]
                    rc = np.concatenate(
                        (
                            wi_m * ((2.0 / float(nxx2)) * (jrh @ cm)),
                            wb_m * ((2.0 / float(nxx2)) * (bc @ cm)),
                        )
                    )
                    rs = np.concatenate(
                        (
                            wi_m * ((2.0 / float(nxx2)) * (jrh @ sm)),
                            wb_m * ((2.0 / float(nxx2)) * (bc @ sm)),
                        )
                    )
                thresh = 1.0e-15 * max(norm_cur, 1.0e-30)
                need_c = float(np.linalg.norm(rc)) > thresh
                need_s = (rs is not None) and (float(np.linalg.norm(rs)) > thresh)
                if not (need_c or need_s):
                    continue

                bu_m, bl_m, bbc_m = _build_mode_2d_basis(
                    m,
                    info["kf_m"],
                    info["km_m"],
                    info["n_rf"],
                    info["n_rc"],
                    rf0_flat,
                    rf1_flat,
                    rf2_flat,
                    rfo0[:, 0],
                    rfo1[:, 0],
                    pde["xx1"],
                    xx1_1d,
                    pde,
                    rob,
                )
                # Diagonal phi-weighted Newton potential for harmonic m.
                dn_m = np.mean(dn_du, axis=1)
                if m > 0 and 2 * m < nxx2 // 2:
                    dn_m = dn_m + (1.0 / float(nxx2)) * (
                        dn_du @ np.cos(2.0 * float(m) * xx2_1d)
                    )
                j_i = (wi_m * eps)[:, None] * (bl_m.T + dn_m[:, None] * bu_m.T)
                j_b = (wb_m * eps)[:, None] * bbc_m.T
                jac_m = np.vstack((j_i, j_b))
                c_norms = np.linalg.norm(jac_m, axis=0)
                max_col = float(np.max(c_norms)) if c_norms.size else 1.0
                col_scale = np.maximum(c_norms, max(1.0e-10 * max_col, 1.0e-15))
                j_scaled = jac_m / col_scale[None, :]
                del bu_m, bl_m, bbc_m, j_i, j_b, jac_m

                rhs_cols: list[np.ndarray] = []
                if need_c:
                    rhs_cols.append(rc)
                if need_s:
                    assert rs is not None
                    rhs_cols.append(rs)
                try:
                    r_mat, qtr_list = _blocked_qr_r_and_qtr(j_scaled, rhs_cols)
                    u_r, s_vals, vt_mat = np.linalg.svd(r_mat, full_matrices=False)
                except np.linalg.LinAlgError:
                    continue
                finally:
                    del j_scaled

                smax = float(s_vals[0]) if s_vals.size else 1.0
                pos = 0
                ut_qc = u_r.T @ qtr_list[pos] if need_c else None
                if need_c:
                    pos += 1
                ut_qs = u_r.T @ qtr_list[pos] if need_s else None

                az_c = ones_phi if m == 0 else phi_train_cache[0][m]
                az_s = None if m == 0 else phi_train_cache[1][m]
                azm_c = ones_phi if m == 0 else phi_mid_cache[0][m]
                azm_s = None if m == 0 else phi_mid_cache[1][m]

                best_score = (
                    math.hypot(norm_cur, mid_cur) if anti_alias_guard else norm_cur
                )
                best_update: tuple[Any, ...] | None = None

                for rel_ridge in _RIDGE_LADDER:
                    lam = max(rel_ridge * smax, 1.0e-30)
                    filt = -(s_vals / (s_vals * s_vals + lam * lam))
                    dwc = (
                        (vt_mat.T @ (filt * ut_qc)) / col_scale
                        if ut_qc is not None
                        else None
                    )
                    dws = (
                        (vt_mat.T @ (filt * ut_qs)) / col_scale
                        if ut_qs is not None
                        else None
                    )

                    du_step = np.zeros_like(u_cur)
                    dl_step = np.zeros_like(lin_cur)
                    db_step = np.zeros_like(bc_cur)
                    if dwc is not None:
                        duc_1d, dlc_1d, dbc_1d = _eval_single_mode_1d(
                            eps * dwc,
                            m,
                            info["kf_m"],
                            info["km_m"],
                            info["n_rf"],
                            info["n_rc"],
                            rf_train_cache,
                            cf_train_cache,
                            pde,
                            rob,
                        )
                        du_step += duc_1d[:, None] * az_c[None, :]
                        dl_step += dlc_1d[:, None] * az_c[None, :]
                        db_step += dbc_1d[:, None] * az_c[None, :]
                    if dws is not None and az_s is not None:
                        dus_1d, dls_1d, dbs_1d = _eval_single_mode_1d(
                            eps * dws,
                            m,
                            info["kf_m"],
                            info["km_m"],
                            info["n_rf"],
                            info["n_rc"],
                            rf_train_cache,
                            cf_train_cache,
                            pde,
                            rob,
                        )
                        du_step += dus_1d[:, None] * az_s[None, :]
                        dl_step += dls_1d[:, None] * az_s[None, :]
                        db_step += dbs_1d[:, None] * az_s[None, :]

                    step_max_du = float(np.max(np.abs(du_step)))
                    if not math.isfinite(step_max_du):
                        continue

                    dum_step: np.ndarray | None = None
                    dlm_step: np.ndarray | None = None
                    dbm_step: np.ndarray | None = None

                    for alpha in (1.0, 0.5, 0.25):
                        if alpha * step_max_du > max_stage_amplitude:
                            continue
                        u_try = u_cur + alpha * du_step
                        if np.any(pbg + u_try <= 0.0):
                            continue
                        l_try = lin_cur + alpha * dl_step
                        b_try = bc_cur + alpha * db_step
                        n_val_try, dn_du_try = operator.nonlinear_source_and_du(
                            u_try, pbg, src3
                        )
                        jrh_try = l_try + n_val_try
                        ri_try = w_int_2d[:, None] * jrh_try
                        rb_try = w_bc_1d[:, None] * b_try
                        if not (np.all(np.isfinite(ri_try)) and np.all(np.isfinite(rb_try))):
                            continue
                        n_try = math.hypot(
                            float(np.linalg.norm(ri_try)),
                            float(np.linalg.norm(rb_try)),
                        )
                        if n_try >= norm_cur:
                            continue

                        if anti_alias_guard:
                            if dum_step is None:
                                dum_step = np.zeros_like(um_cur)
                                dlm_step = np.zeros_like(lm_cur)
                                dbm_step = np.zeros_like(bm_cur)
                                if dwc is not None:
                                    duc_m, dlc_m, dbc_m = _eval_single_mode_1d(
                                        eps * dwc,
                                        m,
                                        info["kf_m"],
                                        info["km_m"],
                                        info["n_rf"],
                                        info["n_rc"],
                                        rf_mid_cache,
                                        cf_mid_cache,
                                        pde_m,
                                        rob_m,
                                    )
                                    dum_step += duc_m[:, None] * azm_c[None, :]
                                    dlm_step += dlc_m[:, None] * azm_c[None, :]
                                    dbm_step += dbc_m[:, None] * azm_c[None, :]
                                if dws is not None and azm_s is not None:
                                    dus_m, dls_m, dbs_m = _eval_single_mode_1d(
                                        eps * dws,
                                        m,
                                        info["kf_m"],
                                        info["km_m"],
                                        info["n_rf"],
                                        info["n_rc"],
                                        rf_mid_cache,
                                        cf_mid_cache,
                                        pde_m,
                                        rob_m,
                                    )
                                    dum_step += dus_m[:, None] * azm_s[None, :]
                                    dlm_step += dls_m[:, None] * azm_s[None, :]
                                    dbm_step += dbs_m[:, None] * azm_s[None, :]
                            assert dlm_step is not None and dbm_step is not None
                            um_try = um_cur + alpha * dum_step
                            if np.any(pbg_m + um_try <= 0.0):
                                continue
                            lm_try = lm_cur + alpha * dlm_step
                            bm_try = bm_cur + alpha * dbm_step
                            jrh_m_try = lm_try + operator.nonlinear_source(
                                um_try, pbg_m, src3_m
                            )
                            rim_try = w_int_mid[:, None] * jrh_m_try
                            rbm_try = w_bc_mid[:, None] * bm_try
                            if not (
                                np.all(np.isfinite(rim_try))
                                and np.all(np.isfinite(rbm_try))
                            ):
                                continue
                            nm_try = math.hypot(
                                float(np.linalg.norm(rim_try)),
                                float(np.linalg.norm(rbm_try)),
                            )
                            if stage_index > 0 and nm_try > max(
                                1.05 * mid_norm_start, 3.0 * max(n_try, 1.0e-15)
                            ):
                                continue
                            score_try = math.hypot(n_try, nm_try)
                        else:
                            um_try, lm_try, bm_try = um_cur, lm_cur, bm_cur
                            nm_try = n_try
                            score_try = n_try

                        if score_try < best_score:
                            best_score = score_try
                            best_update = (
                                alpha,
                                dwc,
                                dws,
                                u_try,
                                l_try,
                                b_try,
                                jrh_try,
                                dn_du_try,
                                n_try,
                                um_try,
                                lm_try,
                                bm_try,
                                nm_try,
                            )
                            break

                if best_update is not None:
                    (
                        alpha_acc,
                        dwc_acc,
                        dws_acc,
                        u_cur,
                        lin_cur,
                        bc_cur,
                        jrh,
                        dn_du,
                        norm_cur,
                        um_cur,
                        lm_cur,
                        bm_cur,
                        mid_cur,
                    ) = best_update
                    bc = bc_cur
                    if dwc_acc is not None and info["cos"] is not None:
                        s_i, e_i = info["cos"]
                        w_vec[s_i:e_i] += alpha_acc * dwc_acc
                    if dws_acc is not None and info["sin"] is not None:
                        s_i, e_i = info["sin"]
                        w_vec[s_i:e_i] += alpha_acc * dws_acc
                    sweep_improved = True

            if not sweep_improved:
                break
            accepted_steps += 1
            if on_accepted_sweep is not None:
                on_accepted_sweep(
                    dict(stage_spec, eps=eps, W=w_vec.copy(), theta=theta.copy()),
                    {
                        "sweep": accepted_steps,
                        "norm": norm_cur,
                        "mid_norm": mid_cur,
                        "elapsed_seconds": perf_counter() - t_start,
                    },
                )
            if norm_cur <= 1.0e-15:
                break

        stop_reason = "freeze_trunk_varpro"
    else:
        # Trainable-trunk or frozen-trunk ``rf_tanh_3d`` stage (supports varpro, varpro_lm, ssbroyden).
        _, norm_start, _ = _eval_3d_norm(
            w_vec, theta, grid, base_state, want_state=True
        )
        mid_norm_start, _ = _eval_3d_norm(
            w_vec, theta, grid_mid, base_state_mid, want_state=False
        )
        norm_cur = norm_start
        mid_cur = mid_norm_start

        if signed_pilot is not None:
            signed_rows = axisymmetric_readout.SignedPilotRows.from_pilot(
                theta, eps, signed_pilot[0], stage_spec["placement_radius"],
                stage_spec["signed_pilot_weight"], norm_start,
            )
            signed_diagnostics = {
                "weight": stage_spec["signed_pilot_weight"],
                "row_scale": signed_rows.scale,
                "inner_ring_count": signed_rows.target.size,
                "target_norm": float(np.linalg.norm(signed_rows.target) / signed_rows.scale),
                "relative_mismatch_start": 1.0,
                "rejected_candidates": dict(amplitude=0, physics=0, pilot=0, guard=0),
                "accepted_directions": [],
            }

        def _dense_linear_system(theta_fixed):
            pde = grid["pde"]
            rob = grid["rob"]
            n01 = pde["xx0"].size
            n1 = rob["xx1"].size
            n2 = xx2_1d.size
            xx0_3d = np.repeat(pde["xx0"], n2)
            xx1_3d = np.repeat(pde["xx1"], n2)
            xx2_3d = np.tile(xx2_1d, n01)
            out_xx0_3d = np.repeat(rob["xx0"], n2)
            out_xx1_3d = np.repeat(rob["xx1"], n2)
            out_xx2_3d = np.tile(xx2_1d, n1)
            pde_rep = {
                k: np.repeat(pde[k], n2)
                for k in (
                    "sin1",
                    "cos1",
                    "inv_s",
                    "k00",
                    "k0",
                    "k11",
                    "k1",
                    "k_f",
                    "eta",
                    "eta_d0",
                    "eta_d00",
                    "c22_reg",
                )
            }
            rob_rep = {
                k: np.repeat(rob[k], n2)
                for k in ("sin1", "cos1", "eta", "eta_d0", "rob_c0", "rob_c1", "rob_cf")
            }
            f_b, lin_b = model.eval_rf3d_basis_pde_and_robin(
                xx0_3d,
                xx1_3d,
                xx2_3d,
                theta_fixed,
                stage_spec,
                pde_rep,
                is_robin=False,
                xp=np,
            )
            bu_b = f_b * pde_rep["inv_s"][None, :]
            _fo_b, bc_b = model.eval_rf3d_basis_pde_and_robin(
                out_xx0_3d,
                out_xx1_3d,
                out_xx2_3d,
                theta_fixed,
                stage_spec,
                rob_rep,
                is_robin=True,
                xp=np,
            )
            w_int_3d = np.repeat(grid["w_int_2d"], n2)
            w_bc_3d = np.repeat(grid["w_bc_1d"], n2)
            psi_bg_3d = np.repeat(pde["psi_background"], n2)
            src_3d = grid["src_3d"].reshape(-1)
            u_b_flat = base_state["u_base"].reshape(-1)
            lin_b_flat = base_state["lin_base"].reshape(-1)
            bc_b_flat = base_state["bc_base"].reshape(-1)
            j_bc = (w_bc_3d * eps)[:, None] * bc_b.T

            def linear_system(w_cur):
                u_v = u_b_flat + (eps * w_cur) @ bu_b
                if np.any(psi_bg_3d + u_v <= 0.0):
                    return None
                n_val, dn_du = operator.nonlinear_source_and_du(
                    u_v, psi_bg_3d, src_3d
                )
                res_cur = np.concatenate(
                    (
                        w_int_3d * (lin_b_flat + (eps * w_cur) @ lin_b + n_val),
                        w_bc_3d * (bc_b_flat + (eps * w_cur) @ bc_b),
                    )
                )
                j_i = (w_int_3d * eps)[:, None] * (
                    lin_b.T + dn_du[:, None] * bu_b.T
                )
                return np.vstack((j_i, j_bc)), res_cur

            return linear_system

        def _rf3d_linear_steps(
            w_init: np.ndarray, theta_fixed: np.ndarray, n_iters: int
        ) -> tuple[np.ndarray, float, float, int]:
            if meridian_bases:
                def linear_system(w_cur):
                    state, _, valid = _eval_3d_norm(w_cur, theta_fixed, grid, base_state, want_state=True)
                    if not valid:
                        return None
                    return axisymmetric_readout.ring_linear_system(meridian_bases[id(grid)], state, grid, eps)
            else:
                linear_system = _dense_linear_system(theta_fixed)
            w_cur = w_init.copy()
            n_cur = norm_cur
            m_cur = mid_cur
            acc = 0
            for _ in range(n_iters):
                system = linear_system(w_cur)
                if system is None:
                    break
                jac, res_cur = system
                pilot_norm = (float(np.linalg.norm(signed_rows.residual(w_cur)))
                              if signed_rows is not None else None)
                improved = False
                for dw, fraction in _readout_trials(jac, res_cur, signed_rows, w_cur):
                    for alpha in (1.0, 0.5, 0.25):
                        w_try = w_cur + alpha * dw
                        if eps * float(np.max(np.abs(w_try))) > max_stage_amplitude:
                            if signed_rows is not None:
                                signed_diagnostics["rejected_candidates"]["amplitude"] += 1
                            continue
                        n_try, ok_try = _eval_3d_norm(
                            w_try, theta_fixed, grid, base_state, want_state=False
                        )
                        if not ok_try or n_try >= n_cur:
                            if signed_rows is not None:
                                signed_diagnostics["rejected_candidates"]["physics"] += 1
                            continue
                        if signed_rows is not None:
                            trial_norm = float(np.linalg.norm(signed_rows.residual(w_try)))
                            # The lower physics and signed norms together guarantee
                            # a lower combined nonlinear least-squares objective.
                            if not trial_norm < pilot_norm:
                                signed_diagnostics["rejected_candidates"]["pilot"] += 1
                                continue
                        nm_try, ok_m = (
                            _eval_3d_norm(
                                w_try,
                                theta_fixed,
                                grid_mid,
                                base_state_mid,
                                want_state=False,
                            )
                            if anti_alias_guard or signed_rows is not None
                            else (n_try, True)
                        )
                        if not ok_m or (signed_rows is not None and nm_try >= m_cur):
                            if signed_rows is not None:
                                signed_diagnostics["rejected_candidates"]["guard"] += 1
                            continue
                        if signed_rows is not None:
                            signed_diagnostics["accepted_directions"].append(
                                {"signed_fraction": fraction, "alpha": alpha}
                            )
                        w_cur = w_try
                        n_cur = n_try
                        m_cur = nm_try
                        acc += 1
                        improved = True
                        break
                    if improved:
                        break
                if not improved:
                    break
            return w_cur, n_cur, m_cur, acc

        if freeze_trunk:
            w_vec, norm_cur, mid_cur, accepted_steps = _rf3d_linear_steps(
                w_vec, theta, steps
            )
            stop_reason = "freeze_trunk_varpro"
        else:
            w_vec, norm_cur, mid_cur, vp_steps = _rf3d_linear_steps(
                w_vec, theta, min(3, max(steps, 1))
            )
            accepted_steps += vp_steps
            full_eval, full_jac, scalar_obj = _get_rf3d_stage_kernels(
                stage_spec, n_int=nxx0 * nxx1 * nxx2, n_out=nxx1 * nxx2
            )
            ctx = _pack_rf3d_jax_ctx(grid, base_state, eps=eps)
            ctx_mid = _pack_rf3d_jax_ctx(grid_mid, base_state_mid, eps=eps)
            p_cur = np.concatenate((w_vec, theta)).astype(np.float64, copy=False)
            best_guarded_p = p_cur.copy()
            best_guarded_mid = mid_cur

            if optimizer == "varpro_lm" and steps > 0:
                r_np = np.asarray(full_eval(p_cur, ctx)[0], dtype=np.float64)
                norm_cur = float(np.linalg.norm(r_np))
                lam = float(training.lm_init_damping)
                stop_reason = "step_limit"
                for step in range(1, steps + 1):
                    if norm_cur <= 1.0e-15:
                        stop_reason = "machine_floor"
                        break
                    j_np = np.asarray(full_jac(p_cur, ctx), dtype=np.float64)
                    if not np.all(np.isfinite(j_np)):
                        stop_reason = "nonfinite_jacobian"
                        break
                    col_norm = np.maximum(np.linalg.norm(j_np, axis=0), 1.0e-10)
                    j_scaled = j_np / col_norm[None, :]
                    gram = j_scaled.T @ j_scaled
                    grad = j_scaled.T @ r_np
                    if float(np.linalg.norm(grad)) <= 1.0e-18:
                        stop_reason = "zero_gradient"
                        break
                    step_accepted = False
                    for _ in range(12):
                        mat = gram.copy()
                        mat.flat[:: len(p_cur) + 1] += lam
                        try:
                            ds = np.linalg.solve(mat, -grad)
                        except np.linalg.LinAlgError:
                            lam = min(lam * 10.0, 1.0e10)
                            continue
                        cand = p_cur + ds / col_norm
                        if (
                            eps * float(np.max(np.abs(cand[:n_lin])))
                            > max_stage_amplitude
                        ):
                            lam = min(lam * 4.0, 1.0e10)
                            continue
                        r_try, ok_try = full_eval(cand, ctx)
                        if bool(ok_try):
                            r_try_np = np.asarray(r_try, dtype=np.float64)
                            n_try = float(np.linalg.norm(r_try_np))
                            if n_try < norm_cur:
                                p_cur = cand
                                r_np = r_try_np
                                norm_cur = n_try
                                accepted_steps += 1
                                step_accepted = True
                                lam = max(lam / 2.0, 1.0e-14)
                                if anti_alias_guard and (step % 5 == 0 or step == steps):
                                    rm_s, ok_m_s = full_eval(p_cur, ctx_mid)
                                    if bool(ok_m_s):
                                        nm_s = float(
                                            np.linalg.norm(
                                                np.asarray(rm_s, dtype=np.float64)
                                            )
                                        )
                                        mid_cur = nm_s
                                        if nm_s < best_guarded_mid:
                                            best_guarded_mid = nm_s
                                            best_guarded_p = p_cur.copy()
                                break
                        lam = min(lam * 4.0, 1.0e10)
                        if lam >= 1.0e10:
                            break
                    if not step_accepted:
                        stop_reason = "damping_limit"
                        break
                w_vec = p_cur[:n_lin]
                theta = p_cur[n_lin:]

            elif optimizer == "ssbroyden" and steps > 0:
                config.enable_jax_x64()
                import jax.numpy as jnp

                SSBroyden, run_optimization = load_ssbroyden_api()
                best_state = {
                    "p": p_cur.copy(),
                    "loss": float(scalar_obj(jnp.asarray(p_cur), ctx)),
                }

                def obj_fn(curr_p):
                    return scalar_obj(curr_p, ctx)

                def cb(_iteration, curr_p, _state, curr_loss):
                    val = float(curr_loss)
                    if math.isfinite(val) and val < best_state["loss"]:
                        cand_np = np.asarray(curr_p, dtype=np.float64)
                        if (
                            eps * float(np.max(np.abs(cand_np[:n_lin])))
                            <= max_stage_amplitude
                        ):
                            best_state["loss"] = val
                            best_state["p"] = cand_np.copy()
                    return False

                result = run_optimization(
                    SSBroyden(
                        rtol=float(training.ssbroyden_rtol),
                        atol=float(training.ssbroyden_atol),
                    ),
                    obj_fn,
                    jnp.asarray(p_cur, dtype=jnp.float64),
                    maxiter=steps,
                    callback=cb,
                    verbose=False,
                )
                accepted_steps += int(result.num_iters)
                stop_reason = f"ssbroyden:{result.result}"
                p_cur = best_state["p"]
                w_vec = p_cur[:n_lin]
                theta = p_cur[n_lin:]

            w_vec, norm_cur, mid_cur, pol_steps = _rf3d_linear_steps(w_vec, theta, 2)
            accepted_steps += pol_steps
            if anti_alias_guard and stage_index > 0 and mid_cur > best_guarded_mid:
                p_cur = best_guarded_p
                w_vec = p_cur[:n_lin]
                theta = p_cur[n_lin:]
                r_fin, _ = full_eval(p_cur, ctx)
                norm_cur = float(np.linalg.norm(np.asarray(r_fin, dtype=np.float64)))
                mid_cur = best_guarded_mid
                stop_reason = f"{stop_reason}_reverted_mid_guard"

    stage_accepted = True
    if (anti_alias_guard and stage_index > 0 or signed_rows is not None) and mid_cur >= mid_norm_start:
        w_vec = np.zeros((n_lin,), dtype=np.float64)
        norm_cur = norm_start
        mid_cur = mid_norm_start
        stage_accepted = False
        stop_reason = f"{stop_reason}_zeroed_no_mid_gain"

    stage_record: dict[str, Any] = {
        "arch": arch,
        "omega": float(stage_spec["omega"]),
        "core_max": float(stage_spec["core_max"]),
        "eps": float(eps),
        "Nxx0": nxx0,
        "Nxx1": nxx1,
        "Nxx2": nxx2,
        "W": np.asarray(w_vec, dtype=np.float64),
        "theta": np.asarray(theta, dtype=np.float64),
    }
    if arch == "azimuthal_fourier_rf_tanh":
        stage_record["n_core"] = int(stage_spec["n_core"])
        stage_record["n_outer"] = int(stage_spec["n_outer"])
        stage_record["m_phi_max"] = int(stage_spec["m_phi_max"])
        stage_record["k_full"] = int(stage_spec["k_full"])
        stage_record["k_max"] = int(stage_spec["k_max"])
        stage_record["radial_basis"] = str(stage_spec.get("radial_basis", "overlap"))
    else:
        stage_record["width"] = int(stage_spec["width"])
        stage_record["omega_ang"] = float(stage_spec["omega_ang"])
        stage_record["m_phi_max"] = int(stage_spec["m_phi_max"])
        stage_record.update({key: stage_spec[key] for key in config.RF_STAGE_POLICY_KEYS if key in stage_spec})

    stage_meta: dict[str, Any] = {
        "stage_index": int(stage_index),
        "arch": arch,
        "n_readout": int(n_lin),
        "n_trunk": int(theta.size),
        "omega": float(stage_spec["omega"]),
        "Nxx0": nxx0,
        "Nxx1": nxx1,
        "Nxx2": nxx2,
        "optimizer": optimizer,
        "freeze_trunk": freeze_trunk,
        "eps": float(eps),
        "norm_start": float(norm_start),
        "norm_final": float(norm_cur),
        "mid_norm_start": float(mid_norm_start),
        "mid_norm_final": float(mid_cur),
        "max_abs_W": float(np.max(np.abs(w_vec))),
        "max_abs_eps_W": float(eps * np.max(np.abs(w_vec))),
        "accepted": bool(stage_accepted),
        "accepted_steps": int(accepted_steps),
        "stop_reason": stop_reason,
        "elapsed_seconds": float(perf_counter() - t_start),
    }
    if arch == "azimuthal_fourier_rf_tanh":
        stage_meta["n_core"] = int(stage_spec["n_core"])
        stage_meta["n_outer"] = int(stage_spec["n_outer"])
        stage_meta["m_phi_max"] = int(stage_spec["m_phi_max"])
        stage_meta["k_full"] = int(stage_spec["k_full"])
        stage_meta["k_max"] = int(stage_spec["k_max"])
        stage_meta["radial_basis"] = str(stage_spec.get("radial_basis", "overlap"))
    else:
        stage_meta["width"] = int(stage_spec["width"])
        stage_meta["omega_ang"] = float(stage_spec["omega_ang"])
        stage_meta["m_phi_max"] = int(stage_spec["m_phi_max"])
        if placement is not None:
            stage_meta["placement"] = placement
        if signed_rows is not None:
            initial = float(np.linalg.norm(signed_rows.target))
            final = float(np.linalg.norm(signed_rows.residual(w_vec)))
            signed_diagnostics["relative_mismatch_final"] = final / initial
            signed_diagnostics["combined_norm_start"] = math.hypot(norm_start, initial)
            signed_diagnostics["combined_norm_final"] = math.hypot(norm_cur, final)
            stage_meta["signed_pilot"] = signed_diagnostics

    return stage_record, stage_meta


def make_audit_grid_1d(lo: float, hi: float, count: int) -> np.ndarray:
    """Return Chebyshev-interior off-grid coordinates avoiding cell-center alignment."""

    indices = np.arange(1, count + 1, dtype=np.float64)
    angles = math.pi * (indices - 0.5) / float(count)
    unit = 0.5 * (1.0 - np.cos(angles))
    return (lo + (hi - lo) * unit).astype(np.float64, copy=False)


def audit_physics_3d(
    params: Mapping[str, Any],
    run: config.RunConfig,
    *,
    count0: int = 65,
    count1: int = 65,
    count2: int = 33,
) -> dict[str, Any]:
    """Equation-only off-grid 3D PDE, outer Robin, and all-5 coordinate-ID audit."""

    assert isinstance(run.collocation, config.MultistageCollocation)
    assert run.loss is not None
    col = run.collocation
    geom = run.geometry

    x0_a = make_audit_grid_1d(col.xx0_min, col.xx0_max, count=count0)
    x1_a = make_audit_grid_1d(col.xx1_min, col.xx1_max, count=count1)
    # Irrational-offset uniform azimuthal grid avoiding training cell centers.
    x2_a = (
        col.xx2_min
        + np.mod(
            np.linspace(0.0, col.xx2_max - col.xx2_min, count2, endpoint=False)
            + 0.1731,
            col.xx2_max - col.xx2_min,
        )
    ).astype(np.float64, copy=False)

    grid_a = _precompute_3d_grid_system(
        x0_a,
        x1_a,
        x2_a,
        xx0_max=col.xx0_max,
        geometry=geom,
        physics=run.physics,
        loss_cfg=run.loss,
    )
    state_a = _base_state_for_grid(params["stages"], grid_a)
    pde = grid_a["pde"]
    jrh = state_a["lin_base"] + operator.nonlinear_source(
        state_a["u_base"], pde["psi_background"][:, None], grid_a["src_3d"]
    )
    bc_res = state_a["bc_base"]

    r_sph = coordinates.spherical_radius_from_xx(pde["xx0"], pde["xx1"], geom, xp=np)
    core_mask = r_sph < 15.0
    far_mask = ~core_mask
    op_scale = (
        np.abs(pde["k00"])
        + np.abs(pde["k11"])
        + np.abs(pde["c22_reg"])
        + np.abs(pde["k_f"])
        + 1.0e-15
    )
    norm_res = np.abs(jrh) / op_scale[:, None]

    # Audit ALL 5 SinhSymTP coordinate identifications (Eqs. 28a-28e):
    # (a) Eq. 28a: focal segment xx0 -> -xx0 with xx2 -> xx2 + pi
    d0 = np.linspace(1.0e-4, 0.08, 16, dtype=np.float64)
    th_f = np.linspace(0.1, math.pi - 0.1, 16, dtype=np.float64)
    ph_f = np.linspace(-math.pi, math.pi, 16, endpoint=False, dtype=np.float64)
    gd0, gth, gph = np.meshgrid(d0, th_f, ph_f, indexing="ij")
    d0_f, th_ff, ph_ff = gd0.reshape(-1), gth.reshape(-1), gph.reshape(-1)
    anti_ph = np.mod(ph_ff + 2.0 * math.pi, 2.0 * math.pi) - math.pi
    u_pos0 = model.forward_numpy(
        params, np.column_stack((d0_f, th_ff, ph_ff)), geom
    )[:, 0]
    u_neg0 = model.forward_numpy(
        params, np.column_stack((-d0_f, th_ff, anti_ph)), geom
    )[:, 0]
    focal_xx0_mse = float(np.mean((u_neg0 - u_pos0) ** 2))

    # (b) Eqs. 28b & 28c: polar axes xx1 = 0 and xx1 = pi with xx2 -> xx2 + pi
    ax_x0 = np.linspace(col.boundary_xx0_min, col.xx0_max, 16, dtype=np.float64)
    ax_d = np.linspace(
        col.xx1_axis_delta_min, col.xx1_axis_delta_max, 16, dtype=np.float64
    )
    ax_ph = np.linspace(col.xx2_min, col.xx2_max, 16, endpoint=False, dtype=np.float64)
    gax0, gaxd, gaxp = np.meshgrid(ax_x0, ax_d, ax_ph, indexing="ij")
    ax0_f, axd_f, axp_f = gax0.reshape(-1), gaxd.reshape(-1), gaxp.reshape(-1)
    axp_anti = np.mod(axp_f + 2.0 * math.pi, 2.0 * math.pi) - math.pi
    lo_in = model.forward_numpy(
        params, np.column_stack((ax0_f, axd_f, axp_f)), geom
    )[:, 0]
    lo_out = model.forward_numpy(
        params, np.column_stack((ax0_f, -axd_f, axp_anti)), geom
    )[:, 0]
    hi_in = model.forward_numpy(
        params, np.column_stack((ax0_f, math.pi - axd_f, axp_f)), geom
    )[:, 0]
    hi_out = model.forward_numpy(
        params, np.column_stack((ax0_f, math.pi + axd_f, axp_anti)), geom
    )[:, 0]
    theta_axis_mse = float(
        0.5 * (np.mean((lo_out - lo_in) ** 2) + np.mean((hi_out - hi_in) ** 2))
    )

    # (c) Eqs. 28d & 28e: C^0 value AND C^1 derivative periodicity at xx2 = +-pi
    per_x0 = np.linspace(col.boundary_xx0_min, col.xx0_max, 24, dtype=np.float64)
    per_x1 = np.linspace(
        col.boundary_xx1_epsilon,
        math.pi - col.boundary_xx1_epsilon,
        24,
        dtype=np.float64,
    )
    gp0, gp1 = np.meshgrid(per_x0, per_x1, indexing="ij")
    p0_f, p1_f = gp0.reshape(-1), gp1.reshape(-1)
    p_lo = np.full_like(p0_f, col.xx2_min)
    p_hi = np.full_like(p0_f, col.xx2_max)
    u_phi_lo = model.forward_numpy(params, np.column_stack((p0_f, p1_f, p_lo)), geom)[
        :, 0
    ]
    u_phi_hi = model.forward_numpy(params, np.column_stack((p0_f, p1_f, p_hi)), geom)[
        :, 0
    ]
    phi_val_mse = float(np.mean((u_phi_hi - u_phi_lo) ** 2))
    du_phi_lo = model.forward_dphi_numpy(params, p0_f, p1_f, p_lo, geom)
    du_phi_hi = model.forward_dphi_numpy(params, p0_f, p1_f, p_hi, geom)
    phi_d1_mse = float(np.mean((du_phi_hi - du_phi_lo) ** 2))

    return {
        "grid_shape": [int(count0), int(count1), int(count2)],
        "n_points": int(jrh.size),
        "rms_JR_H": float(np.sqrt(np.mean(jrh * jrh))),
        "max_abs_JR_H": float(np.max(np.abs(jrh))),
        "core_r_lt_15_rms_JR_H": (
            float(np.sqrt(np.mean(jrh[core_mask] ** 2))) if np.any(core_mask) else 0.0
        ),
        "core_r_lt_15_max_abs_JR_H": (
            float(np.max(np.abs(jrh[core_mask]))) if np.any(core_mask) else 0.0
        ),
        "far_r_ge_15_rms_JR_H": (
            float(np.sqrt(np.mean(jrh[far_mask] ** 2))) if np.any(far_mask) else 0.0
        ),
        "rms_operator_normalized_JR_H": float(np.sqrt(np.mean(norm_res * norm_res))),
        "focal_xx0_regularity_loss": focal_xx0_mse,
        "theta_axis_regularity_loss": theta_axis_mse,
        "phi_periodicity_value_loss": phi_val_mse,
        "phi_periodicity_d1_loss": phi_d1_mse,
        "outer_robin_rms": float(np.sqrt(np.mean(bc_res * bc_res))),
        "outer_robin_max_abs": float(np.max(np.abs(bc_res))),
    }


def blind_self_convergence_3d(
    prev_params: Mapping[str, Any] | None,
    curr_params: Mapping[str, Any],
    run: config.RunConfig,
    *,
    nxx0: int = 96,
    nxx1: int = 96,
    nxx2: int = 32,
) -> dict[str, float]:
    """Equation-only stage-to-stage volume-weighted 3D L2 self-convergence certificate."""

    assert isinstance(run.collocation, config.MultistageCollocation)
    col = run.collocation
    geom = run.geometry

    x0_1d = make_audit_grid_1d(col.xx0_min, col.xx0_max, count=nxx0)
    x1_1d = make_audit_grid_1d(col.xx1_min, col.xx1_max, count=nxx1)
    x2_1d = _cell_centers_1d(col.xx2_min, col.xx2_max, nxx2)

    u_curr = model.forward_tensor_grid_numpy(curr_params, x0_1d, x1_1d, x2_1d, geom)
    if prev_params is None or (
        model.is_multistage_params(prev_params) and not prev_params["stages"]
    ):
        u_prev = np.zeros_like(u_curr)
    else:
        u_prev = model.forward_tensor_grid_numpy(
            prev_params, x0_1d, x1_1d, x2_1d, geom
        )

    g0, g1 = np.meshgrid(x0_1d, x1_1d, indexing="ij")
    vol_j = coordinates.volume_element_from_xx(g0, g1, geom, xp=np)
    dvol = (
        vol_j
        * ((col.xx0_max - col.xx0_min) / float(nxx0))
        * ((col.xx1_max - col.xx1_min) / float(nxx1))
        * ((col.xx2_max - col.xx2_min) / float(nxx2))
    )
    r_sph = coordinates.spherical_radius_from_xx(g0, g1, geom, xp=np)
    diff = u_curr - u_prev

    def _region(mask_2d: np.ndarray) -> tuple[float, float]:
        if not np.any(mask_2d):
            return 0.0, 0.0
        w_m = dvol[mask_2d][:, None]
        d_m = diff[mask_2d]
        u_m = u_curr[mask_2d]
        num = float(np.sum(w_m * (d_m * d_m)))
        den = float(np.sum(w_m * (u_m * u_m)))
        return math.sqrt(num / max(den, 1.0e-30)), float(np.max(np.abs(d_m)))

    rel_15, max_15 = _region(r_sph < 15.0)
    rel_all, max_all = _region(np.ones_like(r_sph, dtype=bool))
    return {
        "rel_l2_r_lt_15": rel_15,
        "max_abs_r_lt_15": max_15,
        "rel_l2_full": rel_all,
        "max_abs_full": max_all,
    }


def _stage_label(spec: Mapping[str, Any]) -> str:
    arch = str(spec["arch"])
    if arch == "azimuthal_fourier_rf_tanh":
        return (
            f"{arch} n={spec['n_core']}+{spec['n_outer']} "
            f"Mphi={spec['m_phi_max']} k=0..{spec['k_full']}/{spec['k_max']} "
            f"omega={spec['omega']:g} {spec['Nxx0']}x{spec['Nxx1']}x{spec['Nxx2']}"
        )
    return (
        f"{arch} w={spec['width']} Mphi={spec['m_phi_max']} "
        f"omega={spec['omega']:g}/{spec['omega_ang']:g} "
        f"{spec['Nxx0']}x{spec['Nxx1']}x{spec['Nxx2']}"
    )


def run_multistage_training(
    run: config.RunConfig,
    *,
    output_dir: str | Path,
    resume_checkpoint: str | Path | None = None,
) -> Path:
    """Train a sequential multi-stage 3D PINN and save versioned atomic NPZ checkpoints."""

    assert run.is_multistage
    assert isinstance(run.architecture, config.MultistageArchitecture)
    assert isinstance(run.training, config.MultistageTraining)
    assert run.loss is not None

    t_all = perf_counter()
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)

    parent_hash: str | None = None
    stages: list[dict[str, Any]] = []
    stage_summaries: list[dict[str, Any]] = []
    if resume_checkpoint is not None:
        loaded_params, loaded_metadata, parent_hash = checkpoint.load_for_run(
            run, resume_checkpoint
        )
        if loaded_metadata["stage"] == "diagnostic_sweep":
            raise ValueError("a diagnostic sweep is for evaluation; resume from a completed stage checkpoint")
        stages = [
            {
                **stage,
                "W": np.asarray(stage["W"], dtype=np.float64),
                "theta": np.asarray(stage["theta"], dtype=np.float64),
            }
            for stage in loaded_params["stages"]
        ]
        loaded_diag = loaded_metadata.get("diagnostics", {})
        if isinstance(loaded_diag, Mapping) and isinstance(
            loaded_diag.get("stages"), list
        ):
            stage_summaries = list(loaded_diag["stages"])
        print(
            f"Continuing 3D multistage run from {resume_checkpoint} "
            f"({len(stages)} frozen stage(s), sha256={parent_hash})",
            flush=True,
        )

    stage_specs = run.architecture.stages
    total_stages = len(stage_specs)
    save_stages = bool(run.training.save_stage_checkpoints)
    start_index = len(stages)
    last_self_conv: dict[str, float] | None = None

    def save_sweep(record: dict[str, Any], sweep: dict[str, Any]) -> None:
        index = len(stages)
        current = [*stages, record]
        metadata = checkpoint.build_multistage_metadata(
            run, stage="diagnostic_sweep", step=index + 1, parent_sha256=parent_hash,
            accepted_stages=current, diagnostics=sweep,
        )
        filename = f"stage_{index:02d}_sweep_{sweep['sweep']:02d}.npz"
        checkpoint.save_multistage(
            destination / "sweeps" / filename, {"kind": "multistage", "stages": current}, metadata,
        )
        print(f"Saved {filename} (norm={sweep['norm']:.6e}, guard={sweep['mid_norm']:.6e})", flush=True)

    for stage_index in range(start_index, total_stages):
        spec = stage_specs[stage_index]
        prev_params = {"kind": "multistage", "stages": list(stages)}
        stage_record, stage_meta = fit_single_stage(
            stage_index=stage_index,
            base_stages=stages,
            stage_spec=spec,
            run=run,
            on_accepted_sweep=save_sweep if run.training.save_sweep_checkpoints else None,
        )
        stages.append(stage_record)
        current_params = {"kind": "multistage", "stages": stages}
        offgrid = audit_physics_3d(current_params, run)
        self_conv = blind_self_convergence_3d(prev_params, current_params, run)
        last_self_conv = self_conv

        stage_meta["offgrid_rms_JR_H"] = offgrid["rms_JR_H"]
        stage_meta["offgrid_core_r_lt_15_rms_JR_H"] = offgrid["core_r_lt_15_rms_JR_H"]
        stage_meta["blind_self_rel_l2_r_lt_15"] = self_conv["rel_l2_r_lt_15"]
        stage_summaries.append(stage_meta)

        print(
            f"Stage {stage_index + 1}/{total_stages} ({_stage_label(spec)}) | "
            f"eps={stage_meta['eps']:.3e} | "
            f"weighted_norm={stage_meta['norm_start']:.3e}->{stage_meta['norm_final']:.3e} | "
            f"offgrid_JR_H={offgrid['rms_JR_H']:.3e} (r<15: {offgrid['core_r_lt_15_rms_JR_H']:.3e}) | "
            f"self_dL2(r<15)={self_conv['rel_l2_r_lt_15']:.3e} | "
            f"elapsed={stage_meta['elapsed_seconds']:.2f}s ({stage_meta['stop_reason']})",
            flush=True,
        )

        if save_stages:
            stage_metadata = checkpoint.build_multistage_metadata(
                run,
                stage=f"stage_{stage_index:02d}",
                step=stage_index + 1,
                parent_sha256=parent_hash,
                accepted_stages=stages,
                diagnostics={
                    "total_loss": offgrid["rms_JR_H"] ** 2
                    + run.loss.outer_robin_weight * (offgrid["outer_robin_rms"] ** 2),
                    "offgrid_audit": offgrid,
                    "blind_self_convergence": self_conv,
                    "stages": stage_summaries,
                },
            )
            checkpoint.save_multistage(
                destination / f"checkpoint_stage_{stage_index:02d}.npz",
                current_params,
                stage_metadata,
            )

    final_params = {"kind": "multistage", "stages": stages}
    final_offgrid = audit_physics_3d(final_params, run)
    if last_self_conv is None:
        prev_for_final = (
            {"kind": "multistage", "stages": stages[:-1]} if len(stages) > 1 else None
        )
        last_self_conv = blind_self_convergence_3d(prev_for_final, final_params, run)
    total_elapsed = float(perf_counter() - t_all)
    final_total_loss = final_offgrid["rms_JR_H"] ** 2 + run.loss.outer_robin_weight * (
        final_offgrid["outer_robin_rms"] ** 2
    )
    final_metadata = checkpoint.build_multistage_metadata(
        run,
        stage="complete",
        step=len(stages),
        parent_sha256=parent_hash,
        accepted_stages=stages,
        diagnostics={
            "total_loss": final_total_loss,
            "offgrid_audit": final_offgrid,
            "blind_self_convergence": last_self_conv,
            "stages": stage_summaries,
            "total_elapsed_seconds": total_elapsed,
        },
    )
    final_path = destination / "checkpoint_final.npz"
    digest = checkpoint.save_multistage(final_path, final_params, final_metadata)
    print(
        f"Multistage 3D training complete ({len(stages)} stages in {total_elapsed:.2f}s) | "
        f"offgrid_JR_H={final_offgrid['rms_JR_H']:.3e} (r<15: {final_offgrid['core_r_lt_15_rms_JR_H']:.3e}) | "
        f"focal={final_offgrid['focal_xx0_regularity_loss']:.2e} "
        f"axis={final_offgrid['theta_axis_regularity_loss']:.2e} "
        f"phi_c0={final_offgrid['phi_periodicity_value_loss']:.2e} "
        f"phi_c1={final_offgrid['phi_periodicity_d1_loss']:.2e} | "
        f"Saved {final_path} sha256={digest}",
        flush=True,
    )
    return final_path
