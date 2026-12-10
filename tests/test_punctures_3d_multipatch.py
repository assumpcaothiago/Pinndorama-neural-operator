"""Phase 1–3 verification tests for ``punctures_3d_multipatch``."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from pinndorama.reproducibility.reference import load_solver_physics
from pinndorama.reproducibility.twopunctures import (
    TP_BINARY_HEADER,
    TP_BINARY_MAGIC,
    TP_BINARY_VERSION,
)
from pinndorama.solvers.punctures_3d_multipatch import (
    checkpoint,
    config,
    coordinates,
    evaluate,
    model,
    multistage,
    operator,
    relative_l2_twopunctures,
    ssbroyden_trainer,
)


def _sample_geometry_and_physics(
    *, asymmetric_origin_in_annulus: bool = False
) -> tuple[config.Geometry, config.Physics, config.LossConfig]:
    z_punc = 5.0
    if asymmetric_origin_in_annulus:
        # Allowed asymmetric geometry with R1_0 < zPunc < R2_0 and R2_0 + R2_1 < 2*zPunc!
        geom = config.Geometry(
            coordinate_system=config.SUPPORTED_COORDINATE_SYSTEM,
            AMAX=1.0e4,
            sinhw_ext=0.14,
            R0_ext=3.0,
            r_in_0=0.0,
            R1_0=3.5,
            R2_0=6.5,
            sinhw_0=0.22,
            R0_0=1.5,
            r_in_1=0.0,
            R1_1=1.2,
            R2_1=2.5,
            sinhw_1=0.18,
            R0_1=0.8,
        )
        r_start = z_punc + max(geom.R2_0, geom.R2_1)
    else:
        geom = config.Geometry(
            coordinate_system=config.SUPPORTED_COORDINATE_SYSTEM,
            AMAX=1.0e6,
            sinhw_ext=0.065,
            R0_ext=4.0,
            r_in_0=0.0,
            R1_0=1.8,
            R2_0=3.7,
            sinhw_0=0.18,
            R0_0=1.2,
            r_in_1=0.0,
            R1_1=1.8,
            R2_1=3.7,
            sinhw_1=0.14,
            R0_1=1.0,
        )
        r_start = 10.0

    physics = config.Physics(
        model=config.SUPPORTED_PHYSICS_MODEL,
        residual=config.SUPPORTED_RESIDUAL,
        bare_mass_0=0.61,
        bare_mass_1=0.29,
        zPunc=z_punc,
        P0_x=0.072,
        P0_y=-0.019,
        P0_z=0.011,
        P1_x=-0.058,
        P1_y=0.027,
        P1_z=-0.008,
        S0_x=0.083,
        S0_y=-0.064,
        S0_z=0.051,
        S1_x=-0.021,
        S1_y=0.032,
        S1_z=-0.017,
    )
    loss = config.LossConfig(
        interior_residual=config.SUPPORTED_RESIDUAL,
        outer_robin_mode="multipole_consistent",
        outer_robin_weight=1.0,
        q_transition_r_start=r_start,
        q_transition_r_end=max(40.0, 2.0 * r_start),
    )
    return geom, physics, loss


def _sample_stage_spec(**overrides) -> dict[str, object]:
    spec: dict[str, object] = {
        "arch": "multipatch_legendre_ylm",
        "optimizer": "varpro",
        "ball_n_rad": 5,
        "ball_l_max": 4,
        "ext_n_rad_inner": 5,
        "ext_n_rad_outer": 4,
        "ext_l_full": 3,
        "ext_l_max": 4,
        "m_phi_max": 3,
        "cusp_enrichment": True,
        "cusp_l_max": 3,
        "cusp_n_max": 5,
        "ext_tail_feature": True,
        "ball_Nxx0": 16,
        "ball_Nxx1": 12,
        "ext_Nxx0": 20,
        "ext_Nxx1": 14,
        "Nxx2": 12,
        "v_cycles": 1,
        "even_polish_sweeps": 0,
        "max_stage_amplitude": 10.0,
        "svd_rel_cutoff": 1.0e-14,
    }
    spec.update(overrides)
    return spec


def _cartesian_fd_laplacian(fn, x: np.ndarray, y: np.ndarray, z: np.ndarray, h: float = 1.0e-5) -> np.ndarray:
    """Fourth-order central Cartesian finite-difference Laplacian for independent verification."""

    f0 = fn(x, y, z)
    lap = np.zeros_like(f0)
    for dx, dy, dz in ((h, 0.0, 0.0), (0.0, h, 0.0), (0.0, 0.0, h)):
        fp1 = fn(x + dx, y + dy, z + dz)
        fm1 = fn(x - dx, y - dy, z - dz)
        fp2 = fn(x + 2.0 * dx, y + 2.0 * dy, z + 2.0 * dz)
        fm2 = fn(x - 2.0 * dx, y - 2.0 * dy, z - 2.0 * dz)
        lap += (-fp2 + 16.0 * fp1 - 30.0 * f0 + 16.0 * fm1 - fm2) / (12.0 * h * h)
    return lap


def test_even_legendre_conditioning_and_exact_center_quotient() -> None:
    """Verify O(1) conditioning of sqrt(4n+1) P_{2n}(s) vs half-frequency cosines and exact center limit."""

    s = coordinates.cell_centers_1d(0.0, 1.0, 256)
    g_leg, g_ds, g_d2s, g_over_s = model.even_legendre_basis_and_jets(s, 29)

    sv_leg20 = np.linalg.svd(g_leg[:21].T, compute_uv=False)
    sv_leg28 = np.linalg.svd(g_leg[:29].T, compute_uv=False)
    cond_leg20 = float(sv_leg20[0] / sv_leg20[-1])
    cond_leg28 = float(sv_leg28[0] / sv_leg28[-1])

    cos_half = np.column_stack([np.cos(0.5 * n * math.pi * s) for n in range(21)])
    sv_cos20 = np.linalg.svd(cos_half, compute_uv=False)
    cond_cos20 = float(sv_cos20[0] / sv_cos20[-1])

    assert cond_leg20 < 2.0
    assert cond_leg28 < 5.0
    assert cond_cos20 > 1.0e14

    # Check exact quotient g_n'(s)/s == g_n''(0) at s = 0 and matches g_ds / s away from 0.
    g0, g0_ds, g0_d2s, g0_over_s = model.even_legendre_basis_and_jets(
        np.asarray([0.0, 1.0e-8, 0.37]), 12
    )
    assert np.allclose(g0_ds[:, 0], 0.0, atol=1.0e-15)
    assert np.allclose(g0_over_s[:, 0], g0_d2s[:, 0], rtol=1.0e-13, atol=1.0e-13)
    assert np.allclose(g0_over_s[:, 2], g0_ds[:, 2] / 0.37, rtol=1.0e-13, atol=1.0e-13)

    # Direct §3.2 center test: Delta[g_n Y_00](0) == 3 * g_n''(0) * Y_00 / r'(0)^2 on balls & exterior.
    for length, width in ((3.7, 0.14), (1.0e6, 0.11)):
        r_c, dr_c, d2r_c, srd_c = coordinates.sinh_map_r_and_derivs(
            np.asarray([0.0]), length=length, width=width
        )
        r0p = length / (width * math.sinh(1.0 / width))
        assert srd_c[0] == pytest.approx(1.0 / (r0p * r0p), rel=1.0e-14)
        _, _, _, lap_rad = operator._radial_solid_harmonic_jets(
            r_c, dr_c, d2r_c, srd_c, g0[:, :1], g0_ds[:, :1], g0_d2s[:, :1], g0_over_s[:, :1], 0, 1.0
        )
        expected = 3.0 * g0_d2s[:, 0] / (r0p * r0p)
        assert np.allclose(lap_rad[:, 0], expected, rtol=1.0e-13, atol=1.0e-12)


def test_c6_smoothstep_nearer_endpoint_accuracy_and_derivatives() -> None:
    """Verify exact C^6 symmetry, cancellation-free complement, and radial derivatives."""

    r1, r2 = 1.8, 3.7
    pts = np.asarray(
        [
            0.0,
            r1 - 1.0e-4,
            r1,
            r1 + 1.0e-5,
            r1 + 1.0e-3,
            0.5 * (r1 + r2),
            r2 - 1.0e-3,
            r2 - 1.0e-5,
            r2,
            r2 + 1.0e-4,
        ],
        dtype=np.float64,
    )
    chi, omc, dchi, d2chi, lap_chi = coordinates.partition_window_and_derivs(pts, r1, r2)
    assert np.allclose(chi + omc, 1.0, rtol=0.0, atol=1.0e-15)
    # Near r1 + 1e-5, 1 - chi = S_6(t) ~ 1716 * t^7 ~ 5e-35 must stay non-zero (no 1 - (1 - eps) underflow).
    assert omc[3] > 0.0
    assert chi[7] > 0.0
    # Outside (r1, r2), exact constant branches with zero derivatives.
    for idx in (0, 1, 2, 8, 9):
        assert dchi[idx] == 0.0 and d2chi[idx] == 0.0 and lap_chi[idx] == 0.0

    # Check dchi and d2chi against central differences inside the annulus.
    r_mid = np.linspace(r1 + 0.05, r2 - 0.05, 11)
    h = 1.0e-5
    c_p, _, dc_p, _, _ = coordinates.partition_window_and_derivs(r_mid + h, r1, r2)
    c_m, _, dc_m, _, _ = coordinates.partition_window_and_derivs(r_mid - h, r1, r2)
    _, _, dc_0, d2c_0, lap_0 = coordinates.partition_window_and_derivs(r_mid, r1, r2)
    assert np.allclose(dc_0, (c_p - c_m) / (2.0 * h), rtol=1.0e-8, atol=1.0e-10)
    assert np.allclose(d2c_0, (dc_p - dc_m) / (2.0 * h), rtol=1.0e-8, atol=1.0e-10)
    assert np.allclose(lap_0, d2c_0 + (2.0 / r_mid) * dc_0, rtol=1.0e-14, atol=1.0e-14)


def test_distinct_patch_blended_laplacian_matches_cartesian_fd() -> None:
    """Verify blended Delta(w * sum chi_a f_a) on distinct fields across cores, annuli, poles, and seam."""

    geom, physics, _loss = _sample_geometry_and_physics()
    spec = _sample_stage_spec()
    rng = np.random.default_rng(12345)
    n_tot = model.stage_param_size(spec)
    w_vec = rng.normal(0.0, 0.25, size=n_tot)
    params = {"kind": "multipatch", "stages": [{"spec": spec, "W": w_vec}]}

    # Distinct probe points: Ball 0 core, Ball 0 annulus, Ball 1 core, Ball 1 annulus,
    # Exterior near origin, Exterior far, polar axis, azimuth seam phi = +-pi, and near R1/R2 edges.
    probes = np.asarray(
        [
            [0.35, -0.25, 5.45],   # Ball 0 core
            [1.65, 1.35, 6.20],    # Ball 0 annulus (r0 ~ 2.45 in (1.8, 3.7))
            [-0.40, 0.30, -4.40],  # Ball 1 core
            [-1.70, -1.20, -6.40], # Ball 1 annulus (r1 ~ 2.51 in (1.8, 3.7))
            [0.80, -0.60, 0.25],   # Exterior near origin
            [12.0, -9.5, 7.2],     # Exterior mid-field
            [0.0, 0.0, 7.40],      # North polar axis inside Ball 0 annulus
            [0.0, 0.0, -7.40],     # South polar axis inside Ball 1 annulus
            [-2.20, 1.0e-12, 5.80],# Azimuth seam near phi = +pi
            [-2.20, -1.0e-12, 5.80],# Azimuth seam near phi = -pi
            [1.795, 0.0, 5.0],     # Just inside R1_0
            [1.805, 0.0, 5.0],     # Just outside R1_0
            [3.695, 0.0, 5.0],     # Just inside R2_0
            [3.705, 0.0, 5.0],     # Just outside R2_0
        ],
        dtype=np.float64,
    )
    x, y, z = probes[:, 0], probes[:, 1], probes[:, 2]
    rho = np.hypot(x, y)
    phi = np.arctan2(y, x)
    pu = coordinates.partition_of_unity_meridian(rho, z, geom, physics.zPunc)

    u_analytic = np.zeros(x.size, dtype=np.float64)
    lap_analytic = np.zeros(x.size, dtype=np.float64)
    for m, trig, start, stop in model.stage_channel_slices(spec):
        w_ch = w_vec[start:stop]
        u_b, lap_b = operator.build_mode_blended_basis_on_meridian(
            m, spec, pu, geom, physics.zPunc
        )
        az = model.azimuthal_trig_value(m, trig, phi)
        u_analytic += (w_ch @ u_b) * az
        lap_analytic += (w_ch @ lap_b) * az

    u_direct = model.forward_cartesian_numpy(params, x, y, z, geom, physics.zPunc)
    assert np.allclose(u_analytic, u_direct, rtol=1.0e-13, atol=1.0e-14)

    lap_fd = _cartesian_fd_laplacian(
        lambda xx, yy, zz: model.forward_cartesian_numpy(params, xx, yy, zz, geom, physics.zPunc),
        x,
        y,
        z,
        h=1.0e-3,
    )
    assert np.allclose(lap_analytic, lap_fd, rtol=1.0e-8, atol=1.0e-8)
    # Azimuth seam continuity (value & Laplacian identical across phi = +-pi).
    assert abs(u_analytic[8] - u_analytic[9]) < 1.0e-11
    assert abs(lap_analytic[8] - lap_analytic[9]) < 1.0e-10


def test_asymmetric_annulus_containing_global_origin_is_direction_independent() -> None:
    """Verify Delta u at r = 0 inside Annulus 0 (R1_0 < zPunc < R2_0) from multiple directions."""

    geom, physics, _loss = _sample_geometry_and_physics(asymmetric_origin_in_annulus=True)
    spec = _sample_stage_spec(cusp_enrichment=False, m_phi_max=2)
    rng = np.random.default_rng(77)
    w_vec = rng.normal(0.0, 0.2, size=model.stage_param_size(spec))
    params = {"kind": "multipatch", "stages": [{"spec": spec, "W": w_vec}]}

    # Global origin plus 6 directions at radius eps = 1e-4 around the origin.
    eps = 1.0e-4
    pts = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [eps, 0.0, 0.0],
            [-eps, 0.0, 0.0],
            [0.0, eps, 0.0],
            [0.0, 0.0, eps],
            [0.0, 0.0, -eps],
            [eps / math.sqrt(3.0), -eps / math.sqrt(3.0), eps / math.sqrt(3.0)],
        ],
        dtype=np.float64,
    )
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    pu = coordinates.partition_of_unity_meridian(np.hypot(x, y), z, geom, physics.zPunc)
    phi = np.arctan2(y, x)
    lap = np.zeros(x.size, dtype=np.float64)
    for m, trig, start, stop in model.stage_channel_slices(spec):
        _, lap_b = operator.build_mode_blended_basis_on_meridian(
            m, spec, pu, geom, physics.zPunc
        )
        lap += (w_vec[start:stop] @ lap_b) * model.azimuthal_trig_value(m, trig, phi)

    assert np.all(np.isfinite(lap))
    # Every off-origin approach at eps = 1e-4 must converge cleanly to the exact origin value.
    assert np.max(np.abs(lap[1:] - lap[0])) < 5.0e-4
    lap_fd_origin = _cartesian_fd_laplacian(
        lambda xx, yy, zz: model.forward_cartesian_numpy(params, xx, yy, zz, geom, physics.zPunc),
        np.asarray([0.0]),
        np.asarray([0.0]),
        np.asarray([0.0]),
        h=1.0e-3,
    )[0]
    assert lap[0] == pytest.approx(lap_fd_origin, rel=1.0e-8, abs=1.0e-8)


def test_outer_robin_operators_match_radial_fd() -> None:
    """Verify both monopole_first_order and multipole_consistent outer Robin operators."""

    geom, physics, loss_mp = _sample_geometry_and_physics()
    loss_mono = config.LossConfig(
        interior_residual=loss_mp.interior_residual,
        outer_robin_mode="monopole_first_order",
        outer_robin_weight=1.0,
        q_transition_r_start=loss_mp.q_transition_r_start,
        q_transition_r_end=loss_mp.q_transition_r_end,
    )
    spec = _sample_stage_spec(m_phi_max=2)
    rob = coordinates.build_outer_robin_meridian(12, 16, geom, loss_mono)

    # Check monopole_first_order against radial finite differences of u(r, theta).
    rng = np.random.default_rng(42)
    w_vec = rng.normal(0.0, 0.3, size=model.stage_param_size(spec))
    params = {"kind": "multipatch", "stages": [{"spec": spec, "W": w_vec}]}
    phi_val = 0.63

    bc_analytic = np.zeros(rob["r"].size, dtype=np.float64)
    for m, trig, start, stop in model.stage_channel_slices(spec):
        bc_m = operator.build_mode_outer_robin_basis(m, spec, rob, geom, loss_mono)
        az = float(model.azimuthal_trig_value(m, trig, np.asarray([phi_val]))[0])
        bc_analytic += (w_vec[start:stop] @ bc_m) * az

    r0 = rob["r"]
    th = rob["theta"]
    dr = 1.0e-2
    u_0 = model.forward_cartesian_numpy(
        params, r0 * np.sin(th) * math.cos(phi_val), r0 * np.sin(th) * math.sin(phi_val), r0 * np.cos(th), geom, physics.zPunc
    )
    u_p = model.forward_cartesian_numpy(
        params, (r0 + dr) * np.sin(th) * math.cos(phi_val), (r0 + dr) * np.sin(th) * math.sin(phi_val), (r0 + dr) * np.cos(th), geom, physics.zPunc
    )
    u_m = model.forward_cartesian_numpy(
        params, (r0 - dr) * np.sin(th) * math.cos(phi_val), (r0 - dr) * np.sin(th) * math.sin(phi_val), (r0 - dr) * np.cos(th), geom, physics.zPunc
    )
    # Note: u_p uses s(AMAX + dr) > 1 smoothly via sinh_map_s_from_r.
    bc_fd = (1.0 + r0) * (r0 * (u_p - u_m) / (2.0 * dr) + u_0)
    assert np.allclose(bc_analytic, bc_fd, rtol=1.0e-6, atol=1.0e-7)

    # Multipole_consistent must vanish to O(AMAX^-2) on tail l=1 u ~ (1+r^2)^(-1) Y_10 (~ 1/r^2).
    blocks_m0 = model.mode_patch_descriptors(spec, 0)
    tail_l1 = next(b for b in blocks_m0 if b["patch"] == "ext" and b["l"] == 1 and b["kind"] == "tail")
    bc_mp = operator.build_mode_outer_robin_basis(0, spec, rob, geom, loss_mp)
    bc_m1 = operator.build_mode_outer_robin_basis(0, spec, rob, geom, loss_mono)
    # For u ~ r^-2, monopole Robin gives (1+r)*(-r^-2) ~ -1/r ~ 1e-6; multipole_consistent gives ~ O(r^-3) ~ 1e-12!
    assert float(np.max(np.abs(bc_mp[tail_l1["start"]]))) < 1.0e-4 * float(
        np.max(np.abs(bc_m1[tail_l1["start"]]))
    )


def test_pre_contraction_factored_source_and_5angle_match_pinned_nrpy() -> None:
    """Verify factored r_alpha^3(A_0 + A_1) and 5-angle decomposition match vendored NRPy."""

    from pinndorama.solvers.punctures_3d import nrpy_expression_builder as nrpy_b
    import sympy as sp
    from nrpy.equations.nrpyelliptic.ConformallyFlat_SourceTerms import (
        compute_psi_background_and_ADD_times_AUU,
    )

    _ = nrpy_b.build_symbolic_expressions()  # ensures vendored nrpy is on sys.path
    psi_sym, a2_sym = compute_psi_background_and_ADD_times_AUU("Cartesian")
    geom, physics, loss = _sample_geometry_and_physics()

    all_syms = {s.name: s for s in (psi_sym.free_symbols | a2_sym.free_symbols)}
    param_vals = config.source_parameter_dict(physics)
    subs_map = {all_syms[k]: v for k, v in param_vals.items() if k in all_syms}
    fn_nrpy = sp.lambdify(
        (all_syms["xx0"], all_syms["xx1"], all_syms["xx2"]),
        (psi_sym.subs(subs_map), a2_sym.subs(subs_map)),
        "numpy",
    )

    # Asymmetric off-axis points near Ball 0, near Ball 1, and in Exterior.
    pts = np.asarray(
        [
            [0.12, -0.09, 5.07],
            [-0.45, 0.71, 4.15],
            [0.08, 0.14, -5.06],
            [1.90, -2.30, -3.40],
            [6.10, 4.40, 2.70],
        ],
        dtype=np.float64,
    )
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    psi_nrpy, a2_nrpy = fn_nrpy(x, y, z)
    psi_unfac, a2_unfac = operator.evaluate_bowen_york_source_at_cartesian(x, y, z, physics)
    assert np.allclose(psi_unfac, psi_nrpy, rtol=1.0e-14, atol=1.0e-15)
    assert np.allclose(a2_unfac, a2_nrpy, rtol=1.0e-13, atol=1.0e-15)

    # Verify locally factored r_alpha^3 (A_0 + A_1) matches exact physical source N(u).
    u_test = np.full(x.size, 0.037, dtype=np.float64)
    n_exact = 0.125 * a2_nrpy * ((psi_nrpy + u_test) ** (-7.0))
    for punc, z_c in ((0, physics.zPunc), (1, -physics.zPunc)):
        r_a = np.sqrt(x * x + y * y + (z - z_c) ** 2)
        psi_hat, a2_hat = operator.evaluate_bowen_york_source_at_cartesian(
            x, y, z, physics, factor_puncture=punc
        )
        n_fac = 0.125 * a2_hat * r_a * ((psi_hat + r_a * u_test) ** (-7.0))
        assert np.allclose(n_fac, n_exact, rtol=1.0e-14, atol=1.0e-15)

    # Verify exact 5-angle azimuthal decomposition across all 3 patches on a 12-angle grid.
    phi_12 = coordinates.cell_centers_1d(-math.pi, math.pi, 12)
    for patch in ("ball_0", "ball_1", "ext"):
        pg = coordinates.build_patch_meridian_grid(patch, 10, 8, 12, geom, physics.zPunc, loss)
        src = operator.precompute_patch_source_5angle(pg, physics, phi_12)
        rho = pg["pu"]["rho"]
        z_p = pg["pu"]["z"]
        fp = 0 if patch == "ball_0" else 1 if patch == "ball_1" else None
        for j, phi_v in enumerate(phi_12):
            _, a2_direct = operator.evaluate_bowen_york_source_at_cartesian(
                rho * math.cos(float(phi_v)),
                rho * math.sin(float(phi_v)),
                z_p,
                physics,
                factor_puncture=fp,
            )
            a2_5 = src["a2_hat_3d"][:, j] if fp is not None else src["a2_3d"][:, j]
            assert np.allclose(a2_5, a2_direct, rtol=1.0e-13, atol=1.0e-13)


def test_chart_independent_overlap_integral_converges_under_independent_refinement() -> None:
    """Verify sum_alpha W_alpha^2 (J_alpha f)^2 -> int_{R^3} f(x)^2 dV across both annuli."""

    geom, physics, loss = _sample_geometry_and_physics()
    # Smooth Gaussian localized inside r < 10 (where q(r) == 1 identically across all 3 charts).
    # Integral of exp(-2 * ((x-0.5)^2 + (y+0.3)^2 + (z-2.5)^2) / 9) over R^3 = (9 pi / 2)^(3/2).
    sigma2 = 4.5
    exact_integral = (math.pi * sigma2 / 2.0) ** 1.5

    def eval_integrand_sq(rho: np.ndarray, z: np.ndarray, phi_1d: np.ndarray) -> np.ndarray:
        x = rho[:, None] * np.cos(phi_1d)[None, :]
        y = rho[:, None] * np.sin(phi_1d)[None, :]
        d2 = (x - 0.5) ** 2 + (y + 0.3) ** 2 + (z[:, None] - 2.5) ** 2
        return np.exp(-2.0 * d2 / sigma2)

    errors: list[float] = []
    # Refine Ball 0, Ball 1, and Exterior independently with mismatched resolutions.
    resolutions = (
        (16, 14, 14, 12, 24, 18, 12),
        (28, 22, 22, 18, 40, 30, 18),
        (44, 34, 32, 26, 64, 46, 24),
    )
    for b0s, b0t, b1s, b1t, es, et, nphi in resolutions:
        phi = coordinates.cell_centers_1d(-math.pi, math.pi, nphi)
        total = 0.0
        for patch, ns, nt in (("ball_0", b0s, b0t), ("ball_1", b1s, b1t), ("ext", es, et)):
            pg = coordinates.build_patch_meridian_grid(patch, ns, nt, nphi, geom, physics.zPunc, loss)
            f2 = eval_integrand_sq(pg["pu"]["rho"], pg["pu"]["z"], phi)
            # Inside r <= 10, q == 1 so (row_weight_on_rh^2) == p_alpha * J_alpha * dxi!
            w2 = (pg["p_coverage"] * pg["J"] * pg["dxi"])[:, None]
            total += float(np.sum(w2 * f2))
        errors.append(abs(total - exact_integral) / exact_integral)

    assert errors[1] < 0.5 * errors[0]
    assert errors[2] < 1.0e-3


def test_spectral_cusp_and_ext_mp_blended_laplacian_matches_cartesian_fd() -> None:
    """Verify spectral odd-parity ball cusp and puncture-exterior multipole Laplacians for m=0,1,2."""

    geom, physics, _loss = _sample_geometry_and_physics()
    spec = _sample_stage_spec(
        m_phi_max=2,
        cusp_enrichment=True,
        cusp_kind="spectral",
        cusp_l_max=3,
        cusp_n_rad=4,
        ext_mp_n_rad=4,
        ext_mp_l_max=3,
    )
    rng = np.random.default_rng(2026)
    w_vec = rng.normal(0.0, 0.2, size=model.stage_param_size(spec))
    params = {"kind": "multipatch", "stages": [{"spec": spec, "W": w_vec}]}

    probes = np.asarray(
        [
            [0.25, -0.18, 5.35],    # Ball 0 core
            [1.65, 1.35, 6.20],     # Ball 0 annulus (ext_p0 own annulus + ext_p1 companion annulus)
            [-0.30, 0.22, -4.55],   # Ball 1 core
            [-1.70, -1.20, -6.40],  # Ball 1 annulus
            [0.80, -0.60, 0.25],    # Exterior near origin
            [11.5, -8.2, 6.1],      # Exterior mid-field
            [0.0, 0.0, 7.40],       # North polar axis in Ball 0 annulus
            [-2.20, 1.0e-12, 5.80], # Azimuth seam +pi
            [-2.20, -1.0e-12, 5.80],# Azimuth seam -pi
        ],
        dtype=np.float64,
    )
    x, y, z = probes[:, 0], probes[:, 1], probes[:, 2]
    pu = coordinates.partition_of_unity_meridian(np.hypot(x, y), z, geom, physics.zPunc)
    phi = np.arctan2(y, x)

    u_analytic = np.zeros(x.size, dtype=np.float64)
    lap_analytic = np.zeros(x.size, dtype=np.float64)
    for m, trig, start, stop in model.stage_channel_slices(spec):
        u_b, lap_b = operator.build_mode_blended_basis_on_meridian(
            m, spec, pu, geom, physics.zPunc
        )
        az = model.azimuthal_trig_value(m, trig, phi)
        u_analytic += (w_vec[start:stop] @ u_b) * az
        lap_analytic += (w_vec[start:stop] @ lap_b) * az

    u_direct = model.forward_cartesian_numpy(params, x, y, z, geom, physics.zPunc)
    assert np.allclose(u_analytic, u_direct, rtol=1.0e-13, atol=1.0e-14)

    lap_fd = _cartesian_fd_laplacian(
        lambda xx, yy, zz: model.forward_cartesian_numpy(params, xx, yy, zz, geom, physics.zPunc),
        x,
        y,
        z,
        h=1.0e-3,
    )
    assert np.allclose(lap_analytic, lap_fd, rtol=1.0e-8, atol=1.0e-8)
    assert abs(u_analytic[7] - u_analytic[8]) < 1.0e-11
    assert abs(lap_analytic[7] - lap_analytic[8]) < 1.0e-10


def test_ext_mp_outer_robin_fd_and_exact_harmonic_annihilation() -> None:
    """Verify ext_mp outer Robin matches radial FD (monopole) and annihilates harmonics (multipole)."""

    geom, physics, loss_mp = _sample_geometry_and_physics()
    loss_mono = config.LossConfig(
        interior_residual=loss_mp.interior_residual,
        outer_robin_mode="monopole_first_order",
        outer_robin_weight=1.0,
        q_transition_r_start=loss_mp.q_transition_r_start,
        q_transition_r_end=loss_mp.q_transition_r_end,
    )
    spec = _sample_stage_spec(
        m_phi_max=2,
        cusp_enrichment=False,
        ext_mp_n_rad=4,
        ext_mp_l_max=3,
    )
    rob = coordinates.build_outer_robin_meridian(12, 16, geom, loss_mono)

    with pytest.raises(ValueError, match="z_punc > 0"):
        operator.build_mode_outer_robin_basis(0, spec, rob, geom, loss_mono)

    rng = np.random.default_rng(99)
    w_vec = rng.normal(0.0, 0.25, size=model.stage_param_size(spec))
    params = {"kind": "multipatch", "stages": [{"spec": spec, "W": w_vec}]}
    phi_val = 0.71

    bc_analytic = np.zeros(rob["r"].size, dtype=np.float64)
    for m, trig, start, stop in model.stage_channel_slices(spec):
        bc_m = operator.build_mode_outer_robin_basis(
            m, spec, rob, geom, loss_mono, z_punc=physics.zPunc
        )
        az = float(model.azimuthal_trig_value(m, trig, np.asarray([phi_val]))[0])
        bc_analytic += (w_vec[start:stop] @ bc_m) * az

    r0 = rob["r"]
    th = rob["theta"]
    dr = 1.0e-2
    u_0 = model.forward_cartesian_numpy(
        params, r0 * np.sin(th) * math.cos(phi_val), r0 * np.sin(th) * math.sin(phi_val), r0 * np.cos(th), geom, physics.zPunc
    )
    u_p = model.forward_cartesian_numpy(
        params, (r0 + dr) * np.sin(th) * math.cos(phi_val), (r0 + dr) * np.sin(th) * math.sin(phi_val), (r0 + dr) * np.cos(th), geom, physics.zPunc
    )
    u_m = model.forward_cartesian_numpy(
        params, (r0 - dr) * np.sin(th) * math.cos(phi_val), (r0 - dr) * np.sin(th) * math.sin(phi_val), (r0 - dr) * np.cos(th), geom, physics.zPunc
    )
    bc_fd = (1.0 + r0) * (r0 * (u_p - u_m) / (2.0 * dr) + u_0)
    assert np.allclose(bc_analytic, bc_fd, rtol=1.0e-6, atol=1.0e-7)

    # Under multipole_consistent, k = 0 harmonic columns t_alpha^{l+1} Y_lm must vanish identically!
    for m in (0, 1, 2):
        blocks = model.mode_patch_descriptors(spec, m)
        bc_mul = operator.build_mode_outer_robin_basis(
            m, spec, rob, geom, loss_mp, z_punc=physics.zPunc
        )
        for blk in blocks:
            if blk["kind"] == "ext_mp":
                assert float(np.max(np.abs(bc_mul[blk["start"]]))) < 1.0e-15


def test_weighted_operator_rank_and_manufactured_axisymmetric_poisson() -> None:
    """Verify full operator rank and spectral convergence on manufactured Poisson at AMAX=1e6."""

    geom = config.Geometry(
        coordinate_system=config.SUPPORTED_COORDINATE_SYSTEM,
        AMAX=1.0e6,
        sinhw_ext=0.065,
        R0_ext=5.0,
        r_in_0=0.0,
        R1_0=1.8,
        R2_0=3.7,
        sinhw_0=0.35,
        R0_0=1.0,
        r_in_1=0.0,
        R1_1=1.8,
        R2_1=3.7,
        sinhw_1=0.35,
        R0_1=1.0,
    )
    z_punc = 5.0
    loss = config.LossConfig(
        interior_residual=config.SUPPORTED_RESIDUAL,
        outer_robin_mode="multipole_consistent",
        outer_robin_weight=1.0,
        q_transition_r_start=15.0,
        q_transition_r_end=40.0,
    )
    spec = _sample_stage_spec(
        ball_n_rad=16,
        ball_l_max=10,
        ext_n_rad_inner=16,
        ext_n_rad_outer=16,
        ext_l_full=10,
        ext_l_max=10,
        m_phi_max=0,
        cusp_enrichment=False,
        ext_tail_feature=True,
        ext_mp_n_rad=10,
        ext_mp_l_max=6,
    )

    train_patches = (
        coordinates.build_patch_meridian_grid("ball_0", 64, 24, 8, geom, z_punc, loss),
        coordinates.build_patch_meridian_grid("ball_1", 64, 24, 8, geom, z_punc, loss),
        coordinates.build_patch_meridian_grid("ext", 72, 40, 8, geom, z_punc, loss),
    )
    rob = coordinates.build_outer_robin_meridian(40, 8, geom, loss)
    guard_patches = (
        coordinates.build_patch_meridian_grid("ball_0", 40, 20, 8, geom, z_punc, loss, shifted=True),
        coordinates.build_patch_meridian_grid("ball_1", 40, 20, 8, geom, z_punc, loss, shifted=True),
        coordinates.build_patch_meridian_grid("ext", 48, 32, 8, geom, z_punc, loss, shifted=True),
    )

    a_blocks = []
    for p in train_patches:
        _, lap_b = operator.build_mode_blended_basis_on_meridian(0, spec, p["pu"], geom, z_punc)
        a_blocks.append(p["row_weight_on_rh"][:, None] * lap_b.T)
    bc_b = operator.build_mode_outer_robin_basis(0, spec, rob, geom, loss, z_punc=z_punc)
    a_mat = np.vstack((*a_blocks, rob["row_weight"][:, None] * bc_b.T))
    col_norm = np.linalg.norm(a_mat, axis=0)
    col_norm = np.where(col_norm > 0.0, col_norm, 1.0)
    a_eq = a_mat / col_norm[None, :]

    # Verify full numerical rank and bounded condition number after column equilibration.
    s_vals = np.linalg.svd(a_eq, compute_uv=False)
    assert float(s_vals[-1] / s_vals[0]) > 1.0e-12

    # 1. Exact smooth global envelope 1/sqrt(1 + r^2) solved to machine precision.
    b_exact = np.concatenate(
        [
            *[
                p["row_weight_on_rh"] * (-3.0 / ((1.0 + p["pu"]["r_ext"] ** 2) ** 2.5))
                for p in train_patches
            ],
            np.zeros(rob["r"].size, dtype=np.float64),
        ]
    )
    c_exact = np.linalg.lstsq(a_eq, b_exact, rcond=1.0e-13)[0] / col_norm
    for p in guard_patches:
        u_b, _ = operator.build_mode_blended_basis_on_meridian(0, spec, p["pu"], geom, z_punc)
        u_ref = 1.0 / np.sqrt(1.0 + p["pu"]["r_ext"] ** 2)
        assert float(np.max(np.abs(u_b.T @ c_exact - u_ref))) < 1.0e-13

    # 2. Multi-center smooth Poisson across all 3 patches achieves < 1e-5 off-grid at AMAX = 1e6.
    def _multi_u_lap(rho: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d0 = 1.0 + rho * rho + z * z
        d1 = 0.6 + rho * rho + (z - z_punc) ** 2
        d2 = 0.4 + rho * rho + (z + z_punc) ** 2
        u = 1.0 / np.sqrt(d0) + 0.3 / np.sqrt(d1) - 0.2 / np.sqrt(d2)
        lap = -3.0 / (d0**2.5) - 0.54 / (d1**2.5) + 0.24 / (d2**2.5)
        return u, lap

    b_multi = np.concatenate(
        [
            *[
                p["row_weight_on_rh"] * _multi_u_lap(p["pu"]["rho"], p["pu"]["z"])[1]
                for p in train_patches
            ],
            np.zeros(rob["r"].size, dtype=np.float64),
        ]
    )
    c_multi = np.linalg.lstsq(a_eq, b_multi, rcond=1.0e-13)[0] / col_norm
    for p in guard_patches:
        u_b, _ = operator.build_mode_blended_basis_on_meridian(0, spec, p["pu"], geom, z_punc)
        u_ref, _ = _multi_u_lap(p["pu"]["rho"], p["pu"]["z"])
        assert float(np.max(np.abs(u_b.T @ c_multi - u_ref))) < 1.0e-5


def _write_sample_toml(
    path: Path,
    *,
    stages_toml: str,
    outer_robin_mode: str = "multipole_consistent",
    physics_overrides: dict[str, float] | None = None,
) -> Path:
    phys = {
        "bare_mass_0": 0.55,
        "bare_mass_1": 0.35,
        "zPunc": 5.0,
        "P0_x": 0.04,
        "P0_y": -0.015,
        "P0_z": 0.005,
        "P1_x": -0.035,
        "P1_y": 0.012,
        "P1_z": -0.004,
        "S0_x": 0.06,
        "S0_y": -0.05,
        "S0_z": 0.04,
        "S1_x": -0.02,
        "S1_y": 0.03,
        "S1_z": -0.015,
    }
    if physics_overrides:
        phys.update(physics_overrides)
    text = f"""schema_version = 1
name = "unit_test_multipatch"
dtype = "float64"

[geometry]
coordinate_system = "MultiPatchSinhSpherical"
AMAX = 1.0e6
sinhw_ext = 0.065
R0_ext = 5.0
R1_0 = 1.8
R2_0 = 3.7
sinhw_0 = 0.25
R0_0 = 0.6
R1_1 = 1.8
R2_1 = 3.7
sinhw_1 = 0.22
R0_1 = 0.5

[physics]
model = "bowen_york_two_punctures_z_axis"
residual = "divergence_form_regularized_j_times_r_h"
bare_mass_0 = {phys["bare_mass_0"]!r}
bare_mass_1 = {phys["bare_mass_1"]!r}
zPunc = {phys["zPunc"]!r}
P0_x = {phys["P0_x"]!r}
P0_y = {phys["P0_y"]!r}
P0_z = {phys["P0_z"]!r}
P1_x = {phys["P1_x"]!r}
P1_y = {phys["P1_y"]!r}
P1_z = {phys["P1_z"]!r}
S0_x = {phys["S0_x"]!r}
S0_y = {phys["S0_y"]!r}
S0_z = {phys["S0_z"]!r}
S1_x = {phys["S1_x"]!r}
S1_y = {phys["S1_y"]!r}
S1_z = {phys["S1_z"]!r}

[ansatz]
output_transform = "smooth_inverse_radius"

[loss]
interior_residual = "divergence_form_regularized_j_times_r_h"
outer_robin_mode = "{outer_robin_mode}"
outer_robin_weight = 1.0
q_transition_r_start = 15.0
q_transition_r_end = 40.0

[architecture]
kind = "multistage"

{stages_toml}

[collocation]
sampling = "cell_centered"
Nxx0 = 32
Nxx1 = 20
Nxx2 = 12
audit_ball_Nxx0 = 16
audit_ball_Nxx1 = 12
audit_ext_Nxx0 = 20
audit_ext_Nxx1 = 14
audit_Nxx2 = 12

[training]
seed = 7
anti_alias_guard = true
save_stage_checkpoints = true
qr_chunk_rows = 128
"""
    path.write_text(text, encoding="utf-8")
    return path


def test_streamed_qr_svd_matches_dense_on_rank_deficient_fixture() -> None:
    """Verify two-pass row-block streamed QR+SVD matches dense QR+SVD on rank-deficient matrix."""

    rng = np.random.default_rng(314)
    n_rows, n_cols = 430, 36
    # Rank-28 matrix with widely varying column scales (1e-9 to 1e+5) + exact collinear and zero columns.
    u_base = rng.normal(size=(n_rows, 28))
    v_base = rng.normal(size=(28, n_cols))
    a_dense = u_base @ v_base
    col_scales_true = 10.0 ** np.linspace(-9.0, 5.0, n_cols)
    a_dense = a_dense * col_scales_true[None, :]
    a_dense[:, -1] = 3.0 * a_dense[:, 0] - 2.0 * a_dense[:, 5]
    a_dense[:, -2] = 0.0  # Exact zero column
    b_dense = a_dense @ rng.normal(size=n_cols) + 1.0e-3 * rng.normal(size=n_rows)

    def chunks():
        for s0 in range(0, n_rows, 64):
            yield a_dense[s0 : s0 + 64], b_dense[s0 : s0 + 64]

    # Dense equilibrated reference with unit-norm equilibration and identical nullspace truncation.
    cn = np.linalg.norm(a_dense, axis=0)
    floor = max(1.0e-30 * float(np.max(cn)), 1.0e-300)
    zero_mask = cn <= floor
    c_ref = np.where(zero_mask, 1.0, cn)
    a_eq_ref = np.where(zero_mask[None, :], 0.0, a_dense / c_ref[None, :])
    u_d, s_d, vt_d = np.linalg.svd(a_eq_ref, full_matrices=False)
    smax = float(s_d[0])
    mask = s_d > 1.0e-12 * smax
    lam = 1.0e-10 * smax
    x_dense = (
        vt_d.T @ (np.where(mask, s_d / (s_d * s_d + lam * lam), 0.0) * (u_d.T @ b_dense))
    ) / c_ref
    x_dense_pinv = (
        vt_d.T @ (np.where(mask, 1.0 / np.where(mask, s_d, 1.0), 0.0) * (u_d.T @ b_dense))
    ) / c_ref

    for qr_chunk in (128, 4096):
        u_r, s_vals, vt_mat, qtr, col_scale = multistage.streamed_qr_svd_factor(
            chunks, n_cols, qr_chunk_rows=qr_chunk
        )
        x_stream = multistage.solve_from_svd(
            u_r, s_vals, vt_mat, qtr, col_scale, rel_ridge=1.0e-10, svd_rel_cutoff=1.0e-12
        )
        x_stream_pinv = multistage.solve_from_svd(
            u_r, s_vals, vt_mat, qtr, col_scale, rel_ridge=0.0, svd_rel_cutoff=1.0e-12
        )
        assert np.allclose(s_vals, s_d, rtol=1.0e-12, atol=1.0e-12)
        assert np.allclose(x_stream, x_dense, rtol=1.0e-11, atol=1.0e-11)
        assert np.allclose(x_stream_pinv, x_dense_pinv, rtol=1.0e-10, atol=1.0e-10)


def test_coupled_2x2_mode_jvp_matches_full_3d_directional_derivative() -> None:
    """Verify exact coupled 2x2 (cos m phi, sin m phi) JVP with nonzero sin(2m phi) coupling."""

    geom, physics, loss = _sample_geometry_and_physics()
    spec = _sample_stage_spec(
        ball_n_rad=4,
        ball_l_max=3,
        ext_n_rad_inner=4,
        ext_n_rad_outer=4,
        ext_l_full=3,
        ext_l_max=3,
        m_phi_max=2,
        cusp_enrichment=True,
        cusp_kind="spectral",
        cusp_l_max=2,
        cusp_n_rad=3,
        ext_mp_n_rad=3,
        ext_mp_l_max=2,
    )
    grid = multistage.get_grid_system(12, 10, 14, 12, 12, geom, physics, loss, kind="train")
    rng = np.random.default_rng(707)
    w_base = rng.normal(0.0, 0.01, size=model.stage_param_size(spec))
    base_stage = [{"spec": spec, "W": w_base}]
    u0, lap0, bc0 = multistage.evaluate_fields_on_grid(
        base_stage, grid, geom, loss, physics.zPunc
    )
    st0 = multistage.evaluate_residual_state(u0, lap0, bc0, grid, need_derivs=True)
    assert st0["ok"]

    # Pick m = 1 (and verify sin(2*m*phi) coupling term d_cs is strictly nonzero for misaligned spins!).
    m_test = 1
    phi_1d = grid["phi_1d"]
    projs = [
        multistage.projected_mode_potentials_and_rhs(
            m_test, r_p, dn_p, pg["row_weight_on_rh"], phi_1d
        )
        for r_p, dn_p, pg in zip(st0["res_list"], st0["dn_list"], grid["patches"])
    ]
    assert max(float(np.max(np.abs(pr["d_cs"]))) for pr in projs) > 1.0e-4
    rob_proj = multistage.projected_robin_rhs(m_test, bc0, grid["rob"]["row_weight"], phi_1d)
    basis_blocks = multistage._get_mode_basis_blocks(
        m_test, spec, grid, geom, loss, physics.zPunc
    )

    n_c = int(basis_blocks["bc_rob"].shape[0])
    dx = rng.normal(0.0, 1.0, size=2 * n_c)

    # Assemble analytic J @ dx from the streaming chunk iterator.
    jvp_chunks = [
        j_blk @ dx
        for j_blk, _rhs in multistage.iter_coupled_mode_chunks(
            m_test, basis_blocks, projs, rob_proj, qr_chunk_rows=50
        )
    ]
    jvp_analytic = np.concatenate(jvp_chunks)

    # Compute exact projected full-3D directional derivative via central finite difference!
    slices = model.stage_channel_slices(spec)
    c_sl = next((s, e) for m, t, s, e in slices if m == m_test and t == "cos")
    s_sl = next((s, e) for m, t, s, e in slices if m == m_test and t == "sin")
    eps_fd = 1.0e-7

    def _proj_vec(sign: float) -> np.ndarray:
        w_p = w_base.copy()
        w_p[c_sl[0] : c_sl[1]] += sign * eps_fd * dx[:n_c]
        w_p[s_sl[0] : s_sl[1]] += sign * eps_fd * dx[n_c:]
        up, lp, bcp = multistage.evaluate_fields_on_grid(
            [{"spec": spec, "W": w_p}], grid, geom, loss, physics.zPunc
        )
        stp = multistage.evaluate_residual_state(up, lp, bcp, grid, need_derivs=True)
        out_parts: list[np.ndarray] = []
        step = max(1, 50 // 2)
        for r_p, dn_p, pg in zip(stp["res_list"], stp["dn_list"], grid["patches"]):
            pr = multistage.projected_mode_potentials_and_rhs(
                m_test, r_p, dn_p, pg["row_weight_on_rh"], phi_1d
            )
            n_pts = pr["r_cos"].size
            for s0 in range(0, n_pts, step):
                s1 = min(s0 + step, n_pts)
                out_parts.append(np.concatenate((pr["r_cos"][s0:s1], pr["r_sin"][s0:s1])))
        rp = multistage.projected_robin_rhs(m_test, bcp, grid["rob"]["row_weight"], phi_1d)
        out_parts.append(np.concatenate((rp["rb_cos"], rp["rb_sin"])))
        return np.concatenate(out_parts)

    jvp_fd = (_proj_vec(+1.0) - _proj_vec(-1.0)) / (2.0 * eps_fd)
    assert np.allclose(jvp_analytic, jvp_fd, rtol=1.0e-7, atol=1.0e-9)


def test_zero_momentum_zero_spin_exact_u_zero(tmp_path: Path) -> None:
    """Verify exact u == 0 solution when all momenta and spins vanish."""

    stage1 = """[[architecture.stages]]
arch = "multipatch_legendre_ylm"
optimizer = "varpro"
ball_n_rad = 6
ball_l_max = 4
ext_n_rad_inner = 6
ext_n_rad_outer = 4
ext_l_full = 3
ext_l_max = 4
m_phi_max = 2
cusp_enrichment = true
cusp_kind = "spectral"
cusp_l_max = 2
cusp_n_rad = 4
ext_tail_feature = true
ext_mp_n_rad = 4
ext_mp_l_max = 2
ball_Nxx0 = 16
ball_Nxx1 = 12
ext_Nxx0 = 20
ext_Nxx1 = 14
Nxx2 = 8
v_cycles = 1
"""
    zeros = {k: 0.0 for k in ("P0_x", "P0_y", "P0_z", "P1_x", "P1_y", "P1_z", "S0_x", "S0_y", "S0_z", "S1_x", "S1_y", "S1_z")}
    cfg_path = _write_sample_toml(tmp_path / "zero.toml", stages_toml=stage1, physics_overrides=zeros)
    run = config.load(cfg_path)
    res = multistage.train_multistage(run, tmp_path / "out_zero")
    pts = np.asarray([[0.2, -0.3, 5.1], [2.2, 1.1, 6.0], [1.0, 2.0, -4.5], [8.0, -3.0, 4.0]])
    u_val = model.forward_cartesian_numpy(
        res["params"], pts[:, 0], pts[:, 1], pts[:, 2], run.geometry, run.physics.zPunc
    )
    assert float(np.max(np.abs(u_val))) == 0.0
    assert res["diagnostics"]["audit"]["audit_total_weighted_l2"] == 0.0


def test_checkpoint_roundtrip_resume_equivalence_export_and_rejection(tmp_path: Path) -> None:
    """Verify atomic float64 checkpoints, coeff export, resumed==uninterrupted, parent SHA, and rejections."""

    stage1 = """[[architecture.stages]]
arch = "multipatch_legendre_ylm"
optimizer = "varpro"
ball_n_rad = 6
ball_l_max = 4
ext_n_rad_inner = 6
ext_n_rad_outer = 4
ext_l_full = 3
ext_l_max = 4
m_phi_max = 2
cusp_enrichment = true
cusp_kind = "spectral"
cusp_l_max = 2
cusp_n_rad = 4
ext_tail_feature = true
ext_mp_n_rad = 4
ext_mp_l_max = 2
ball_Nxx0 = 18
ball_Nxx1 = 12
ext_Nxx0 = 22
ext_Nxx1 = 14
Nxx2 = 8
v_cycles = 1
"""
    stage2 = """[[architecture.stages]]
arch = "multipatch_legendre_ylm"
optimizer = "varpro"
ball_n_rad = 8
ball_l_max = 5
ext_n_rad_inner = 8
ext_n_rad_outer = 6
ext_l_full = 4
ext_l_max = 5
m_phi_max = 2
cusp_enrichment = true
cusp_kind = "spectral"
cusp_l_max = 2
cusp_n_rad = 5
ext_tail_feature = true
ext_mp_n_rad = 5
ext_mp_l_max = 3
ball_Nxx0 = 20
ball_Nxx1 = 14
ext_Nxx0 = 24
ext_Nxx1 = 16
Nxx2 = 8
v_cycles = 1
"""
    cfg1_path = _write_sample_toml(tmp_path / "s1.toml", stages_toml=stage1)
    cfg2_path = _write_sample_toml(tmp_path / "s2.toml", stages_toml=stage1 + "\n" + stage2)
    run1 = config.load(cfg1_path)
    run2 = config.load(cfg2_path)

    # Uninterrupted 2-stage run vs 1-stage prefix + resumed 2-stage continuation.
    res_unint = multistage.train_multistage(run2, tmp_path / "uninterrupted")
    res_p1 = multistage.train_multistage(run1, tmp_path / "prefix")
    res_resumed = multistage.train_multistage(
        run2, tmp_path / "resumed", resume_checkpoint=res_p1["checkpoint_path"]
    )
    assert res_resumed["metadata"]["parent_checkpoint_sha256"] == res_p1["checkpoint_sha256"]

    pts = np.asarray(
        [[0.2, -0.1, 5.3], [2.1, 1.0, 5.9], [-0.4, 0.2, -4.7], [7.5, -4.2, 2.3]],
        dtype=np.float64,
    )
    u_unint = model.forward_cartesian_numpy(
        res_unint["params"], pts[:, 0], pts[:, 1], pts[:, 2], run2.geometry, run2.physics.zPunc
    )
    u_resumed = model.forward_cartesian_numpy(
        res_resumed["params"], pts[:, 0], pts[:, 1], pts[:, 2], run2.geometry, run2.physics.zPunc
    )
    assert np.allclose(u_unint, u_resumed, rtol=1.0e-13, atol=1.0e-14)

    # Checkpoint round-trip + physical coefficient export & reconstruction.
    loaded_params, loaded_meta, _ = checkpoint.load_for_run(run2, res_resumed["checkpoint_path"])
    u_loaded = model.forward_cartesian_numpy(
        loaded_params, pts[:, 0], pts[:, 1], pts[:, 2], run2.geometry, run2.physics.zPunc
    )
    assert np.allclose(u_loaded, u_resumed, rtol=0.0, atol=1.0e-15)

    exported = checkpoint.export_physical_coefficients(loaded_params, run2)
    rebuilt = checkpoint.reconstruct_params_from_export(exported)
    u_rebuilt = model.forward_cartesian_numpy(
        rebuilt, pts[:, 0], pts[:, 1], pts[:, 2], run2.geometry, run2.physics.zPunc
    )
    assert np.allclose(u_rebuilt, u_resumed, rtol=0.0, atol=1.0e-15)

    # Reject incompatible outer_robin_mode and incompatible prefix basis spec.
    cfg_mono = config.load(
        _write_sample_toml(
            tmp_path / "s2_mono.toml",
            stages_toml=stage1 + "\n" + stage2,
            outer_robin_mode="monopole_first_order",
        )
    )
    with pytest.raises(ValueError, match="outer_robin_mode"):
        checkpoint.validate_resume(cfg_mono, loaded_meta)

    cfg_bad_basis = config.load(
        _write_sample_toml(
            tmp_path / "s2_bad.toml",
            stages_toml=stage1.replace("ball_n_rad = 6", "ball_n_rad = 7") + "\n" + stage2,
        )
    )
    with pytest.raises(ValueError, match="stage 0 basis"):
        checkpoint.validate_resume(cfg_bad_basis, loaded_meta)


def test_evaluate_cli_selects_cartesian_columns_from_6col_and_3col_and_npz(tmp_path: Path) -> None:
    """Verify evaluate.py uses cols 3:6 for 6-col tables with deliberately distinct native vs Cartesian cols."""

    stage1 = """[[architecture.stages]]
arch = "multipatch_legendre_ylm"
optimizer = "varpro"
ball_n_rad = 5
ball_l_max = 3
ext_n_rad_inner = 5
ext_n_rad_outer = 4
ext_l_full = 3
ext_l_max = 3
m_phi_max = 1
cusp_enrichment = false
ext_tail_feature = true
ext_mp_n_rad = 3
ext_mp_l_max = 2
ball_Nxx0 = 14
ball_Nxx1 = 10
ext_Nxx0 = 16
ext_Nxx1 = 12
Nxx2 = 6
v_cycles = 1
"""
    cfg_path = _write_sample_toml(tmp_path / "eval.toml", stages_toml=stage1)
    run = config.load(cfg_path)
    res = multistage.train_multistage(run, tmp_path / "eval_run")

    # Deliberately distinct native cols 0:3 vs Cartesian cols 3:6!
    xyz = np.asarray([[0.3, -0.4, 5.2], [2.4, 1.2, 6.1], [9.0, -5.0, -2.0]], dtype=np.float64)
    fake_native = np.asarray([[0.11, 0.22, 0.33], [0.44, 0.55, 0.66], [0.77, 0.88, 0.99]], dtype=np.float64)
    expected = model.forward_cartesian_numpy(
        res["params"], xyz[:, 0], xyz[:, 1], xyz[:, 2], run.geometry, run.physics.zPunc
    )

    p3 = tmp_path / "pts3.txt"
    np.savetxt(p3, xyz)
    out3 = evaluate.evaluate_checkpoint(run, res["checkpoint_path"], p3, tmp_path / "out3.txt")
    t3 = np.loadtxt(out3, comments="#", ndmin=2)
    assert t3.shape == (3, 4)
    assert np.allclose(t3[:, 3], expected, rtol=1.0e-14, atol=1.0e-15)

    p6 = tmp_path / "pts6.txt"
    np.savetxt(p6, np.hstack((fake_native, xyz)))
    out6 = evaluate.evaluate_checkpoint(run, res["checkpoint_path"], p6, tmp_path / "out6.txt")
    t6 = np.loadtxt(out6, comments="#", ndmin=2)
    assert t6.shape == (3, 7)
    assert np.allclose(t6[:, :3], fake_native)
    assert np.allclose(t6[:, 3:6], xyz)
    assert np.allclose(t6[:, 6], expected, rtol=1.0e-14, atol=1.0e-15)

    pnpz = tmp_path / "pts.npz"
    np.savez(pnpz, x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2])
    out_npz = evaluate.evaluate_checkpoint(run, res["checkpoint_path"], pnpz, tmp_path / "out_npz.txt")
    tn = np.loadtxt(out_npz, comments="#", ndmin=2)
    assert np.allclose(tn[:, 3], expected, rtol=1.0e-14, atol=1.0e-15)


def test_load_solver_physics_and_so2_rotation_covariance_and_ssbroyden_smoke(tmp_path: Path) -> None:
    """Verify physics-only loader, z-axis SO(2) rotation covariance, and float64 SSBroyden smoke."""

    stage1 = """[[architecture.stages]]
arch = "multipatch_legendre_ylm"
optimizer = "varpro"
ball_n_rad = 6
ball_l_max = 4
ext_n_rad_inner = 6
ext_n_rad_outer = 4
ext_l_full = 3
ext_l_max = 4
m_phi_max = 2
cusp_enrichment = true
cusp_kind = "spectral"
cusp_l_max = 2
cusp_n_rad = 4
ext_tail_feature = true
ext_mp_n_rad = 4
ext_mp_l_max = 2
ball_Nxx0 = 18
ball_Nxx1 = 12
ext_Nxx0 = 22
ext_Nxx1 = 14
Nxx2 = 12
v_cycles = 2
"""
    cfg_a = _write_sample_toml(tmp_path / "rot_a.toml", stages_toml=stage1)
    # Physics-only loader must accept MultiPatchSinhSpherical TOML cleanly!
    phys_loaded = load_solver_physics(cfg_a)
    assert phys_loaded["zPunc"] == 5.0 and phys_loaded["bare_mass_0"] == 0.55

    # Rotate transverse momenta and spins by phi_0 = 0.73 rad about z-axis.
    phi0 = 0.73
    cp, sp = math.cos(phi0), math.sin(phi0)

    def _rot_xy(vx: float, vy: float) -> tuple[float, float]:
        return cp * vx - sp * vy, sp * vx + cp * vy

    p0x, p0y = _rot_xy(phys_loaded["P0_x"], phys_loaded["P0_y"])
    p1x, p1y = _rot_xy(phys_loaded["P1_x"], phys_loaded["P1_y"])
    s0x, s0y = _rot_xy(phys_loaded["S0_x"], phys_loaded["S0_y"])
    s1x, s1y = _rot_xy(phys_loaded["S1_x"], phys_loaded["S1_y"])
    cfg_b = _write_sample_toml(
        tmp_path / "rot_b.toml",
        stages_toml=stage1,
        physics_overrides={
            "P0_x": p0x, "P0_y": p0y,
            "P1_x": p1x, "P1_y": p1y,
            "S0_x": s0x, "S0_y": s0y,
            "S1_x": s1x, "S1_y": s1y,
        },
    )
    run_a = config.load(cfg_a)
    run_b = config.load(cfg_b)
    res_a = multistage.train_multistage(run_a, tmp_path / "out_a")
    res_b = multistage.train_multistage(run_b, tmp_path / "out_b")

    pts_a = np.asarray(
        [[0.4, -0.3, 5.2], [2.1, 0.9, 6.1], [-1.3, 1.5, -3.9], [6.5, -2.1, 3.3]],
        dtype=np.float64,
    )
    pts_b = np.column_stack(
        (cp * pts_a[:, 0] - sp * pts_a[:, 1], sp * pts_a[:, 0] + cp * pts_a[:, 1], pts_a[:, 2])
    )
    ua = model.forward_cartesian_numpy(
        res_a["params"], pts_a[:, 0], pts_a[:, 1], pts_a[:, 2], run_a.geometry, run_a.physics.zPunc
    )
    ub = model.forward_cartesian_numpy(
        res_b["params"], pts_b[:, 0], pts_b[:, 1], pts_b[:, 2], run_b.geometry, run_b.physics.zPunc
    )
    rel_diff = float(np.linalg.norm(ua - ub) / np.linalg.norm(ua))
    assert rel_diff < 1.0e-5

    # Float64 SSBroyden smoke test via shared vendored runtime (2-component split >= 2 DOF).
    grid = multistage.get_grid_system(12, 8, 14, 10, 8, run_a.geometry, run_a.physics, run_a.loss, kind="train")
    u_p, lap_p, bc_p = multistage.evaluate_fields_on_grid(
        res_a["params"]["stages"], grid, run_a.geometry, run_a.loss, run_a.physics.zPunc
    )
    sb = ssbroyden_trainer.run_ssbroyden_stage_scale_polish(
        [np.stack((0.6 * arr, 0.4 * arr), axis=0) for arr in u_p],
        [np.stack((0.6 * arr, 0.4 * arr), axis=0) for arr in lap_p],
        [np.stack((0.6 * bc_p, 0.4 * bc_p), axis=0)],
        [pg["row_weight_on_rh"] for pg in grid["patches"]],
        grid["rob"]["row_weight"],
        list(grid["sources"]),
        max_steps=8,
    )
    assert sb["best_params"].dtype == np.float64
    assert math.isfinite(sb["best_loss"]) and sb["best_loss"] <= sb["initial_loss"] + 1.0e-12


def test_evaluate_tpspec01_cancellation_free_matches_clenshaw_chebyshev(tmp_path: Path) -> None:
    """Verify optional Python TPSPEC01 evaluator matches canonical Clenshaw chebev + fourev."""

    n1, n2, n3 = 6, 6, 6
    b = 5.0
    rng = np.random.default_rng(202612)
    coeffs = rng.normal(0.0, 0.35, size=(n3, n2, n1)).astype("<f8")

    # Pack a valid version-1 TPSPEC01 binary with nonzero j >= 2 Chebyshev and Fourier modes.
    physics_15 = (
        0.5, 0.4, b,
        0.09, 0.0, -0.001, -0.09, 0.0, 0.001,
        0.0, 0.09, 0.0, 0.0, -0.09, 0.0,
    )
    spectral_6 = (1.0e-12, 1.0e-14, 1.0e-15, 0.52, 0.41, 0.99)
    header_bytes = TP_BINARY_HEADER.pack(
        TP_BINARY_MAGIC,
        TP_BINARY_VERSION,
        n1,
        n2,
        n3,
        n1 * n2 * n3,
        *physics_15,
        *spectral_6,
    )
    tp_path = tmp_path / "synthetic.bin"
    tp_path.write_bytes(header_bytes + coeffs.tobytes())

    def _clenshaw_chebev(c_vec: np.ndarray, y: float) -> float:
        dj = 0.0
        djp1 = 0.0
        for j in range(c_vec.size - 1, 0, -1):
            djp2 = djp1
            djp1 = dj
            dj = 2.0 * y * djp1 - djp2 + float(c_vec[j])
        return y * dj - djp1 + 0.5 * float(c_vec[0])

    def _fourev(u_vec: np.ndarray, phi: float) -> float:
        m_half = u_vec.size // 2
        res = 0.5 * (float(u_vec[0]) + float(u_vec[m_half]) * math.cos(float(m_half) * phi))
        for l_idx in range(1, m_half):
            ang = float(l_idx) * phi
            res += float(u_vec[l_idx]) * math.cos(ang) + float(u_vec[m_half + l_idx]) * math.sin(ang)
        return res

    pts = np.asarray(
        [
            [0.3, -0.4, 5.2],
            [-1.7, 2.1, -3.4],
            [6.4, 3.2, 1.5],
            [0.0, 0.0, 7.25],
            [4.0e4, -3.0e4, 8.66e4],
        ],
        dtype=np.float64,
    )
    pred = relative_l2_twopunctures.evaluate_tpspec01_cancellation_free(tp_path, pts)

    expected = np.empty(pts.shape[0], dtype=np.float64)
    for idx, (px, py, pz) in enumerate(pts):
        xs, ys, zs = pz / b, px / b, py / b
        rs = math.hypot(ys, zs)
        rs2 = ys * ys + zs * zs
        phi = math.atan2(zs, ys)
        if phi < 0.0:
            phi += 2.0 * math.pi
        aux1 = 0.5 * (xs * xs + rs2 - 1.0)
        aux2 = math.hypot(aux1, rs)
        if aux1 >= 0.0:
            plus_t = aux1 + aux2
            minus_t = rs2 / plus_t if plus_t > 0.0 else 0.0
        else:
            diff_n = -aux1 + aux2
            plus_t = rs2 / diff_n if diff_n > 0.0 else 0.0
            minus_t = diff_n
        X = math.asinh(math.sqrt(max(plus_t, 0.0)))
        R = math.asin(min(1.0, math.sqrt(max(minus_t, 0.0))))
        if xs < 0.0:
            R = math.pi - R
        a_minus_1 = (-4.0 * math.exp(-X)) / (1.0 + math.exp(-X))
        A = 1.0 + a_minus_1
        B = math.tan(0.5 * R - 0.25 * math.pi)
        v_k = np.empty(n3, dtype=np.float64)
        for k in range(n3):
            v_j = np.array([_clenshaw_chebev(coeffs[k, j, :], A) for j in range(n2)], dtype=np.float64)
            v_k[k] = _clenshaw_chebev(v_j, B)
        expected[idx] = a_minus_1 * _fourev(v_k, phi)

    assert np.allclose(pred, expected, rtol=1.0e-14, atol=1.0e-15)
