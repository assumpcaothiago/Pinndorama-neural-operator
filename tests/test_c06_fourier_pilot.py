"""Manufactured sign, parity and mode-coupling checks for the Fourier defect pilot."""

import numpy as np
import pytest

from pinndorama.solvers.punctures_3d import config, defect_pilot, fourier_pilot, operator


def _system(n, nphi=21):
    geo = config.Geometry(AMAX=8.0, bScale=1.2, SINHWAA=0.65)
    h0, h1 = 1/n, np.pi/n
    x0, x1 = (np.arange(n) + 0.5)*h0, (np.arange(n) + 0.5)*h1
    s, t = (x.ravel() for x in np.meshgrid(x0, x1, indexing="ij"))
    pde = operator.precompute_2d_meridian_coefficients(s, t, geo, compute_source=False)
    robin = operator.precompute_outer_robin_2d_coefficients(np.ones(n), x1, geo)
    phi = -np.pi + (np.arange(nphi) + 0.5) * (2*np.pi/nphi)
    grid = dict(xx0_1d=x0, xx1_1d=x1, xx2_1d=phi, pde=pde, rob=robin)
    return grid, s, t, phi, h0, h1


def _jets(s, t, m):
    a = np.pi/2
    if m == 0:
        radial, dr, ddr = np.cos(2*a*s), -2*a*np.sin(2*a*s), -4*a*a*np.cos(2*a*s)
        polar, dt, ddt = np.cos(2*t), -2*np.sin(2*t), -4*np.cos(2*t)
    elif m == 1:
        radial, dr, ddr = np.sin(a*s), a*np.cos(a*s), -a*a*np.sin(a*s)
        polar, dt, ddt = np.sin(t), np.cos(t), -np.sin(t)
    else:
        radial, dr, ddr = np.sin(a*s)**2, a*np.sin(2*a*s), 2*a*a*np.cos(2*a*s)
        polar, dt, ddt = np.sin(t)**2, np.sin(2*t), 2*np.cos(2*t)
    return radial*polar, dr*polar, ddr*polar, radial*dt, radial*ddt


def test_full_real_fourier_newton_has_second_order_convergence():
    errors = []
    for n in (20, 40, 80):
        grid, s, t, phi, h0, h1 = _system(n)
        pde, rb = grid["pde"], grid["rob"]
        reaction = -(0.4 * pde["J"][:, None]) * (1 + 0.35*np.sin(phi) + 0.3*np.cos(2*phi))
        total = np.zeros_like(reaction)
        boundary = np.zeros((n, len(phi)))
        truth = []
        for m in (0, 1, 2):
            v, ds, dss, dt, dtt = _jets(s, t, m)
            v_face, ds_face, _, dt_face, _ = _jets(np.ones(n), grid["xx1_1d"], m)
            linear = (pde["k00"]*dss + pde["k0"]*ds + pde["k11"]*dtt + pde["k1"]*dt
                      + (pde["k_f"] - m*m*pde["k22"])*v)
            robin = rb["rob_c0"]*ds_face + rb["rob_c1"]*dt_face + rb["rob_cf"]*v_face
            # Deliberately use sine-dominated odd error and arbitrary phases.
            c, d = ((1, 0), (-0.3, 0.8), (0.4, -0.6))[m]
            wave = c*np.cos(m*phi) + d*np.sin(m*phi)
            total += linear[:, None]*wave + reaction*(v*pde["inv_s"])[:, None]*wave
            boundary += robin[:, None]*wave
            truth.append(c*v)
            if m:
                truth.append(d*v)
        raw, _, _, _, history = fourier_pilot._coupled_correction(
            grid, h0, h1, reaction, -total, -boundary, 2
        )
        assert history[-1] <= 1e-9
        assert len(history) > 2  # azimuth-dependent reaction required cross-mode updates
        error = (raw[:, :-1].reshape(5, -1) - truth) * pde["inv_s"]
        errors.append(np.max(np.abs(error), axis=1))
    np.testing.assert_array_less(errors[1], 0.34*errors[0])
    np.testing.assert_array_less(errors[2], 0.34*errors[1])


def test_axisymmetric_limit_matches_existing_pilot_and_rejects_nyquist():
    grid, _, _, phi, h0, h1 = _system(14, 16)
    rng = np.random.default_rng(954)
    reaction = -grid["pde"]["J"][:, None] * (1 + 0.2*np.cos(phi))
    residual = rng.normal(size=reaction.shape)
    bc = rng.normal(size=(14, len(phi)))
    expected = defect_pilot._solve_raw_correction(
        grid, h0, h1, reaction.mean(axis=1), residual.mean(axis=1), bc.mean(axis=1)
    )
    raw, _, _, _, _ = fourier_pilot._coupled_correction(grid, h0, h1, reaction, residual, bc, 0)
    np.testing.assert_allclose(raw[0, :-1], expected, rtol=2e-12, atol=2e-13)
    with pytest.raises(ValueError, match="sine/cosine"):
        fourier_pilot._coupled_correction(grid, h0, h1, reaction, residual, bc, 8)
