"""Manufacture raw modes of both parities with nonzero drift and oblique Robin terms."""
import numpy as np
import pytest

from pinndorama.solvers.punctures_3d import pn_native_stencil


def manufactured(n, m):
    h, dt = 1./n, np.pi/n
    x, t = np.meshgrid((np.arange(n+1)+.5)*h, (np.arange(n)+.5)*dt, indexing="ij")
    k, l = 2.13, 3
    def tensor(x, t):
        if m == 2:
            return 1-np.cos(k*x), k*np.sin(k*x), k*k*np.cos(k*x), 1-np.cos(2*t), 2*np.sin(2*t), 4*np.cos(2*t)
        if m % 2:
            return np.sin(k*x), k*np.cos(k*x), -k*k*np.sin(k*x), np.sin(l*t), l*np.cos(l*t), -l*l*np.sin(l*t)
        return np.cos(k*x), -k*np.sin(k*x), -k*k*np.cos(k*x), np.cos(l*t), -l*np.sin(l*t), -l*l*np.cos(l*t)
    a, ax, axx, c, ct, ctt = tensor(x,t)
    raw = a*c
    def arr(x):
        return np.ravel(x[:-1])
    cf = dict(k00=arr(.71+.04*x), k11=arr(.31+.03*np.cos(t)), k0=arr(.63+.2*x), k1=arr(.47+.05*np.sin(t)),
              k22=arr(.21+.04*x), k_f=arr(-.17+.05*x), inv_s=arr(.9+.03*x))
    reaction = arr(.36-.1*x+.025*np.cos(t))
    exact = (cf["k00"]*arr(axx*c)+cf["k11"]*arr(a*ctt)+cf["k0"]*arr(ax*c)+cf["k1"]*arr(a*ct)
             + (cf["k_f"]-m*m*cf["k22"]+reaction*cf["inv_s"])*arr(raw))
    theta = t[0]
    rb = dict(rob_cf=1+.15*np.sin(theta), rob_c0=.7+.08*np.sin(theta), rob_c1=.21+.03*np.cos(theta))
    a, ax, _, c, ct, _ = tensor(1., theta)
    rob = rb["rob_cf"]*a*c + rb["rob_c0"]*ax*c + rb["rob_c1"]*a*ct
    grid = dict(xx0_1d=x[:-1,0], xx1_1d=theta, pde=cf, rob=rb)
    return grid, h, dt, reaction, raw, exact, rob


def errors(n, m):
    grid, h, dt, reaction, raw, exact, rob = manufactured(n, m)
    got = pn_native_stencil.matrix(grid,h,dt,reaction,m)@raw.ravel()
    cell = (got[:n*n]-exact).reshape(n,n)
    return np.array([np.max(abs(cell[2:-2,2:-2])), np.max(abs(cell[:2,:])), np.max(abs(cell[:,[0,1,-2,-1]])),
                     np.max(abs(cell[-1,:])), np.max(abs(got[n*n:]-rob))])


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_fourth_order_native_operator_and_robin(mode):
    samples = np.array([errors(n, mode) for n in (24, 48, 96)])
    orders = np.log2(samples[:-1]/samples[1:])
    assert np.min(orders) > 3.65, (mode, samples, orders)


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_manufactured_fourth_order_solution(mode):
    from pinndorama.solvers.punctures_3d.pn_newton_modes import solve_modes

    discrepancies = []
    for n in (16, 32, 64):
        grid, h, dt, reaction, raw, exact, robin = manufactured(n, mode)
        phi = (np.arange(7)+.5)*2*np.pi/7
        grid["xx2_1d"] = phi
        # Both quadratures see the same continuous manufactured differential equations.
        phase = np.cos(mode*phi)+.31*np.sin(mode*phi)
        modes, _, _, _ = solve_modes(grid, h, dt, reaction[:, None]*np.ones_like(phi),
                                    (-exact[:, None]*phase)[...,None], (-robin[:, None]*phase)[...,None],
                                    mode, mode_matrix=pn_native_stencil.matrix)
        numerical = modes[0, 0 if mode == 0 else 2*mode-1]
        if mode:
            np.testing.assert_allclose(modes[0, 2*mode], .31*numerical, atol=2e-10)
        discrepancies.append(np.linalg.norm(numerical-raw)/np.linalg.norm(raw))
    orders = np.log2(np.array(discrepancies[:-1])/discrepancies[1:])
    assert min(orders) > 3.5, discrepancies
