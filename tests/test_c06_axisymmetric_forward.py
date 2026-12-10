"""Regression test for mixed-stage field scoring on full azimuthal rings."""

from types import SimpleNamespace

import numpy as np

from pinndorama.solvers.punctures_3d import c06_sweep_score, config, model


def test_axisymmetric_stage_contracted_once_per_meridian(monkeypatch):
    geometry = config.Geometry(AMAX=1e6, bScale=5.0, SINHWAA=0.07)
    fourier = dict(arch="azimuthal_fourier_rf_tanh", n_core=2, n_outer=1,
                   k_full=2, k_max=3, m_phi_max=2)
    ridge = dict(arch="rf_tanh_3d", width=5, m_phi_max=0)
    rng = np.random.default_rng(503)
    stages = [
        dict(spec, eps=0.24, W=rng.normal(size=model.readout_param_size(spec)),
             theta=rng.normal(size=model.trunk_param_size(spec)))
        for spec in (fourier, ridge)
    ]
    params = {"kind": "multistage", "stages": stages}
    x0 = np.array([0., 0.2, 0.9])
    x1 = np.array([0., 1.4, np.pi])
    phi = np.linspace(-2.7, 1.1, 7)
    grids = np.meshgrid(x0, x1, phi, indexing="ij")
    expected = model.forward_numpy(params, np.column_stack([g.ravel() for g in grids]), geometry)
    expected = expected.reshape(x0.size * x1.size, phi.size)
    assert np.max(np.ptp(expected, axis=1)) > 0

    contractions = []
    evaluate = model.eval_stage_contracted

    def count(x0, x1, phi, *args, **kwargs):
        contractions.append(len(phi))
        return evaluate(x0, x1, phi, *args, **kwargs)

    monkeypatch.setattr(model, "eval_stage_contracted", count)
    tensor = model.forward_tensor_grid_numpy(params, x0, x1, phi, geometry)
    g0, g1 = np.meshgrid(x0, x1, indexing="ij")
    rings = model.forward_meridian_phi_numpy(params, g0.ravel(), g1.ravel(), phi, geometry)
    np.testing.assert_allclose(tensor.reshape(expected.shape), expected, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(rings, expected, rtol=1e-13, atol=1e-14)
    assert contractions == [g0.size, g0.size]


def test_native_flux_matches_constant_raw_readout():
    config.enable_jax_x64()
    geometry = config.Geometry(AMAX=10.0, bScale=5.0, SINHWAA=0.07)
    stage = dict(arch="rf_tanh_3d", width=1, m_phi_max=0,
                 W=np.array([2.0, 0.0]), eps=0.5, theta=np.ones(3))
    params = {"kind": "multistage", "stages": [stage]}
    radius = geometry.AMAX
    phi = np.linspace(-np.pi, np.pi, 4, endpoint=False)
    theta = (np.arange(6) + 0.5) * np.pi / 6
    ring_rho, ring_z = np.array([1.0]), np.array([-3.])
    grid = {
        "phi_1d": phi, "dphi": 2 * np.pi / len(phi),
        "patches": [{"pu": {"rho": ring_rho, "z": ring_z},
                     "p_coverage": 1., "J": np.ones(1), "dxi": 4*np.pi/len(phi)}],
        "sources": [{"factored": False, "psi_bg": np.ones(1), "a2_3d": np.full((1, len(phi)), 8.)}],
        "rob": {"r": radius, "sin_theta": np.sin(theta), "cos_theta": np.cos(theta)},
    }
    result = c06_sweep_score._native_flux(SimpleNamespace(geometry=geometry), params, grid, {"ext_n1": 6})
    solid = np.pi / 12 * np.sum(np.sin(theta))
    flux = solid * radius**3 / (1 + radius**2)**1.5
    source = (1 + 1 / np.sqrt(1 + ring_rho[0]**2 + ring_z[0]**2))**-7
    np.testing.assert_allclose(result["source_integral_over_4pi"], source, rtol=1e-13)
    np.testing.assert_allclose(result["minus_outward_flux_over_4pi"], flux, rtol=1e-13)
    np.testing.assert_allclose(result["hamiltonian_source_minus_flux"], source - flux, rtol=1e-13)
