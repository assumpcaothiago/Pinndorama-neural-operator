"""Check the binary Newton inverse and two mass directions against a dense physical stencil."""
import numpy as np
import pytest

from pinndorama.solvers.punctures_3d.pn_newton_modes import solve_modes


def _fixture():
    n0, n1, nphi = 4, 5, 9
    h0, h1 = 1/n0, np.pi/n1
    x, t = np.meshgrid((np.arange(n0)+.5)*h0, (np.arange(n1)+.5)*h1, indexing="ij")
    phi = 2*np.pi*(np.arange(nphi)+.21)/nphi
    x, t = x.ravel(), t.ravel()
    grid = dict(xx0_1d=x[::n1], xx1_1d=t[:n1], xx2_1d=phi,
                pde=dict(k00=.7+.1*x, k11=.3+.02*np.cos(t), k0=.18*x, k1=.08*np.cos(t),
                         k22=.23+.02*x, k_f=-.9-.1*x, inv_s=.7+.15*np.sin(t)),
                rob=dict(rob_cf=1+.1*np.sin(t[:n1]), rob_c0=.8+.05*np.cos(t[:n1]),
                         rob_c1=.12*np.cos(t[:n1])))
    reaction = -(.7+.06*x[:, None])*(1+.17*np.sin(phi)+.08*np.cos(2*phi-.42))
    return grid, h0, h1, reaction


def _basis(phi):
    return np.stack((np.ones_like(phi), np.cos(phi), np.sin(phi), np.cos(2*phi), np.sin(2*phi)))


def _stencil(grid, h0, h1, modes):
    """Apply the meridional finite differences in physical azimuth, before Galerkin projection."""
    phi = grid["xx2_1d"]
    field = np.einsum("mrt,mp->rtp", modes, _basis(phi))
    reflected = np.einsum("mrt,mp->rtp", modes, _basis(phi + np.pi))
    dphi2 = np.einsum("m,mrt,mp->rtp", [0., -1., -1., -4., -4.], modes, _basis(phi))
    base = field[:-1]
    left = np.concatenate((reflected[0:1], field[:-2]))
    right = field[1:]
    down = np.concatenate((reflected[:, :1], field[:, :-1]), axis=1)
    up = np.concatenate((field[:, 1:], reflected[:, -1:]), axis=1)
    cells, nphi = base.reshape(-1, len(phi)).shape
    def term(key, values):
        return grid["pde"][key][:, None] * values.reshape(cells, nphi)
    lap = (term("k00", (right-2*base+left)/h0**2) + term("k0", (right-left)/(2*h0))
           + term("k11", (up[:-1]-2*base+down[:-1])/h1**2)
           + term("k1", (up[:-1]-down[:-1])/(2*h1)) + term("k22", dphi2[:-1])
           + term("k_f", base))
    cf, c0, c1 = (grid["rob"][k][:, None] for k in ("rob_cf", "rob_c0", "rob_c1"))
    robin = (cf*.5*(field[-1]+field[-2]) + c0*(field[-1]-field[-2])/h0
             + c1*(up[-1]-down[-1]+up[-2]-down[-2])/(4*h1))
    return lap, robin, term("inv_s", base)


def _dense_system(grid, h0, h1, reaction):
    shape = (5, len(grid["xx0_1d"])+1, len(grid["xx1_1d"]))
    projector = np.linalg.pinv(_basis(grid["xx2_1d"]))  # samples to mode coefficients
    def coefficients(values):
        return (values @ projector).T.ravel()
    columns = []
    for col in np.eye(np.prod(shape)):
        lap, bc, physical = _stencil(grid, h0, h1, col.reshape(shape))
        columns.append(coefficients(np.concatenate((lap + reaction*physical, bc))))
    return np.column_stack(columns), coefficients, shape


def test_coupled_sources_against_independent_dense_phi_stencil():
    grid, h0, h1, reaction = _fixture()
    matrix, project, shape = _dense_system(grid, h0, h1, reaction)
    rng = np.random.default_rng(115903)
    scale = np.array([1., 4e-7, 3e3])
    cell = rng.standard_normal((*reaction.shape, 3)) * scale
    bc = rng.standard_normal((shape[-1], reaction.shape[1], 3)) * scale
    modes, jlap, robin, history = solve_modes(grid, h0, h1, reaction, cell, bc, 2)
    assert modes.shape == (3, *shape) and jlap.shape == cell.shape and robin.shape == bc.shape
    measured = []
    rhs = np.stack([project(np.concatenate((cell[:, :, i], bc[:, :, i]))) for i in range(3)], axis=1)
    reference = np.linalg.solve(matrix, -rhs)
    for i in range(3):
        lap, boundary, _ = _stencil(grid, h0, h1, modes[i])
        np.testing.assert_allclose(jlap[:, :, i]/scale[i], lap/scale[i], rtol=1e-10, atol=2e-13)
        np.testing.assert_allclose(robin[:, :, i]/scale[i], boundary/scale[i], rtol=1e-10, atol=2e-13)
        observed = modes[i].ravel()
        assert np.linalg.norm(observed-reference[:, i]) / np.linalg.norm(reference[:, i]) < 3e-9
        measured.append(np.linalg.norm(matrix@observed+rhs[:, i])/np.linalg.norm(rhs[:, i]))
    assert len(history) > 2  # asymmetry in phi couples different Fourier modes
    np.testing.assert_array_equal(history[0], np.ones(3))
    np.testing.assert_allclose(history[-1], measured, rtol=5e-4, atol=5e-14)
    assert max(measured) <= 1.001e-9


def test_angular_resolution_requires_paired_channels():
    grid, h0, h1, reaction = _fixture()
    shape = (*reaction.shape, 3)
    with pytest.raises(ValueError, match="quadrature"):
        solve_modes(grid, h0, h1, reaction, np.zeros(shape), np.zeros((5, 9, 3)), 5)


def test_coupled_modes_and_mass_schur_match_one_augmented_dense_solve():
    from pinndorama.solvers.punctures_3d.pn_newton_teacher import mass_response

    grid, h0, h1, reaction = _fixture()
    matrix, project, shape = _dense_system(grid, h0, h1, reaction)
    rng = np.random.default_rng(5858)
    n = matrix.shape[0]
    # Map raw modes into two physical focal values. Each linear functional samples
    # radial/polar corners, weighting the first two radii for a center extrapolation.
    focal = np.zeros((2, *shape))
    for i, j in enumerate((0, -1)):
        focal[i, 0, 0, j], focal[i, 0, 1, j] = 1.125, -.125
    focal = focal.reshape(2, n)
    mass = np.array([.57, .18])
    amplitudes = np.array([1.37, 1.12])
    separation = 10.
    d_target_dm = np.diag(amplitudes) + np.tile(mass[::-1], (2, 1))/(2*separation)
    d_target_du = np.diag(mass)
    dm_du = np.linalg.solve(d_target_dm, -d_target_du)

    base_rhs = rng.standard_normal(reaction.shape)
    nx, nphi = reaction.shape
    radius = np.linspace(.34, 12., nx)
    greens = np.column_stack((.5/radius, .5/radius[::-1]))
    source_m = reaction[:, :, None] * greens[:, None, :]
    cell = np.concatenate((base_rhs[:, :, None], source_m), axis=2)
    boundary = np.zeros((shape[-1], nphi, 3))
    boundary[:, :, 0] = rng.standard_normal((shape[-1], nphi))
    rhs = np.stack([project(np.concatenate((cell[:, :, i], boundary[:, :, i]))) for i in range(3)], axis=1)

    # Differentiate the target masses directly as the final two rows, avoiding Schur elimination.
    augmented = np.block([[matrix, rhs[:, 1:]], [d_target_du @ focal, d_target_dm]])
    expected = np.linalg.solve(augmented, np.r_[-rhs[:, 0], 0., 0.])
    modes, _, _, _ = solve_modes(grid, h0, h1, reaction, cell, boundary, 2)
    responses = modes.reshape(3, n).T
    focus_columns = focal @ responses
    dm, condition = mass_response(dm_du, focus_columns)
    field = responses[:, 0] + responses[:, 1:] @ dm
    np.testing.assert_allclose(dm, expected[-2:], rtol=3e-8, atol=1e-11)
    assert np.linalg.norm(field-expected[:-2])/np.linalg.norm(field) < 3e-9
    np.testing.assert_allclose(condition, np.linalg.cond(np.eye(2)-dm_du@focus_columns[:, 1:]), rtol=3e-12)
    np.testing.assert_allclose(d_target_dm@dm+d_target_du@focal@field, 0., rtol=0, atol=3e-13)


def test_second_native_step_uses_accumulated_stencil_and_closed_masses(monkeypatch):
    from types import SimpleNamespace

    from pinndorama._paths import solver_config_dir
    from pinndorama.solvers.punctures_3d import pn_inputs, pn_model, pn_newton_teacher as teacher

    cfg = pn_model.load_config(solver_config_dir("punctures_3d")/"G23_wide_signed_spin_orbit.toml")
    case = pn_inputs.PNCase((4., 10., 0., 0., .21, 0., 0., -.36), .08, .001)
    separation = case.inputs[1]
    grid, h0, h1, _ = _fixture()
    phi = -np.pi + 2*np.pi*(np.arange(9)+.5)/9
    grid["xx2_1d"] = phi
    n = len(grid["pde"]["k00"])
    rng = np.random.default_rng(150969)
    green = rng.uniform(.15, .7, (n, 2))
    source = (.4+rng.uniform(.01, .2, (n, 1)))*(1+.2*np.sin(phi)+.1*np.cos(2*phi))
    grid["src_3d"] = source
    u = np.zeros_like(source)
    base_focus = np.array([.05, .03])
    base_mass = np.asarray(pn_model.bare_masses(case.targets, base_focus, separation))
    prepared = SimpleNamespace(geometry=cfg.run.geometry, focus=lambda:base_focus, masses=lambda:base_mass)
    monkeypatch.setattr(teacher.pn_signed_spin_orbit, "prepare", lambda *args: prepared)
    boundary = np.zeros((5, len(phi)))
    monkeypatch.setattr(teacher, "_parent_data", lambda *args: (grid, u, u.copy(), boundary, source, green))
    args = (cfg, None, case, [4, 5, 9], 2)
    stages = list(teacher.iterates(*args, 2))
    np.testing.assert_array_equal(teacher.solve(*args)[2], stages[0][2])
    for k, (x, t, raw, record) in enumerate(stages):
        lap, bc, du = _stencil(grid, h0, h1, raw)
        focus = base_focus + teacher.focal_response(raw[None], x, t, cfg.run.geometry)[:, 0]
        m = np.asarray(pn_model.bare_masses(case.targets, focus, separation))
        residual = lap + source/(1+du+(green@m)[:, None])**7
        np.testing.assert_allclose(record["bare_after"], m, rtol=2e-14)
        np.testing.assert_allclose(record["nonlinear_JR_H_rms_after"], np.sqrt(np.mean(residual**2)), atol=5e-14)
        np.testing.assert_allclose(record["robin_rms_after"], np.sqrt(np.mean(bc**2)), atol=2e-14)
        if k:
            np.testing.assert_allclose(record["bare_before"], stages[0][3]["bare_after"], rtol=0., atol=0.)
            np.testing.assert_allclose(record["nonlinear_JR_H_rms_before"], stages[0][3]["nonlinear_JR_H_rms_after"], atol=1e-15)
