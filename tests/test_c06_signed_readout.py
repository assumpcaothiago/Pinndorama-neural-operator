"""The signed pilot guides only the new physical field inside the requested sphere."""

import numpy as np
import pytest

from pinndorama.solvers.punctures_3d import axisymmetric_readout, config, coordinates, model, multistage


def test_signed_rows_match_forward_field_and_fixed_parent_normalization():
    x0 = np.array([0.04, 0.19, 0.88])
    x1 = np.array([0.2, 1.3, 2.8])
    geometry = config.Geometry(AMAX=20, bScale=1.5, SINHWAA=0.45)
    r = coordinates.spherical_radius_from_xx(x0[:, None], x1[None, :], geometry)
    vol = 1 + np.arange(r.size).reshape(r.shape)
    delta = np.sin(np.arange(r.size)).reshape(r.shape)
    mask = r < 8
    i, j = np.nonzero(mask)
    theta = np.array([3.0, -2.0, 1.5, 3.0, 0.2, -0.8])
    spec = {"arch": "rf_tanh_3d", "width": 2, "m_phi_max": 0}
    w = np.array([0.17, -0.12, 0.26])
    eps = 0.03
    rows = axisymmetric_readout.SignedPilotRows.from_pilot(
        theta, eps, (x0, x1, delta, vol, r), 8, 0.25, 3,
    )
    raw = model.eval_stage_contracted(x0[i], x1[j], np.zeros(len(i)), w, theta, spec, geometry)
    expected = np.sqrt(vol[mask]) * (eps * raw / np.hypot(1, r[mask]) - delta[mask])
    np.testing.assert_allclose(rows.residual(w), rows.scale * expected, atol=1e-15)
    assert np.linalg.norm(rows.residual(np.zeros(3))) == pytest.approx(1.5)
    assert rows.target.size < r.size


def test_joint_trials_fit_signed_field_and_blend_directions_at_same_state():
    jac, residual = np.diag([1.0, 2.0]), np.array([2.0, 4.0])
    current = np.array([3.0, -1.0])
    rows = axisymmetric_readout.SignedPilotRows(np.diag([3.0, 5.0]), np.array([-4.0, 2.0]), 1)
    joint = np.vstack((jac, rows.jacobian))
    rhs = np.concatenate((residual, rows.residual(current)))
    expected = np.linalg.lstsq(joint, -rhs, rcond=None)[0]
    physics = np.linalg.solve(jac, -residual)
    trials = list(multistage._readout_trials(jac, residual, rows, current))
    np.testing.assert_allclose(trials[0][0], expected, atol=1e-13)
    for dw, fraction in trials[-3:]:
        np.testing.assert_allclose(dw, fraction * expected + (1 - fraction) * physics, atol=1e-13)
    assert trials[-1][1] == 0.125
