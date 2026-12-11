"""Check physical readout columns, phase convention and constrained spatial fits."""

import numpy as np

from pinndorama.solvers.punctures_3d import config, coordinates, global_fit, model, multistage
from pinndorama.solvers.punctures_3d import pn_newton_student as student


def test_projection_uses_inference_mode_order_and_physical_field():
    geo = config.Geometry(AMAX=10., bScale=1.4, SINHWAA=.4)
    spec = dict(arch="azimuthal_fourier_rf_tanh", n_core=5, n_outer=2, k_full=3, k_max=6,
                omega=8., core_max=.22, m_phi_max=4, radial_basis="overlap")
    rng = np.random.default_rng(25)
    x = np.r_[rng.random(21), 0., 0.]
    t = np.r_[rng.uniform(0, np.pi, 21), 0., np.pi]
    phi = rng.uniform(-np.pi, np.pi, len(x))
    r = coordinates.spherical_radius_from_xx(x, t, geo)
    sample = dict(x=x, t=t, radius=r, geometry=geo)
    theta = multistage.init_stage_trunk(spec, 14)
    weights = rng.normal(size=model.readout_param_size(spec))
    field = np.zeros_like(x)
    for layout, slices in global_fit._mode_groups(spec):
        m = layout[0]
        basis = student._fourier_matrix(sample, theta, layout)
        phases = [np.cos(m*phi), np.sin(m*phi)] if m else [np.ones_like(phi)]
        for sl, phase in zip(slices, phases, strict=True):
            field += (basis @ weights[sl])*phase
    direct = model.eval_stage_contracted(x, t, phi, weights, theta, spec, geo)
    np.testing.assert_allclose(field, direct/np.hypot(1., r), atol=2e-14)


def test_focal_and_outer_constraints_hold_with_inconsistent_volume_targets():
    rng = np.random.default_rng(12)
    field = rng.normal(size=(48, 9))
    constraints = rng.normal(size=(3, 9))
    target = rng.normal(size=(48, 2))
    trace = rng.normal(size=(3, 2))
    w = student._fit(field, target, constraints, trace)
    np.testing.assert_allclose(constraints @ w, trace, atol=3e-14)
    # Constrained optimality also holds independently of row and coefficient scaling.
    multiplier = np.linalg.lstsq(constraints.T, field.T @ (target - field @ w), rcond=None)[0]
    np.testing.assert_allclose(constraints.T @ multiplier, field.T @ (target-field@w), atol=1e-12)
