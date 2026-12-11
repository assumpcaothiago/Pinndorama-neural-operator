"""Fit the seven physical projection terms against a directly stacked residual system."""
import numpy as np
import pytest

from pinndorama.solvers.punctures_3d import pn_newton_branch as branch
from pinndorama.solvers.punctures_3d import pn_newton_branch_projection as projection


@pytest.mark.parametrize("with_equation", [False, True])
def test_weighted_projection_matches_stacked_field_mass_and_outer_rows(with_equation):
    rng = np.random.default_rng(62001)
    count, width = 50, 5
    rows = np.zeros((count, 8))
    rows[:, 0] = 10**rng.random(count)
    rows[:, [4, 7]] = rng.uniform(-.9, .9, (count, 2))
    sensors = rng.normal(size=(count, branch.N_SENSOR))
    y = rng.normal(size=(count, width))
    local = rng.normal(size=(count, 7, 3, width))
    grams = np.einsum("nkri,nkrj->nkij", local, local)
    eq = rng.normal(size=(count, 8, width))
    defect = rng.normal(size=(count, 8))
    tangent = (np.einsum("nki,nkj->nij", eq, eq), np.einsum("nki,nk->ni", eq, defect)) if with_equation else None
    head, info = projection.fit(rows, sensors, y, grams, pde_tangent=tangent)
    features = branch._features(head.arm, rows, sensors, head.sensor_mean, head.sensor_std, head.basis)
    z = (features-head.feature_mean) / head.feature_std
    scale2 = np.mean(np.sum(np.einsum("nkri,ni->nkr", local, y)**2, axis=2), axis=0)
    system, target = [], []
    scaled = local / np.sqrt(7*scale2)[None, :, None, None]
    for zi, li, yi in zip(z, scaled, y, strict=True):
        l = li.reshape(-1, width)
        system.append(np.kron(zi, l))
        target.append(l @ yi)
    average = np.einsum("nkri,nkrj->ij", scaled, scaled) / count
    if with_equation:
        for zi, mat, rhs in zip(z, eq, defect, strict=True):
            system.append(np.kron(zi, mat))
            target.append(-rhs)
        average += np.einsum("nri,nrj->ij", eq, eq)/count
    penalty = np.sqrt(info["ridge_squared"]) * np.linalg.cholesky(average).T
    for i in range(1, len(z[0])):
        row = np.zeros(len(z[0]))
        row[i] = 1.
        system.append(np.kron(row, penalty))
        target.append(np.zeros(width))
    dense = np.linalg.lstsq(np.vstack(system), np.concatenate(target), rcond=None)[0]
    np.testing.assert_allclose(head.coefficient.ravel(), dense, atol=2.e-12, rtol=2.e-11)
    assert info["normal_relative_residual"] < 1.e-12


def test_objective_selection_needs_both_field_and_mass_improvement():
    parent = dict(total_relative=[1.,2.,3.,4.], bare_relative=[1.,2.])
    bad = dict(total_relative=[.5,.9,.4,1.], bare_relative=[1.,3.])
    good = dict(total_relative=[.5,.9,.4,1.], bare_relative=[.4,.6])
    assert not projection.better_objective(bad, parent, parent)[0]
    assert projection.better_objective(good, parent, parent)[0]
