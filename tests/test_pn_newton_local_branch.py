"""Check the convex local correction head, its exact interpolation and restored exterior queries."""
import numpy as np
import pytest

from pinndorama.solvers.punctures_3d import pn_newton_local_branch as local


def test_local_partition_and_numerical_checkpoint(tmp_path):
    rng = np.random.default_rng(6259)
    rows = np.zeros((19, 8))
    rows[:, 0] = 10**rng.random(19)
    rows[:, 1] = 10.
    rows[:, [4, 7]] = rng.uniform(-.9, .9, size=(19, 2))
    weights = rng.normal(size=(19, 7))
    model = local.fit(rows, weights)
    np.testing.assert_array_equal(local.readout(model, rows), weights)
    queries = rows[:3].copy()
    queries[:, 0] = [1., 3., 10.]
    w = local.coefficients(model, queries)
    assert np.all(w >= 0) and np.all(w <= 1)
    np.testing.assert_allclose(w.sum(axis=1), 1., atol=2*np.finfo(float).eps, rtol=0)
    np.testing.assert_allclose(local.readout(model, queries), np.stack([w_i @ weights for w_i in w]))
    close = rows[0].copy()
    close[4] += 1e-8
    np.testing.assert_allclose(local.readout(model, close), weights[0], atol=1e-14, rtol=5e-14)
    path = tmp_path/"local.npz"
    local.write(path, model, parent_sha="a"*64, provenance={"input_rows":rows.tolist()})
    restored, _ = local.read(path, parent_sha="a"*64, size=7)
    np.testing.assert_array_equal(local.readout(restored, queries), local.readout(model, queries))
    with pytest.raises(ValueError, match="parent"):
        local.read(path, parent_sha="b"*64, size=7)
