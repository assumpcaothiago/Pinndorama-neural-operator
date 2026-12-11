import numpy as np
import pytest

from pinndorama.solvers.punctures_3d import config, pn_snapshot_amplitudes as model


def test_residual_branch_replay_and_global_scaling():
    config.enable_jax_x64()
    rng = np.random.default_rng(760)
    rows = np.zeros((40, 8))
    rows[:, 0] = rng.uniform(1, 10, len(rows))
    rows[:, 4] = rng.uniform(-.9, .9, len(rows))
    rows[:, 7] = rng.uniform(-.9, .9, len(rows))
    base = rng.normal(size=(40, 6))
    target = base + .05 * np.sin(base)
    fitted = model.fit(rows, base, target, 5, 1e-10)
    pred = np.asarray(fitted.adjust(rows, base))
    np.testing.assert_allclose(pred, target, rtol=0, atol=1e-6)
    row = rows[0].copy()
    row[0] = 3.211
    np.testing.assert_allclose(fitted.adjust(row, base[0]), fitted.adjust(row[None], base[:1])[0])
    scaled = model.fit(rows, 1e-7*base, 1e-7*target, 5, 1e-10)
    np.testing.assert_allclose(scaled.adjust(row, 1e-7*base[0]), 1e-7*fitted.adjust(row, base[0]), atol=1e-18)
    with pytest.raises(ValueError, match="nonzero parameter distance"):
        model.fit(np.repeat(rows[:1],40,axis=0), base, target, 5, 1e-6)
