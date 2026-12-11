"""Test shared-target splits, training-only sensor compression and standalone readout restoration."""
import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import pn_model, pn_newton_branch as branch, pn_wide


def test_prescribed_cases_and_genuinely_omitted_folds():
    cfg = pn_model.load_config(solver_config_dir("punctures_3d")/"G23_wide_signed_spin_orbit.toml")
    rows = pn_wide.training_inputs(cfg.wide)
    idx = branch.select_indices(rows)
    np.testing.assert_array_equal(idx[:27], np.arange(27))
    assert len(np.unique(idx)) == 59
    folded = branch.folds(rows[idx])
    np.testing.assert_array_equal(folded[:27], -np.ones(27))
    np.testing.assert_array_equal(np.bincount(folded[27:]), [8]*4)
    coords = np.column_stack((2*np.log10(rows[:, 0])-1, rows[:, 4]/.9, rows[:, 7]/.9))
    left = set(range(27, len(rows)))
    for n in range(27, 59):
        nearest = {i: np.min(np.linalg.norm(coords[idx[:n]]-coords[i], axis=1)) for i in left}
        assert nearest[idx[n]] == max(nearest.values())
        left.remove(idx[n])


def test_train_only_sensor_modes_and_packed_forward(tmp_path):
    rng = np.random.default_rng(6060)
    n = 51
    rows = np.zeros((n, 8))
    rows[:, 1] = 10
    rows[:, 0] = 10**rng.uniform(size=n)
    rows[:, [4, 7]] = rng.uniform(-.9, .9, (n, 2))
    latent = rng.normal(size=(n, 4))
    sensors = latent @ rng.normal(size=(4, 96))
    target = latent @ rng.normal(size=(4, 9)) + rows[:, 4, None]**2
    nfit = 39
    truth = target[nfit:]
    error = []
    for arm, rank in zip(branch.ARMS, (10, 14, 14), strict=True):
        head = branch.fit(arm, rows[:nfit], sensors[:nfit], target[:nfit])
        assert len(head.feature_mean) == rank
        got = branch.readout(head, rows[nfit:], sensors[nfit:])
        error.append(np.linalg.norm(got-truth)/np.linalg.norm(truth))
        path = tmp_path/(arm+".npz")
        branch.write(path, head, parent_sha="a"*64, provenance={"fixture": True})
        restored, _ = branch.read(path, parent_sha="a"*64, size=9)
        np.testing.assert_array_equal(branch.readout(restored, rows[nfit:], sensors[nfit:]), got)
        with pytest.raises(ValueError, match="parent"):
            branch.read(path, parent_sha="b"*64, size=9)
    assert max(error[2:]) < 1.e-4 and min(error[:2]) > .5
    np.testing.assert_allclose(head.sensor_mean, sensors[:nfit].mean(axis=0), rtol=0., atol=1.e-14)
