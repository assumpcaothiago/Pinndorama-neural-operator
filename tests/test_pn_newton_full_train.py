import numpy as np

from pinndorama.solvers.punctures_3d import pn_newton_branch as branch, pn_newton_full_train as full


def test_extended_folds_preserve_pilot_and_coverage():
    rng = np.random.default_rng(115)
    rows = np.zeros((283, 8))
    rows[:, 0] = 10**rng.uniform(size=283)
    rows[:, [4, 7]] = rng.uniform(-.9, .9, size=(283, 2))
    pilot = branch.select_indices(rows)
    labels = full.labels(rows)
    np.testing.assert_array_equal(labels[pilot], branch.folds(rows[pilot]))
    np.testing.assert_array_equal(labels[:27], -1)
    np.testing.assert_array_equal(np.bincount(labels[27:]), [64]*4)
    np.testing.assert_array_equal(full.labels(rows), labels)
    spin = np.max(abs(rows[:, [4, 7]]), axis=1)
    strata = 3*np.digitize(np.log10(rows[:, 0]), [1/3, 2/3]) + np.digitize(spin, [.3, .7])
    for group in range(9):
        indices = np.setdiff1d(np.where(strata == group)[0], pilot)
        counts = np.bincount(labels[indices], minlength=4)
        assert np.ptp(counts) <= 1


def test_node_resume_binds_spatial_readout_to_teacher_and_input(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import pytest
    from pinndorama.solvers.punctures_3d import checkpoint

    config_path = tmp_path/"config.toml"
    config_path.write_text("test source")
    path = tmp_path/"teacher.npz"
    path.write_bytes(b"test teacher")
    cfg = SimpleNamespace(path=config_path, core=SimpleNamespace(size=2, grid_stage=4))
    parent = SimpleNamespace(sha256="parent")
    row = dict(index=1, input_sha256="input", pn_table_sha256="table")
    cache = tmp_path/"weights.npz"
    calls = []
    def teacher(*args):
        calls.append("read")
        return None, checkpoint.sha256(path)
    monkeypatch.setattr(full.pilot, "_teacher", teacher)
    seeded = {1: (checkpoint.sha256(path), np.array([.1, .2]), np.zeros(branch.N_SENSOR))}
    first = full._node(cfg, parent, None, row, path, cache, seeded)
    replay = full._node(cfg, parent, None, row, path, cache, {})
    np.testing.assert_array_equal(first[0], replay[0])
    np.testing.assert_array_equal(first[1], replay[1])
    assert first[2] == replay[2] and calls == ["read"]
    with pytest.raises(ValueError, match="does not match"):
        full._node(cfg, parent, None, dict(row, input_sha256="different"), path, cache, {})
    path.write_bytes(b"different teacher")
    with pytest.raises(ValueError, match="does not match"):
        full._node(cfg, parent, None, row, path, cache, {})
