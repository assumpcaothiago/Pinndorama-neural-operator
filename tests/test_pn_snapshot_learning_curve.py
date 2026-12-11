import numpy as np

from pinndorama.solvers.punctures_3d import pn_snapshot_learning_curve as curve


def test_nested_sampling_spreads_training_rows_without_selecting_heldout_or_anchors():
    rng = np.random.default_rng(2026)
    rows = np.zeros((160, 8))
    rows[:, 0] = 10 ** rng.random(len(rows))
    rows[:, [4, 7]] = rng.uniform(-.9, .9, (len(rows), 2))
    train, anchors = np.arange(142), np.arange(27)
    order = curve.nested_order(rows, train, anchors)
    np.testing.assert_array_equal(np.sort(order), train[len(anchors):])
    changed = rows.copy()
    changed[142:, [4, 7]] = 0
    np.testing.assert_array_equal(curve.nested_order(changed, train, anchors), order)
    groups = curve.strata(rows)[order]
    for count in (24, 48, 96):
        actual = np.bincount(groups[:count], minlength=9)
        expected = count * np.bincount(groups, minlength=9) / len(order)
        assert np.max(abs(actual - expected)) < 1
