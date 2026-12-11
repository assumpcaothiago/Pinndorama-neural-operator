import numpy as np
import pytest

from pinndorama.solvers.punctures_3d import pn_snapshot_branch as branch, pn_snapshot_rank as rank


def test_additional_band_extends_the_frozen_span_and_uses_only_training_rows():
    rng = np.random.default_rng(80)
    physical = rng.normal(size=(90, 65))
    train, test = np.arange(72), np.arange(72,90)
    gram = physical @ physical.T
    first, _ = branch.pod(gram,train)
    first_copy = first.copy()
    extra = rank.next_band(gram,train,first)
    joint = np.column_stack((first,extra))
    target,_ = branch.pod(gram,train,48)
    g = gram[np.ix_(train,train)]
    overlap = target.T @ g @ joint
    np.testing.assert_allclose(overlap.T @ overlap,np.eye(48),atol=1e-12)
    np.testing.assert_array_equal(first,first_copy)
    gram[test] *= 2.
    gram[:,test] *= 2.
    np.testing.assert_array_equal(rank.next_band(gram,train,first), extra)
    with pytest.raises(AssertionError):
        rank.next_band(gram,train,first*1.05)
