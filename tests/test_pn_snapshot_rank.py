from dataclasses import dataclass, replace
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from pinndorama.solvers.punctures_3d import pn_snapshot_branch as branch, pn_snapshot_rank as rank
from pinndorama.solvers.punctures_3d import config, pn_patch_student as patch, pn_snapshot_charts as charts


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


def test_unequal_chart_resolutions_preserve_both_readouts_and_their_shared_azimuth():
    config.enable_jax_x64()
    rng = np.random.default_rng(94)
    spec = charts.Spec(8, 6, 2, 16, 12, .1, .025, 1e-6)
    fine = replace(spec, radial_count=12, polar_count=9, outer_taper_count=8)
    units, radii = np.array([.01, .002, .25]), np.array([2., 2., 1000.])
    first, second = (charts.Stage(s, radii, units, rng.normal(size=s.shape)) for s in (fine, spec))
    joint = rank.join_charts(first, second)
    amp = rng.normal(size=48)
    scales = (None, None, None, jnp.array([5., -5., 0.]), patch.Windows(1., 2., 1., 2.))
    geo = config.Geometry(1000., 5., .2)
    x, t = np.array([.001, .01, .2]), np.array([0., .9, 1.5])
    base = SimpleNamespace(spec=None, geometry=geo, scales=scales, modes=lambda x, t: jnp.zeros((len(x), 5)))

    @dataclass
    class Query:
        patch: object

    got = joint.prepare(Query(base), amp).patch.modes(x, t)
    for i, xyz in enumerate(patch._xyz(x, t, geo)):
        expected = first.raw(xyz, scales) @ amp[:24] + second.raw(xyz, scales) @ amp[24:]
        np.testing.assert_allclose(joint.raw(xyz, scales) @ amp, expected, atol=1e-13)
        np.testing.assert_allclose(got[i], expected / np.sqrt(1 + xyz @ xyz), atol=1e-13)
    with pytest.raises(ValueError, match="tapers"):
        rank.join_charts(first, replace(second, spec=replace(spec, outer_taper_count=7)))
