"""Regression tests for GWJ-059's mass-based coordinate and genuinely omitted folds."""
import jax
import jax.numpy as jnp
import numpy as np

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import pn_isolated_spin as spin, pn_model, pn_spin_coordinate_audit as audit, pn_wide


def test_spin_coordinate_maps_preserve_geometry_and_the_zero_spin_slope():
    cfg = pn_model.load_config(solver_config_dir("punctures_3d") / "G17_wide_short_scale_core.toml")
    nodes = (1 - np.cos(np.pi * np.arange(5) / 4)) / 2
    weights = (1 + nodes[:, None]**2) * np.array([[.58, .11, .05, -.02, .05, .06, .1, .2]])
    kernel = spin.unpack(dict(nodes=nodes, weights=weights, centers=np.array([-.5, 1.5]),
                              slopes=np.array([2., 2.]), spin_factor=np.array(1.)))
    large = .9
    for name in audit.MAPS:
        def actual(chi):
            return audit.design(cfg, kernel, name, jnp.array([6.5, 10., 0., 0., chi, 0., 0., -.9]))
        for chi in [-.9, -.25, 0., .25, .9]:
            if name == "raw":
                target = chi
            elif name == "signed_sqrt_tau":
                target = .9 * np.sign(chi) * np.sqrt((1-np.sqrt(1-chi**2))/(1-np.sqrt(1-large**2)))
            else:
                def bare(value):
                    return 1/(1+float(spin.spin_weights(kernel, jnp.asarray(value))[0]))
                target = .9*np.sign(chi)*np.sqrt((1-bare(chi))/(1-bare(large)))
            expected = pn_wide.branch_values(cfg.wide, jnp.array([6.5, 10., 0., 0., target, 0., 0., -.9]))
            np.testing.assert_allclose(actual(chi), expected, rtol=3e-14, atol=2e-14)
        slope = jax.jacfwd(actual)(0.)
        np.testing.assert_allclose(slope, (actual(1e-6)-actual(-1e-6))/(2e-6), rtol=2e-9, atol=2e-9)
        assert np.isfinite(slope).all() and np.max(np.abs(slope)) > .1


def test_non_anchor_folds_are_disjoint_and_stratified():
    cfg = pn_model.load_config(solver_config_dir("punctures_3d") / "G17_wide_short_scale_core.toml")
    rows = pn_wide.training_inputs(cfg.wide)
    folds = audit._folds(rows)
    assert len(rows) == 283 and np.all(folds[:27] == -1)
    np.testing.assert_array_equal(np.sort(np.concatenate([np.flatnonzero(folds==i) for i in range(5)])),
                                  np.arange(27, 283))
    counts = np.bincount(folds[27:])
    assert counts.max()-counts.min() == 1
    for group in range(3):
        assert all(np.any((folds==i) & (audit._groups(rows)==group)) for i in range(5))
