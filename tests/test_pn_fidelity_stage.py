import jax
import numpy as np
import pytest
from scipy.linalg import null_space

from pinndorama.solvers.punctures_3d import pn_fidelity_stage as stage, pn_fidelity_targets as targets
from pinndorama.solvers.punctures_3d import pn_snapshot_coverage, pn_snapshot_sensors as sensors


def test_finite_signed_mesh_estimate_differs_from_continuum():
    solution = np.array([.27, -.13])
    coefficient = np.array([-1032., 490.])
    field = lambda n: solution + coefficient/n**2.5
    predicted = targets.finite_estimate(field(160), field(256), 160, 256, 512, 2.5)
    np.testing.assert_allclose(predicted, field(512), rtol=2.e-15)
    assert np.linalg.norm(predicted - solution) > 1.e-5


def test_panel_is_disjoint_deterministic_and_stratified():
    rng = np.random.default_rng(61)
    rows = np.zeros((9717, 8))
    rows[:, 0] = 10**rng.random(len(rows))
    rows[:, [4, 7]] = rng.uniform(-.9, .9, (len(rows), 2))
    settings = dict(weak_limit=.3, strong_limit=.8, fit=[8, 8, 16, 16, 16], omit=[2, 2, 4, 4, 4], seed=96)
    indices, membership, bands = targets.select_panel(rows, settings)
    replay, _, _ = targets.select_panel(rows, settings)
    np.testing.assert_array_equal(indices, replay)
    assert len(np.unique(indices)) == 80
    np.testing.assert_array_equal(np.bincount(bands[membership]), settings["fit"])
    np.testing.assert_array_equal(np.bincount(bands[~membership]), settings["omit"])


def test_projection_matches_foci_and_minimizes_deployed_weighted_defect():
    rng = np.random.default_rng(18)
    frame = rng.normal(size=(7, 50))
    signal = rng.normal(size=50)
    fitted = targets.project(frame, signal)
    np.testing.assert_allclose(fitted @ frame[:, -3:-1], signal[-3:-1], atol=1.e-14)
    tangent = null_space(frame[:, -3:-1].T)
    np.testing.assert_allclose(tangent.T @ frame @ (signal-fitted @ frame), 0, atol=1.e-13)
    broken = frame.copy()
    broken[:, -2] = broken[:, -3]
    with pytest.raises(ValueError, match="distinguish"):
        targets.project(broken, signal)


def test_paired_controls_are_additive_in_forward_readout_and_use_both_masses():
    rng = np.random.default_rng(731)
    with jax.experimental.enable_x64():
        rows = np.zeros((150, 8))
        rows[:, 0] = 10**rng.random(len(rows))
        rows[:, 1] = 10
        rows[:, [4, 7]] = rng.uniform(-.9, .9, (len(rows), 2))
        sensor = rng.normal(size=(len(rows), 96))
        fake = rng.normal(size=(len(rows), 24))
        pack = pn_snapshot_coverage.train_heads(rows, sensor, fake)
        prefix = np.asarray(sensors.predict_amplitudes("conditioned", pack, rows, sensor))
        a = rng.normal(size=prefix.shape)*.01
        b = rng.normal(size=prefix.shape)*.05
        outs = []
        for d in (a, b, a+b):
            follow, _ = stage.fit_update(pack, rows[:64], sensor[:64], prefix[:64], d[:64],
                                          dict(amplitude_floor_fraction=.001, ridge_in_spacing_cubes=1.e-5))
            outs.append(np.asarray(sensors.predict_amplitudes("conditioned", follow, rows, sensor)))
        np.testing.assert_allclose(outs[0]+outs[1]-prefix, outs[2], atol=1.e-12)
        frame = np.eye(24)*1.e-5
        signal = prefix @ frame
        metrics = stage.equation_metrics(prefix, frame @ frame.T, signal @ frame.T,
                    (signal*signal).sum(axis=1), frame[:, -3:-1], signal[:, -3:-1], np.zeros((len(rows), 2)), rows)
        assert metrics.shape == (len(rows), 3)
        np.testing.assert_allclose(metrics[:, 1:], 0., atol=1.e-15)
        assert np.max(metrics[:, 0]) < 4.e-8
