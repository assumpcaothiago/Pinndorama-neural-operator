from types import SimpleNamespace

import jax
import numpy as np
import pytest

from pinndorama.solvers.punctures_3d import pn_snapshot_coverage as coverage
from pinndorama.solvers.punctures_3d import pn_snapshot_expansion as expansion
from pinndorama.solvers.punctures_3d import pn_wide


def test_extra_design_is_reproducible_and_rejects_a_previously_used_orbit(monkeypatch):
    wide = pn_wide.WideBranch((1, 10), (-.9, .9), (-.9, .9), 10., 2, 32, 52)
    cfg = SimpleNamespace(wide=wide)
    settings = dict(additional_count=24, design_seed=53)
    existing = [SimpleNamespace(inputs=row) for row in pn_wide.training_inputs(wide)]
    monkeypatch.setattr(expansion.pn_model, "load_training_table", lambda _: (existing, {}))
    before = expansion.new_inputs(cfg, settings, [])
    after = expansion.new_inputs(cfg, settings, [])
    np.testing.assert_array_equal(before, after)
    assert before.shape == (24, 8)
    monkeypatch.setattr(expansion.pn_inputs, "load_table", lambda _: ([SimpleNamespace(inputs=before[0])], {}))
    with pytest.raises(ValueError, match="overlaps"):
        expansion.new_inputs(cfg, settings, ["evaluation"])
    with pytest.raises(ValueError, match="separate"):
        expansion.new_inputs(cfg, dict(settings, design_seed=wide.design_seed), [])


def test_refit_predicts_known_frozen_modes_from_the_new_training_rows():
    rng = np.random.default_rng(2083)
    bounds = pn_wide.WideBranch((1, 10), (-.9, .9), (-.9, .9), 10., 2, 173, 79)
    rows = pn_wide.training_inputs(bounds)
    readings = rng.normal(size=(len(rows), 96))
    params = np.column_stack((2 * np.log10(rows[:, 0]) - 1, rows[:, 4] / .9, rows[:, 7] / .9))
    signals = 1 + params @ rng.normal(size=(3, 24))
    with jax.experimental.enable_x64():
        pack = coverage.train_heads(rows[:-17], readings[:-17], signals[:-17])
        np.testing.assert_allclose(pack["sensor_mean"], readings[:-17].mean(axis=0), atol=2e-15)
        for arm in coverage.sensors.ARMS:
            heldout = coverage.sensors.predict_amplitudes(arm, pack, rows[-17:], readings[-17:])
            assert heldout.dtype == np.float64
            np.testing.assert_allclose(heldout, signals[-17:], atol=5e-5, rtol=5e-5)
