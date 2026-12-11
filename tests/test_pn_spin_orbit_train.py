"""Verify resumable local equation fits and the parameter weighting of a new spin-orbit stage."""
from dataclasses import replace

import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import config, pn_inputs, pn_model, pn_spin_orbit_train as trainer


def test_signed_interaction_trainer_preserves_the_control_design():
    from pinndorama.solvers.punctures_3d import pn_signed_spin_orbit, pn_spin_orbit

    configs = solver_config_dir("punctures_3d")
    original = pn_model.load_config(configs / "G22_wide_spin_orbit_interactions.toml")
    signed = pn_model.load_config(configs / "G23_wide_signed_spin_orbit.toml")
    assert trainer._operator(original) is pn_spin_orbit
    assert trainer._operator(signed) is pn_signed_spin_orbit
    np.testing.assert_array_equal(pn_model.training_inputs(original), pn_model.training_inputs(signed))
    assert original.core == signed.core
    assert original.run.architecture == signed.run.architecture
    assert original.fourier_projection == signed.fourier_projection
    assert original.table_path == signed.table_path


def test_interaction_node_retry_authenticates_its_frozen_parent(tmp_path, monkeypatch):
    cfg = config.load(solver_config_dir("punctures_3d") / "G22_wide_spin_orbit_interactions.toml")
    case = pn_inputs.PNCase((4., 10., 0., 0., -.4, 0., 0., .6), .06, .0002)
    weights = np.arange(cfg.core.size, dtype=np.float64)
    identity = dict(stage=2, parent_sha256="1"*64)
    calls = []

    def fit(*args):
        calls.append(1)
        return {"weights": weights}, {"norm_start": 1., "norm_final": .25}

    monkeypatch.setattr(trainer, "_binary_fit", fit)
    first, note = trainer._node(cfg, None, case, None, None, 0, tmp_path, identity)
    second, again = trainer._node(cfg, None, case, None, None, 0, tmp_path, identity)
    np.testing.assert_array_equal(first["weights"], second["weights"])
    assert calls == [1] and note == again
    with pytest.raises(ValueError, match="different fit"):
        trainer._node(cfg, None, case, None, None, 0, tmp_path, {**identity, "parent_sha256": "2"*64})


def test_core_projection_uses_the_frozen_field_at_physical_probes():
    cfg = config.load(solver_config_dir("punctures_3d") / "G22_wide_spin_orbit_interactions.toml")
    cfg = replace(cfg, wide=replace(cfg.wide, degree=2, design_count=2))
    rows = pn_model.training_inputs(cfg)
    design = np.asarray(pn_model.branch_values(cfg, rows))
    rng = np.random.default_rng(150957)
    weights = rng.normal(size=(len(rows), cfg.core.size))
    probes = np.asarray(pn_model.core_field_probes(cfg, rows, weights))
    widths = np.linspace(.1, 2., len(rows))[:, None]
    base = widths*rng.normal(size=probes.shape)
    candidates = trainer._candidates(cfg, None, [{"weights": w} for w in weights], design, rows, base)
    norm = np.linalg.norm(base + probes, axis=1)
    expected = np.linalg.lstsq(design/norm[:, None], weights/norm[:, None], rcond=None)[0]
    np.testing.assert_allclose(candidates["relative_total_field"]["head"], expected, atol=3e-13, rtol=3e-13)
