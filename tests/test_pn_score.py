"""Check independence of target-mass diagnostics and authentication of orbital inputs."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import checkpoint, config, pn_inputs, pn_model, pn_score


def test_spectral_coefficients_must_reproduce_the_target_mode_mass_header(monkeypatch):
    bare = np.array([.51, .41])
    focus = np.array([.052, .12])
    achieved = pn_score._adm_masses(focus, bare, 10.)
    tp = SimpleNamespace(binary_path=None, spectral=dict(mp_adm=achieved[0], mm_adm=achieved[1]))
    def query(binary, points):
        np.testing.assert_array_equal(points, [[0., 0., 5.], [0., 0., -5.]])
        return focus
    monkeypatch.setattr(pn_score.comparison, "evaluate_tpspec01_cancellation_free", query)
    np.testing.assert_array_equal(pn_score._reference_focus(tp, bare, 10.)[1], achieved)
    focus[0] += .02
    with pytest.raises(ValueError, match="mass header"):
        pn_score._reference_focus(tp, bare, 10.)


def test_exact_network_adm_identity_can_coexist_with_wrong_bare_masses():
    config.enable_jax_x64()
    targets = np.array([.56, .44])
    tp_focus = np.array([.052, .12])
    network_focus = np.array([.062, .09])
    truth = np.asarray(pn_model.bare_masses(targets, tp_focus, 10.))
    predicted = np.asarray(pn_model.bare_masses(targets, network_focus, 10.))
    diag = pn_score._mass_errors(predicted, truth, targets, 10., network_focus, tp_focus)
    np.testing.assert_allclose(diag["mass_identity_errors"], 0, atol=3e-16)
    np.testing.assert_allclose(diag["bare_relative_errors"], np.abs(predicted/truth - 1))
    np.testing.assert_allclose(diag["adm_errors_using_reference_focus"], (tp_focus-network_focus)*predicted)
    assert max(diag["bare_relative_errors"]) > .02
    with pytest.raises(ValueError, match="ADM identities"):
        pn_score._mass_errors(truth, truth, targets, 10., network_focus, tp_focus)


def test_score_checks_the_pn_source_revision_and_training_table(tmp_path, monkeypatch):
    cfg = pn_model.load_config(solver_config_dir("punctures_3d") / "G13_pn_target.toml")
    cfg = replace(cfg, table_path=tmp_path / "train.json")
    query_file = tmp_path / "query.json"
    sources = {"module.py": "a"*64}
    provenance = dict(nrpypn_revision=cfg.nrpypn_revision, nrpypn_sources=sources,
                      nrpypn_source_sha256=pn_inputs._digest(sources))
    monkeypatch.setattr(pn_inputs, "_evaluator", lambda *args: (
        lambda x: pn_inputs.PNCase(x, .08, .001), provenance))
    pn_inputs.prepare_table(pn_model.training_inputs(cfg), tmp_path, cfg.table_path)
    metadata = {"source_provenance": {"pn_table_sha256": checkpoint.sha256(cfg.table_path)}}
    unseen = np.array(cfg.center) + .15*np.asarray(cfg.half_width)
    pn_inputs.prepare_table([cfg.center, unseen], tmp_path, query_file)
    assert pn_model.authenticated_case(cfg, metadata, query_file, 0)[1]
    assert not pn_model.authenticated_case(cfg, metadata, query_file, 1)[1]
    with pytest.raises(ValueError, match="zero-based"):
        pn_model.authenticated_case(cfg, metadata, query_file, -1)
    monkeypatch.setattr(pn_inputs, "_evaluator", lambda *args: (
        lambda x: pn_inputs.PNCase(x, .09, .001), provenance))
    pn_inputs.prepare_table([cfg.center], tmp_path, query_file)
    with pytest.raises(ValueError, match="shared parameter node"):
        pn_model.authenticated_case(cfg, metadata, query_file, 0)
    provenance["nrpypn_revision"] = "f"*40
    pn_inputs.prepare_table([unseen], tmp_path, query_file)
    with pytest.raises(ValueError, match="same pinned"):
        pn_model.authenticated_case(cfg, metadata, query_file, 0)
