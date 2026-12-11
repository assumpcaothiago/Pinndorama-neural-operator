"""A trained parameter branch includes the full spatial stage and authenticates its physics proposals."""

from dataclasses import replace

import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import (
    checkpoint,
    model,
    multistage,
    pn_inputs,
    pn_learned_branch as learned,
    pn_model,
    pn_fit,
    pn_train,
    pn_wide_fit,
)


def test_trainable_parameter_branch_reload_and_field_mass_consistency(tmp_path, monkeypatch):
    cfg = pn_model.load_config(solver_config_dir("punctures_3d") / "G15_wide_aligned.toml")
    cfg = replace(
        cfg, wide=replace(cfg.wide, degree=2, design_count=5), table_path=tmp_path / "table.json"
    )
    rows = pn_model.training_inputs(cfg)
    source = {"test.py": "f" * 64}
    manifest = dict(
        nrpypn_revision=cfg.nrpypn_revision,
        nrpypn_sources=source,
        nrpypn_source_sha256=pn_inputs._digest(source),
    )
    monkeypatch.setattr(
        pn_inputs, "_evaluator", lambda *args: (lambda x: pn_inputs.PNCase(x, 0.08, 0.001), manifest)
    )
    pn_inputs.prepare_table(rows, tmp_path, cfg.table_path)
    table_hash = checkpoint.sha256(cfg.table_path)
    spatial = cfg.run.architecture.stages[0]
    theta = multistage.init_stage_trunk(spatial, cfg.run.training.seed)
    rng = np.random.default_rng(16)
    raw = rng.normal(0.0, 1.0e-4, (3, model.readout_param_size(spatial)))
    coef = (
        np.column_stack(
            (np.ones(len(rows)), rows[:, 4] ** 2, np.tanh(3 * rows[:, 7] - 0.4 * np.log(rows[:, 0])))
        )
        @ raw
    )
    nodes = [{"node": i} for i in range(len(rows))]
    records = [dict(theta=theta, eps=np.array(1.0), W=v) for v in coef]
    stages = [pn_model.pack_stage(cfg, 0, records)]
    parent = tmp_path / "previous.npz"
    proposal = tmp_path / "proposals.npz"
    output = tmp_path / "candidate.npz"
    psha = pn_model.save(
        cfg, parent, stages, [{"nodes": nodes}], None, source_provenance={"pn_table_sha256": table_hash}
    )
    identity = pn_wide_fit.identity(cfg, table_hash)
    pn_wide_fit.save_partial(proposal, 0, records, nodes, b"", identity, 1.0)
    source_settings = solver_config_dir("punctures_3d") / "GWJ042_trainable_parameter_branch.toml"
    fit_settings = tmp_path / "design.toml"
    fit_settings.write_text(
        source_settings.read_text()
        .replace("base_degree = 4", "base_degree = 2")
        .replace("hidden_width = 49", "hidden_width = 2")
        .replace("max_iterations = 200", "max_iterations = 8")
    )

    # The integration test exercises fitting/authentication. The independent nonlinear
    # guard has dedicated numeric tests and runs on every real candidate.
    def guard(config, index, previous, candidate, design, cases, grids):
        assert design.shape == (len(cases), 12)
        return {**candidate, "eps": np.array(0.5)}, {"fraction": 0.5, "normalized_rms": [.8, .9]}

    monkeypatch.setattr(pn_wide_fit, "guard", guard)
    digest, log = learned.train(cfg, fit_settings, parent, proposal, output)
    assert log["fit"]["final_regularized_loss"] < log["fit"]["initial_regularized_loss"]
    learned_stages, meta, loaded = pn_model.load(cfg, output)
    assert loaded == digest and meta["parent_checkpoint_sha256"] == psha
    assert meta["proposal_sha256"] == checkpoint.sha256(proposal)
    assert meta["parameter_design_sha256"] == checkpoint.sha256(fit_settings)
    incorrect = tmp_path / "wrong_proposals.npz"
    altered = list(records)
    altered[0] = {**records[0], "W": 2.0 * records[0]["W"]}
    pn_wide_fit.save_partial(incorrect, 0, altered, nodes, b"", identity, 1.0)
    with pytest.raises(ValueError, match="reconstruct"):
        learned._proposals(cfg, parent, incorrect, rows)

    # The fixed branch and the learned branch have different ranks. Check
    # every local solve sees the saved learned field at that binary.
    design = np.asarray(learned.branch_values(cfg, learned_stages[0], rows))
    expected_parent = design @ learned_stages[0]["head"]
    spec2 = cfg.run.architecture.stages[1]
    trunk2 = multistage.init_stage_trunk(spec2, 80)
    corrections = rng.normal(0., 1e-6, (len(rows), model.readout_param_size(spec2)))
    corrections[0] = 0.  # A rejected local correction still has a finite weight.
    fitted_rows = []
    def fit_stage(*, base_stages, **kwargs):
        i = len(fitted_rows)
        assert len(base_stages) == 1 and base_stages[0]["eps"] == .5
        np.testing.assert_allclose(base_stages[0]["W"], expected_parent[i], atol=2e-15)
        fitted_rows.append(i)
        return dict(theta=trunk2, eps=np.array(.25), W=corrections[i]), {"node": i}
    monkeypatch.setattr(pn_fit, "fit_stage", fit_stage)
    full = pn_train.train(cfg, output_dir=tmp_path/"full", resume_checkpoint=output, stop_after_stage=2)
    full_stages, full_meta, full_sha = pn_model.load(cfg, full)
    assert full_meta["parent_checkpoint_sha256"] == full_meta["first_learned_checkpoint_sha256"] == digest
    assert full_sha == checkpoint.sha256(tmp_path/"full/checkpoint_stage_02.npz")
    assert full_meta["history"][1]["proposal_sha256"] == checkpoint.sha256(tmp_path/"full/checkpoint_stage_02_proposals.npz")
    assert full_meta["history"][1]["projection"]["max_abs_projection_disagreement"] < 1e-12
    # Direct augmented NumPy least-squares independently checks the weighted
    # fit including the per-case correction scales and both frozen focuses.
    delta_fields = learned._field_probes(cfg, 1, trunk2, .25*corrections)
    parent_fields = learned._field_probes(cfg, 0, theta, .5*expected_parent)
    norms = np.linalg.norm(parent_fields + delta_fields, axis=1)
    scale = np.median(norms) / norms
    lhs = np.vstack((design * scale[:, None], np.eye(design.shape[1])*1e-7*np.sqrt(len(rows))))
    truth = np.vstack((.25*corrections * scale[:, None], np.zeros_like(full_stages[1]["head"])))
    np.testing.assert_allclose(full_stages[1]["head"], np.linalg.lstsq(lhs, truth, rcond=None)[0], atol=2e-15)

    restart = tmp_path/"interrupted.npz"
    _, _, _, data, saved, logs, seconds = pn_wide_fit.resume_partial(cfg, tmp_path/"full/checkpoint_partial.npz", identity)
    assert data == output.read_bytes()
    pn_wide_fit.save_partial(restart, 1, saved[:7], logs[:7], data, identity, seconds)
    fitted_rows[:] = fitted_rows[:7]
    continued = pn_train.train(cfg, output_dir=tmp_path/"resumed", resume_checkpoint=restart, stop_after_stage=2)
    restored = pn_model.load(cfg, continued)[0]
    for a, b in zip(full_stages, restored, strict=True):
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
    for key in learned_stages[0]:
        np.testing.assert_array_equal(learned_stages[0][key], full_stages[0][key])
    with np.load(full) as archive:
        changed = {k: archive[k] for k in archive.files}
    changed["s0_head"][0, 0] += .1
    np.savez(tmp_path/"corrupted_prefix.npz", **changed)
    with pytest.raises(ValueError, match="hashes"):
        pn_model.load(cfg, tmp_path/"corrupted_prefix.npz")
    # Inference uses only the new checkpoint and solver domain config, even without
    # the training table, parent checkpoint and proposal file.
    cfg.table_path.unlink()
    parent.unlink()
    proposal.unlink()
    st = pn_model.load(cfg, output)[0][0]
    params = [3.27, 0.297, -0.73]
    inputs = pn_model.validate_query(cfg, params)
    x = np.array([2 * np.log(inputs[0]) / np.log(10) - 1, inputs[4] / 0.9, inputs[7] / 0.9])
    fixed = np.asarray(pn_model.branch_values(cfg, inputs))
    b = np.r_[fixed, np.tanh(x @ st["hidden"][:, :3].T + st["hidden"][:, 3])]
    coeff = 0.5 * (b @ st["head"])
    native = np.array([*pn_model.FOCI, [0.20, 1.0, -0.5], [0.09, 2.0, 0.91]])
    expected = model.forward_numpy(
        {"kind": "multistage", "stages": [{**spatial, "theta": theta, "eps": 1.0, "W": coeff}]},
        native,
        pn_model.geometry_for_input(cfg, params),
    ).ravel()
    actual = pn_model.predict(cfg, learned_stages, params, native)
    np.testing.assert_allclose(actual.field, expected, rtol=1e-11, atol=1e-13)
    rings = pn_model.predict_rings(cfg, learned_stages, params, *native.T)
    np.testing.assert_allclose(np.diag(rings), actual.field, atol=2e-13)
    combined = pn_model.predict(cfg, restored, params, native)
    expected_update = model.forward_numpy(
        {"kind": "multistage", "stages": [{**spec2, "theta": trunk2, "eps": .5, "W": b @ restored[1]["head"]}]},
        native, pn_model.geometry_for_input(cfg, params),
    ).ravel()
    np.testing.assert_allclose(combined.field, actual.field + expected_update, atol=2e-13)
    np.testing.assert_allclose(
        actual.bare_masses * (1 + expected[:2]) + np.prod(actual.bare_masses) / 20.0,
        pn_model.target_masses(params[0]),
        atol=2e-15,
    )
    with np.load(output) as d:
        arrays = {k: d[k] for k in d.files}
    bad = tmp_path / "broken.npz"
    arrays["hidden"] = arrays["hidden"].astype(np.float32)
    np.savez(bad, **arrays)
    with pytest.raises(ValueError, match="float64"):
        pn_model.load(cfg, bad)
