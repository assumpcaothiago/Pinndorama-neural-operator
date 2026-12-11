"""A residual-conditioned correction must use its actual frozen field and survive restart."""

from dataclasses import replace
import fcntl
import json

import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import (
    checkpoint,
    evaluate,
    model,
    multistage,
    pn_fit,
    pn_inputs,
    pn_model,
    pn_sensor_branch as sensor,
    pn_sensor_train as train,
    pn_wide_fit,
)


def test_sparse_defect_agrees_with_isolated_bowen_york_spin_tensor():
    cfg = pn_model.load_config(solver_config_dir("punctures_3d") / "G16_wide_core.toml")
    row = pn_model.validate_query(cfg, [10.0, 0.9, 0.0])
    masses = np.asarray(pn_model.target_masses(row[0]))
    centers = np.array([[0.0, 0.0, row[1] / 2], [0.0, 0.0, -row[1] / 2]])
    points = (centers[:, None, :] + masses[:, None, None] * sensor.OFFSETS).reshape(-1, 3)
    r = np.linalg.norm(points[:, None, :] - centers, axis=-1)
    bare = np.asarray(pn_model.bare_masses(masses, np.zeros(2), row[1]))
    psi = 1 + (0.5 / r) @ bare
    # With just the light hole spinning about solver y, A^2 = 18 S^2 sin^2(theta_y)/r^6.
    spin = masses[1] ** 2 * row[4]
    expected = (
        np.repeat(masses**2, len(sensor.OFFSETS))
        * 18
        * spin**2
        * (1 - (points[:, 1] / r[:, 1]) ** 2)
        / (8 * r[:, 1] ** 6 * psi**7)
    )
    got = sensor.residual(cfg.core, row, np.zeros(cfg.core.size), 0.0, 0.0)
    np.testing.assert_allclose(got, expected, rtol=2e-13, atol=2e-15)


def test_sensor_forward_and_resumable_correction(tmp_path, monkeypatch):
    cfg = pn_model.load_config(solver_config_dir("punctures_3d") / "G16_wide_core.toml")
    cfg = replace(cfg, wide=replace(cfg.wide, degree=2, design_count=3), table_path=tmp_path / "pn.json")
    rows = pn_model.training_inputs(cfg)
    sources = {"fixture.py": "f" * 64}
    manifest = dict(
        nrpypn_revision=cfg.nrpypn_revision,
        nrpypn_sources=sources,
        nrpypn_source_sha256=pn_inputs._digest(sources),
    )
    monkeypatch.setattr(
        pn_inputs, "_evaluator", lambda *a: (lambda row: pn_inputs.PNCase(row, 0.08, 0.001), manifest)
    )
    pn_inputs.prepare_table(rows, tmp_path, cfg.table_path)
    sha = checkpoint.sha256(cfg.table_path)
    rng = np.random.default_rng(1977)
    core = {"eps": np.array(1.0), "head": rng.normal(0.0, 1.0e-4, (cfg.rank, cfg.core.size))}
    parent = tmp_path / "core.npz"
    pn_model.save(cfg, parent, [core], [{"stage": 1}], None, source_provenance={"pn_table_sha256": sha})
    spec, second = cfg.run.architecture.stages[:2]
    theta = multistage.init_stage_trunk(spec, cfg.run.training.seed)
    theta2 = multistage.init_stage_trunk(second, cfg.run.training.seed + 1009)
    records = [
        dict(theta=theta, eps=np.array(1.0), W=rng.normal(0.0, 1.0e-6, model.readout_param_size(spec)))
        for _ in rows
    ]
    proposals = tmp_path / "nodes.npz"
    pn_wide_fit.save_partial(
        proposals, 0, records, [{} for _ in rows], parent.read_bytes(), pn_wide_fit.identity(cfg, sha), 0.0
    )
    settings = tmp_path / "sensor.toml"
    settings.write_text("schema_version=1\nrank=3\nrelative_ridge=0.0001\n")
    monkeypatch.setattr(
        pn_wide_fit,
        "guard",
        lambda cfg, index, prefix, stage, *a: (stage, {"fraction": 1.0, "normalized_rms": [0.4, 0.4]}),
    )
    first = train.train(cfg, settings, parent, tmp_path / "fit", proposals=proposals)
    branch, stages, meta, digest = sensor.read(cfg, first, for_training=True)
    assert meta["parent_checkpoint_sha256"] == checkpoint.sha256(parent)
    zero_spin = rows[0].copy()
    zero_spin[[4, 7]] = 0.0
    np.testing.assert_array_equal(
        sensor.residual(cfg.core, zero_spin, np.zeros(cfg.core.size), 0.0, 0.0), np.zeros(sensor.SENSORS)
    )
    fit_rows = []
    interrupt_at = [3]

    def fit_node(*, run, patch, counts, stage_index, base_stages, targets, core_prefix):
        i = len(fit_rows)
        if interrupt_at and i == interrupt_at[0]:
            interrupt_at.clear()
            raise InterruptedError("allocation ended")
        fit_rows.append(i)
        assert stage_index == 1
        predicted = sensor.predict(cfg, branch, stages, rows[i], np.asarray(pn_model.FOCI))
        np.testing.assert_allclose(
            predicted.field,
            np.asarray(core_prefix.focus() + pn_fit._focus_values(base_stages, run.physics.zPunc)),
            atol=5.0e-14,
        )
        w = np.sin(i + np.arange(model.readout_param_size(second))) * 1.0e-7
        return {"W": w, "eps": np.array(0.2), "theta": theta2}, {"norm_final": 0.123}

    monkeypatch.setattr(pn_fit, "fit_stage", fit_node)
    with pytest.raises(InterruptedError, match="allocation ended"):
        train.train(cfg, settings, first, tmp_path / "more")
    with (tmp_path / "more/.training.lock").open("a+b") as other_job:
        fcntl.flock(other_job.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="another trainer"):
            train.train(cfg, settings, first, tmp_path / "more")
    completed_nodes = sorted((tmp_path / "more/stage03_nodes").glob("node_*.npz"))
    assert len(completed_nodes) == 3
    original_hashes = [checkpoint.sha256(path) for path in completed_nodes]
    second_path = train.train(cfg, settings, first, tmp_path / "more")
    assert [checkpoint.sha256(path) for path in completed_nodes] == original_hashes
    b2, s2, m2, _ = sensor.read(cfg, second_path)
    assert m2["parent_checkpoint_sha256"] == digest and fit_rows == list(range(len(rows)))
    for name in branch:
        np.testing.assert_array_equal(branch[name], b2[name])
    for name in stages[0]:
        np.testing.assert_array_equal(stages[0][name], s2[0][name])
    row = rows[4]
    x0 = np.array([0.015, 0.1, 0.3])
    x1 = np.array([0.21, 1.2, 0.75])
    phi = np.array([-0.71, 0.41, 0.93])
    pts = np.stack((x0, x1, phi), axis=1)
    rings = sensor.forward(cfg, sensor.prepare(cfg, b2, s2, row), x0, x1, phi, rings=True)
    pred = sensor.predict(cfg, b2, s2, row, pts)
    np.testing.assert_allclose(np.diag(rings), pred.field, atol=5.0e-14)
    native = tmp_path / "native.txt"
    np.savetxt(native, pts)
    # Forward inference is independent of the PN table after training.
    cfg_no_table = replace(cfg, table_path=tmp_path / "absent.json")
    table = evaluate.evaluate_checkpoint(
        cfg_no_table, second_path, native, tmp_path / "output.txt", pn_inputs=tuple(row), batch_size=2
    )
    values = np.loadtxt(table)
    np.testing.assert_allclose(values[:, -3], pred.field, atol=1.0e-14)
    np.testing.assert_allclose(values[:, -2:], np.tile(pred.bare_masses, (len(pts), 1)), atol=1.0e-14)
    # A resumed writer must detect any saved proposal from an unrelated frozen model.
    restored = tmp_path / "bad"
    nodes = restored / "stage03_nodes"
    nodes.mkdir(parents=True)
    orig = tmp_path / "more/stage03_nodes/node_0000.npz"
    with np.load(orig, allow_pickle=False) as ar:
        bad = {k: ar[k] for k in ar}
    md = json.loads(bad["metadata_json"].tobytes())
    md["parent_sha256"] = "0" * 64
    bad["metadata_json"] = np.frombuffer(checkpoint._json_bytes(md), np.uint8)
    checkpoint._atomic_write_npz(nodes / orig.name, bad)
    with pytest.raises(ValueError, match="frozen parent"):
        train.train(cfg, settings, first, restored)
