"""Check branch inputs, public fields, and lossless mass-family checkpoints."""
from dataclasses import replace
import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import mass_ratio_model as family, model, multistage


@pytest.fixture()
def cfg():
    return family.load_config(solver_config_dir("punctures_3d") / "G10_mass_ratio.toml")


def test_ratio_and_conditioned_neural_branch(cfg):
    p = cfg.run.physics
    for q in (cfg.q_min, p.bare_mass_0 / p.bare_mass_1, cfg.q_max):
        new = family.physics_for_ratio(cfg, q)
        assert np.isclose(new.bare_mass_0 / new.bare_mass_1, q, rtol=2e-16)
        assert np.isclose(new.bare_mass_0 + new.bare_mass_1, p.bare_mass_0 + p.bare_mass_1, rtol=2e-16)
        assert replace(new, bare_mass_0=p.bare_mass_0, bare_mass_1=p.bare_mass_1) == p
    assert family.physics_for_ratio(cfg, p.bare_mass_0 / p.bare_mass_1) == p
    nodes = -np.cos(np.pi * np.arange(cfg.rank) / (cfg.rank - 1))
    low, high = ((q - 1.0) / (q + 1.0) for q in (cfg.q_min, cfg.q_max))
    d = low + (high - low) * (nodes + 1.0) / 2.0
    values = np.asarray(family.branch_values(cfg, (1.0 + d) / (1.0 - d)))
    np.testing.assert_allclose(values, np.eye(cfg.rank), rtol=0, atol=1e-10)
    branch = np.asarray(family.branch_values(cfg, cfg.train_ratios))
    assert np.linalg.cond(branch) < 10
    with pytest.raises(ValueError, match="ratio"):
        family.physics_for_ratio(cfg, cfg.q_max + 0.1)
    assert np.isnan(family.branch_values(cfg, np.array([cfg.q_max + .1]))).all()


def test_stage_and_sweep_checkpoint_forward(cfg, tmp_path):
    rng = np.random.default_rng(18)
    stages = []
    for i, spec in enumerate(cfg.run.architecture.stages[:2]):
        stages.append({"head": rng.normal(scale=.01, size=(cfg.rank, model.readout_param_size(spec))),
                       "theta": multistage.init_stage_trunk(spec, 507 + i), "eps": np.array(.25)})
    history = [{"stage": 1}]
    prefix_path, active_path = tmp_path / "stage1.npz", tmp_path / "sweep1.npz"
    parent = family.save(cfg, prefix_path, stages[:1], history, None)
    digest = family.save(cfg, active_path, stages, history, parent, completed_stages=1, sweep=1)
    loaded, meta, actual = family.load(cfg, active_path, for_resume=True)
    assert actual == digest and meta["parent_checkpoint_sha256"] == parent
    assert (meta["completed_stages"], meta["sweep"], meta["history"]) == (1, 1, history)
    for a, b in zip(stages, loaded, strict=True):
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])

    radial = np.array([.02, .17, .5])
    theta = np.array([.15, 2.57, 1.5])
    phi = np.array([-2.3, -.31, 1.33])
    points = np.column_stack((np.repeat(radial, len(phi)), np.repeat(theta, len(phi)), np.tile(phi, len(radial))))
    q = 1.39
    # Independent NumPy evaluation using the unconditioned hidden layer and its
    # exact linear change of basis, followed by the existing native field evaluator.
    low, high = ((value - 1.0) / (value + 1.0) for value in (cfg.q_min, cfg.q_max))
    x = 2 * ((q - 1) / (q + 1) - low) / (high - low) - 1
    nodes = -np.cos(np.arange(cfg.rank) * np.pi / (cfg.rank - 1))
    centers = -np.cos((.5 + np.arange(cfg.rank - 1)) * np.pi / (cfg.rank - 1))
    H = np.column_stack((np.ones(cfg.rank), np.tanh(cfg.branch_slope * (nodes[:, None] - centers))))
    b = np.linalg.solve(H.T, np.r_[1., np.tanh(cfg.branch_slope * (x - centers))])
    eff = [{**s, "W": b @ a["head"], "theta": a["theta"], "eps": a["eps"]}
           for s, a in zip(cfg.run.architecture.stages[:2], loaded, strict=True)]
    expected = model.forward_numpy({"kind": "multistage", "stages": eff}, points, cfg.run.geometry)[:, 0]
    actual_field = np.asarray(family.predict(cfg, loaded, q, points))
    np.testing.assert_allclose(actual_field, expected, rtol=0, atol=1e-11)
    np.testing.assert_allclose(family.predict_rings(cfg, loaded, q, radial, theta, phi).ravel(),
                               actual_field, rtol=0, atol=1e-13)
    assert np.linalg.norm(actual_field - family.predict(cfg, loaded, 1.74, points)) > 1e-4
    changed = replace(cfg, run=replace(cfg.run, training=replace(cfg.run.training, seed=101)))
    family.load(changed, active_path)
    with pytest.raises(ValueError, match="restart"):
        family.load(changed, active_path, for_resume=True)
    family.load(changed, prefix_path, for_resume=True)
    with pytest.raises(ValueError, match="branch"):
        family.load(replace(cfg, branch_slope=1.1), active_path)
    with pytest.raises(ValueError, match="branch"):
        family.load(replace(cfg, branch_evaluation="rational_cardinal"), active_path, for_resume=True)
    with pytest.raises(ValueError, match="progress"):
        family.save(cfg, active_path, stages, history, parent, completed_stages=1, sweep=0)
    with np.load(active_path, allow_pickle=False) as archive:
        arrays = dict(archive)
    arrays["stage_0_head"] = arrays["stage_0_head"].astype(np.float32)
    bad = tmp_path / "corrupt.npz"
    np.savez(bad, **arrays)
    with pytest.raises(ValueError, match="float64"):
        family.load(cfg, bad)


def test_high_rank_cardinal_branch_spans_shifted_tanh_and_preserves_g10(cfg):
    high = family.load_config(solver_config_dir("punctures_3d") / "G11_mass_ratio.toml")
    assert high.rank < len(high.train_ratios) and high.branch_evaluation == "rational_cardinal"
    for case in (cfg, high):
        x = np.linspace(-1., 1., 97)
        nodes = -np.cos(np.arange(case.rank) * np.pi / (case.rank - 1))
        centers = -np.cos((.5 + np.arange(case.rank - 1)) * np.pi / (case.rank - 1))

        def ratio(x):
            asym = ((x + 1.) / 2.) * ((case.q_max - 1.) / (case.q_max + 1.))
            return np.clip((1. + asym) / (1. - asym), case.q_min, case.q_max)

        def raw(x):
            return np.column_stack((np.ones(len(x)), np.tanh(case.branch_slope * (x[:, None] - centers))))

        stable = replace(case, branch_evaluation="rational_cardinal")
        sampled = np.asarray(family.branch_values(stable, ratio(x)))
        np.testing.assert_allclose(family.branch_values(stable, ratio(nodes)), np.eye(case.rank), rtol=0, atol=2e-13)
        np.testing.assert_allclose(sampled @ raw(nodes), raw(x), rtol=0, atol=4e-14)
        assert np.linalg.cond(family.branch_values(stable, stable.train_ratios)) < 2.
        if case.branch_evaluation == "dense_transform":
            np.testing.assert_allclose(sampled, family.branch_values(case, ratio(x)), rtol=0, atol=8e-12)
