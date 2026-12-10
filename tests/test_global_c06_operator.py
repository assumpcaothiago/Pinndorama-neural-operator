from dataclasses import replace

import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import config, evaluate, global_model, model, multistage


def test_global_checkpoint_and_forward(tmp_path):
    run = config.load(solver_config_dir("punctures_3d") / "G01_global_c06_native.toml")
    spec = run.architecture.stages[0]
    rng = np.random.default_rng(7)
    stage = {**spec, "eps": 0.01, "theta": multistage.init_stage_trunk(spec, 503),
             "W": rng.normal(size=model.readout_param_size(spec))}
    stages = [global_model.condition_readout(run, 0, stage)]
    path = tmp_path / "checkpoint.npz"
    digest = global_model.save(run, path, stages, [], None)
    loaded, _, saved_digest = global_model.load(run, path)
    assert saved_digest == digest
    x0, x1, ph = rng.random(5), rng.random(5) * np.pi, np.array([-3.0, 0.5, 3.0])
    points = np.column_stack((np.repeat(x0, len(ph)), np.repeat(x1, len(ph)), np.tile(ph, len(x0))))
    control = model.forward_numpy({"kind": "multistage", "stages": [stage]}, points, run.geometry)[:, 0]
    np.testing.assert_allclose(global_model.predict(run, loaded, points), control, atol=1e-13)
    np.testing.assert_allclose(global_model.predict_rings(run, loaded, x0, x1, ph).ravel(), control, atol=1e-13)
    coords = tmp_path / "native.txt"
    np.savetxt(coords, points)
    out = evaluate.evaluate_checkpoint(run, path, coords, tmp_path / "result.txt", batch_size=8)
    np.testing.assert_allclose(np.loadtxt(out)[:, -1], control, atol=1e-13)
    changed = replace(run, physics=replace(run.physics, P0_x=0.3))
    assert not np.allclose(global_model.predict(changed, loaded, points), control)
    with pytest.raises(ValueError, match="physics"):
        global_model.load(changed, path)


def test_patch_resolution_override_scales_both_ball_and_exterior_counts():
    run = config.load(solver_config_dir("punctures_3d") / "G02_global_c06_patch.toml")
    updated = config.with_overrides(run, Nxx0=run.collocation.Nxx0 // 2)
    for original, new in zip(run.global_operator.patch_counts, updated.global_operator.patch_counts):
        br, bt, er, et = original
        assert new == (round(br / 2), bt, round(er / 2), et)
