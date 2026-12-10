"""Scientific checkpoint contract and a public CLI smoke for the staged JAX operator."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import shutil

import numpy as np
import pytest

from pinndorama._paths import REPO_ROOT, solver_config_dir
from pinndorama.reproducibility import evaluate as dispatch
from pinndorama.solvers.punctures_3d_multipatch import (
    checkpoint,
    jax_checkpoint,
    jax_config,
    jax_model,
    train,
)


@pytest.fixture
def pilot_config(tmp_path: Path) -> Path:
    case = "MP01_gw150914_monopole_robin_3d.toml"
    shutil.copyfile(solver_config_dir("punctures_3d_multipatch") / case, tmp_path / case)
    path = tmp_path / "pilot.toml"
    path.write_text(f"""schema_version = 1
dtype = "float64"
name = "two-stage dispatch smoke"
science_config = "{case}"
[architecture]
kind = "multipatch_branch_trunk"
activation = "tanh"
[[architecture.stages]]
width = 4
depth = 1
rank = 3
steps = 1
learning_rate = 0.001
scale = 1.0
[[architecture.stages]]
width = 4
depth = 1
rank = 3
steps = 1
learning_rate = 0.001
scale = 0.1
[collocation]
sampling = "cell_centered"
ball_n0 = 4
ball_n1 = 4
ext_n0 = 5
ext_n1 = 4
n_phi = 6
[training]
seed = 89
optimizer = "adam"
batch_size = 8
""", encoding="utf-8")
    return path


def test_prefix_checkpoint_scientific_compatibility(pilot_config, tmp_path):
    run = jax_config.load(pilot_config)
    spec = run.stages[0]
    prefix = [jax_model.init_stage(run.seed, spec.width, spec.rank, depth=spec.depth)]
    path = tmp_path / "prefix.npz"
    digest = jax_checkpoint.save(run, prefix, path, None, [])
    options = jax_config.with_overrides(run, seed=17, Nxx0=7, Nxx2=8, adam_steps=4)
    loaded, metadata, actual_digest = jax_checkpoint.load(options, path)
    assert actual_digest == digest and metadata["source_config_sha256"] == checkpoint.sha256(pilot_config)
    assert metadata["config"]["collocation"]["sampling"] == "cell_centered"
    assert set(prefix[0]) == set(loaded[0])
    for key in prefix[0]:
        np.testing.assert_array_equal(loaded[0][key], prefix[0][key])
        assert loaded[0][key].dtype == np.float64
    with np.load(path, allow_pickle=False) as archive:
        assert archive["metadata_json"].dtype == np.uint8
    for incompatible in (
        replace(run, physics=replace(run.physics, S0_y=run.physics.S0_y + 0.01)),
        replace(run, geometry=replace(run.geometry, sinhw_0=0.3)),
        replace(run, ansatz=replace(run.ansatz, output_transform="identity")),
        replace(run, loss=replace(run.loss, outer_robin_mode="multipole_consistent")),
        replace(run, stages=(replace(spec, rank=spec.rank + 1),)),
        replace(run, stages=(replace(spec, scale=0.5),)),
    ):
        with pytest.raises(ValueError, match="incompatible"):
            jax_checkpoint.load(incompatible, path)


def test_train_resume_frozen_prefix_and_fresh_evaluator(pilot_config, tmp_path, monkeypatch):
    run = jax_config.load(pilot_config)
    # Save a known prefix and perform one real Adam step on a new stage via the public trainer.
    spec = run.stages[0]
    prefix = [jax_model.init_stage(run.seed, spec.width, spec.rank, depth=spec.depth)]
    prior = tmp_path / "prefix.npz"
    parent_hash = jax_checkpoint.save(run, prefix, prior, None, [])
    output = tmp_path / "trained"
    assert train.main([
        "--config", str(pilot_config), "--output-dir", str(output),
        "--resume-checkpoint", str(prior), "--adam-steps", "1",
    ]) == 0
    final = output / "checkpoint_final.npz"
    stages, info, _ = jax_checkpoint.load(run, final)
    assert len(stages) == 2 and info["parent_checkpoint_sha256"] == parent_hash
    for key in prefix[0]:
        np.testing.assert_array_equal(stages[0][key], prefix[0][key])

    xyz = np.array([[0.1, 0.05, 5.0], [-0.1, 0.2, -5.0], [2.2, 0.1, 5.0], [5.0, 0.4, 0.0]])
    preds = []
    for params, stage in zip(stages, run.stages, strict=True):
        values, _, _ = jax_model.make_stage_functions(run.geometry, run.physics, stage.scale)
        preds.append(np.asarray(values(params, xyz)))
    assert np.max(np.abs(preds[1])) > 0.0

    # A deliberately unrelated native prefix catches accidentally scoring the first three columns.
    coordinates = np.column_stack((np.ones_like(xyz), xyz))
    coords_path = tmp_path / "coords.txt"
    np.savetxt(coords_path, coordinates)
    target = tmp_path / "predictions.txt"
    monkeypatch.setenv("PYTHONPATH", str(REPO_ROOT / "src"))
    assert dispatch.main([
        "punctures-3d-multipatch", "--config", str(pilot_config), "--checkpoint", str(final),
        "--coords", str(coords_path), "--output", str(target),
    ]) == 0
    restored = np.loadtxt(target)
    np.testing.assert_array_equal(restored[:, :6], coordinates)
    np.testing.assert_allclose(restored[:, 6], preds[0] + preds[1], rtol=1e-12, atol=1e-14)
