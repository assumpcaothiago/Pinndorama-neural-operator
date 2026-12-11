import json
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from pinndorama.solvers.punctures_3d import checkpoint, pn_large_multistage as large
from pinndorama.solvers.punctures_3d import pn_snapshot_sensors as sensors
from pinndorama.solvers.punctures_3d import pn_snapshot_coverage as coverage


def test_frozen_stages_reload_for_single_and_batched_forward_queries(tmp_path):
    with jax.experimental.enable_x64():
        rng = np.random.default_rng(5086)
        rows = np.zeros((154, 8))
        rows[:, 0] = 10**rng.random(len(rows))
        rows[:, [4, 7]] = rng.uniform(-.9, .9, (len(rows), 2))
        readings = rng.normal(size=(len(rows), 96))
        target = rng.normal(size=(len(rows), 24)) + 1
        pack = coverage.train_heads(rows, readings, target)
        before = sensors.predict_amplitudes("conditioned", pack, rows, readings)
        path = tmp_path / "decoder.npz"
        path.write_bytes(b"immutable fixture")
        cfg = SimpleNamespace(path=path)
        parent = SimpleNamespace(sha256="parent")
        for stage in (2, 3):
            settings = dict(centers_per_axis=[3, 5], width_in_grid_spacings=.8, ridge=.001)
            following = large.add_stage(pack, rows, readings, target, stage, settings)
            for key in pack:
                np.testing.assert_array_equal(pack[key], following[key])
            after = sensors.predict_amplitudes("conditioned", following, rows, readings)
            norm = np.linalg.norm(target, axis=1)
            assert np.linalg.norm((target-after)/norm[:, None]) < np.linalg.norm((target-before)/norm[:, None])
            meta = dict(format=sensors.MULTISTAGE_FORMAT, stage_count=stage, fold=-1, rank=24,
                        ridge=sensors.sensors.RIDGE, parent_sha256="parent",
                        config_sha256=checkpoint.sha256(path), decoder_sha256=checkpoint.sha256(path))
            saved = tmp_path / f"stage{stage}.npz"
            checkpoint._atomic_write_npz(saved, dict(**following, metadata_json=large.encode(meta)))
            restored, _ = sensors.read(saved, cfg, parent, path)
            single = sensors.predict_amplitudes("conditioned", restored, rows[1], readings[1])
            np.testing.assert_allclose(single, after[1], rtol=2e-12, atol=2e-12)
            pack, before = following, after
        bad = dict(pack, stage3_width=np.array([-1.]), metadata_json=large.encode(meta))
        checkpoint._atomic_write_npz(saved, bad)
        with pytest.raises(ValueError, match="positive"):
            sensors.read(saved, cfg, parent, path)


def test_compact_projection_checks_input_shapes_and_provenance(tmp_path):
    path = tmp_path / "compact.npz"
    info = dict(format="test")
    np.savez(path, cross=np.ones((3, 4)), sensors=np.ones((3, 96)),
             metadata_json=np.frombuffer(json.dumps(info).encode(), np.uint8))
    assert coverage.read_batch(path, info, 3, 4)[0].shape == (3, 4)
    with pytest.raises(ValueError, match="different training data"):
        coverage.read_batch(path, dict(format="other"), 3, 4)


def test_cubic_stage_reproduces_affine_target_and_keeps_frozen_prefix():
    rng = np.random.default_rng(259088)
    with jax.experimental.enable_x64():
        centers = rng.uniform(-1, 1, (67, 3))
        affine_target = rng.normal(size=(4, 24))
        target = centers @ affine_target[1:] + affine_target[0]
        weights, affine, defect = large.fit_cubic(centers, target, 1.e-8)
        assert float(defect) < 1.e-12
        probe = rng.normal(size=(11, 3))
        prefix = rng.normal(size=(11, 24))
        increment = sensors.cubic_increment(probe, prefix, centers, weights, affine, np.array([1.e-12]))
        expected = np.linalg.norm(prefix, axis=1, keepdims=True) * (probe @ affine_target[1:] + affine_target[0])
        np.testing.assert_allclose(increment, expected, rtol=1.e-11, atol=1.e-11)
        single = sensors.cubic_increment(probe[4], prefix[4], centers, weights, affine, np.array([1.e-12]))
        np.testing.assert_allclose(single, increment[4], rtol=1.e-12, atol=1.e-12)
