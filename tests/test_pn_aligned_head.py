"""Aligned-spin design, cubic head and puncture-mass checkpoint regression."""
import json

import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import model, multistage, pn_aligned_head as aligned, pn_model


@pytest.fixture()
def cfg():
    return pn_model.load_config(solver_config_dir("punctures_3d") / "G13_pn_target.toml")


def test_stratified_training_and_independent_cubic_prediction(cfg):
    x = aligned.stratified_rows(cfg)
    test = aligned.independent_validation_rows(cfg)
    assert x.shape == (256, 4) and test.shape == (32, 4)
    np.testing.assert_array_equal(x, aligned.stratified_rows(cfg))
    assert not set(map(tuple, x)) & set(map(tuple, test))
    assert not np.any(aligned.expand_inputs(x)[:, [2, 3, 5, 6]])
    np.testing.assert_array_equal(aligned.expand_inputs(x)[:, [0, 1, 4, 7]], x)
    center, width = aligned._bounds(cfg)
    strata = np.floor(((x-center)/width + 1) * 128)
    np.testing.assert_array_equal(np.sort(strata, axis=0), np.tile(np.arange(256)[:, None], (1, 4)))

    def truth(rows):
        q, d, light, heavy = ((rows-center)/width).T
        return 1. + 1.e-3 * (2*q - d*light + heavy**3 + q*d*heavy - 0.3*q*q*light)

    coeff = aligned.fit(cfg, x, truth(x))
    assert coeff.shape == (35,) and coeff.dtype == np.float64
    np.testing.assert_allclose(aligned.amplitude(cfg, coeff, test), truth(test), rtol=0, atol=3e-16)
    np.testing.assert_array_equal(aligned.fit(cfg, x, np.ones(len(x))), np.zeros(35))
    with pytest.raises(ValueError, match="design"):
        aligned.fit(cfg, x[::-1], truth(x[::-1]))
    with pytest.raises(ValueError, match="domain"):
        aligned.amplitude(cfg, coeff, center + 2*width)
    with pytest.raises(ValueError, match="root"):
        aligned.fit(cfg, x, np.zeros(len(x)))


def test_checkpoint_parent_authentication_and_recomputed_masses(cfg, tmp_path):
    spec = cfg.run.architecture.stages[0]
    rng = np.random.default_rng(913)
    stage = {"head": rng.normal(0., 0.001, (cfg.rank, model.readout_param_size(spec))), "eps": np.array(1.),
             "theta": multistage.init_stage_trunk(spec, cfg.run.training.seed)}
    source = {"pn_table_sha256": "3" * 64, "nrpypn_revision": cfg.nrpypn_revision}
    parent = tmp_path / "parent.npz"
    pn_model.save(cfg, parent, [stage], [{"stage": 1}], None, source_provenance=source)
    path = tmp_path / "head.npz"
    coeff = np.zeros(35)
    coeff[0] = .125
    sha = aligned.save(cfg, path, parent, coeff, training_pn_table_sha256="4" * 64, physics_roots_sha256="5" * 64)
    assert path.stat().st_size < 8192
    stages, read, meta, digest = aligned.load(cfg, path, parent)
    assert digest == sha and meta["training_count"] == 256 and meta["training_seed"] == 150914
    query = aligned.independent_validation_rows(cfg)[2]
    points = np.array([[.11, .43, -1.0], *pn_model.FOCI])
    raw = pn_model.predict(cfg, stages, aligned.expand_inputs(query), points)
    result = aligned.predict(cfg, stages, read, query, points)
    np.testing.assert_allclose(result.field, raw.field * 1.125, rtol=3e-13, atol=1e-16)
    masses = np.asarray(result.bare_masses)
    assert np.max(np.abs(masses - raw.bare_masses)) > 1.e-6
    np.testing.assert_allclose(masses * (1 + result.field[-2:]) + np.prod(masses)/(2*query[1]),
                               pn_model.target_masses(query[0]), rtol=0, atol=3e-16)
    coords, output = tmp_path/"coords.txt", tmp_path/"output.txt"
    np.savetxt(coords, points)
    assert aligned.main(["--config", str(cfg.path), "--parent", str(parent), "--checkpoint", str(path),
                         "--coords", str(coords), "--output", str(output), "--batch-size", "2", "--inputs", *map(str, query)]) == 0
    table = np.loadtxt(output)
    assert table.shape == (3, 9)
    np.testing.assert_allclose(table[:, 6], result.field, rtol=0., atol=2e-16)
    np.testing.assert_allclose(table[:, 7:], np.tile(masses, (3, 1)), rtol=0., atol=2e-16)
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    meta["parent_checkpoint_sha256"] = "6" * 64
    arrays["metadata_json"] = np.frombuffer(json.dumps(meta).encode(), np.uint8)
    damaged = tmp_path/"damaged.npz"
    np.savez(damaged, **arrays)
    with pytest.raises(ValueError, match="frozen parent"):
        aligned.load(cfg, damaged, parent)
    with pytest.raises(ValueError, match="float64"):
        aligned.save(cfg, path, parent, read.astype(np.float32), training_pn_table_sha256="4" * 64, physics_roots_sha256="5" * 64)
    with pytest.raises(ValueError, match="different paths"):
        aligned.save(cfg, parent, parent, read, training_pn_table_sha256="4" * 64, physics_roots_sha256="5" * 64)
