"""Resume the mass-scaled operator from nodal physics fits and protect weak-field anchors."""
import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import config, model, multistage, pn_core_train, pn_model, pn_wide_fit


def test_shared_core_guard_rejects_one_bad_anchor():
    values = np.ones((28, 2, len(pn_wide_fit.FRACTIONS), 2))
    values[:, :, 1, 0] = .25
    values[4, 1, 1, 0] = 1.1
    values[:, :, 2, 0] = .6
    packed = {"head": np.zeros((1, 2)), "eps": np.array(1.)}
    for protect, expected in ((False, 1.), (True, .5)):
        result, meta = pn_wide_fit.select_fraction(packed, values, protect_anchors=protect)
        assert result["eps"] == meta["fraction"] == expected
        assert meta["case_count"] == len(values)


def test_raw_core_checkpoint_authenticates_cases_and_preserves_proposals(tmp_path):
    cfg = config.load(solver_config_dir("punctures_3d") / "G16_wide_core.toml")
    weights = np.arange(2 * cfg.core.size, dtype=np.float64).reshape(2, -1)
    path = tmp_path / "partial.npz"
    identity = pn_wide_fit.identity(cfg, "1" * 64)
    nodes = [{"norm_final": .1}, {"norm_final": .2}]
    pn_core_train._save(path, weights, nodes, identity, 3.1)
    recovered, diagnostics, seconds = pn_core_train.read_partial(cfg, path, identity)
    np.testing.assert_array_equal(recovered, weights)
    assert diagnostics == nodes and seconds == 3.1
    with pytest.raises(ValueError, match="incompatible"):
        pn_core_train.read_partial(cfg, path, {**identity, "pn_table": "2" * 64})


def test_relative_fourier_projection_uses_the_whole_physical_field():
    from dataclasses import replace

    cfg = config.load(solver_config_dir("punctures_3d") / "G20_wide_core_relative_fourier.toml")
    assert cfg.fourier_projection == "relative_total_field"
    cfg = replace(cfg, wide=replace(cfg.wide, degree=2, design_count=2))
    rows = pn_model.training_inputs(cfg)
    design = np.asarray(pn_model.branch_values(cfg, rows))
    rng = np.random.default_rng(5112)
    core = dict(eps=np.array(.7), head=rng.normal(0., 1e-3, (cfg.rank, cfg.core.size)))
    first, second = cfg.run.architecture.stages[:2]
    prefix = dict(theta=multistage.init_stage_trunk(first, 912), eps=np.array(.3),
                  head=rng.normal(0., 1e-3, (cfg.rank, model.readout_param_size(first))))
    theta = multistage.init_stage_trunk(second, 731)
    raw = rng.normal(0., 1e-3, (len(rows), model.readout_param_size(second)))
    updates = [dict(theta=theta, eps=np.array(1./(i+1)), W=w) for i,w in enumerate(raw)]
    scaled, weighted_design, scales = pn_wide_fit.relative_total_projection_rows(
        cfg, 1, [core, prefix], updates, design, rows)
    points = pn_model.projection_probes()
    norms = []
    for i, row in enumerate(rows):
        head = np.zeros((cfg.rank, raw.shape[1]))
        head[0] = raw[i]
        local = dict(theta=theta, head=head, eps=updates[i]["eps"])
        values = pn_model.predict(cfg, [core, prefix, local], row, points).field
        norms.append(np.linalg.norm(values))
    np.testing.assert_allclose(scales, np.median(norms)/np.asarray(norms), rtol=3e-12)
    packed = pn_model.pack_stage(cfg, 1, scaled, design=weighted_design)
    expected = np.linalg.lstsq(weighted_design, np.stack([s["eps"]*s["W"] for s in scaled]), rcond=None)[0]
    np.testing.assert_allclose(packed["head"], expected, atol=2e-14)
