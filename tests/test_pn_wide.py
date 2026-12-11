"""The broad-domain stage projects on case index while preserving the spatial basis."""
from dataclasses import replace
import hashlib

import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import config, model, multistage, pn_model, pn_wide, pn_wide_fit


def test_cross_platform_log_mass_ratio_verification(cfg):
    rows = pn_model.training_inputs(cfg)
    perturbed = rows.copy()
    perturbed[30, 0] = np.nextafter(perturbed[30, 0], np.inf)
    pn_wide.validate_table_design(cfg.wide, perturbed)
    for row, dimension, delta in [(30, 0, 1e-10), (0, 0, np.spacing(1.)), (30, 4, 1e-15)]:
        bad = rows.copy()
        bad[row, dimension] += delta
        with pytest.raises(ValueError, match="training design"):
            pn_wide.validate_table_design(cfg.wide, bad)
    with pytest.raises(ValueError, match="training design"):
        pn_wide.validate_table_design(cfg.wide, rows[::-1])


@pytest.fixture
def cfg():
    return config.load(solver_config_dir("punctures_3d") / "G15_wide_aligned.toml")


def test_wide_design_rank_and_query_contract(cfg):
    rows = pn_model.training_inputs(cfg)
    assert len(rows) == 283 and cfg.rank == 84
    assert len(np.unique(rows, axis=0)) == len(rows)
    np.testing.assert_array_equal(rows[[0, 26]][:, [0, 4, 7]], [[1., -.9, -.9], [10., .9, .9]])
    np.testing.assert_array_equal(pn_model.validate_query(cfg, [10., -.15, .8]), [10, 10, 0, 0, -.15, 0, 0, .8])
    for column in [1, 2, 3, 5, 6]:
        bad = rows[8].copy()
        bad[column] += .01
        with pytest.raises(ValueError, match="outside"):
            pn_model.validate_query(cfg, bad)
    design = np.asarray(pn_model.branch_values(cfg, rows))
    assert np.linalg.matrix_rank(design) == cfg.rank
    np.testing.assert_array_equal(design[:, 0], np.ones(len(rows)))
    # Check the independent numpy-polynomial evaluation for all 84 features.
    x = 2 * np.log(rows[:, 0]) / np.log(10.) - 1
    l, h = rows[:, 4]/.9, rows[:, 7]/.9
    ref = []
    for total in range(cfg.wide.degree + 1):
        for i in range(total+1):
            for j in range(total-i+1):
                ref.append(np.polynomial.legendre.legval(x, [0]*i + [1])
                           * np.polynomial.legendre.legval(l, [0]*j + [1])
                           * np.polynomial.legendre.legval(h, [0]*(total-i-j) + [1]))
    np.testing.assert_allclose(design.T, ref, atol=2e-14)


def test_project_physical_columns_freeze_shared_prefix_and_restart(cfg, tmp_path):
    cfg = replace(cfg, wide=replace(cfg.wide, degree=2, design_count=3), table_path=tmp_path/"table.json")
    cfg.table_path.write_text("test")
    row_inputs = pn_model.training_inputs(cfg)
    design = np.asarray(pn_model.branch_values(cfg, row_inputs))
    rng = np.random.default_rng(76)
    spec = cfg.run.architecture.stages[0]
    theta = multistage.init_stage_trunk(spec, cfg.run.training.seed)
    physical = rng.normal(0., 1e-3, size=(len(row_inputs), model.readout_param_size(spec)))
    # Unequal normalization ensures projection acts on eps_i W_i, which multiplies the common trunk.
    records = [dict(theta=theta, eps=np.array(i + 1.), W=row/(i + 1)) for i, row in enumerate(physical)]
    packed = pn_model.pack_stage(cfg, 0, records)
    oracle = np.linalg.pinv(design) @ physical
    np.testing.assert_allclose(packed["head"], oracle, rtol=1e-9, atol=1e-15)
    i = 5
    local = pn_model.node_stage(cfg, 0, packed, i)
    np.testing.assert_allclose(local["W"], design[i] @ oracle, rtol=1e-9, atol=1e-15)
    assert np.max(np.abs(local["W"] - physical[i])) > 1e-4
    stamp = pn_wide_fit.projection_check(cfg, 0, packed, records, design)
    assert stamp["max_abs_difference"] < 1e-12
    # Compare analytic leave-one-case-out errors to actually dropping each
    # binary. Probe residuals are independent across the binaries at stage one.
    probes = physical[:, :3]
    fitted = design @ np.linalg.lstsq(design, probes, rcond=None)[0]
    press = pn_wide_fit._leave_one_case_out(design, probes, fitted)
    residuals = []
    for k in range(len(design)):
        keep = np.arange(len(design)) != k
        head = np.linalg.lstsq(design[keep], probes[keep], rcond=None)[0]
        residuals.append(design[k] @ head - probes[k])
    np.testing.assert_allclose(press["all"]["relative_l2"], np.linalg.norm(residuals)/np.linalg.norm(probes))
    assert press["all"]["cases"] == len(row_inputs)
    query = [3.1, -.41, .23]
    pub = pn_model.predict(cfg, [packed], query, np.array(pn_model.FOCI))
    np.testing.assert_allclose(pub.bare_masses * (1 + pub.field) + np.prod(pub.bare_masses)/20.,
                               pn_model.target_masses(query[0]), atol=2e-15)
    table_sha = hashlib.sha256(b"test").hexdigest()
    parent_path = tmp_path/"stage1.npz"
    parent_sha = pn_model.save(cfg, parent_path, [packed], [{"stage": 1}], None,
                               source_provenance={"pn_table_sha256": table_sha})
    identity = pn_wide_fit.identity(cfg, table_sha)
    part = tmp_path/"partial.npz"
    spec2 = cfg.run.architecture.stages[1]
    proposals = [dict(theta=multistage.init_stage_trunk(spec2, 331), eps=np.array(.1),
                      W=rng.normal(0., 1e-3, model.readout_param_size(spec2)))]
    pn_wide_fit.save_partial(part, 1, proposals, [{"accepted": True}], parent_path.read_bytes(), identity, 2.4)
    stages, _, actual_sha, data, recovered, nodes, seconds = pn_wide_fit.resume_partial(cfg, part, identity)
    assert actual_sha == parent_sha and seconds == 2.4 and len(nodes) == 1
    assert data == parent_path.read_bytes()
    np.testing.assert_array_equal(stages[0]["head"], packed["head"])
    np.testing.assert_array_equal(recovered[0]["W"], proposals[0]["eps"] * proposals[0]["W"])
    with pytest.raises(ValueError, match="incompatible"):
        pn_wide_fit.resume_partial(cfg, part, {**identity, "pn_table": "0"*64})
