from dataclasses import replace

import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import checkpoint, config, model, multistage, pn_core, pn_inputs, pn_model, pn_residual_audit, pn_train
from pinndorama.solvers.punctures_3d_multipatch import config as patch_config


def test_short_scale_guard_and_fourier_grids_follow_the_core_sampling_rule():
    configs = solver_config_dir("punctures_3d")
    old = config.load(configs / "G16_wide_core.toml")
    short = config.load(configs / "G17_wide_short_scale_core.toml")
    assert old.core.size == 40 and short.core.size == 116
    assert pn_model._family(old)["spatial_prefix"] == "mass_scaled_puncture_profiles_v1"
    assert pn_model._family(short)["spatial_prefix"] == "mass_scaled_short_scale_multipoles_v2"
    source_patch = patch_config.load(configs / short.run.global_operator.patch_config)
    case = pn_inputs.PNCase(tuple(pn_model.validate_query(short, [10., .9, -.9])), .03, .0001)
    base_run, base_patch = pn_inputs.case_configs(short.run, source_patch, case)
    old_run, old_patch = pn_train._case_grid(old, source_patch, case)
    run, patch = pn_train._case_grid(short, source_patch, case)
    assert run == old_run == base_run
    assert old_patch == base_patch
    assert patch == pn_core.sampling_patch(short.core, base_patch, case)
    assert patch.geometry.sinhw_1 < base_patch.geometry.sinhw_1
    assert patch.geometry.sinhw_0 > base_patch.geometry.sinhw_0


def test_core_branches_reproduce_constraints_and_weight_by_physical_field():
    cfg = config.load(solver_config_dir("punctures_3d") / "G16_wide_core.toml")
    rows = pn_model.training_inputs(cfg)
    design = np.asarray(pn_model.branch_values(cfg, rows))
    gen = np.random.default_rng(92)
    weights = gen.normal(0., .003, (len(rows),cfg.core.size))
    norms = pn_model.core_field_norms(cfg,rows,weights)
    for i in (0,26,115):
        q, d = rows[i,:2]
        geo = pn_model.geometry_for_input(cfg,rows[i])
        v = pn_core.field(cfg.core,weights[i],q,d,geo,*pn_model.projection_probes().T)
        assert norms[i] == pytest.approx(np.linalg.norm(v),rel=1e-13)
    results = pn_model.core_candidates(cfg,rows,weights,design=design)
    assert set(results) == {"uniform","relative_field","exact_anchors"}
    expected = np.linalg.lstsq(design/norms[:,None],weights/norms[:,None],rcond=None)[0]
    np.testing.assert_allclose(results["relative_field"]["head"],expected,rtol=1e-9,atol=1e-13)
    np.testing.assert_allclose(design[:27]@results["exact_anchors"]["head"],weights[:27],atol=1e-13)
    assert np.linalg.norm(design@results["exact_anchors"]["head"]-weights) < np.linalg.norm(weights)


def test_core_and_fourier_prefix_share_the_field_and_mass_forward_graph(tmp_path):
    cfg = config.load(solver_config_dir("punctures_3d") / "G16_wide_core.toml")
    assert cfg.stage_count == 5 and cfg.core.size == 40
    cfg = replace(cfg, table_path=tmp_path/"momenta.json")
    cfg.table_path.write_text("table-for-checkpoint-provenance")
    digest = {"pn_table_sha256": checkpoint.sha256(cfg.table_path)}
    probes = np.array([*pn_model.FOCI, [.14, .23, .6], [.24, 1.3, -.5]])
    query = [4.12, -.35, .41]
    inputs = pn_model.validate_query(cfg, query)
    row = np.asarray(pn_model.branch_values(cfg, inputs))
    geo = pn_model.geometry_for_input(cfg, inputs)
    rng = np.random.default_rng(26)
    head = rng.normal(0., .01, (cfg.rank, cfg.core.size))
    design = np.asarray(pn_model.branch_values(cfg, pn_model.training_inputs(cfg)))
    core = pn_model.pack_core(cfg, design @ head, design=design)
    core["eps"] = np.array(.75)
    np.testing.assert_allclose(core["head"], head, rtol=1e-12, atol=2e-15)
    core_weights = .75*(row@head)
    core_values = np.asarray(pn_core.field(cfg.core, core_weights, inputs[0], inputs[1], geo, *probes.T))
    sp = cfg.run.architecture.stages[0]
    fourier = dict(theta=multistage.init_stage_trunk(sp, 289),
                   head=rng.normal(0., 1e-4, (cfg.rank,model.readout_param_size(sp))), eps=np.array(.6))
    effective = {**sp, "theta": fourier["theta"], "W": row @ fourier["head"], "eps": fourier["eps"]}
    add = model.forward_numpy({"kind":"multistage", "stages":[effective]}, probes, geo).ravel()
    previous = None
    for stages, expected in (([core],core_values), ([core,fourier],core_values+add)):
        path = tmp_path/f"stage{len(stages)}.npz"
        sha = pn_model.save(cfg,path,stages,[{}]*len(stages),previous,source_provenance=digest)
        loaded, meta, saved_sha = pn_model.load(cfg,path,for_resume=True)
        assert saved_sha == sha and meta["parent_checkpoint_sha256"] == previous
        assert meta["core_config_sha256"] == checkpoint.sha256(cfg.core_path)
        previous = sha
        got = pn_model.predict(cfg, loaded, inputs, probes)
        np.testing.assert_allclose(got.field, expected, rtol=1e-12, atol=2e-15)
        np.testing.assert_allclose(got.bare_masses*(1+expected[:2]) + np.prod(got.bare_masses)/(2*inputs[1]),
                                   pn_model.target_masses(inputs[0]), atol=2.e-15)
        rings = pn_model.predict_rings(cfg, loaded, inputs, *probes.T)
        np.testing.assert_allclose(np.diag(rings), got.field, atol=2e-15)
    axes = tuple((np.arange(n)+.37)/n*span for n,span in ((9,1.),(7,np.pi),(5,2*np.pi)))
    case = pn_inputs.PNCase(tuple(inputs), .07, .001)
    independent = pn_residual_audit._measure(cfg, [core,fourier], case, axes)
    assert len(independent["rows"]) == 3
    assert all(np.isfinite(row["combined"]) and row["min_psi"] > 0 for row in independent["rows"])
    np.testing.assert_allclose(independent["rows"][1]["focus"],core_values[:2],atol=2e-14)
    alternate = tmp_path/"different.toml"
    alternate.write_text(cfg.core_path.read_text()+"\n")
    with pytest.raises(ValueError, match="core profile"):
        pn_model.load(replace(cfg, core_path=alternate), path)
