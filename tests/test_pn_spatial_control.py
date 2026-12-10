from dataclasses import replace

import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import model, pn_inputs, pn_model, pn_residual_audit, pn_spatial_control as control
from pinndorama.solvers.punctures_3d_multipatch import config as patch_config
from pinndorama.solvers.punctures_3d_multipatch import coordinates


PATH = solver_config_dir("punctures_3d") / "GWJ038_spatial_controls.toml"


def test_long_sweep_control_changes_only_iteration_budgets():
    short, _, qref = control.load_experiment(PATH)
    long, arms, new_qref = control.load_experiment(PATH.with_name("GWJ038_long_sweeps.toml"))
    assert arms == ["original"] and new_qref == qref
    specs = long.run.architecture.stages
    assert [spec["steps"] for spec in specs] == [24, 12, 6, 4]
    assert [spec["steps"] for spec in short.run.architecture.stages] == [4, 2, 2, 2]
    reset = tuple(dict(spec, steps=ref["steps"]) for spec,ref in zip(specs,short.run.architecture.stages,strict=True))
    assert replace(long, run=replace(long.run, architecture=replace(long.run.architecture, stages=reset))) == short


def test_mass_stretch_matches_shell_locations_and_keeps_patch_supports():
    cfg, _, qref = control.load_experiment(PATH)
    patch = patch_config.load(cfg.run.source_path.parent / cfg.run.global_operator.patch_config)
    case = pn_inputs.PNCase((10., 10., 0., 0., .9, 0., 0., -.9), .04, .001)
    new = control.sampling_patch(patch, case, qref, "mass_scaled")
    assert control.sampling_patch(patch, case, qref, "original") is patch
    g = patch.geometry
    assert replace(new.geometry, sinhw_0=g.sinhw_0, sinhw_1=g.sinhw_1) == g
    for i, (ref, mass) in enumerate(zip((qref/(1+qref), 1/(1+qref)), case.targets)):
        r2 = getattr(g, f"R2_{i}")
        w = getattr(g, f"sinhw_{i}")
        w_new = getattr(new.geometry, f"sinhw_{i}")
        x_ref = coordinates.sinh_map_s_from_r(ref, length=r2, width=w)
        x_new = coordinates.sinh_map_s_from_r(mass, length=r2, width=w_new)
        np.testing.assert_allclose(x_new, x_ref, atol=2e-13)
        for n in (30, 73):
            x = (np.arange(n)+.5)/n
            r = coordinates.sinh_map_r_and_derivs(x, length=r2, width=w_new)[0]
            assert (r < mass).sum() == (x < x_ref).sum()
    assert new.geometry.sinhw_1 < g.sinhw_1
    assert new.geometry.sinhw_0 > g.sinhw_0


def test_control_checkpoint_matches_fitted_field_and_binds_pn_row(tmp_path, monkeypatch):
    cfg, _, qref = control.load_experiment(PATH)
    sources = {"fixture.py": "f"*64}
    data = dict(nrpypn_revision=cfg.nrpypn_revision, nrpypn_sources=sources,
                nrpypn_source_sha256=pn_inputs._digest(sources))
    monkeypatch.setattr(pn_inputs, "_evaluator", lambda *args: (lambda x: pn_inputs.PNCase(x,.04,.001), data))
    inputs = [(4.,10.,0.,0.,.2,0.,0.,-.1), (3.,10.,0.,0.,.2,0.,0.,-.1)]
    table = tmp_path/"cases.json"
    cases, _ = pn_inputs.prepare_table(inputs, tmp_path, table)
    spec = dict(cfg.run.architecture.stages[0], n_core=4, n_outer=3, k_full=3, k_max=5,
                m_phi_max=2, Nxx2=12, Nxx1=11, steps=1)
    run = replace(cfg.run, architecture=replace(cfg.run.architecture, stages=(spec,)),
                  global_operator=replace(cfg.run.global_operator,patch_counts=((12,11,25,16),)))
    cfg = replace(cfg, run=run)
    sha = control.fit(cfg, table, 0, "mass_scaled", qref, tmp_path, experiment_sha256="a"*64)
    path = tmp_path/"mass_scaled/case_00/checkpoint_final.npz"
    stages, meta, saved = control.load(cfg, path, table, 0)
    assert saved == sha and meta["history"][0]["accepted"]
    with pytest.raises(ValueError, match="table or case"):
        control.load(cfg, path, table, 1)
    pts = np.array([[0.,0.,0.], [0.,np.pi,-.7], [.6,2.,.7]])
    out = control.predict(cfg, stages, cases[0], pts)
    independent = model.forward_numpy({"kind":"multistage","stages":stages}, pts, cfg.run.geometry)
    np.testing.assert_allclose(out.field, independent.ravel(), atol=5e-13)
    np.testing.assert_allclose(out.bare_masses, meta["history"][0]["bare_masses"], atol=5e-13)
    ring = control.predict_rings(cfg, stages, cases[0], pts[:,0], pts[:,1], pts[:,2])
    np.testing.assert_allclose(np.diag(ring), out.field, atol=5e-13)
    monkeypatch.setattr(pn_model, "load_config", lambda _: cfg)
    monkeypatch.setattr(pn_residual_audit, "COUNTS", (15, 17, 13))
    audit = pn_residual_audit.audit(PATH, path, table, [0], spatial_control=True)
    assert audit["checkpoint_sha256"] == sha
    case_audit = audit["cases"]["0"]
    assert case_audit["sampling"] == "mass_scaled"
    assert case_audit["rows"][0]["combined_over_zero"] == 1.
    assert 0 < case_audit["rows"][1]["combined_over_zero"] < 1.
    distribution = case_audit["rows"][-1]["interior_distribution"]
    np.testing.assert_allclose(sum(distribution["azimuthal_fractions"]), 1., atol=2e-14)
    np.testing.assert_allclose(sum(distribution["mass_shell_fractions"].values()), 1., atol=2e-14)


@pytest.mark.parametrize("nphi", [12, 13])
def test_residual_distribution_resolves_a_single_azimuthal_harmonic(nphi):
    phi = 2*np.pi*(np.arange(nphi) + .37)/nphi
    weighted = np.array([1., 2.])[:,None] * np.cos(3*phi)
    dist = pn_residual_audit._interior_distribution(weighted, np.array([[2.,.1],[.1,2.]]), [0.7,0.3])
    np.testing.assert_allclose(dist["azimuthal_fractions"][3], 1., atol=1e-14)
    np.testing.assert_allclose(dist["mass_shell_fractions"]["heavy_0_1"], .2, atol=1e-14)
    np.testing.assert_allclose(dist["mass_shell_fractions"]["light_0_1"], .8, atol=1e-14)
