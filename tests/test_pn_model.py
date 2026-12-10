"""Target mass, sparse branch and reload tests independent of the training residual."""
from dataclasses import replace

import jax
import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import checkpoint, model, multistage, pn_model as pn


@pytest.fixture()
def cfg():
    return pn.load_config(solver_config_dir("punctures_3d") / "G13_pn_target.toml")


def test_analytic_bare_masses_and_tangent():
    bare = np.array([[.54, .42], [.84, .14], [.05, .02]])
    focus = np.array([[.07, .13], [.10, .24], [-.015, .78]])
    separation = np.array([10., 7., .0001])
    target = bare * (1 + focus) + np.prod(bare, axis=1)[:, None] / (2 * separation[:, None])
    result = np.asarray(pn.bare_masses(target, focus, separation))
    np.testing.assert_allclose(result[:2], bare[:2], rtol=4e-16, atol=0.)
    # At D=1e-4 the common interaction term is 5. Rounding the two targets
    # there loses absolute precision when recovering masses of order .01.
    np.testing.assert_allclose(result[2], bare[2], rtol=1e-14, atol=0.)
    recovered = result * (1 + focus) + np.prod(result, axis=1)[:, None] / (2 * separation[:, None])
    np.testing.assert_allclose(recovered, target, rtol=4e-16, atol=0.)
    # From differentiating the two ADM mass identities with targets fixed.
    jac = np.diag(1 + focus[0]) + np.tile(bare[0, ::-1] / (2 * separation[0]), (2, 1))
    expected = -np.linalg.solve(jac, np.diag(bare[0]))
    np.testing.assert_allclose(jax.jacfwd(pn.bare_masses, 1)(target[0], focus[0], separation[0]),
                               expected, rtol=5e-15, atol=1e-16)
    assert np.isnan(pn.bare_masses(target[0], [0., -1.1], 10.)).all()
    np.testing.assert_allclose(pn.target_masses(np.array([1., 2.])), [[.5, .5], [2/3, 1/3]])


def test_cardinal_normalized_mass_spin_and_separation_cross_terms(cfg):
    rng = np.random.default_rng(523)
    for pairs in ((), ((1, 5),), cfg.mixed_pairs):
        c = replace(cfg, mixed_pairs=pairs)
        nodes = pn.training_inputs(c)
        assert nodes.shape == (c.rank, 8)
        np.testing.assert_array_equal(pn.branch_values(c, nodes), np.eye(c.rank))
        cases = np.asarray(c.center) + c.half_width * rng.uniform(-1., 1., (31, 8))
        def powers(x):
            t = np.tanh(c.branch_slope * ((x - c.center) / c.half_width)) / np.tanh(c.branch_slope)
            return np.column_stack((np.ones(len(t)), t, t**2, *(t[:, i]*t[:, j] for i, j in pairs)))
        np.testing.assert_allclose(np.asarray(pn.branch_values(c, cases)) @ powers(nodes), powers(cases),
                                   rtol=0., atol=2e-14)
    bad = list(cfg.center)
    bad[1] += 2 * cfg.half_width[1]
    assert np.isnan(pn.branch_values(cfg, [bad])).all()
    with pytest.raises(ValueError, match="outside"):
        pn.validate_query(cfg, bad)


def test_checkpoint_forward_masses_and_physical_geometry(cfg, tmp_path):
    from pinndorama.solvers.punctures_3d.evaluate import evaluate_checkpoint

    rng = np.random.default_rng(821)
    spec = cfg.run.architecture.stages[0]
    theta = multistage.init_stage_trunk(spec, cfg.run.training.seed)
    records = [{"theta": theta, "eps": np.array((j + 1)/20.),
                "W": rng.normal(0., 2e-5, model.readout_param_size(spec))} for j in range(cfg.rank)]
    stage = pn.pack_stage(cfg, 0, records)
    for i, row in enumerate(records):
        node = pn.node_stage(cfg, 0, stage, i)
        np.testing.assert_array_equal(node["W"]*node["eps"], row["W"]*row["eps"])
    focal = np.asarray(pn.FOCI)
    coords = np.array([[.16, .4, .9], [.26, 2.8, -2.], [.002, .22, .4]])
    case = np.asarray(cfg.center) + np.asarray(cfg.half_width) * np.linspace(-.7, .9, 8)
    geometry = pn.geometry_for_input(cfg, case)
    assert geometry.bScale == case[1] / 2
    c = replace(cfg, table_path=tmp_path/"unused.json")
    c.table_path.write_text("{}")
    provenance = {"pn_table_sha256": checkpoint.sha256(c.table_path), "nrpypn_revision": cfg.nrpypn_revision}
    dst = tmp_path/"checkpoint_final.npz"
    sha = pn.save(c, dst, [stage], [{"stage": 1}], None, source_provenance=provenance)
    stages, meta, digest = pn.load(c, dst, for_resume=True)
    assert sha == digest and meta["family"]["input_order"] == list(pn.PARAMETER_NAMES)
    c.table_path.write_text("changed")
    with pytest.raises(ValueError, match="momentum table"):
        pn.load(c, dst, for_resume=True)
    c.table_path.unlink()
    pn.load(c, dst)
    branch = np.asarray(pn.branch_values(c, case))
    # The raw stage evaluator uses independent NumPy contractions, separately
    # from the JIT path that evaluates all requested points and foci together.
    weight = sum(v*row["eps"]*row["W"] for v, row in zip(branch, records, strict=True))
    raw = {"kind": "multistage", "stages": [{**spec, "theta": theta, "W": weight, "eps": 1.}]}
    ref = model.forward_numpy(raw, np.vstack((coords, focal)), geometry).ravel()
    prediction = pn.predict(c, stages, case, coords)
    np.testing.assert_allclose(prediction.field, ref[:len(coords)], atol=3e-15, rtol=0)
    bare = np.asarray(prediction.bare_masses)
    np.testing.assert_allclose(bare*(1 + ref[-2:]) + bare.prod()/(2*case[1]), pn.target_masses(case[0]),
                               rtol=0., atol=2e-16)
    rings = pn.predict_rings(c, stages, case, coords[:, 0], coords[:, 1], coords[:, 2])
    np.testing.assert_allclose(np.diag(rings), prediction.field, rtol=0., atol=2e-15)

    coordfile, outfile = tmp_path/"coords", tmp_path/"u.txt"
    np.savetxt(coordfile, coords)
    evaluate_checkpoint(c, dst, coordfile, outfile, pn_inputs=tuple(case), batch_size=2)
    data = np.loadtxt(outfile)
    assert data.shape == (3, 9)
    np.testing.assert_allclose(data[:, 6], prediction.field, rtol=0., atol=3e-15)
    np.testing.assert_allclose(data[:, -2:], np.tile(bare, (3, 1)), rtol=0., atol=3e-15)

    with np.load(dst, allow_pickle=False) as archive:
        weights = dict(archive)
    weights["stage_0_head"] = weights["stage_0_head"].astype(np.float32)
    np.savez(tmp_path/"bad.npz", **weights)
    with pytest.raises(ValueError, match="float64"):
        pn.load(c, tmp_path/"bad.npz")
    with pytest.raises(ValueError, match="domain"):
        pn.load(replace(c, branch_slope=.1), dst)
    with pytest.raises(ValueError, match="identical spatial trunk"):
        pn.pack_stage(cfg, 0, [*records[:-1], {**records[-1], "theta": theta + 1.}])
