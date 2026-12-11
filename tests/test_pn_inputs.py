"""Check orbital-frame labels, target-mass units, geometry and offline PN inputs."""

import json

import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import config, pn_inputs
from pinndorama.solvers.punctures_3d_multipatch import config as patch_config


def test_target_masses_and_vector_rotation_at_non_aligned_orbit():
    # The in-plane components and unequal masses distinguish every label and sign.
    case = pn_inputs.PNCase((2., 12., .1, .2, .3, -.4, .2, -.1), .07, -.002)
    solver = case.source_parameters(bare_masses=(.61, .29))
    heavy, light = case.targets
    assert (heavy, light) == (2/3, 1/3)
    assert (solver["bare_mass_0"], solver["bare_mass_1"], solver["zPunc"]) == (.61, .29, 6.)
    def components(prefix):
        return np.array([solver[f"{prefix}_{axis}"] for axis in "xyz"])
    np.testing.assert_array_equal(components("P0"), [.07, 0., .002])
    np.testing.assert_array_equal(components("P1"), [-.07, 0., -.002])
    np.testing.assert_allclose(components("S0"), heavy**2 * np.array([-.2, -.1, .4]))
    np.testing.assert_allclose(components("S1"), light**2 * np.array([-.2, .3, -.1]))
    np.testing.assert_array_equal(np.cross(pn_inputs._rotate([1., 0., 0.]), pn_inputs._rotate([0., 1., 0.])),
                                  pn_inputs._rotate([0., 0., 1.]))


def test_case_uses_variable_foci_and_scaled_patch_coverage():
    run = config.load(solver_config_dir("punctures_3d") / "G12_four_spatial_stages.toml")
    patch = patch_config.load(solver_config_dir("punctures_3d_multipatch") / "MP01_gw150914_monopole_robin_3d.toml")
    case = pn_inputs.PNCase((1., 12., 0., 0., 0., 0., 0., 0.), .08, .001)
    native, charts = pn_inputs.case_configs(run, patch, case)
    assert native.geometry.bScale == native.physics.zPunc == charts.physics.zPunc == 6.
    assert native.geometry.AMAX == charts.geometry.AMAX == run.geometry.AMAX
    assert native.architecture is run.architecture
    assert charts.geometry.R2_0 == 1.2 * patch.geometry.R2_0
    assert charts.loss.q_transition_r_end == 1.2 * patch.loss.q_transition_r_end
    assert config.source_parameter_dict(native.physics) == patch_config.source_parameter_dict(charts.physics)
    with pytest.raises(ValueError, match="spin vector"):
        pn_inputs.validate_inputs((2., 10., .8, .8, 0., 0., 0., 0.))


def test_case_table_authenticates_contents_and_parameter_order(monkeypatch, tmp_path):
    sources = {"module.py": "f" * 64}
    meta = dict(nrpypn_revision="b" * 40, nrpypn_sources=sources, nrpypn_source_sha256=pn_inputs._digest(sources))
    monkeypatch.setattr(pn_inputs, "_evaluator", lambda *args: (lambda x: pn_inputs.PNCase(x, .08, .001), meta))
    cases = [(1.2, 10., 0., 0., 0., 0., 0., 0.), (1.3, 10., 0., 0., 0., 0., 0., 0.)]
    path = tmp_path / "inputs.json"
    pn_inputs.prepare_table(cases, tmp_path, path)
    rows, loaded = pn_inputs.load_table(path, cases)
    assert rows[0].inputs == cases[0] and loaded == meta
    with pytest.raises(ValueError, match="ordering"):
        pn_inputs.load_table(path, reversed(cases))
    document = json.loads(path.read_text())
    document["cases"][0]["p_r"] *= 2
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="digest"):
        pn_inputs.load_table(path, cases)


def test_compiled_momenta_preserve_all_inputs_and_feed_pt_into_pr():
    import sympy as sp
    from types import SimpleNamespace

    q, d, *spins = sp.symbols("q d a b c e f g")
    tangent = sp.Symbol("Pt")
    pt = q / (1 + d) + sum(i * x for i, x in enumerate(spins, 1))
    pr = tangent**2 / (1 + q) + spins[0] * spins[5] - spins[1] * spins[3]
    row = (4., 10., .1, -.2, .3, -.4, .15, .5)

    def substitute(expr, *inputs, nPt=None):
        values = dict(zip((q, d, *spins), inputs, strict=True))
        if nPt is not None:
            values[tangent] = nPt
        return expr.xreplace(values)

    evaluate = pn_inputs._compiled_momenta(SimpleNamespace(num_eval=substitute), pt, pr, sp)
    case = evaluate(row)
    t = float(substitute(pt, *row))
    np.testing.assert_allclose([case.p_t, case.p_r], [t, float(substitute(pr, *row, nPt=t))], rtol=2e-15)


def test_extend_with_exact_prepared_rows(monkeypatch, tmp_path):
    sources = {"module.py": "f" * 64}
    meta = dict(nrpypn_revision="b" * 40, nrpypn_sources=sources, nrpypn_source_sha256=pn_inputs._digest(sources))
    evaluated = []

    def factory(checkout, expected, method):
        def evaluate(row):
            evaluated.append(row)
            return pn_inputs.PNCase(row, .08, .001 if method == "upstream" else np.nextafter(.001, 1.))
        return evaluate, meta.copy()

    monkeypatch.setattr(pn_inputs, "_evaluator", factory)
    a, b = [(q, 10., 0., 0., 0., 0., 0., 0.) for q in (3., 4.)]
    original, output = tmp_path / "original.json", tmp_path / "extended.json"
    pn_inputs.prepare_table([a], tmp_path, original)
    old = original.read_bytes()
    evaluated.clear()
    pn_inputs.prepare_table([b, a], tmp_path, output, method="compiled", reuse_table=original)
    rows, src = pn_inputs.load_table(output)
    assert evaluated == [b] and src == meta and old == original.read_bytes()
    assert rows[0].p_r == np.nextafter(.001, 1.) and rows[1].p_r == .001
    assert json.loads(output.read_text())["evaluation"] == {
        "method": "compiled", "reused_table_sha256": pn_inputs.sha256_file(original), "reused_rows": 1}
    with pytest.raises(ValueError, match="different path"):
        pn_inputs.prepare_table([a, b], tmp_path, original, method="compiled", reuse_table=original)
    meta["nrpypn_revision"] = "a" * 40
    with pytest.raises(ValueError, match="authenticated NRPyPN source"):
        pn_inputs.prepare_table([a, b], tmp_path, output, method="compiled", reuse_table=original)
