"""Frozen orbital, isolated-spin and interaction prefix contracts."""

from dataclasses import replace

import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import (
    checkpoint,
    evaluate,
    model,
    multistage,
    pn_core,
    pn_inputs,
    pn_isolated_spin,
    pn_isolated_boost,
    pn_signed_spin_orbit as signed,
    pn_model,
    pn_sensor_branch,
    pn_spin_orbit,
    pn_wide_fit,
)


@pytest.fixture
def embedded_prior(tmp_path):
    root = solver_config_dir("punctures_3d")
    table = tmp_path / "input.json"
    table.write_text("{}")
    normal = pn_model.load_config(root / "G22_wide_spin_orbit_interactions.toml")
    cfg = replace(normal, table_path=table, wide=replace(normal.wide, degree=2))
    orbit = replace(pn_model.load_config(root / "G16_wide_core.toml"), table_path=table)
    rng = np.random.default_rng(150954)
    spec = orbit.run.architecture.stages[0]
    phi_stage = dict(
        theta=multistage.init_stage_trunk(spec, 314),
        eps=np.array(0.4),
        head=rng.normal(0.0, 2e-6, (orbit.rank + 3, model.readout_param_size(spec))),
    )
    branch = dict(
        core_eps=np.array(0.8),
        core_head=rng.normal(0.0, 2e-4, (orbit.rank, orbit.core.size)),
        momenta=np.zeros((orbit.rank, 2)),
        mean=np.zeros(60),
        dev=np.ones(60),
        pca=rng.normal(0.0, 0.2, (60, 3)),
    )
    branch["momenta"][0] = [0.1, 0.001]
    source = tmp_path / "orbital.npz"
    orbit_meta = dict(
        format=pn_sensor_branch.FORMAT,
        schema_version=1,
        branch=dict(rank=3, relative_ridge=1e-4),
        identity=pn_wide_fit.identity(orbit, checkpoint.sha256(table)),
        source_core_sha256="a" * 64,
        parent_checkpoint_sha256="a" * 64,
        stage_count=2,
        history=[dict(stage=1), dict(stage=2)],
    )
    orbit_sha = pn_sensor_branch.write(source, branch, [phi_stage], orbit_meta)
    iso = tmp_path / "isolated.npz"
    im = dict(
        format=pn_isolated_spin.FORMAT,
        radial_units="bare_mass",
        chi="S/target_ADM_mass^2",
        spec=dict(
            count=3, lmax=2, envelope="hypot", hidden="tanh", start=0.2, stop=0.9, slope=2.0, factor_spin=True
        ),
    )
    checkpoint._atomic_write_npz(
        iso,
        dict(
            nodes=np.array([0.0, 1.0]),
            weights=rng.normal(0.001, 0.0004, (2, 10)),
            metadata_json=np.frombuffer(checkpoint._json_bytes(im), np.uint8),
        ),
    )
    path = tmp_path / "first.npz"
    sha = pn_spin_orbit.bootstrap(cfg, orbit, source, iso, path)
    assert pn_spin_orbit.bootstrap(cfg, orbit, source, iso, path) == sha
    return cfg, orbit, branch, phi_stage, path, source, iso, sha, orbit_sha


def test_embedded_priors_independent_of_interaction_rank_and_total_mass_closure(tmp_path, embedded_prior):
    cfg, orbit, branch, phi_stage, path, source, iso, sha, orbit_sha = embedded_prior
    table = cfg.table_path
    rng = np.random.default_rng(197)
    spec = cfg.run.architecture.stages[0]
    source.unlink()
    iso.unlink()
    state = pn_spin_orbit.read(cfg, path)
    assert state.metadata["orbital_checkpoint_sha256"] == orbit_sha
    assert state.orbital_config.rank == 84 and cfg.rank == 10
    points = np.vstack((pn_model.FOCI, [[0.2, 0.3, 0.4], [0.3, 0.7, -0.6], [0.7, 1.7, 2.0]]))
    zero = [4.0, 0.0, 0.0]
    np.testing.assert_allclose(
        pn_spin_orbit.prepare(cfg, state, zero).predict(points).field,
        pn_sensor_branch.predict(orbit, branch, [phi_stage], zero, points).field,
        rtol=1e-10,
        atol=2e-13,
    )
    row = pn_model.validate_query(cfg, [4.0, -0.65, 0.25])
    prior = pn_spin_orbit.prepare(cfg, state, row)
    correction = dict(eps=np.array(0.3), head=rng.normal(0.0, 2e-4, (cfg.rank, cfg.core.size)))
    with pytest.raises(ValueError, match="checksum"):
        pn_spin_orbit.write_next(cfg, state, correction, {"stage": 2}, "b" * 64, tmp_path / "bad.npz")
    second = tmp_path / "second.npz"
    sha2 = pn_spin_orbit.write_next(cfg, state, correction, {"stage": 2}, sha, second)
    more = dict(phi_stage, head=rng.normal(0.0, 2e-6, (cfg.rank, model.readout_param_size(spec))))
    third = tmp_path / "third.npz"
    pn_spin_orbit.write_next(cfg, pn_spin_orbit.read(cfg, second), more, {"stage": 3}, sha2, third)
    complete = pn_spin_orbit.read(cfg, third)
    two = pn_spin_orbit.prepare(cfg, complete, row, correction_count=1)
    core = pn_model.effective_core(cfg, correction, row)
    np.testing.assert_allclose(
        two.point(*points.T),
        prior.point(*points.T)
        + pn_core.field(core.spec, core.weights, core.q, core.separation, core.geometry, *points.T),
    )
    field = pn_spin_orbit.prepare(cfg, complete, row)
    value, bare = field.predict(points)
    np.testing.assert_allclose(np.diag(field.rings(*points.T)), value, atol=1e-12)
    np.testing.assert_allclose(field.focus(), value[:2], atol=1e-12)
    np.testing.assert_allclose(
        (1 + value[:2]) * bare + np.prod(bare) / (2 * row[1]), pn_model.target_masses(row[0])
    )
    case = pn_inputs.PNCase(tuple(row), 0.07, 0.0002)
    axes = (np.linspace(0.1, 0.85, 12), np.linspace(0.2, 2.7, 10), np.linspace(-3.0, 2.0, 7))
    report = pn_spin_orbit.audit_case(cfg, [complete, *complete.corrections], case, axes)
    assert len(report["rows"]) == 4 and report["independent_mass_difference"] < 1e-9
    native = tmp_path / "points.tsv"
    np.savetxt(native, points, header="xx0 xx1 xx2")
    output = tmp_path / "field.tsv"
    table.unlink()
    evaluate.evaluate_checkpoint(cfg, third, native, output, batch_size=2, pn_inputs=row)
    result = np.loadtxt(output)
    np.testing.assert_allclose(result[:, -3], value, atol=2e-13)
    np.testing.assert_allclose(result[:, -2:], np.tile(bare, (len(points), 1)), atol=2e-13)


def test_signed_prior_uses_the_signed_pn_input_and_survives_source_removal(tmp_path, embedded_prior):
    plain_cfg, _, _, _, path, source, iso, _, _ = embedded_prior
    cfg = pn_model.load_config(solver_config_dir("punctures_3d") / "G23_wide_signed_spin_orbit.toml")
    cfg = replace(cfg, table_path=plain_cfg.table_path, wide=plain_cfg.wide)
    br_source = tmp_path / "boost.npz"
    info = dict(
        format=pn_isolated_boost.FORMAT,
        schema_version=1,
        conventions=pn_isolated_boost.CONVENTIONS,
        config_sha256="1" * 64,
        isolated_sha256=checkpoint.sha256(iso),
    )
    arrays = dict(
        nodes=np.array([0.0, 1.0]),
        centers=np.array([-0.1, 0.6]),
        slopes=np.array([2.0, 2.0]),
        weights=np.full((2, 1, 4), 0.04),
    )
    checkpoint._atomic_write_npz(
        br_source, {**arrays, "metadata_json": np.frombuffer(checkpoint._json_bytes(info), np.uint8)}
    )
    base = tmp_path / "signed.npz"
    digest = signed.bootstrap(cfg, plain_cfg, path, br_source, base)
    with pytest.raises(ValueError, match="configured signed"):
        signed.read(plain_cfg, base)
    plain = pn_spin_orbit.read(plain_cfg, path)
    for external in (br_source, path, source, iso):
        external.unlink()
    first = signed.read(cfg, base)
    pts = np.vstack((pn_model.FOCI, [[0.3, 1.0, 0.2], [0.4, 0.5, 1.5], [0.6, 2.1, 0.7]]))
    q = 4.0
    plus = signed.prepare(cfg, first, [q, 0.6, -0.8])
    minus = signed.prepare(cfg, first, [q, -0.6, 0.8])
    common = pn_spin_orbit.prepare(plain_cfg, plain, [q, 0.6, -0.8])
    # This fixture has a constant signed-momentum head, so the boost alone is exactly odd in both spins.
    a, b, even = [np.asarray(obj.point(*pts.T)) for obj in (plus, minus, common)]
    np.testing.assert_allclose((a + b) / 2, even, atol=4e-14)
    assert np.max(abs(a - b)) > 1e-6
    zero = signed.prepare(cfg, first, [q, 0.0, 0.0])
    np.testing.assert_array_equal(zero.isolated.boost.point(*pts.T), np.zeros(len(pts)))
    np.testing.assert_allclose(plus.masses(), pn_model.bare_masses(pn_model.target_masses(q), a[:2], 10.0))
    corrected = tmp_path / "corrected.npz"
    addition = {"head": np.full((cfg.rank, cfg.core.size), 2e-5), "eps": np.asarray(0.5)}
    signed.write_next(cfg, first, addition, {"stage": 2}, digest, corrected)
    saved = signed.read(cfg, corrected)
    physical = pn_inputs.PNCase(tuple(plus.row), 0.056, 0.00015)
    report = signed.audit_case(
        cfg,
        [saved, *saved.corrections],
        physical,
        (np.linspace(0.05, 0.95, 13), np.linspace(0.1, 3.0, 11), np.linspace(-2.8, 2.8, 9)),
    )
    assert len(report["rows"]) == 3 and report["independent_mass_difference"] < 1.0e-9
    cfg.table_path.unlink()
    replay = signed.prepare(cfg, signed.read(cfg, corrected), plus.row)
    native = tmp_path / "points.tsv"
    np.savetxt(native, pts, header="xx0 xx1 xx2")
    output = tmp_path / "evaluated.tsv"
    evaluate.evaluate_checkpoint(cfg, corrected, native, output, pn_inputs=plus.row, batch_size=3)
    np.testing.assert_allclose(np.loadtxt(output)[:, -3], replay.point(*pts.T), atol=2e-13)
