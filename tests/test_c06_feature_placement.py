"""Matched axisymmetric feature placement, monitoring, and checkpoint compatibility."""

from dataclasses import replace

import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import checkpoint, config, coordinates, defect_pilot, multistage


def _stage(mode, **overrides):
    spec = dict(arch="rf_tanh_3d", width=32, omega=40, omega_ang=4, core_max=0.1,
                m_phi_max=0, Nxx0=12, Nxx1=10, Nxx2=8, optimizer="varpro",
                freeze_trunk=True, steps=1, max_stage_amplitude=10, feature_placement=mode)
    return config._validate_multistage_stage(dict(spec, **overrides), 0)


def _run(spec):
    base = config.load(solver_config_dir("punctures_3d") / "C06_multistage_3d.toml")
    return replace(base, architecture=replace(base.architecture, stages=(spec,)),
                   collocation=replace(base.collocation, spectrum_Nxx0=40, spectrum_Nxx1=24))


def test_known_indicator_moves_only_unreserved_biases(monkeypatch):
    run = _run(_stage("uniform"))
    spec = run.architecture.stages[0]
    initial = multistage.init_stage_trunk(spec, 117)
    uniform, control = multistage._place_axisymmetric_features(initial, spec, run, [], 117)

    def known_indicator(run, prefix, grid_shape):
        n0, n1, _ = grid_shape
        col = run.collocation
        x0 = multistage._cell_centers_1d(col.xx0_min, col.xx0_max, n0)
        x1 = multistage._cell_centers_1d(col.xx1_min, col.xx1_max, n1)
        r = coordinates.spherical_radius_from_xx(x0[:, None], x1, run.geometry)
        corr = np.zeros((n0, n1))
        corr[1, 2] = 1.0
        corr[-1, -1] = 1e4  # The target aperture excludes this cell.
        return x0, x1, corr, np.ones_like(corr), r

    monkeypatch.setattr(defect_pilot, "estimate_correction", known_indicator)
    adaptive, diag = multistage._place_axisymmetric_features(initial, _stage("defect"), run, [], 117)
    width = spec["width"]
    np.testing.assert_array_equal(uniform[:2 * width], initial[:2 * width])
    np.testing.assert_array_equal(adaptive[:2 * width], initial[:2 * width])
    reserved = diag["global_coverage_neurons"]
    assert np.count_nonzero(uniform[2 * width:] == adaptive[2 * width:]) >= reserved
    assert diag["effective_indicator_cells"] == 1
    assert diag["centers_inside_radius"] >= width - reserved
    assert control["centers_inside_radius"] < width - reserved
    assert 1 < diag["unique_center_cells"] <= reserved + 1


def test_placed_stage_roundtrips_and_checks_policy_on_resume(tmp_path):
    run = _run(_stage("uniform"))
    spec = run.architecture.stages[0]
    record, summary = multistage.fit_single_stage(stage_index=0, base_stages=[], stage_spec=spec, run=run)
    assert summary["placement"]["mode"] == "uniform"
    meta = checkpoint.build_multistage_metadata(
        run, stage="stage_00", step=1, parent_sha256=None, accepted_stages=[record],
    )
    path = tmp_path / "uniform.npz"
    checkpoint.save_multistage(path, {"kind": "multistage", "stages": [record]}, meta)
    loaded, _, _ = checkpoint.load_for_run(run, path)
    np.testing.assert_array_equal(loaded["stages"][0]["theta"], record["theta"])
    for spec in [_stage("defect"), _stage("uniform", placement_radius=9)]:
        with pytest.raises(ValueError, match="does not match"):
            checkpoint.load_for_run(_run(spec), path)


@pytest.mark.parametrize("change", [
    {"m_phi_max": 1}, {"freeze_trunk": False}, {"placement_uniform_fraction": 0},
])
def test_unsupported_placement_rejected(change):
    with pytest.raises(ValueError, match="placement"):
        _stage("defect", **change)
