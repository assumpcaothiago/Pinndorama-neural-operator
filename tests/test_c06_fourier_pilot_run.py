"""Pilot artifact compatibility and frozen-parent ring evaluation."""

import json

import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import checkpoint, config, fourier_pilot_run, multistage


def test_pilot_artifact_checks_mode_layout_and_parent(tmp_path):
    run = config.load(solver_config_dir("punctures_3d") / "C06_stage6_signed_pilot.toml")
    meta = {"schema_version": 1, "representation": "real_fourier_raw_outer_ghost",
            "m_max": 2, "grid_shape": [7, 8, 9], "parent_sha256": "parent",
            "config_sha256": checkpoint.sha256(run.source_path)}
    path = tmp_path / "pilot.npz"
    x0 = multistage._cell_centers_1d(0.0, 1.0, 7)
    x1 = multistage._cell_centers_1d(0.0, np.pi, 8)
    arrays = dict(xx0=x0, xx1=x1, raw_modes=np.zeros((5, 8, 8)),
                  metadata=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8))
    np.savez(path, **arrays)
    assert fourier_pilot_run.load_pilot(path, run, "parent")["raw_modes"].shape == (5, 8, 8)
    with pytest.raises(ValueError, match="parent"):
        fourier_pilot_run.load_pilot(path, run, "other")
    np.savez(path, **dict(arrays, raw_modes=arrays["raw_modes"][:, :-1]))
    with pytest.raises(ValueError, match="extent"):
        fourier_pilot_run.load_pilot(path, run, "parent")


def test_frozen_axisymmetric_prefix_agrees_with_explicit_full_rings():
    run = config.load(solver_config_dir("punctures_3d") / "C06_stage6_signed_pilot.toml")
    spec = dict(run.architecture.stages[-1], width=3)
    theta = multistage.init_stage_trunk(spec, 218)
    w = np.array([.2, .03, -.01, .07])
    spec.update(theta=theta, W=w, eps=.31)
    c = multistage._cell_centers_1d
    grid = multistage._precompute_3d_grid_system(c(0., 1., 8), c(0., np.pi, 9), c(-np.pi, np.pi, 6),
                xx0_max=1., geometry=run.geometry, physics=run.physics, loss_cfg=run.loss)
    actual = multistage._base_state_for_grid([spec], grid)
    expected = multistage._eval_rf3d_stage_on_tensor_grid(w, theta, spec, grid, eps=spec["eps"])
    for key, values in zip(("u_base", "lin_base", "bc_base"), expected, strict=True):
        np.testing.assert_allclose(actual[key], values, rtol=1e-13, atol=1e-13)
