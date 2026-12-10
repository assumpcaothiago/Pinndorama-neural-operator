"""Small-mesh checks for the reference-free target-mass PDE audit."""

from dataclasses import replace

import numpy as np

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import (
    coordinates, model, multistage, pn_inputs, pn_model, pn_residual_audit as audit,
)


def test_single_spin_source_and_common_zero_prefix():
    cfg = pn_model.load_config(solver_config_dir("punctures_3d") / "G13_pn_target.toml")
    axes = (np.array([.074, .286, .633]), np.array([.17, 1.2, 2.6]), np.array([-.33, .21, 2.8]))
    # With only one nonzero spin, A_ij A^ij = 18 |S cross n|^2/r^6.
    spin = np.array([.11, -.14, .07])
    source_data = {f"{which}{i}_{axis}": 0. for which in "PS" for i in (0, 1) for axis in "xyz"}
    source_data.update({f"S1_{axis}": value for axis, value in zip("xyz", spin, strict=True)})
    run = replace(cfg.run, physics=replace(cfg.run.physics, **source_data))
    grid = multistage._precompute_3d_grid_system(*axes, xx0_max=1., geometry=run.geometry,
                                                physics=run.physics, loss_cfg=run.loss)
    source, greens = audit._cartesian_source(grid, run)
    pde = grid["pde"]
    xyz = coordinates.xx_to_cart(pde["xx0"][:, None], pde["xx1"][:, None], axes[2][None, :], run.geometry)
    to_light = np.stack(np.broadcast_arrays(*xyz), axis=-1) + [0., 0., run.physics.zPunc]
    distance = np.linalg.norm(to_light, axis=-1)
    cross = np.cross(spin, to_light/distance[:, :, None])
    analytic = pde["J"][:, None] * (18./8) * np.sum(cross**2, axis=-1)/distance**6
    np.testing.assert_allclose(source, analytic, rtol=1e-13)
    np.testing.assert_allclose(greens[:, 1], .5/distance[:, 0], rtol=1e-14)

    # A saved zero head must have exactly the same equations and positive
    # fitted masses as prefix zero for a genuine off-node binary.
    params = np.array(cfg.center) + np.array(cfg.half_width)*.25
    case = pn_inputs.PNCase(params, .093, .001)
    spec = cfg.run.architecture.stages[0]
    stage = dict(head=np.zeros((cfg.rank, model.readout_param_size(spec))),
                 theta=multistage.init_stage_trunk(spec, cfg.run.training.seed), eps=np.array(1.))
    report = audit._measure(cfg, [stage], case, axes)
    assert [r["prefix"] for r in report["rows"]] == [0, 1]
    for row in report["rows"]:
        assert row["combined_over_zero"] == 1. and row["robin"] == 0.
        assert row["interior"] == row["combined"] > 0.
        assert row["source_check_relative"] < 1e-12
        masses = np.array(row["bare"])
        np.testing.assert_allclose(masses + np.prod(masses)/(2*params[1]), case.targets, rtol=3e-16)
