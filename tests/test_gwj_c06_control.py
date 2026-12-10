"""Check native C06 and regional JAX scores at exactly the same ordered points."""

import numpy as np

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import config, model, multistage
from pinndorama.solvers.punctures_3d.relative_l2_twopunctures import build_evaluation_grid_3d
from pinndorama.solvers.punctures_3d_multipatch import jax_c06_control as control
from pinndorama.solvers.punctures_3d_multipatch.relative_l2_twopunctures import build_c06_evaluation_grid_3d


def test_original_meridian_blocks_preserve_order_and_geometry():
    run = config.load(solver_config_dir("punctures_3d") / "C06_multistage_3d.toml")
    dims = (18, 14, 7)
    native = build_evaluation_grid_3d(*dims, run, 15.0)
    regional = control._regional_grid(native, run.geometry)
    expected = build_c06_evaluation_grid_3d(*dims, z_punc=run.physics.zPunc, radius_limit=15.0)
    for attribute in ("rho_2d", "z_2d", "phi_1d", "cartesian", "weights"):
        np.testing.assert_array_equal(getattr(regional, attribute), getattr(expected, attribute))

    stage = dict(run.architecture.stages[0], n_core=4, n_outer=3, k_full=2, k_max=3, m_phi_max=2)
    stage.update(
        eps=0.7,
        theta=multistage.init_stage_trunk(stage, 73),
        W=np.random.default_rng(22).normal(size=model.readout_param_size(stage)),
    )
    params = {"kind": "multistage", "stages": [stage]}
    points = np.column_stack((
        np.repeat(native.xx0_2d, native.nxx2),
        np.repeat(native.xx1_2d, native.nxx2),
        np.tile(native.xx2_1d, native.xx0_2d.size),
    ))
    actual = control._fixed_field(params, native, run.geometry, chunk=3)
    np.testing.assert_allclose(actual, model.forward_numpy(params, points, run.geometry)[:, 0], atol=5e-14)
