"""Check the shared chart kernel, its physical decoder and the controlled exterior."""

import jax.numpy as jnp
import numpy as np

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import pn_inputs, pn_model, pn_patch_student as student
from pinndorama.solvers.punctures_3d_multipatch import config, jax_c06_basis as basis


def test_dynamic_patch_columns_match_original_and_preserve_exterior():
    config.enable_jax_x64()
    cfg = pn_model.load_config(solver_config_dir("punctures_3d") / "G23_wide_signed_spin_orbit.toml")
    case = pn_inputs.PNCase((10., 10., 0., 0., .2, 0., 0., -.3), .01, .0001)
    patch = config.load(cfg.run.source_path.parent / cfg.run.global_operator.patch_config)
    _, single = pn_inputs.case_configs(cfg.run, patch, case)
    stock, mass = [student.chart_scales(cfg, case, a) for a in ("stock", "mass")]
    spec = student.Trunk(5, 3, 2, 3, 1, 3, .14, 15.)
    params = student._template(spec)
    xyz = jnp.asarray([[.3, 0., 4.5], [.5, 0., -5.], [3., 0., 12.], [0., 0., 5.]])
    for m in range(4):
        fn = student._column_kernel(spec, m)
        evaluate = lambda scales: np.asarray(fn(params["c06_w"], params["c06_b"], scales, xyz))
        fixed = evaluate(stock)
        orig = basis.make_basis_functions(single.geometry, single.physics, 1., m)[0](params, xyz)
        np.testing.assert_allclose(fixed, orig, rtol=1.e-13, atol=3.e-15)
        varying = evaluate(mass)
        np.testing.assert_array_equal(fixed[2], varying[2])
        assert np.linalg.norm(fixed[:2] - varying[:2]) > 1.e-4
        if m > 0:
            np.testing.assert_array_equal(varying[-1], 0.)


def test_patch_decoder_retains_both_quadratures_at_shifted_phi():
    config.enable_jax_x64()
    cfg = pn_model.load_config(solver_config_dir("punctures_3d") / "G23_wide_signed_spin_orbit.toml")
    case = pn_inputs.PNCase((4., 10., 0., 0., -.5, 0., 0., .15), .02, .001)
    spec = student.Trunk(5, 3, 2, 3, 1, 3, .14, 15.)
    params = student._template(spec)
    scales = student.chart_scales(cfg, case, "mass")
    geo = pn_model.geometry_for_input(cfg, case.inputs)
    x, t, phi = np.array([.05,.20,.7]), np.array([.13,2.9,1.47]), np.array([1.2,-.7])
    xyz = student._xyz(x, t, geo)
    rng = np.random.default_rng(17)
    weights = []
    target = np.zeros((len(x),len(phi)))
    for m in range(4):
        matrix = student._batched_columns(student._column_kernel(spec, m), params, scales, xyz)
        coeff = rng.normal(size=(matrix.shape[1], 1 if m == 0 else 2))
        phase = np.stack([np.cos(m*phi), np.sin(m*phi)]) if m else np.ones((1,len(phi)))
        target += matrix @ coeff @ phase
        weights.append(coeff)
    decoder = student.Readout(spec, geo, scales, params["c06_w"], params["c06_b"], tuple(weights))
    np.testing.assert_allclose(decoder.rings(x,t,phi), target, atol=1.e-14)
