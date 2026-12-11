"""Regressions for fitting a regular field under target puncture ADM masses."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import config, global_fit, global_jax_fit, model, pn_fit, pn_inputs, pn_model
from pinndorama.solvers.punctures_3d_multipatch import config as patch_config


def test_monopole_jacobian_includes_the_implicit_bare_mass_derivative():
    config.enable_jax_x64()
    rng = np.random.default_rng(534)
    n, k = 7, 3
    field, lap = (jnp.asarray(rng.normal(size=(n, k))) for _ in range(2))
    focus = jnp.array([.05, .11])
    dfocus = jnp.asarray(rng.normal(size=(2, k)))
    greens = jnp.asarray(rng.uniform(.1, 1., size=(n, 2)))
    source = jnp.asarray(rng.uniform(.1, 1., size=(n, 1)))
    targets = pn_model.target_masses(36/29)
    eq = greens, source, jnp.ones((n, 1)), jnp.ones((1, 1)), targets, 10.

    def equations(w):
        state = ((field @ w)[:, None], (lap @ w)[:, None], jnp.zeros((1, 1)),
                 (focus + dfocus @ w)[:, None])
        return pn_fit._monopole_residual(state, *eq)

    w = jnp.zeros(k)
    _, derivative, _ = equations(w)
    source_tangent = pn_fit._monopole_tangent(field, dfocus, greens, targets, focus, 10.)
    jacobian = lap + derivative * source_tangent
    direction = jnp.asarray(rng.normal(size=k))
    step = 1.e-6
    direct = (equations(w + step*direction)[0] - equations(w - step*direction)[0]) / (2*step)
    np.testing.assert_allclose(jacobian @ direction, direct[:, 0], rtol=2e-8, atol=2e-9)
    assert np.max(np.abs((jacobian - (lap + derivative*field)) @ direction)) > 1e-2
    assert np.isinf(equations(jnp.asarray([np.nan, 0., 0.]))[2])


def test_target_conditioned_fit_reconstructs_accepted_loss_and_focal_values():
    config.enable_jax_x64()
    path = solver_config_dir("punctures_3d") / "G12_four_spatial_stages.toml"
    run = config.load(path)
    patch = patch_config.load(path.parent / run.global_operator.patch_config)
    case = pn_inputs.PNCase((36/29, 10., 0., 0., -.46, 0., 0., .31),
                            .09532593075278573, .0009939366792188183)
    run, patch = pn_inputs.case_configs(run, patch, case)
    spec = dict(run.architecture.stages[0], n_core=5, n_outer=3, k_full=4, k_max=7,
                m_phi_max=2, Nxx2=16, Nxx1=15, steps=2)
    run = replace(run, architecture=replace(run.architecture, stages=(spec,)))
    inputs = dict(run=run, patch=patch, counts=(16, 13, 35, 22), stage_index=0, targets=case.targets)
    record, diag = pn_fit.fit_stage(**inputs, base_stages=[])
    assert diag["accepted"] and diag["mid_norm_final"] < .8 * diag["mid_norm_start"]
    audited = pn_fit.physics_audit(**inputs, stages=[record])
    np.testing.assert_allclose(audited["norm"], diag["mid_norm_final"], rtol=2e-12)
    points = np.array([[0., 0., 1.37], [0., np.pi, -.94]])
    raw = model.eval_stage_contracted(*points.T, record["W"], record["theta"], spec, run.geometry)
    focus = float(record["eps"]) * np.asarray(raw) / np.hypot(1., run.physics.zPunc)
    np.testing.assert_allclose(focus, diag["focus_u"], atol=5e-13)
    masses = np.asarray(diag["bare_masses"])
    np.testing.assert_allclose((1 + focus)*masses + np.prod(masses)/20., case.targets, atol=5e-13)
    # Compare with the original, independently evaluated pinned NRPy background
    # after installing those same derived bare masses in a fixed-mass problem.
    fixed_run = replace(run, physics=replace(run.physics, bare_mass_0=masses[0], bare_mass_1=masses[1]))
    fixed_grid = pn_fit._grid(fixed_run, patch, inputs["counts"], spec, True)
    fixed_state = global_fit._base_state([record], jax.device_get(fixed_grid))
    expected = global_fit._residual(fixed_state, *global_fit._equation_inputs(fixed_grid))[2]
    np.testing.assert_allclose(audited["norm"], float(expected), rtol=2e-10)

    # Supply a known field through the frozen-prefix interface, then verify the
    # correction against the ordinary reconstruction from both saved readouts.
    half_record = {**record, "eps": record["eps"] * .5}

    class FrozenField:
        def focus(self):
            return .5 * jnp.asarray(focus)

        def grid_state(self, grid):
            return global_jax_fit._base_state([half_record], grid)

    correction, next_diag = pn_fit.fit_stage(**inputs, base_stages=[], core_prefix=FrozenField())
    half_audit = pn_fit.physics_audit(**inputs, stages=[half_record])
    np.testing.assert_allclose(next_diag["mid_norm_start"], half_audit["norm"], rtol=1e-11)
    assert next_diag["accepted"] and next_diag["mid_norm_final"] < next_diag["mid_norm_start"]
    reconstructed = pn_fit.physics_audit(**inputs, stages=[half_record, correction])
    np.testing.assert_allclose(next_diag["mid_norm_final"], reconstructed["norm"], rtol=5e-11)
    np.testing.assert_allclose(next_diag["bare_masses"], reconstructed["bare_masses"], rtol=2e-12)
