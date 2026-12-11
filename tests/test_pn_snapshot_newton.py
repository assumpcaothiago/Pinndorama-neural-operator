"""Check the reduced Newton systems against the uncompressed nonlinear residual and mass closure."""
import jax
import jax.numpy as jnp
import numpy as np

from pinndorama._paths import solver_config_dir

from pinndorama.solvers.punctures_3d import config, pn_model, pn_snapshot_newton as solver


def _settings():
    return solver.Settings.read(solver_config_dir("punctures_3d")/"GWJ067_snapshot_newton.toml")


def _fixture():
    config.enable_jax_x64()
    rng = np.random.default_rng(150967)
    nb, n, nf, p = 4, 19, 5, 6
    phi = 2*np.pi*np.arange(12)/12
    phase = np.column_stack((np.ones(phi.size), np.cos(phi), np.sin(phi), np.cos(2*phi), np.sin(2*phi)))
    eq = dict(phase=phase, source=rng.uniform(.02, .4, (n, phi.size)),
              wi=rng.uniform(.5, 1., n), wb=rng.uniform(.4, 1., nb),
              base_field=rng.normal(0., .03, (n, phi.size)), base_lap=rng.normal(0., .03, (n, phi.size)),
              base_robin=rng.normal(0., .03, (nb, phi.size)), base_focus=np.array([.01, .05]),
              value=rng.normal(0, .1, (n, nf, p)), lap=rng.normal(0, .4, (n, nf, p)),
              robin=rng.normal(0, .1, (nb, nf, p)), green=rng.uniform(.1, .6, (n, 2)))
    return jax.tree.map(jnp.array, eq), jnp.array(rng.normal(0., .08, (2, p))), jnp.arange(6)*.005


def test_svd_matches_dense_mass_coupled_nonlinear_jacobian():
    eq, foci, amp = _fixture()
    targets, separation = jnp.array([.82, .18]), 10.
    def full(a):
        mass = pn_model.bare_masses(targets, eq["base_focus"]+foci@a, separation)
        psi = 1 + eq["base_field"]+(eq["value"]@a)@eq["phase"].T+(eq["green"]@mass)[:, None]
        pde = eq["wi"][:, None]*(eq["base_lap"]+(eq["lap"]@a)@eq["phase"].T+eq["source"]*psi**-7)
        bc = eq["wb"][:, None]*(eq["base_robin"]+(eq["robin"]@a)@eq["phase"].T)
        return jnp.r_[pde.ravel(), bc.ravel()]
    residual = np.asarray(full(amp))
    jac = np.asarray(jax.jacfwd(full)(amp))
    matrix = np.column_stack((jac, residual))
    reduced = solver.reduced_system(amp, eq, foci, targets, separation)
    np.testing.assert_allclose(reduced.T@reduced, matrix.T@matrix, atol=1e-12, rtol=3e-13)
    step, rank, _ = solver.direction(reduced, len(amp), _settings().relative_singular_cutoff)
    assert rank == len(amp)
    np.testing.assert_allclose(step, np.linalg.lstsq(jac, -residual, rcond=None)[0], atol=1e-14)
    _, lower_rank, _ = solver.direction(reduced, 3, _settings().relative_singular_cutoff)
    assert lower_rank == 3
    assert np.linalg.norm(full(amp+step)) < np.linalg.norm(residual)


def test_continuation_rejects_step_that_degrades_shifted_pde():
    eq, foci, amp = _fixture()
    targets = jnp.array([.7, .3])
    # The independent guard is solved exactly at the initial amplitude.
    eq2 = dict(eq)
    mass = pn_model.bare_masses(targets, eq["base_focus"] + foci@amp, 10.)
    psi = 1+eq["base_field"]+(eq["value"]@amp)@eq["phase"].T+(eq["green"]@mass)[:, None]
    eq2["base_lap"] = -((eq["lap"]@amp)@eq["phase"].T+eq["source"]*psi**-7)
    eq2["base_robin"] = -((eq["robin"]@amp)@eq["phase"].T)
    result, history = solver.fit(amp, (eq, eq2), (1., 1.), foci, targets, 10., 6, _settings())
    np.testing.assert_array_equal(result, np.array(amp)[None, :])
    assert history[-1]["fraction"] is None and len(history[-1]["trials"]) == 6
