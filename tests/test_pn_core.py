from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import config, coordinates, pn_core, pn_core_fit, pn_inputs, pn_model
from pinndorama.solvers.punctures_3d_multipatch import config as patch_config


CONFIG = solver_config_dir("punctures_3d")
config.enable_jax_x64()


@pytest.mark.parametrize("filename,size", [("GWJ038_core_profiles.toml", 40), ("GWJ038_short_scale_core.toml", 116)])
def test_core_regular_jets_and_foci_match_cartesian_automatic_differentiation(filename, size):
    spec = pn_core.load_config(CONFIG / filename)
    assert spec.size == size
    geometry = pn_model.load_config(CONFIG / "G13_pn_target.toml").run.geometry
    # Use a separation different from the template; the inference graph must follow the input.
    q, sep = 9., 12.
    b = sep/2
    weights = .07*jnp.sin(jnp.arange(spec.size) + .2)
    centers = jnp.repeat(jnp.array([b,-b]), len(spec.widths_over_mass))
    widths = (pn_model.target_masses(q)[:,None] * jnp.asarray(spec.widths_over_mass)).ravel()

    def cartesian(pos):
        d2 = pos[0]**2 + pos[1]**2 + (pos[2]-centers)**2
        den = jnp.sqrt(widths**2+d2)
        polar2 = (3*pos[1]**2-d2)/2
        channels = [widths/den, widths**3*polar2/den**5]
        if spec.short_widths_over_mass:
            polar4 = (35*pos[1]**4 - 30*pos[1]**2*d2 + 3*d2**2)/8
            channels.extend((pos[0]*widths**2/den**3, (pos[2]-centers)*widths**2/den**3,
                             polar4*widths**5/den**9))
            short = (pn_model.target_masses(q)[:,None]*jnp.asarray(spec.short_widths_over_mass)).ravel()
            short_centers = jnp.repeat(jnp.array([b,-b]),len(spec.short_widths_over_mass))
            short_r2 = pos[0]**2 + pos[1]**2 + (pos[2]-short_centers)**2
            soft = jnp.sqrt(short**2+short_r2)
            channels.extend((short/soft, .5*short**3*(3*pos[1]**2-short_r2)/soft**5))
        return jnp.concatenate(channels) @ weights

    x = np.array([0., .004, .21, 1.])
    t = np.array([0., np.pi-.015, 1.83, .85])
    phi = np.array([.67, 1.23, 2.9, -2.5])
    query = replace(geometry,bScale=b)
    pos = np.column_stack(coordinates.xx_to_cart(x,t,phi,query))
    prefix = pn_core.Prefix(spec, weights, q, sep, geometry)
    grid = dict(pde=dict(xx0=x, xx1=t), rob=dict(xx0=x, xx1=t), xx2_1d=phi)
    u, lap, robin = prefix.grid_state(grid)
    truth = jax.vmap(cartesian)(pos)
    np.testing.assert_allclose(np.diag(u), truth, rtol=2e-11, atol=5e-13)
    np.testing.assert_allclose(pn_core.field(spec, weights, q, sep, geometry, x, t, phi),truth,atol=5e-13)
    np.testing.assert_allclose(pn_core.field(spec, weights, q, sep, geometry, x, t, phi, rings=True),u,atol=5e-13)
    hess = jax.vmap(jax.hessian(cartesian))(pos)
    lap_ref = np.trace(hess, axis1=1,axis2=2) * coordinates.volume_element_from_xx(x,t,query)
    np.testing.assert_allclose(np.diag(lap), lap_ref, rtol=4e-10, atol=3e-12)
    grad = jax.vmap(jax.grad(cartesian))(pos)
    radial = np.einsum("ij,ij->i",pos,grad)
    np.testing.assert_allclose(np.diag(robin), (1 + np.linalg.norm(pos,axis=1))*(truth+radial),
                               rtol=5e-10,atol=1e-12)
    focus = jax.vmap(cartesian)(jnp.array([[0.,0.,b],[0.,0.,-b]]))
    np.testing.assert_allclose(prefix.focus(), focus, atol=5e-13)
    bare = np.asarray(pn_core.bare(spec,weights,q,sep))
    np.testing.assert_allclose((1+focus)*bare+np.prod(bare)/(2*sep),pn_model.target_masses(q),atol=1e-13)


@pytest.mark.parametrize("short,qref", [((), None), ((.06,.12), 36/29)])
def test_coupled_full_azimuth_projection_and_guarded_fit(short, qref):
    spec = pn_core.CoreSpec((.18,.65,2.),1,3,short,qref)
    cfg = pn_model.load_config(CONFIG / "G13_pn_target.toml")
    opt = replace(cfg.run.global_operator,patch_counts=((15,12,27,17),))
    cfg = replace(cfg,run=replace(cfg.run,global_operator=opt))
    case = pn_inputs.PNCase((4.,10.,0.,0.,.44,0.,0.,-.62),.046,.0004)
    weights, diag = pn_core_fit.fit(spec,cfg,case)
    history = np.asarray(diag["history"])
    assert diag["accepted_steps"] >= 1
    assert np.all(np.diff(history,axis=0) < 0)
    assert weights.dtype == np.float64
    run, patch = pn_inputs.case_configs(cfg.run,patch_config.load(cfg.run.source_path.parent/opt.patch_config),case)
    adapted = pn_core.sampling_patch(spec,patch,case)
    if short:
        assert adapted.geometry.sinhw_1 < patch.geometry.sinhw_1
    else:
        assert adapted is patch
    train = pn_core_fit._equation(spec,run,adapted,opt.patch_counts[0],run.architecture.stages[0],case,False)
    q,sep = case.inputs[:2]
    args = (train,pn_core._focus_basis(spec,q,sep),pn_model.target_masses(q),sep)
    delta = .02*jnp.cos(jnp.arange(spec.size))

    def full_residual(w):
        _, r, _, bc = pn_core_fit._values(w,*args)
        return jnp.concatenate(((train["wi"][:,None]*r).ravel(), (train["wb"][:,None]*bc).ravel()))

    full, response = jax.jvp(full_residual,(weights,),(delta,))
    jac, rhs = pn_core_fit._projected_system(weights,*args)
    projected = jac@delta
    np.testing.assert_allclose(projected@rhs, response@full, atol=3e-12, rtol=1e-11)
    np.testing.assert_allclose(projected@projected, response@response, atol=2e-12,rtol=1e-11)
    from pinndorama.solvers.punctures_3d import pn_newton_equation_metric
    H, g, norm = pn_newton_equation_metric.quadratic(*args)
    zero_full, zero_response = jax.jvp(full_residual, (jnp.zeros_like(weights),), (delta,))
    np.testing.assert_allclose(norm, np.linalg.norm(zero_full), rtol=2e-13)
    np.testing.assert_allclose(1 + 2*g@delta + delta@H@delta,
                               np.sum(np.asarray(zero_full+zero_response)**2)/norm**2, rtol=3e-12)


def test_core_correction_preserves_frozen_field_and_coupled_mass_tangent():
    cfg = pn_model.load_config(CONFIG / "G13_pn_target.toml")
    options = replace(cfg.run.global_operator, patch_counts=((15, 12, 27, 17),))
    cfg = replace(cfg, run=replace(cfg.run, global_operator=options))
    spec = pn_core.CoreSpec((.18, .65), 1, 2)
    case = pn_inputs.PNCase((4., 10., 0., 0., .44, 0., 0., -.62), .046, .0004)
    patch = patch_config.load(cfg.run.source_path.parent / options.patch_config)
    run, sampling = pn_inputs.case_configs(cfg.run, patch, case)
    q, separation = case.inputs[:2]
    frozen = .015*jnp.cos(jnp.arange(spec.size))
    parent = pn_core.Prefix(spec, frozen, q, separation, run.geometry)
    delta, info = pn_core_fit.fit(spec, cfg, case, frozen_prefix=parent)
    np.testing.assert_array_equal(parent.weights, frozen)
    foci = pn_core._focus_basis(spec, q, separation)
    targets = pn_model.target_masses(q)
    final_focus = foci @ (frozen + delta)
    np.testing.assert_allclose(info["focus_u"], final_focus, atol=2e-14)
    np.testing.assert_allclose(info["bare_masses"], pn_model.bare_masses(targets, final_focus, separation))
    for shifted in (False, True):
        args = spec, run, sampling, options.patch_counts[0], run.architecture.stages[0], case, shifted
        base = pn_core_fit._equation(*args)
        corrected = pn_core_fit._equation(*args, frozen_prefix=parent)
        plain_args = (frozen + delta, base, foci, targets, separation)
        split_args = (delta, corrected, foci, targets, separation)
        plain = pn_core_fit._values(*plain_args)
        split = pn_core_fit._values(*split_args)
        for a, b in zip(plain, split, strict=True):
            np.testing.assert_allclose(a, b, atol=1e-12, rtol=2e-12)
        # QR factors can choose different signs for equivalent residuals.
        j0, r0 = pn_core_fit._projected_system(*plain_args)
        j1, r1 = pn_core_fit._projected_system(*split_args)
        np.testing.assert_allclose(j0.T @ j0, j1.T @ j1, atol=2e-12, rtol=2e-12)
        np.testing.assert_allclose(j0.T @ r0, j1.T @ r1, atol=2e-12, rtol=2e-12)
