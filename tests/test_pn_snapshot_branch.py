import numpy as np

from pinndorama.solvers.punctures_3d import pn_snapshot_branch as branch


def test_physical_pod_on_independent_functions_and_heldout_rows():
    rng = np.random.default_rng(265)
    fields = rng.normal(size=(23, 17))
    gram = fields @ fields.T
    train = np.arange(14)
    mix, projected = branch.pod(gram, train, rank=5)
    modes = mix.T @ fields[train]
    np.testing.assert_allclose(modes @ modes.T, np.eye(5), atol=1e-13)
    np.testing.assert_allclose(fields @ modes.T, projected, atol=1e-13)
    normalized = fields[train] / np.linalg.norm(fields[train], axis=1)[:, None]
    basis = np.linalg.svd(normalized, full_matrices=False)[2][:5]
    np.testing.assert_allclose(modes.T @ modes, basis.T @ basis, atol=1e-13)
    changed = fields.copy()
    changed[14:] *= -239.
    mix2, _ = branch.pod(changed @ changed.T, train, rank=5)
    np.testing.assert_allclose(mix, mix2, atol=1e-13)


def test_cylindrical_laplacian_and_robin_match_cartesian_autodiff():
    import jax
    import jax.numpy as jnp
    from pinndorama.solvers.punctures_3d import pn_snapshot_audit

    xy = jnp.array([.37, .14])
    radius = jnp.linalg.norm(xy)
    z = -.63
    m = 2
    def meridian(p):
        return p[0]**m * jnp.exp(-.4*p[0]**2-.7*p[1]**2)
    def physical(p):
        rho2 = p[0]**2+p[1]**2
        return (p[0]**2-p[1]**2)*jnp.exp(-.4*rho2-.7*p[2]**2)*jax.lax.rsqrt(1.+p@p)
    xyz = jnp.array([*xy, z])
    azimuth = jnp.cos(m*jnp.arctan2(xy[1], xy[0]))
    values = pn_snapshot_audit.cylindrical_ops(meridian, jnp.array([radius, z]), jnp.array(m))
    reference = (physical(xyz), jnp.trace(jax.hessian(physical)(xyz)),
                 (1+jnp.linalg.norm(xyz))*(physical(xyz)+xyz @ jax.grad(physical)(xyz)))
    np.testing.assert_allclose(np.asarray(values)*azimuth, reference, rtol=2e-13, atol=2e-15)


def test_weighted_residual_map_reproduces_dense_ridge():
    import jax.numpy as jnp
    from pinndorama.solvers.punctures_3d import pn_snapshot_sensors as sensors

    rng = np.random.default_rng(266)
    x = rng.normal(size=(55, 14))
    y = rng.normal(size=(55, 6))
    mean, std, bias, head = map(np.asarray, sensors.fit(jnp.asarray(x), jnp.asarray(y)))
    weight = np.median(np.linalg.norm(y, axis=1))/np.linalg.norm(y, axis=1)
    a = ((x-mean)/std)*weight[:, None]
    lam = sensors.sensors.RIDGE*np.linalg.svd(a, compute_uv=False)[0]
    h = np.linalg.lstsq(np.vstack((a, lam*np.eye(14))),
                        np.vstack(((y-bias)*weight[:, None], np.zeros((14, 6)))), rcond=None)[0]
    np.testing.assert_allclose(head, h, rtol=1e-11, atol=3e-14)


def test_device_qr_preserves_hard_focal_and_outer_conditions():
    import jax.numpy as jnp
    from pinndorama.solvers.punctures_3d import pn_newton_student as student, pn_snapshot_device as device

    rng = np.random.default_rng(146)
    columns = rng.normal(size=(91, 13))*np.geomspace(1e-4, 1e2, 13)
    desired = rng.normal(size=(91, 5))
    constraints = rng.normal(size=(3, 13))*np.geomspace(1e-4, 1e2, 13)
    values = rng.normal(size=(3, 5))
    for args in ((), (constraints, values)):
        ref = student._fit(columns, desired, *args)
        result = np.asarray(device.fit(jnp.asarray(columns), jnp.asarray(desired),
                                       *(jnp.asarray(x) for x in args)))
        np.testing.assert_allclose(columns @ result, columns @ ref, rtol=1e-11, atol=1e-13)
        if args:
            np.testing.assert_allclose(constraints @ result, values, rtol=1e-12, atol=2e-14)


def test_retrained_head_uses_physical_rotation_of_identical_subspaces(tmp_path):
    import json
    from pinndorama.solvers.punctures_3d import pn_snapshot_device as device

    rng = np.random.default_rng(270)
    s = rng.normal(size=(16, 8))
    gram = s @ s.T
    mix, _ = branch.pod(gram, np.arange(len(s)), rank=5)
    rotation = np.linalg.qr(rng.normal(size=(5, 5)))[0]
    head = rng.normal(size=(9, 5))
    meta = np.frombuffer(json.dumps({"rank": 5}).encode(), np.uint8)
    data = dict(rows=np.arange(len(s)), metadata_json=meta)
    for arm in branch.ARMS:
        data[arm+"_head"] = head
        data[arm+"_hidden"] = rng.normal(size=(4, 4))
    np.savez(tmp_path/"src.npz", mix=mix, **data)
    np.savez(tmp_path/"new.npz", mix=mix @ rotation, **data)
    np.savez(tmp_path/"metric.npz", gram=gram, metadata_json=meta)
    result = device.align_branch(tmp_path/"src.npz", tmp_path/"new.npz", tmp_path/"metric.npz")
    np.testing.assert_allclose(result["learned_head"] @ (mix.T @ s),
                               head @ ((mix @ rotation).T @ s), rtol=1e-12, atol=2e-14)


def test_additive_radial_layout_preserves_each_original_chart_and_polar_block():
    from dataclasses import replace
    from pinndorama.solvers.punctures_3d import pn_patch_student as patch, pn_snapshot_radial as radial

    rng = np.random.default_rng(272)
    old = patch.Trunk(1, 3, 2, 6, 4, 6, .22, 36.)
    add = replace(old, n_core=4, n_outer=0)
    for m in range(old.m_max+1):
        dims = [radial.layout(spec, m) for spec in (old, add)]
        x, y = [rng.normal(size=(3*sum(k*n for k, n in parts), 2, 5)) for parts in dims]
        y[~radial.active_columns(dims[1])] = 0.
        combined = radial.joined(x,y,old,add,m).reshape(3,-1,2,5)
        i = j = k = 0
        for (nk,nr), (_,nb) in zip(*dims, strict=True):
            shape = (3,nk,-1,2,5)
            block = combined[:,k:k+nk*(nr+nb-1)].reshape(shape)
            preserved = np.concatenate((block[:,:,:old.n_core+1],block[:,:,old.n_core+nb:]),axis=2)
            assert np.array_equal(preserved, x.reshape(3,-1,2,5)[:,i:i+nk*nr].reshape(shape))
            assert np.array_equal(block[:,:,old.n_core+1:old.n_core+nb],y.reshape(3,-1,2,5)[:,j:j+nk*nb].reshape(shape)[:,:,1:])
            i += nk*nr
            j += nk*nb
            k += nk*(nr+nb-1)
