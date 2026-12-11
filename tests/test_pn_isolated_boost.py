"""Check the independently trained signed P×S response and its binary coordinate derivatives."""
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import (
    checkpoint, pn_inputs, pn_isolated_boost as boost, pn_isolated_boost_train as train,
    pn_isolated_spin as spin, pn_model,
)


def _sample():
    n = np.array([0., .5, 1.])
    p = np.arange(8, dtype=float).reshape(2, 4) / 9 + .1
    return boost.unpack(dict(nodes=n, weights=(1 + n[:, None, None]**2) * p,
                             centers=np.array([-.3, 1.3]), slopes=np.array([2., 2.])))


def _isolated(path):
    nodes = np.array([0., .5, 1.])
    weights = (1 + nodes[:, None]) * np.array([.5, .01, .02, -.03, .015, .04, -.02, .013])[None, :]
    spec = dict(envelope='hypot', hidden='tanh', count=2, lmax=2, slope=2., start=-.3, stop=1.3, factor_spin=True)
    info = dict(format=spin.FORMAT, radial_units='bare_mass', chi='S/target_ADM_mass^2', spec=spec)
    checkpoint._atomic_write_npz(path, dict(nodes=nodes, weights=weights, metadata_json=np.frombuffer(checkpoint._json_bytes(info), np.uint8)))
    return spin.load(path)[0]


def test_barycentric_derivative_and_independent_radial_laplacian():
    k = _sample()
    for chi in (-.9, .0, .72, .9):
        c = jnp.asarray(chi)
        dt = chi / (np.sqrt(1 - chi**2) * spin.TAU_MAX)
        np.testing.assert_allclose(jax.jacfwd(lambda a: boost.response_weights(k, a))(c),
                                   2 * spin.spin_coordinate(c) * dt * k.weights[0], atol=2e-14)
    for ell in (1, 3, 9):
        def field(r):
            s = r / (r + .5)
            return boost.radial_columns(s[None], ell, k.centers, k.slopes, xp=jnp)[0][0]
        for r in (.05, .5, 4.):
            x = jnp.asarray(r)
            expected = r**2 * jax.jacfwd(jax.jacfwd(field))(x) + 2*r*jax.jacfwd(field)(x) - ell*(ell+1)*field(x)
            _, actual = boost.radial_columns(jnp.asarray([r/(r+.5)]), ell, k.centers, k.slopes, xp=jnp)
            np.testing.assert_allclose(actual[0], expected, rtol=1e-11, atol=3e-15)
        for radius in (.001, .1, 1.2, 100.):
            s = radius/(radius+.5)
            inv = .25/radius
            np.testing.assert_allclose(inv/(inv+.5), 1-s, atol=2e-16)
    restored = boost.unpack(boost.pack(k));np.testing.assert_array_equal(restored.weights, k.weights)
    with pytest.raises(ValueError, match='float64'):
        boost.unpack({**boost.pack(k), 'centers': np.array([-.3, 1.3], dtype=np.float32)})


def test_rotated_binary_cartesian_jets_foci_and_momentum_reversal(tmp_path):
    cfg = pn_model.load_config(solver_config_dir('punctures_3d')/'G22_wide_spin_orbit_interactions.toml')
    isolated = _isolated(tmp_path/'spin.npz')
    case = pn_inputs.PNCase((10., 10., 0., 0., .9, 0., 0., -.6), .033, .0002)
    prior = spin.prepare(cfg, isolated, case.inputs)
    model = boost.prepare(cfg, _sample(), prior, case)
    xyz_centers = jnp.asarray([5., -5.])
    def evaluate(x, pack=model.pack):
        rho=jnp.hypot(x[0], x[1]); phi=jnp.arctan2(x[1], x[0]);dz=x[2]-xyz_centers
        return boost.meridian(pack, rho[None], dz[None, :], phi[None], rings=False)
    for point in ((.01, .03, -5.012), (.13, -.22, 4.97), (1., .7, .2)):
        x=jnp.array(point)
        expected=jnp.trace(jax.hessian(lambda q: evaluate(q)[0][0])(x))
        np.testing.assert_allclose(evaluate(x)[1][0], expected, rtol=2e-12, atol=2e-12)
        reversed_pack = model.pack._replace(amplitude_vectors=-model.pack.amplitude_vectors)
        np.testing.assert_array_equal(evaluate(x,reversed_pack),-np.array(evaluate(x)))
    params = case.source_parameters(); M=np.asarray(case.targets); b=1/(1+np.asarray(prior.pack.readouts[:,0])); C=np.asarray(prior.pack.background)
    for i in (0,1):
        p=np.asarray([params[f'P{i}_{axis}'] for axis in 'xyz']); s=np.asarray([params[f'S{i}_{axis}'] for axis in 'xyz'])
        np.testing.assert_allclose(model.pack.amplitude_vectors[i],np.cross(p,s)/(C[i]*(M[i]*b[i])**3),rtol=3e-15)
    solo = model.pack._replace(amplitude_vectors=model.pack.amplitude_vectors.at[1].set(0))
    val, lap = boost.meridian(solo, jnp.zeros(1), jnp.array([[0.,10.]]), jnp.zeros(1), rings=False)
    np.testing.assert_array_equal([val,lap], np.zeros((2,1)))
    np.testing.assert_array_equal(model.focus(),model.point(*jnp.asarray(pn_model.FOCI).T))
    with pytest.raises(ValueError, match='incompatible'):
        boost.prepare(cfg, _sample(), spin.prepare(cfg, isolated, [2., .9, -.6]), case)


def test_linear_source_sign_from_independent_cartesian_contraction():
    position = np.array([.27, -.14, .38])
    radius = np.linalg.norm(position)
    normal = position / radius
    spin_vector = np.array([0., -.73, 0.])
    momentum = np.array([.32, 0., -.043])
    nk = np.outer(normal, np.cross(spin_vector, normal))
    curvature_spin = 3 * (nk + nk.T) / radius**3
    pn = np.outer(momentum, normal)
    curvature_p = 1.5 * (pn + pn.T + (np.outer(normal, normal) - np.eye(3)) * (momentum @ normal)) / radius**2
    step = 1e-4
    plus = np.sum((curvature_spin + step * curvature_p)**2) / 8
    minus = np.sum((curvature_spin - step * curvature_p)**2) / 8
    analytic = 2.25 * (normal @ np.cross(momentum, spin_vector)) / radius**5
    np.testing.assert_allclose((plus - minus) / (2 * step), analytic, rtol=3e-11)


def test_physics_trainer_weak_spin_radial_green_solution(tmp_path):
    parent=tmp_path/'isolated.npz';_isolated(parent)
    cfg=tmp_path/'boost.toml';cfg.write_text('''schema_version = 1
spin_nodes = 4
max_degree = 3
hidden_count = 8
center_start = -0.45
center_stop = 1.45
slope = 2.1
train_radial = 47
train_polar = 9
guard_radial = 61
guard_polar = 13
guard_offset = 0.31
rcond = 7e-14
''')
    dst=train.train(cfg,parent,tmp_path/'fit');kernel,info,digest=boost.load(dst)
    assert digest == checkpoint.sha256(dst) and info['isolated_sha256'] == checkpoint.sha256(parent)
    assert info['config_sha256'] == checkpoint.sha256(cfg)
    assert max(info['midpoint_guard']) < .01
    w=np.asarray(boost.response_weights(kernel, jnp.asarray(0.)))[0]
    r=np.geomspace(.02,20.,16);v,_=boost.radial_columns(r/(r+.5),1,np.asarray(kernel.centers),np.asarray(kernel.slopes),xp=np)
    # Solve the scalar perturbation at zero background spin, after factoring out P×S.
    # The dipole Green function has independent inner and outer integrals on the entire half-line.
    source=lambda x: 2.25*x**2/(x+.5)**7
    analytic=np.array([(quad(lambda x:x**3*source(x),0,a)[0]/a**2+a*quad(source,a,np.inf)[0])/3 for a in r])
    np.testing.assert_allclose(v@w,analytic,rtol=1e-4,atol=1e-10)
    # Reciprocal radii are separate degrees of freedom for the linear-momentum equation.
    # Its Schwarzschild-limit dipole takes 16/405 and 17/405 at this inverse pair.
    inverse_pair = np.array([.25, 1.])
    columns, _ = boost.radial_columns(inverse_pair / (inverse_pair + .5), 1, kernel.centers, kernel.slopes, xp=np)
    np.testing.assert_allclose(columns @ w, [16 / 405, 17 / 405], rtol=1e-4)
    assert json.loads((dst.parent/'training.json').read_text())['checkpoint_sha256'] == digest
