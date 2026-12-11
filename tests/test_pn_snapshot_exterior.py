import jax
import jax.numpy as jnp
import numpy as np

from pinndorama.solvers.punctures_3d import config, pn_snapshot_exterior as exterior


def test_exterior_radial_partition_axis_parity_and_compact_physical_jets():
    config.enable_jax_x64()
    spec = exterior.Spec(15., 24, 4, 80, 16, 1e-7)
    outer = 1e6
    weights = np.random.default_rng(77).normal(size=spec.count)

    def raw(point):
        return exterior.columns(spec, outer, point) @ weights

    for pt in ([0., 0., 0.], [0., 0., 5.], [15., 0., 0.], [2.e6, 0., 0.]):
        p = jnp.array(pt)
        for fn in (raw, jax.grad(raw), jax.hessian(raw)):
            np.testing.assert_array_equal(fn(p), 0.)
    r = 100.
    plus = np.asarray(exterior.columns(spec,outer,jnp.array([0.,0.,r]))).reshape(spec.radial_count,-1)
    minus = np.asarray(exterior.columns(spec,outer,jnp.array([0.,0.,-r]))).reshape(spec.radial_count,-1)
    np.testing.assert_allclose(plus.sum(axis=0), 1., rtol=0, atol=1e-14)
    np.testing.assert_allclose(minus, plus * np.array([1,-1,1,-1,1]))
    axis = jax.grad(raw)(jnp.array([0.,0.,r]))
    np.testing.assert_array_equal(axis[:2],0.)
    p = jnp.array([0.,0.,outer])
    for fn in (raw, jax.grad(raw), jax.hessian(raw)):
        np.testing.assert_allclose(fn(p), 0., rtol=0, atol=1e-25)
