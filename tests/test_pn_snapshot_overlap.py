"""Physical support and smoothness of the additive branch-conditioned overlap stage."""

import jax
import jax.numpy as jnp
import numpy as np

from pinndorama.solvers.punctures_3d import config, pn_patch_student as patch, pn_snapshot_overlap as overlap


def test_overlap_field_is_smooth_at_foci_and_edges_and_regular_in_azimuth():
    config.enable_jax_x64()
    spec = overlap.Spec(5, 4, 2, 1e-5)
    windows = patch.Windows(1., 2., .5, 1.5)
    scales = (None,None,None,jnp.array([5., -5., 0.]),windows)
    weights = np.random.default_rng(75).normal(size=spec.shape)
    stage = overlap.Stage(spec, weights)
    def raw(rz):
        return stage.raw(jnp.array([rz[0],0.,rz[1]]),scales)[:,0]
    for point in ((0.,5.), (0.,-5.), (1.,5.), (2.,5.), (1.5,-5.), (4.,0.)):
        p = jnp.asarray(point)
        for derivative in (raw,jax.jacfwd(raw),jax.jacfwd(jax.jacfwd(raw))):
            np.testing.assert_array_equal(derivative(p),0.)
    # A nonzero axisymmetric value inside the shell is compatible with zero m>0 on the axis.
    axis = raw(jnp.array([0.,6.5]))
    assert abs(axis[0]) > .01
    np.testing.assert_array_equal(axis[1:],0.)
    a, b = [np.asarray(raw(jnp.array([rho,6.5]))) for rho in (1e-5,2e-5)]
    np.testing.assert_allclose(b[1:] / a[1:],[2,2,4,4],rtol=1e-7)


def test_overlap_readout_restores_residual_scaling_and_unchanged_latent_amplitudes():
    config.enable_jax_x64()
    rng = np.random.default_rng(75)
    mat = rng.normal(size=(90,12))
    coef = rng.normal(size=(12,5))*np.array([1, .01, 2., 1e-10, 0.])
    fit = np.asarray(overlap._fit(jnp.asarray(mat),jnp.asarray(mat@coef),1e-8))
    np.testing.assert_allclose(fit,coef,rtol=1e-11,atol=1e-22)
