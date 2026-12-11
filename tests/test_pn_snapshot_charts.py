import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import BSpline

from pinndorama.solvers.punctures_3d import config, pn_patch_student as patch, pn_snapshot_charts as charts


def test_cubic_spatial_columns_and_first_two_derivatives_match_independent_splines():
    config.enable_jax_x64()
    n = 13
    points = np.array([0., .001, .052, .33, .5407, .985, 1.])
    for polar in (False,True):
        expected = BSpline(charts.knots(n,polar),np.eye(n),3)
        np.testing.assert_allclose(charts.basis_matrix(points,n,polar),expected(points),atol=1e-13)
        def dense(x):
            idx, value = charts.spline(x,n,polar)
            return jnp.zeros(n).at[idx].set(value)
        for order, fn in enumerate((jax.jacfwd(dense),jax.jacfwd(jax.jacfwd(dense))),1):
            np.testing.assert_allclose(jax.vmap(fn)(jnp.asarray(points[1:-1])),expected(points[1:-1],order),
                                       atol=2e-10,rtol=1e-12)


def test_partition_locality_focal_regularization_and_axis_fourier_factors():
    config.enable_jax_x64()
    spec=charts.Spec(8,6,2,16,12,.1,.025,1e-6)
    units=np.array([.01,.002,.25])
    radii=np.array([2.,2.,1000.])
    scales=(None,None,None,jnp.array([5.,-5.,0.]),patch.Windows(1.,2.,1.,2.))
    coeff=np.ones(spec.shape[:-1])
    def modes(r,z):
        return charts.interpolate(spec,jnp.array([r,0.,z]),scales,radii,units,coeff)
    for center in (5.,-5.):
        f=lambda v:modes(v[0],v[1])
        p=jnp.array([0.,center])
        for fn in (f,jax.jacfwd(f),jax.jacfwd(jax.jacfwd(f))):
            np.testing.assert_array_equal(fn(p),0.)
    np.testing.assert_allclose(modes(0.,5.5),[1,0,0,0,0],atol=1e-14)
    # A constant restriction on each chart must sum to unity through the blend.
    np.testing.assert_allclose(modes(1.5,5.)[0],1.,atol=1e-14)
    np.testing.assert_array_equal(modes(2000.,0.),0.)


def test_refined_radial_chart_preserves_existing_exterior_window_when_configured():
    from dataclasses import replace
    config.enable_jax_x64()
    original = charts.Spec(8, 6, 0, 16, 12, .1, .025, 1e-6)
    refined = replace(original, radial_count=16, outer_taper_count=8)
    scales = (None, None, None, jnp.array([5., -5., 0.]), patch.Windows(1., 2., 1., 2.))
    units = jnp.array([.01, .002, .25])
    radii = jnp.array([2., 2., 1000.])
    def evaluate(spec):
        return charts.interpolate(spec, jnp.array([840., 0., 0.]), scales, radii, units,
                                  jnp.ones(spec.shape[:-1]))[0]
    original_value = evaluate(original)
    assert 0 < original_value < 1
    np.testing.assert_allclose(evaluate(refined), original_value, atol=1e-14)
    assert abs(evaluate(replace(refined, outer_taper_count=None)) - original_value) > .01
