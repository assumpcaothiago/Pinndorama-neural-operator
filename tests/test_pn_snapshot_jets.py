"""Compare mapped Fourier jets with an analytic field differentiated in Cartesian coordinates."""
import jax
import jax.numpy as jnp
import numpy as np

from pinndorama.solvers.punctures_3d import config, operator, pn_native_map, pn_patch_student as patch
from pinndorama.solvers.punctures_3d.fourier_pilot_physics import _correction_operator_modes, _robin_modes


def test_mapped_physical_jets_against_cartesian_laplacian_and_robin():
    config.enable_jax_x64()
    geo = config.Geometry(12., 1.5, .45)
    maps = (pn_native_map.AxisMap(1., .49, 1., 8), pn_native_map.AxisMap(np.pi, .92, .49, 8))
    n = 240
    x = (np.arange(n) + .5) / n
    t = np.pi*x
    r, a = np.meshgrid(maps[0].evaluate(np.r_[x, 1 + .5/n])[0], maps[1].evaluate(t)[0], indexing="ij")
    xyz = patch._xyz(r, a, geo)

    def functions(xyz):
        e = jnp.exp(-.016 * (xyz @ xyz))
        # Both m=1 quadratures have the same meridional envelope, with distinct readouts.
        return e*jnp.array([jnp.cos(.21*xyz[2]), .2*xyz[0], -.46*xyz[0]])

    raw = np.asarray(jax.vmap(functions)(jnp.asarray(xyz.reshape(-1,3))))
    pilot = pn_native_map.MappedPilot(dict(xx0=x, xx1=t, raw_modes=raw.T.reshape(3,n+1,n)), maps)
    px = np.array([.1, .23, .45, .72, .89])
    pt = np.array([.105, .64, 2.81, 2.31, 1.16])
    points = patch._xyz(px, pt, geo)
    def physical(xyz):
        return functions(xyz)/jnp.hypot(1., jnp.linalg.norm(xyz))
    pde = operator.precompute_2d_meridian_coefficients(px, pt, geo, compute_source=False)
    _, lap = _correction_operator_modes(pilot, pde)
    hess = jax.vmap(jax.hessian(physical))(points)
    expected = pde["J"][:, None]*np.trace(hess, axis1=2, axis2=3)
    np.testing.assert_allclose(lap, expected, atol=3e-4, rtol=4e-4)
    xx = np.ones_like(pt)
    bc = operator.precompute_outer_robin_2d_coefficients(xx, pt, geo)
    points = patch._xyz(xx,pt,geo)
    def robin(xyz):
        f, dil = jax.jvp(physical,(xyz,),(xyz,))
        return (1+jnp.linalg.norm(xyz))*(f+dil)
    np.testing.assert_allclose(_robin_modes(pilot,bc),jax.vmap(robin)(points),atol=1e-5,rtol=7e-5)
