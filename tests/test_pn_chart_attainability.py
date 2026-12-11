import jax
import numpy as np

from pinndorama.solvers.punctures_3d.pn_chart_attainability import constrained_amplitudes


def test_spatial_fit_obeys_focal_and_monopole_constraints():
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(97)
    design = rng.normal(size=(70, 12))
    constraints = rng.normal(size=(3, 12))
    planted = rng.normal(size=12)
    target = design @ planted + 0.02 * rng.normal(size=70)
    controls = constraints @ planted
    fit, info = constrained_amplitudes(design, target, constraints, controls)
    np.testing.assert_allclose(constraints @ fit, controls, atol=2e-13, rtol=0.0)
    projected_gradient = design.T @ (design @ fit - target)
    _, _, vh = np.linalg.svd(constraints, full_matrices=True)
    np.testing.assert_allclose(vh[3:] @ projected_gradient, 0.0, atol=2e-12, rtol=0.0)
    assert info["free_condition"] < 10.0


def test_two_band_spatial_matrix_reproduces_contracted_field(monkeypatch):
    from types import SimpleNamespace
    import jax.numpy as jnp
    from pinndorama.solvers.punctures_3d import config, pn_chart_attainability as audit
    from pinndorama.solvers.punctures_3d import pn_patch_student as patch, pn_snapshot_charts as charts

    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(971)
    geometry = config.Geometry(1000.0, 5.0, 0.2)
    scales = (None, None, None, jnp.array([5.0, -5.0, 0.0]), patch.Windows(1.0, 2.0, 1.0, 2.0))
    spec = charts.Spec(8, 6, 1, 16, 12, 0.1, 0.025, 1.0e-6)
    stage = charts.Stage(
        spec,
        np.array([2.0, 2.0, 1000.0]),
        np.array([0.01, 0.002, 0.25]),
        rng.normal(size=(*spec.shape[:-1], 48)),
    )
    weights = (rng.normal(size=(4, 1, 48)), rng.normal(size=(4, 2, 48)))

    def fixed_kernel(slopes, offsets, chart_scales, weights, xyz):
        return jnp.concatenate([jnp.column_stack((jnp.ones(len(xyz)), xyz)) @ w for w in weights], axis=1)

    monkeypatch.setattr(patch, "_forward_kernel", lambda spec: jax.jit(fixed_kernel))
    net = SimpleNamespace(spec=None, slopes=jnp.ones(1), offsets=jnp.zeros(1), modes=weights)
    sample = {"x": np.array([0.001, 0.23, 0.89]), "t": np.array([0.2, 0.9, 2.5])}
    cols = audit.spatial_columns(net, stage, geometry, scales, sample)
    amp = rng.normal(size=48)
    xyz = patch._xyz(sample["x"], sample["t"], geometry)
    base = fixed_kernel(None, None, None, tuple(w @ amp for w in weights), xyz)
    extra = charts.physical_modes(stage.spec, xyz, scales, stage.radii, stage.units, stage.weights @ amp)
    np.testing.assert_allclose(cols @ amp, base + extra, rtol=2.0e-13, atol=1.0e-12)
