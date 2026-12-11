import jax
import numpy as np
from scipy.linalg import null_space

from pinndorama.solvers.punctures_3d import pn_focal_stage as stage, pn_snapshot_sensors as sensors


def test_signed_focal_heads_and_minimum_physical_norm_lift():
    rng = np.random.default_rng(102)
    with jax.experimental.enable_x64():
        centers = rng.uniform(-1, 1, size=(64, 3))
        q, light, heavy = centers.T
        target = np.column_stack((heavy**2 * (1+q), .3*light*q))
        for companion in (0., .1):
            spec = np.array([.75, .55, .8, companion])
            weights, poly = stage.fit_foci(centers, target, spec, .001)
            pack = dict(stage6_centers=centers, stage6_kernel=spec, stage6_weights=weights, stage6_polynomial=poly)
            x = rng.uniform(-1, 1, size=(16, 3))
            true = np.column_stack((x[:,2]**2*(1+x[:,0]), .3*x[:,1]*x[:,0]))
            np.testing.assert_allclose(sensors.focal_values(x, pack), true, atol=1.e-11)
            np.testing.assert_allclose(sensors.focal_values(x[0], pack), true[0], atol=1.e-11)
        test = np.array([[.1,-.8,.5],[.1,.8,.5]])
        zero, _ = sensors.focal_features(test, centers, 2, np.array([.75, .55, .8, 0.]))
        coupled, _ = sensors.focal_features(test, centers, 2, np.array([.75, .55, .8, .1]))
        np.testing.assert_array_equal(zero[0], zero[1])
        assert np.linalg.norm(coupled[0]-coupled[1]) > .001
    frame = rng.normal(size=(24, 80))
    foci, lift = stage.lift(frame)
    increments = rng.normal(size=(16, 24))
    change = (true - increments @ foci) @ lift.T
    np.testing.assert_allclose((increments+change) @ foci, true, atol=1.e-13)
    tangent = null_space(foci.T)
    np.testing.assert_allclose(change @ (frame @ frame.T) @ tangent, 0., atol=1.e-12)


def test_selection_requires_both_signed_mass_rms_and_bounded_field_on_omissions():
    vals = dict(high_defect=np.array([[1.,1.,1.], [.1,-.8,.9]]),
                own_spin=np.array([[3.,1.,1.], [.103,-.1,.1]]),
                companion=np.array([[4.,5.,6.], [.101,-.4,.5]]))
    omitted = np.array([False, True])
    assert stage.select(vals, omitted, 1.02)[0] == "companion"
    vals["companion"][1, 2] = -1.
    assert stage.select(vals, omitted, 1.02)[0] == "high_defect"
