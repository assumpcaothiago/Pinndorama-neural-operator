"""Independent checks of modal interpolation, its derivatives and score convention."""
import numpy as np
import pytest

from pinndorama.solvers.punctures_3d import config, coordinates
from pinndorama.solvers.punctures_3d.fourier_pilot_field import PilotInterpolator, real_harmonics
from pinndorama.solvers.punctures_3d.fourier_pilot_score import _modal_spectra


def _manufactured():
    n0, n1 = 24, 48
    x0 = (np.arange(n0 + 1) + 0.5) / n0  # last point is a Robin ghost
    x1 = (np.arange(n1) + 0.5) * np.pi / n1
    r, theta = np.meshgrid(x0, x1, indexing="ij")
    odd = r * np.sin(theta)
    modes = np.stack((1 + r**2, 3 * odd, -2 * odd, odd**2, 4 * odd**2))
    return PilotInterpolator({"xx0": x0[:-1], "xx1": x1, "raw_modes": modes})


def test_interpolate_round_trip_and_polarity_on_physical_rings():
    interp = _manufactured()
    x = np.array([0.013, 0.2, 0.999, 1])
    theta = np.array([0.015, 1.2, 0.3, np.pi - 0.1])
    phi = np.array([-0.4, 0.27, 1.91])
    a = x * np.sin(theta)
    raw = ((1+x**2)[:,None] + a[:,None] * (3*np.cos(phi)-2*np.sin(phi)) +
           a[:,None]**2 * (np.cos(2*phi)+4*np.sin(2*phi)))
    geom = config.Geometry(AMAX=10, bScale=1.5, SINHWAA=0.8)
    np.testing.assert_allclose(interp.field(x, theta, phi, geom),
                               raw/np.hypot(1, coordinates.spherical_radius_from_xx(x, theta, geom))[:,None], atol=2e-6)
    np.testing.assert_allclose(interp.modes(x, theta, dx=1)[:,1], 3*np.sin(theta), atol=2e-6)
    np.testing.assert_allclose(interp.modes(x, theta, dy=2)[:,1], -3*a, atol=3e-3)
    # At both physical axes and the focal segment every m>0 amplitude vanishes.
    np.testing.assert_allclose(interp.modes([0,0.32,1], [0.73,0,np.pi])[:,1:], 0, atol=1e-13)
    np.testing.assert_allclose(interp.modes([0], [1.4], dx=1)[0,::3], 0, atol=1e-10)
    np.testing.assert_allclose(interp.modes([0.0,1.0], [1.4,1.4], dx=1)[:,0], [0,2], atol=1e-11)
    with pytest.raises(ValueError, match="outside"):
        interp.modes([1.1], [0.3])


def test_modal_energy_counts_full_rings_and_both_real_phases():
    phi = 0.13 + np.arange(11) * (2*np.pi/11)
    du = np.array([[0, 2., 0., 1., -3], [0, 0., 0., 0., 0.]]) @ real_harmonics(phi, 2)
    volumes = np.tile([[1.], [2.]], (1, phi.size))
    energies = _modal_spectra(du, volumes, np.array([True,False]))
    for aperture in energies:
        np.testing.assert_allclose(energies[aperture]["squared_error_by_m"][:3], [0,22,55], atol=1e-12)
        assert energies[aperture]["squared_error"] == pytest.approx(77)
    assert energies["all"]["sample_count"] == 22
    assert energies["r_lt_15"]["sample_count"] == 11
