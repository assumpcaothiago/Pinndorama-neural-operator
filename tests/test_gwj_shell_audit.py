"""Independent checks of the finite-sphere radial Green kernel and shell energy budget."""

import numpy as np
from numpy.polynomial.legendre import leggauss

from pinndorama.solvers.punctures_3d_multipatch import jax_shell_audit as shell


def test_green_integral_for_regular_poisson_multipoles_with_first_order_robin():
    # Δu = -s^l P_l(cosθ). Split at the target to integrate both radial kernels.
    # Regularity at zero and (L∂r+1)u=0 select the analytic integration constant.
    outer = 20.0
    nodes, weights = leggauss(10)
    ell = shell.ORDERS
    for target in (3.0, 11.0, outer):
        coeff = np.zeros(len(ell))
        for lo, hi in ((0.0, target), (target, outer)):
            s = (lo + hi + (hi - lo) * nodes) / 2
            ds = weights * (hi - lo) / 2
            kernel = shell.radial_kernel([target], s, outer)[0]
            # (1/4π)∫P_l² dΩ = 1/(2l+1).
            coeff += np.sum(ds[:, None] * s[:, None] ** (ell + 2) * kernel, axis=0) / (2 * ell + 1)
        constant = (ell + 3) * outer**2 / ((ell + 1) * (4 * ell + 6))
        exact = constant * target**ell - target ** (ell + 2) / (4 * ell + 6)
        np.testing.assert_allclose(coeff, exact, rtol=3e-14)


def test_shell_energy_budget_keeps_nonaxisymmetric_error_in_denominator():
    directions, mu, weights = shell.shell_samples(12, 16)
    p2 = 0.5 * (3 * mu**2 - 1)
    # Angular error has squared mean 4/5 + 1/3. The m=1 component survives
    # replacement of the m=0 quadrupole even when its Green prediction is exact.
    reference = np.broadcast_to(1.0 + mu, (len(shell.RADII), len(mu)))
    values = reference + 2.0 * p2 + directions[:, 0]
    green = np.zeros((len(shell.RADII), 5))
    green[:, :2] = 1.0
    metrics = shell.shell_metrics(values, reference, mu, weights, green)
    np.testing.assert_allclose(np.asarray(metrics["model_coefficients"])[:, 2], 2.0)
    np.testing.assert_allclose(metrics["mode_error_fraction_of_full"][2], 12 / 17)
    np.testing.assert_allclose(metrics["fraction_mode_error_removed"][2], 1.0)
    np.testing.assert_allclose(metrics["fraction_low_band_error_removed"][2], 1.0)
    np.testing.assert_allclose(metrics["full_error_fraction_remaining"][2], 5 / 17)
