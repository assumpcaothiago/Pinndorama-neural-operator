import numpy as np

from pinndorama.solvers.punctures_3d import config, operator
from pinndorama.solvers.punctures_3d.defect_pilot import _solve_raw_correction


def test_manufactured_newton_correction_and_robin_converge_at_second_order():
    """Independent analytic jets exercise the signs, physical transform and ghosts."""
    geometry = config.Geometry(AMAX=8.0, bScale=1.2, SINHWAA=0.65)
    errors = []
    for n in (24, 48, 96):
        h0, h1 = 1 / n, np.pi / n
        x0 = (np.arange(n) + 0.5) * h0
        x1 = (np.arange(n) + 0.5) * h1
        s, theta = (a.ravel() for a in np.meshgrid(x0, x1, indexing="ij"))
        pde = operator.precompute_2d_meridian_coefficients(s, theta, geometry, compute_source=False)
        robin = operator.precompute_outer_robin_2d_coefficients(np.ones(n), x1, geometry)
        grid = {"xx0_1d": x0, "xx1_1d": x1, "pde": pde, "rob": robin}
        f = np.cos(np.pi * s) * np.cos(2 * theta)
        df0 = -np.pi * np.sin(np.pi * s) * np.cos(2 * theta)
        df1 = -2 * np.cos(np.pi * s) * np.sin(2 * theta)
        reaction = -0.1 * pde["J"]
        defect = -(pde["k0"] * df0 + pde["k1"] * df1 +
                   (pde["k_f"] - np.pi**2 * pde["k00"] - 4 * pde["k11"] +
                    reaction * pde["inv_s"]) * f)
        # At s=1 the radial jet vanishes, but the prolate face retains its
        # spherical radial derivative through the nonzero polar Robin term.
        robin_defect = -(-np.cos(2 * x1) * robin["rob_cf"] +
                         2 * np.sin(2 * x1) * robin["rob_c1"])
        estimate = _solve_raw_correction(grid, h0, h1, reaction, defect, robin_defect)
        errors.append(np.max(np.abs((estimate.ravel() - f) * pde["inv_s"])))
    assert errors[1] < 0.3 * errors[0]
    assert errors[2] < 0.3 * errors[1]
