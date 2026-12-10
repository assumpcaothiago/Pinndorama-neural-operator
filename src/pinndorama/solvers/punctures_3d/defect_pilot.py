"""Coarse axisymmetric Newton correction for placing neural correction features."""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from . import coordinates, multistage, operator


def _raw_mode_matrix(grid, radial_step, polar_step, reaction, mode=0):
    """Centered meridian operator for a single real Fourier amplitude of the raw field."""
    n0, n1 = len(grid["xx0_1d"]), len(grid["xx1_1d"])
    pde, robin = grid["pde"], grid["rob"]
    # Add one radial ghost ring for the second-order face Robin equation.
    cells = np.arange((n0 + 1) * n1).reshape(n0 + 1, n1)
    centers = cells[:-1].ravel()
    left = np.maximum(centers - n1, centers % n1)
    down = np.where(centers % n1 > 0, centers - 1, centers)
    up = np.where(centers % n1 < n1 - 1, centers + 1, centers)
    a0 = pde["k00"] / radial_step**2
    a1 = pde["k11"] / polar_step**2
    b0 = pde["k0"] / (2 * radial_step)
    b1 = pde["k1"] / (2 * polar_step)
    # A reflection at the focal segment or either axis shifts phi by pi.
    parity = -1 if mode % 2 else 1
    rows = [centers] * 5
    cols = [centers, left, centers + n1, down, up]
    diagonal = pde["k_f"] + reaction * pde["inv_s"] - 2 * (a0 + a1)
    if mode:
        diagonal -= mode**2 * pde["k22"]
    data = [diagonal, (a0 - b0) * np.where(centers < n1, parity, 1), a0 + b0,
            (a1 - b1) * np.where(centers == down, parity, 1),
            (a1 + b1) * np.where(centers == up, parity, 1)]

    boundary = cells[-1]
    # The face field and tangential derivative are the averages of the last
    # physical and ghost rings. The radial derivative uses their difference.
    for ring, sign in ((cells[-2], -1), (boundary, 1)):
        rows.extend([boundary] * 3)
        cols.extend([ring, np.maximum(ring[0], ring - 1), np.minimum(ring[-1], ring + 1)])
        data.extend([0.5 * robin["rob_cf"] + sign * robin["rob_c0"] / radial_step,
                     -robin["rob_c1"] / (4 * polar_step) * np.where(ring == ring[0], parity, 1),
                     robin["rob_c1"] / (4 * polar_step) * np.where(ring == ring[-1], parity, 1)])

    return coo_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                        shape=(cells.size, cells.size)).tocsc()


def _solve_raw_correction(grid, radial_step, polar_step, reaction, residual, robin_defect):
    """Solve the phi-projected linearization for raw = delta_u * sqrt(1 + r²)."""
    matrix = _raw_mode_matrix(grid, radial_step, polar_step, reaction)
    n0, n1 = len(grid["xx0_1d"]), len(grid["xx1_1d"])
    raw = spsolve(matrix, -np.concatenate([residual, robin_defect]))[:n0*n1]
    if not np.all(np.isfinite(raw)):
        raise FloatingPointError("nonfinite coarse linearized correction")
    return raw.reshape(n0, n1)


def estimate_correction(run, base_stages, grid_shape=(144, 112, 32)):
    """Return x0, x1, estimated physical delta_u, ring volumes and physical radii.

    Project the *full nonlinear prefix* and its source derivative by uniform
    azimuthal averaging. The independent pilot discretizes the resulting
    meridional linear boundary-value problem with centered finite differences.
    Its output only guides the choice of training features.
    """
    n0, n1, n2 = grid_shape
    if min(n0, n1, n2) < 2:
        raise ValueError("defect pilot requires at least two cells in each dimension")
    col = run.collocation
    h0 = (col.xx0_max - col.xx0_min) / n0
    h1 = (col.xx1_max - col.xx1_min) / n1
    c = multistage._cell_centers_1d
    x0 = c(col.xx0_min, col.xx0_max, n0)
    x1 = c(col.xx1_min, col.xx1_max, n1)
    phi = c(col.xx2_min, col.xx2_max, n2)
    grid = multistage._precompute_3d_grid_system(
        x0, x1, phi, xx0_max=col.xx0_max, geometry=run.geometry,
        physics=run.physics, loss_cfg=run.loss,
    )
    base = multistage._base_state_for_grid(base_stages, grid)
    pde = grid["pde"]
    background = pde["psi_background"][:, None]
    if np.any(background + base["u_base"] <= 0):
        raise ValueError("the frozen field has nonpositive conformal factor")
    source, reaction = operator.nonlinear_source_and_du(base["u_base"], background, grid["src_3d"])
    raw = _solve_raw_correction(
        grid, h0, h1, reaction.mean(axis=1), (base["lin_base"] + source).mean(axis=1),
        base["bc_base"].mean(axis=1),
    )
    volume = pde["J"].reshape(n0, n1) * (h0 * h1 * (col.xx2_max - col.xx2_min))
    radius = coordinates.spherical_radius_from_xx(x0[:, None], x1, run.geometry)
    return x0, x1, raw * pde["inv_s"].reshape(n0, n1), volume, radius
