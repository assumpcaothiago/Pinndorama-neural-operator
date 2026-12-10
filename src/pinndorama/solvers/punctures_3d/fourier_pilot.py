"""Physics-only coupled Fourier Newton correction on a cell-centered SinhSymTP grid."""

from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import spsolve

from . import coordinates, defect_pilot, multistage, operator


def real_fourier_basis(phi, m_max):
    """Rows are 1, cos(phi), sin(phi), ..., cos(M phi), sin(M phi)."""
    phi = np.asarray(phi, dtype=np.float64)
    basis = np.ones((2 * m_max + 1, len(phi)), dtype=np.float64)
    angles = np.arange(1, m_max + 1)[:, None] * phi
    basis[1::2] = np.cos(angles)
    basis[2::2] = np.sin(angles)
    return basis


def _coupled_correction(grid, h0, h1, reaction, residual, robin_defect, m_max):
    """Project the linearization and iterate mode-diagonal elliptic inverses."""
    n0, n1, nphi = (len(grid[key]) for key in ("xx0_1d", "xx1_1d", "xx2_1d"))
    if not 0 <= 2 * m_max < nphi:
        raise ValueError("complete sine/cosine pairs require 0 <= 2*m_max < Nphi")
    ncell = n0 * n1
    basis = real_fourier_basis(grid["xx2_1d"], m_max)
    projection = basis / nphi
    projection[1:] *= 2
    # Project with physical phi, including its native midpoint offset.
    rhs = np.concatenate((residual, robin_defect), axis=0) @ projection.T
    mean = reaction.mean(axis=1)
    inv_s = grid["pde"]["inv_s"]
    # Only N'(u) varies in phi. Its multiplication on full rings couples modes.
    offdiag = (reaction - mean[:, None]) * inv_s[:, None]
    blocks = [
        (slice(0, 1) if m == 0 else slice(2*m-1, 2*m+1),
         defect_pilot._raw_mode_matrix(grid, h0, h1, mean, m))
        for m in range(m_max + 1)
    ]
    raw = np.zeros_like(rhs)
    defect = rhs.copy()
    initial = np.linalg.norm(rhs)
    history = [1.0 if initial else 0.0]
    diagonal_action = np.zeros_like(rhs)
    for _ in range(20):
        if history[-1] <= 1e-9:
            break
        for channels, matrix in blocks:
            # Reuse the factorization for both quadratures of each m, then release it.
            update = spsolve(matrix, -defect[:, channels])
            raw[:, channels] += update.reshape(-1, channels.stop - channels.start)
            diagonal_action[:, channels] = matrix @ raw[:, channels]
        defect = rhs + diagonal_action
        defect[:ncell] += ((raw[:ncell] @ basis) * offdiag) @ projection.T
        history.append(float(np.linalg.norm(defect) / initial))
    if not np.isfinite(history[-1]) or history[-1] > 1e-9:
        raise RuntimeError(f"coupled Fourier pilot failed to converge: {history}")
    raw_phi = raw[:ncell] @ basis
    du = raw_phi * inv_s[:, None]
    # Remove the mean reaction already included in the preconditioner's application.
    linear = diagonal_action[:ncell] @ basis - mean[:, None] * du
    boundary = diagonal_action[ncell:] @ basis
    modes = raw.T.reshape(2 * m_max + 1, n0 + 1, n1)
    return modes, du, linear, boundary, history


def solve(run, base_stages, grid_shape, m_max):
    """Return x0, x1, raw correction Fourier amplitudes (outer ghost included), diagnostics."""
    n0, n1, nphi = grid_shape
    if min(n0, n1, nphi) < 2:
        raise ValueError("the pilot requires at least two cells in each dimension")
    col = run.collocation
    if not np.isclose(col.xx2_max - col.xx2_min, 2 * np.pi, rtol=0, atol=1e-13):
        raise ValueError("the projected pilot requires a full azimuthal period")
    centers = multistage._cell_centers_1d
    x0 = centers(col.xx0_min, col.xx0_max, n0)
    x1 = centers(col.xx1_min, col.xx1_max, n1)
    phi = centers(col.xx2_min, col.xx2_max, nphi)
    grid = multistage._precompute_3d_grid_system(
        x0, x1, phi, xx0_max=col.xx0_max, geometry=run.geometry,
        physics=run.physics, loss_cfg=run.loss,
    )
    base = multistage._base_state_for_grid(base_stages, grid)
    total_psi = grid["pde"]["psi_background"][:, None] + base["u_base"]
    if not np.all(total_psi > 0):
        raise ValueError("parent conformal factor must be positive")
    source, derivative = operator.nonlinear_source_and_du(
        base["u_base"], grid["pde"]["psi_background"][:, None], grid["src_3d"]
    )
    residual = base["lin_base"] + source
    h0, h1 = (col.xx0_max - col.xx0_min) / n0, (col.xx1_max - col.xx1_min) / n1
    raw, du, linear, boundary, history = _coupled_correction(
        grid, h0, h1, derivative, residual, base["bc_base"], m_max
    )
    if not np.all(total_psi + du > 0):
        raise ValueError("corrected conformal factor must be positive")
    # Evaluate the actual nonlinear change without subtracting nearly equal source values.
    final = residual + linear + source * np.expm1(-7 * np.log1p(du / total_psi))
    robin = base["bc_base"] + boundary
    pde = grid["pde"]
    amplitude = raw[:, :-1] * pde["inv_s"].reshape(n0, n1)
    half = np.full(amplitude.shape[0], 0.5)
    half[0] = 1.0
    radius = coordinates.spherical_radius_from_xx(x0[:, None], x1, run.geometry)
    volume = pde["J"].reshape(n0, n1) * (2*np.pi*h0*h1)
    inner_energy = np.einsum("kij,kij,ij,k->k", amplitude, amplitude, volume*(radius < 15), half)
    diagnostics = {
        "projected_linear_relative_residual": history,
        "inner_correction_squared_volume_norm_by_channel": inner_energy.tolist(),
        "full_linear_JR_H_rms": float(np.sqrt(np.mean((residual + linear + derivative * du)**2))),
        "nonlinear_JR_H_rms_before": float(np.sqrt(np.mean(residual**2))),
        "nonlinear_JR_H_rms_after": float(np.sqrt(np.mean(final**2))),
        "robin_rms_before": float(np.sqrt(np.mean(base["bc_base"]**2))),
        "robin_rms_after": float(np.sqrt(np.mean(robin**2))),
        "weighted_merit_before": float(np.hypot(np.linalg.norm(grid["w_int_2d"][:, None] * residual),
                                               np.linalg.norm(grid["w_bc_1d"][:, None] * base["bc_base"]))),
        "weighted_merit_after": float(np.hypot(np.linalg.norm(grid["w_int_2d"][:, None] * final),
                                              np.linalg.norm(grid["w_bc_1d"][:, None] * robin))),
        "min_corrected_psi": float(np.min(total_psi + du)),
    }
    return x0, x1, raw, diagnostics
