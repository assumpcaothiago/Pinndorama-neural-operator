"""Coupled Fourier inverse for several physical sources at a single binary."""

import numpy as np
from scipy.sparse.linalg import splu

from .defect_pilot import _raw_mode_matrix
from .fourier_pilot import real_fourier_basis


def solve_modes(grid, h0, h1, reaction, cell_rhs, boundary_rhs, m_max, *, mode_matrix=_raw_mode_matrix):
    """Solve A v = −rhs for each last-axis column, including its Robin data.

    Return raw modes (column, harmonic, radial incl. ghost, polar), physical
    J times the Laplacian, the Robin action, and normalized Galerkin defects.
    """
    n0, n1, nphi = [len(grid[k]) for k in ("xx0_1d", "xx1_1d", "xx2_1d")]
    cells = n0 * n1
    if not 0 <= 2 * m_max < nphi:
        raise ValueError("Fourier channels require complete resolved quadrature pairs")
    if (cell_rhs.ndim != 3 or cell_rhs.shape[:2] != (cells, nphi)
            or reaction.shape != (cells, nphi) or boundary_rhs.shape != (n1, nphi, cell_rhs.shape[2])):
        raise ValueError("incompatible Newton source, reaction and boundary grids")
    harmonics = real_fourier_basis(grid["xx2_1d"], m_max)
    projection = harmonics / nphi
    projection[1:] *= 2
    # Store columns before modes so that projection and reconstruction are batched matrix products.
    rhs = np.concatenate((cell_rhs, boundary_rhs)).swapaxes(1, 2) @ projection.T
    inv_s = np.asarray(grid["pde"]["inv_s"])[:, None, None]
    mean = reaction.mean(axis=1)
    offdiag = (reaction - mean[:, None])[:, None, :] * inv_s
    blocks = []
    for m in range(m_max + 1):
        channels = slice(0, 1) if m == 0 else slice(2*m-1, 2*m+1)
        matrix = mode_matrix(grid, h0, h1, mean, m)
        blocks.append((channels, matrix, splu(matrix)))
    initial = np.linalg.norm(rhs, axis=(0, 2))
    denominator = np.where(initial > 0, initial, 1.0)
    history = [(initial / denominator).tolist()]
    raw = np.zeros_like(rhs)
    defect = rhs.copy()
    diagonal = np.zeros_like(raw)
    for _ in range(20):
        if max(history[-1]) <= 1e-9:
            break
        for channels, matrix, factor in blocks:
            slot = raw[:, :, channels]
            block = defect[:, :, channels].reshape(len(raw), -1)
            slot += factor.solve(-block).reshape(slot.shape)
            diagonal[:, :, channels] = (matrix @ slot.reshape(len(raw), -1)).reshape(slot.shape)
        defect = rhs + diagonal
        defect[:cells] += ((raw[:cells] @ harmonics) * offdiag) @ projection.T
        history.append((np.linalg.norm(defect, axis=(0, 2)) / denominator).tolist())
    if not np.isfinite(history[-1]).all() or max(history[-1]) > 1e-9:
        raise RuntimeError(f"Fourier inverse did not converge for every source: {history}")
    du = (raw[:cells] @ harmonics) * inv_s
    laplacian = diagonal[:cells] @ harmonics - mean[:, None, None] * du
    robin = diagonal[cells:] @ harmonics
    modes = raw.transpose(1, 2, 0).reshape(rhs.shape[1], len(harmonics), n0 + 1, n1)
    return modes, laplacian.swapaxes(1, 2), robin.swapaxes(1, 2), history
