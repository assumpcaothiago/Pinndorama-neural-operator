"""Fourth-order meridional raw-field stencil for the optional native equation teacher."""
from math import factorial

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags, eye, kron, vstack


def weights(offsets, derivative):
    """Polynomial differentiation weights at zero, with offsets in grid-cell units."""
    offsets = np.asarray(offsets, dtype=float)
    powers = np.vander(offsets, len(offsets), increasing=True).T
    rhs = np.zeros(len(offsets))
    rhs[derivative] = factorial(derivative)
    return np.linalg.solve(powers, rhs)


def _derivative(n, h, degree, parity, radial):
    # A true half-turn across the radial focal segment or polar axis multiplies
    # both real Fourier quadratures by (-1)^m. Map before summing repeated knots.
    offsets = np.arange(-2, 3)
    ncenter = n-1 if radial else n
    rows = np.broadcast_to(np.arange(ncenter)[:, None], (ncenter, len(offsets)))
    ix = rows+offsets
    signs = np.where(ix < 0, parity, 1)
    ix = np.where(ix < 0, -1-ix, ix)
    if not radial:
        signs = np.where(ix >= n, parity, signs)
        ix = np.where(ix >= n, 2*n-1-ix, ix)
    data = signs*weights(offsets, degree)/h**degree
    row, col, val = rows.ravel(), ix.ravel(), data.ravel()
    if radial:
        # Last cell center uses the existing single outer ghost. Six points
        # reproduce the second derivative through degree five on this row.
        offsets = np.arange(-4, 2)
        row = np.r_[row, np.full(len(offsets), n-1)]
        col = np.r_[col, n-1+offsets]
        val = np.r_[val, weights(offsets, degree)/h**degree]
    return coo_matrix((val, (row, col)), shape=(n, n+int(radial))).tocsr()


def matrix(grid, h0, h1, reaction, mode):
    """Return cell JΔ, mean reaction, and face Robin for one cosine or sine channel."""
    n0, n1 = len(grid["xx0_1d"]), len(grid["xx1_1d"])
    if n0 < 5 or n1 < 4:
        raise ValueError("fourth-order native stencil requires at least 5 radial and 4 polar cells")
    coeff, boundary = grid["pde"], grid["rob"]
    parity = (-1)**mode
    sample_r = eye(n0, n0+1, format="csr")
    sample_t = eye(n1, format="csr")
    dr = _derivative(n0, h0, 1, parity, True)
    drr = _derivative(n0, h0, 2, parity, True)
    dt = _derivative(n1, h1, 1, parity, False)
    dtt = _derivative(n1, h1, 2, parity, False)
    val = np.asarray(coeff["k_f"]) + reaction*np.asarray(coeff["inv_s"]) - mode**2*np.asarray(coeff["k22"])
    cells = (diags(val) @ kron(sample_r, sample_t, format="csr")
             + diags(coeff["k00"]) @ kron(drr, sample_t, format="csr")
             + diags(coeff["k0"]) @ kron(dr, sample_t, format="csr")
             + diags(coeff["k11"]) @ kron(sample_r, dtt, format="csr")
             + diags(coeff["k1"]) @ kron(sample_r, dt, format="csr"))
    ids = np.arange(n0-4, n0+1)
    offsets = ids+.5-n0
    def face(derivative):
        return csr_matrix((weights(offsets, derivative)/h0**derivative, (np.zeros(len(ids), int), ids)), shape=(1, n0+1))
    value = face(0)
    robin = (diags(boundary["rob_cf"]) @ kron(value, sample_t, format="csr")
             + diags(boundary["rob_c0"]) @ kron(face(1), sample_t, format="csr")
             + diags(boundary["rob_c1"]) @ kron(value, dt, format="csr"))
    return vstack((cells, robin), format="csc")
