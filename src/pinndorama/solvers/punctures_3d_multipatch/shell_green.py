"""Radial Green kernel on a finite sphere with homogeneous first-order Robin data."""

import numpy as np


def radial_kernel(radii, source_radius, outer_radius, degrees):
    """Return K_l(R,s) for Δu=−N, regularity at zero and L u_r+u=0 at L.

    The free kernel is min(R,s)^l/max(R,s)^(l+1). Its exterior Robin
    derivative has coefficient −l. The regular image term R^l therefore
    carries l/(l+1). Integrating K_l P_l(z/s) N dV/(4π) yields the usual
    Legendre coefficient (2l+1)〈P_l u〉 on the shell.
    """
    r = np.asarray(radii)[:, None, None]
    s = np.asarray(source_radius)[None, :, None]
    ell = np.asarray(degrees)
    hi = np.maximum(r, s)
    free = (np.minimum(r, s) / hi) ** ell / hi
    image = ((r / outer_radius) * (s / outer_radius)) ** ell
    return free + image * (ell / (ell + 1)) / outer_radius
