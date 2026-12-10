"""Interpolate cell-centered all-mode pilot corrections in the native charts."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import RectBivariateSpline

from .coordinates import spherical_radius_from_xx
from .fourier_pilot import real_fourier_basis as real_harmonics


def _reflect_face(coords, data, *, axis, sign, lower, zero_at_face):
    """Continue at the focal or polar axis by the azimuthal half-turn symmetry."""
    # 32 reflected cells suppress the influence of the distant not-a-knot
    # boundary on the interior cubic B-spline. Small grids use their full span.
    count = min(32, coords.size)
    block = np.arange(count) if lower else np.arange(coords.size - count, coords.size)
    edge = coords[0] if lower else coords[-1]
    h = coords[1] - coords[0] if lower else coords[-1] - coords[-2]
    face = edge + (-0.5 if lower else 0.5) * h
    reflected_coords = 2 * face - coords[block][::-1]
    reflected = sign * np.take(data, block[::-1], axis=axis)
    if zero_at_face:
        face_shape = list(data.shape)
        face_shape[axis] = 1
        middle_coords = [np.array([face])]
        middle = [np.zeros(face_shape, dtype=data.dtype)]
    else:
        middle_coords, middle = [], []
    if lower:
        return (np.concatenate([reflected_coords, *middle_coords, coords]),
                np.concatenate([reflected, *middle, data], axis=axis))
    return (np.concatenate([coords, *middle_coords, reflected_coords]),
            np.concatenate([data, *middle, reflected], axis=axis))


class PilotInterpolator:
    """Cubic splines of raw real Fourier amplitudes, including the outer Robin ghost."""

    def __init__(self, pilot):
        x0, x1, raw = (np.asarray(pilot[key]) for key in ("xx0", "xx1", "raw_modes"))
        if (x0.ndim != 1 or x1.ndim != 1 or min(x0.size, x1.size) < 2
                or raw.ndim != 3 or raw.shape[0] % 2 != 1
                or raw.shape[1:] != (x0.size + 1, x1.size)):
            raise ValueError("expected regular meridional grid with one outer ghost and real Fourier pairs")
        self.m_max = (raw.shape[0] - 1) // 2
        h0, h1 = x0[1] - x0[0], x1[1] - x1[0]
        radial = np.append(x0, x0[-1] + h0)
        self.bounds = (x0[0] - h0 / 2, radial[-1], x1[0] - h1 / 2, x1[-1] + h1 / 2)
        self._splines = []
        for index, values in enumerate(raw):
            m = (index + 1) // 2
            parity = (-1) ** m
            # Every nonzero azimuthal harmonic vanishes on the physical axis.
            # An explicit face knot also enforces this for even modes.
            r, v = _reflect_face(radial, values, axis=0, sign=parity, lower=True, zero_at_face=m > 0)
            t, v = _reflect_face(x1, v, axis=1, sign=parity, lower=True, zero_at_face=m > 0)
            t, v = _reflect_face(t, v, axis=1, sign=parity, lower=False, zero_at_face=m > 0)
            self._splines.append(RectBivariateSpline(r, t, v, s=0, kx=3, ky=3))

    def modes(self, xx0, xx1, dx=0, dy=0):
        """Evaluate paired meridian points; return shape (npoints, nchannels)."""
        r, t = np.broadcast_arrays(np.asarray(xx0, dtype=np.float64), np.asarray(xx1, dtype=np.float64))
        r, t = r.ravel(), t.ravel()
        lo, hi, south, north = self.bounds
        tol = 32 * np.finfo(np.float64).eps
        if np.any((r < lo - tol) | (r > hi + tol) | (t < south - tol) | (t > north + tol)):
            raise ValueError("native evaluation point outside pilot support")
        return np.column_stack([s.ev(r, t, dx=dx, dy=dy) for s in self._splines])

    def field(self, xx0, xx1, phi, geometry):
        """Physical field correction on the given meridian points and all query azimuths."""
        r = spherical_radius_from_xx(xx0, xx1, geometry).reshape(-1)
        return (self.modes(xx0, xx1) @ real_harmonics(phi, self.m_max)) / np.hypot(1, r[:, None])
