"""Manufactured nonlinear spherical elliptic equation."""

from __future__ import annotations

from typing import Any

import numpy as np


def exact_solution(r: Any, m: float, *, xp=np):
    r = xp.asarray(r)
    return 2.0 * m * (1.0 + r) / (r * r + 2.0 * r + 2.0)


def exact_solution_dr(r: Any, m: float, *, xp=np):
    r = xp.asarray(r)
    denominator = r * r + 2.0 * r + 2.0
    return -2.0 * m * r * (r + 2.0) / (denominator * denominator)


def exact_solution_drr(r: Any, m: float, *, xp=np):
    r = xp.asarray(r)
    denominator = r * r + 2.0 * r + 2.0
    return 4.0 * m * (r + 1.0) * (r * r + 2.0 * r - 2.0) / denominator**3


def exact_laplacian(r: Any, m: float, *, xp=np):
    r = xp.asarray(r)
    denominator = r * r + 2.0 * r + 2.0
    return -4.0 * m * (r * r + 6.0 * r + 6.0) / denominator**3


def psi_background(r: Any, m: float, *, xp=np):
    """Return ``1 + m/(2r)``; callers must exclude the origin."""

    r = xp.asarray(r)
    return 1.0 + m / (2.0 * r)


def source_A(r: Any, m: float, *, xp=np):
    """Return the explicit singular source ``A(r)`` away from the origin."""

    r = xp.asarray(r)
    d = r * r + 2.0 * r + 2.0
    q = r * r + 6.0 * r + 6.0
    b = 2.0 * r * d + m * (5.0 * r * r + 6.0 * r + 2.0)
    return m * q * b**7 / (4.0 * r**7 * d**10)


def nonlinear_term(r: Any, u: Any, m: float, *, xp=np):
    """Evaluate ``A (psi + u)^-7 / 8`` in a finite, equivalent form."""

    value, _ = nonlinear_term_and_du(r, u, m, xp=xp)
    return value


def nonlinear_term_and_du(r: Any, u: Any, m: float, *, xp=np) -> tuple[Any, Any]:
    """Evaluate ``(N(r,u,m), dN/du)`` in a single finite pass."""

    r = xp.asarray(r)
    u = xp.asarray(u)
    d = r * r + 2.0 * r + 2.0
    q = r * r + 6.0 * r + 6.0
    b = 2.0 * r * d + m * (5.0 * r * r + 6.0 * r + 2.0)
    denom_base = m + 2.0 * r * (1.0 + u)
    value = 4.0 * m * q * b**7 / (d**10 * denom_base**7)
    dvalue_du = -14.0 * r * value / denom_base
    return value, dvalue_du


def regularized_residual_from_radial_derivatives(
    r: Any, u: Any, u_r: Any, u_rr: Any, m: float, *, xp=np
):
    """Return ``r^2 R = r^2 u_rr + 2 r u_r + r^2 N(r,u,m)``."""

    return r * (
        r * u_rr + 2.0 * u_r + r * nonlinear_term(r, u, m, xp=xp)
    )


def regularized_residual_from_raw_radial_jets(
    r: Any, f: Any, f_r: Any, f_rr: Any, m: float, *, xp=np
):
    """Return cancellation-free ``r^2 R`` for ``u = f / sqrt(1 + r^2)``.

    Algebraically expanding ``(r^2 u_r)_r`` cancels the large-radius
    ``+-2 r^4 f (1 + r^2)^(-5/2)`` and ``+-r^3 f_r (1 + r^2)^(-3/2)`` terms
    before floating-point arithmetic.
    """

    r = xp.asarray(r)
    f = xp.asarray(f)
    f_r = xp.asarray(f_r)
    f_rr = xp.asarray(f_rr)
    s2 = 1.0 + r * r
    inv_s = 1.0 / xp.sqrt(s2)
    inv_s3 = inv_s / s2
    inv_s5 = inv_s3 / s2
    u = f * inv_s
    return (
        (r * r * inv_s) * f_rr
        + (2.0 * r * inv_s3) * f_r
        - (3.0 * r * r * inv_s5) * f
        + (r * r) * nonlinear_term(r, u, m, xp=xp)
    )
