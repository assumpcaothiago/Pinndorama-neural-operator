"""Meridional basis and exact ring reduction for an axisymmetric readout update."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import model


def meridian_basis(theta, spec, grid):
    """Field, linear PDE and Robin basis matrices, each (features, meridian points)."""
    pde = grid["pde"]
    n = pde["xx0"].size
    values = np.empty((model.readout_param_size(spec), n), dtype=np.float64)
    linear = np.empty_like(values)
    # Chunk the basis jets, which take much more space than the retained matrices.
    for start in range(0, n, 2048):
        sl = slice(start, start + 2048)
        ops = {key: pde[key][sl] for key in (
            "xx0", "xx1", "sin1", "cos1", "inv_s", "k00", "k0", "k11", "k1",
            "k_f", "eta", "eta_d0", "eta_d00", "c22_reg",
        )}
        raw, linear[:, sl] = model.eval_rf3d_basis_pde_and_robin(
            ops["xx0"], ops["xx1"], np.zeros_like(ops["xx0"]), theta, spec, ops,
        )
        values[:, sl] = raw * ops["inv_s"]
    rob = grid["rob"]
    _, robin = model.eval_rf3d_basis_pde_and_robin(
        rob["xx0"], rob["xx1"], np.zeros_like(rob["xx0"]), theta, spec, rob, is_robin=True,
    )
    return values, linear, robin


def ring_linear_system(basis, state, grid, eps):
    """Project each full 3D linearization onto its two active azimuthal directions.

    For an m=0 update the ring Jacobian is L + N'(phi) F. Components of the
    residual orthogonal to 1 and centered N' are independent of the trial update.
    The nonlinear line search still measures the unprojected residual.
    """
    values, linear, robin = basis
    residual, boundary, derivative = state
    root_n = np.sqrt(derivative.shape[1])
    mean_d = derivative.mean(axis=1)
    centered = derivative - mean_d[:, None]
    norm = np.linalg.norm(centered, axis=1)
    centered_rhs = np.einsum("ij,ij->i", centered, residual - residual.mean(axis=1)[:, None])
    centered_rhs = np.divide(centered_rhs, norm, out=np.zeros_like(norm), where=norm > 0)
    wi, wb = grid["w_int_2d"], grid["w_bc_1d"]
    jac = np.vstack((
        (root_n * eps * wi)[:, None] * (linear.T + mean_d[:, None] * values.T),
        (eps * wi * norm)[:, None] * values.T,
        (root_n * eps * wb)[:, None] * robin.T,
    ))
    rhs = np.concatenate((
        root_n * wi * residual.mean(axis=1), wi * centered_rhs, root_n * wb * boundary.mean(axis=1),
    ))
    return jac, rhs


@dataclass(frozen=True)
class SignedPilotRows:
    """Physical field-update rows on the native pilot cells inside the aperture."""

    jacobian: np.ndarray
    target: np.ndarray
    scale: float

    @classmethod
    def from_pilot(cls, theta, eps, pilot, aperture, weight, physics_norm):
        x0, x1, correction, volume, r = pilot
        i, j = np.nonzero(r < aperture)
        w0, w1, bias = np.split(theta, 3)
        radial = x0[i, None] * w0
        angular = np.cos(x1[j, None]) * w1 + bias
        # m=0 gives unit angular multipliers. The pair enforces even focal parity.
        ridges = (np.tanh(angular + radial) + np.tanh(angular - radial)) / 2
        raw = np.column_stack((np.ones(i.size), ridges))
        roots = np.sqrt(volume[i, j])
        field = eps * raw * (roots / np.hypot(1, r[i, j]))[:, None]
        target = roots * correction[i, j]
        target_norm = np.linalg.norm(target)
        if not np.isfinite(target_norm) or target_norm == 0:
            raise ValueError("signed pilot requires a nonzero finite target inside the aperture")
        # Fix this normalization at the frozen parent throughout the update.
        if not np.isfinite(physics_norm) or physics_norm <= 0:
            raise ValueError("signed pilot requires a positive finite initial physics merit")
        factor = float(np.sqrt(weight) * physics_norm / target_norm)
        return cls(factor * field, factor * target, factor)

    def residual(self, w):
        return self.jacobian @ w - self.target
