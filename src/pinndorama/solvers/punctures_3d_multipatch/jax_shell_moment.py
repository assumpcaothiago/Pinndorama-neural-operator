"""Interior monopole Green moments for a frozen-feature, additive m=0 readout.

For Δu = −N(u) in a sphere with L∂r u+u=0, the spherical mean obeys
R〈u(R)〉 = ∫ min(1,R/s) N(u) dV/(4π), where s is source radius. This
follows by integrating the radial equation for the mean. The kernel is one
at the origin and both sides have units of field times length.
"""

from dataclasses import dataclass
from time import monotonic

import numpy as np
from numpy.polynomial.legendre import leggauss

from . import jax_c06_basis as basis
from . import jax_c06_fit as fit
from . import jax_moment, jax_tensor_evaluate


@dataclass
class ShellQuadrature:
    radii: np.ndarray
    kernel: np.ndarray
    volume: np.ndarray

    @classmethod
    def build(cls, radii, outer_radius, source_radius, volume):
        """Volume is p_coverage J dξ/(4π) per meridian and azimuth."""
        r = np.asarray(radii, dtype=np.float64)
        s = np.asarray(source_radius, dtype=np.float64)
        if r.ndim != 1 or not len(r) or not np.all((0 < r) & (r <= outer_radius)):
            raise ValueError("shell radii must be positive and inside the Robin sphere")
        kernel = r[:, None] / np.maximum(r[:, None], s[None, :])
        return cls(r, kernel, np.asarray(volume, dtype=np.float64))

    def rows(self, shell_means, source):
        """Signed residual for the full blended field, using its current nonlinear source."""
        return self.radii * shell_means - self.kernel @ np.sum(
            self.volume * source, axis=1
        )

    def jacobian(self, shell_mean_basis, source_slope, meridian_basis):
        """Exact readout tangent. The axisymmetric update sees every azimuth of dN/du."""
        integral_slope = np.sum(self.volume * source_slope, axis=1)
        return (
            self.radii[:, None] * shell_mean_basis
            - (self.kernel * integral_slope) @ meridian_basis
        )


def _shell_fields(run, index, active, previous, radii, ntheta):
    """Gauss–Legendre means of the fully blended frozen prefix and active basis."""
    spec = run.stages[index]
    mu, weights = leggauss(ntheta)
    rho = (radii[:, None] * np.sqrt(1 - mu**2)).ravel()
    z = (radii[:, None] * mu).ravel()
    phi = (np.arange(run.collocation.n_phi) + 0.5) * (2 * np.pi / run.collocation.n_phi)
    previous_values = jax_tensor_evaluate.predict_rings(
        run, [p for p, _ in previous], rho, z, phi
    )
    prefix_means = previous_values.mean(axis=1).reshape(len(radii), ntheta) @ (
        0.5 * weights
    )
    values, _, _ = basis.make_basis_functions(run.geometry, run.physics, spec.scale, 0)
    xyz = np.column_stack((rho, np.zeros_like(rho), z))
    columns = np.asarray(values(active, xyz)).reshape(len(radii), ntheta, -1)
    return prefix_means, np.einsum("t,stc->sc", 0.5 * weights, columns)


def refine(run, index, active, previous, grid, *, guard_grid=None, chunk_size=64):
    """Fit only the active radial readout against the PDE, Robin and shell moments.

    Each trial uses the actual nonlinear field on both primary and optional
    guard quadratures. Weight multiplies the mean squared shell residual, so
    duplicating a shell set does not change its aggregate penalty.
    """
    started = monotonic()
    spec = run.stages[index]
    radii, weight, ntheta = (
        spec.shell_radii,
        spec.shell_moment_weight,
        spec.shell_ntheta,
    )
    if spec.feature_map != "c06_tensor" or spec.m_max or spec.steps:
        raise ValueError("shell readout fitting requires a frozen m=0 C06 tensor stage")
    if spec.c06_guard != (guard_grid is not None):
        raise ValueError("the shell fit must use the stage's configured guard")
    if spec.max_seconds is not None:
        raise ValueError("shell readout work is budgeted by readout steps")
    if not np.isfinite(weight) or weight <= 0 or ntheta < 2:
        raise ValueError(
            "a positive finite shell weight and at least two polar nodes are required"
        )
    radii = np.asarray(radii, dtype=np.float64)
    domains = []
    for collocation in (grid, guard_grid):
        if collocation is None:
            continue
        d = fit._domain(run, index, active, previous, collocation, chunk_size, None)
        volume, _ = jax_moment.physical_quadrature(run, collocation)
        quad = ShellQuadrature.build(
            radii,
            d.eq.radius,
            np.linalg.norm(d.eq.xi, axis=1),
            volume.reshape(d.eq.bg.shape),
        )
        domains.append((d, quad))
    prefix_means, shell_basis = _shell_fields(
        run, index, active, previous, radii, ntheta
    )
    row_weight = np.sqrt(weight / len(radii))

    def assess(params):
        coeff = basis.effective_coefficients(params, run.physics)
        shell_means = prefix_means + shell_basis @ np.asarray(coeff[0, "cos"])
        states = []
        for d, quad in domains:
            field = d.frozen.plus(fit._fields(d.eq, d.cache, coeff))
            physical = d.eq.quantities(field)
            if physical is None:
                return None
            psi = d.eq.bg + d.eq.scale * field.u
            rows = quad.rows(shell_means, d.eq.prefactor / psi**7)
            loss = float(physical[0] + row_weight**2 * (rows @ rows))
            if not np.isfinite(loss):
                return None
            states.append((field, physical, rows, loss))
        return states

    current = assess(active)
    if current is None:
        raise ValueError(
            "initial shell fit field is nonfinite or has a nonpositive conformal factor"
        )
    first_loss = [s[3] for s in current]
    first_shell = [s[2].tolist() for s in current]
    accepted = []
    for _ in range(spec.readout_steps):
        d, quad = domains[0]
        field, physical, rows, _ = current[0]
        matrix, rhs = fit._system(d.eq, d.cache[0], 0, field, physical)
        jacobian = quad.jacobian(shell_basis, physical[2], d.cache[0].u)
        matrix = np.vstack((matrix, row_weight * jacobian))
        rhs = np.vstack((rhs, -row_weight * rows[:, None]))
        candidates, rank = fit._filtered_steps(matrix, rhs, spec.readout_cutoff)
        winner = None
        for ridge, delta in zip(fit._RIDGES, candidates, strict=True):
            for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625):
                trial = basis.add_readout(
                    active, run.physics, {(0, "cos"): fraction * delta[:, 0]}
                )
                states = assess(trial)
                if states is None or any(
                    a[3] >= b[3] for a, b in zip(states, current, strict=True)
                ):
                    continue
                merit = sum(s[3] for s in states)
                if winner is None or merit < winner[0]:
                    winner = (merit, trial, states, ridge, fraction)
        if winner is None:
            break
        _, active, current, ridge, fraction = winner
        accepted.append({"rank": rank, "relative_ridge": ridge, "fraction": fraction})
    return active, {
        "shell_radii": radii.tolist(),
        "shell_weight": weight,
        "shell_ntheta": ntheta,
        "initial_shell_rows": first_shell,
        "final_shell_rows": [s[2].tolist() for s in current],
        "initial_merits": first_loss,
        "final_merits": [s[3] for s in current],
        "initial_full_loss": first_loss[0],
        "accepted_full_loss": current[0][3],
        "min_psi": min(s[1][4] for s in current),
        "accepted_steps": len(accepted),
        "history": accepted,
        "elapsed_s": monotonic() - started,
    }
