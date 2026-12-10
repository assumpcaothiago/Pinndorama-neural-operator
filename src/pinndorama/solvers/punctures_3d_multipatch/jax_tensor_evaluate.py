"""Forward evaluation of saved stages on a common azimuth grid."""

import numpy as np

from . import jax_c06_basis, jax_checkpoint, jax_grid


def predict_grid(run, stages, grid, meridian_batch_size=256):
    """Reconstruct tensor-stage Fourier modes on each ring, in Cartesian grid order."""
    return predict_rings(
        run, stages, grid.rho_2d, grid.z_2d, grid.phi_1d, meridian_batch_size,
        cartesian=grid.cartesian,
    ).ravel()


def predict_rings(run, stages, rho, z, phi, meridian_batch_size=256, *, cartesian=None):
    """Return u[meridian, azimuth] without expanding tensor bases over Cartesian angles."""
    specs = run.stages[:len(stages)]
    if any(spec.feature_map != "c06_tensor" for spec in specs):
        if cartesian is None:
            cartesian = jax_grid._cartesian(rho, z, phi)
        return jax_checkpoint.predict(run, stages, cartesian).reshape(len(rho), len(phi))
    if meridian_batch_size < 1:
        raise ValueError("meridian_batch_size must be positive")
    xyz = np.column_stack((rho, np.zeros_like(rho), z))
    result = np.zeros((len(xyz), len(phi)), dtype=np.float64)
    for params, spec in zip(stages, specs, strict=True):
        coeffs = jax_c06_basis.effective_coefficients(params, run.physics)
        for m in jax_c06_basis.modes(params):
            values, _, _ = jax_c06_basis.make_basis_functions(
                run.geometry, run.physics, spec.scale, m
            )
            # At phi=0 the cosine basis supplies the common meridian amplitude
            # of the two real channels. Their checkpoint coefficients are independent.
            weights = [np.asarray(coeffs[m, "cos"])]
            carriers = [np.cos(m * phi)]
            if m:
                weights.append(np.asarray(coeffs[m, "sin"]))
                carriers.append(np.sin(m * phi))
            readout = np.column_stack(weights)
            angular = np.stack(carriers)
            for start in range(0, len(xyz), meridian_batch_size):
                block = slice(start, start + meridian_batch_size)
                basis = np.asarray(values(params, xyz[block]))
                result[block] += (basis @ readout) @ angular
    return result
