"""Equation-trained isolated Bowen--York spin decoder and its binary embedding.

The auxiliary table uses unit bare mass, isolated puncture-end target spin
χ=S/M² and inversion radius 1/2. Each member of a binary receives its own
constant conformal background, dimensionless radial coordinate and amplitude.
The total binary field determines both bare masses through the usual ADM closure.
"""
from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import checkpoint, config, coordinates, pn_core, pn_model

FORMAT = "isolated_bowen_york_kelvin_operator_v1"
MAX_SPIN = 0.9
HALF_BARE = 0.5
TAU_MAX = 1.0 - np.sqrt(1.0 - MAX_SPIN**2)


class Kernel(NamedTuple):
    nodes: jax.Array
    weights: jax.Array
    centers: jax.Array
    slopes: jax.Array
    spin_factor: jax.Array


def pack(kernel):
    """Return standalone float64 arrays suitable for embedding in a binary checkpoint."""
    return {k: np.asarray(v).copy() for k, v in kernel._asdict().items()}


def unpack(arrays):
    """Restore and validate a self-contained frozen tanh kernel."""
    config.enable_jax_x64()
    if set(arrays) != set(Kernel._fields):
        raise ValueError("unexpected isolated spin data")
    values = {k: np.asarray(v) for k, v in arrays.items()}
    if any(x.dtype != np.float64 or not np.all(np.isfinite(x)) for x in values.values()):
        raise ValueError("isolated spin arrays must be finite float64")
    nodes, weights, centers, slopes, factor = (values[k] for k in Kernel._fields)
    if nodes.ndim != 1 or len(nodes) < 2:
        raise ValueError("invalid isolated spin parameter grid")
    exact = 0.5 * (1 - np.cos(np.pi * np.arange(len(nodes)) / (len(nodes) - 1)))
    if not np.allclose(nodes, exact, rtol=0, atol=2e-15) or np.any(np.diff(nodes) <= 0):
        raise ValueError("expected increasing Chebyshev--Lobatto parameter nodes")
    if (centers.ndim != 1 or len(centers) < 2 or np.any(np.diff(centers) <= 0)
            or slopes.shape != centers.shape or np.any(slopes <= 0)):
        raise ValueError("invalid radial tanh features")
    width = len(centers) + 2
    if (weights.ndim != 2 or weights.shape[0] != len(nodes)
            or weights.shape[1] % width or weights.shape[1] // width < 2):
        raise ValueError("invalid even-multipole readout layout")
    if factor.shape != () or float(factor) not in (0.0, 1.0):
        raise ValueError("invalid spin normalization convention")
    t = nodes * TAU_MAX
    spin2 = t * (2 - t)
    focals = weights[:, 0] * (spin2 if factor else 1.0)
    if not np.all(1 + focals > 0) or (float(factor) == 0 and np.any(weights[0] != 0)):
        raise ValueError("invalid isolated puncture-end masses or Schwarzschild limit")
    return Kernel(*(jnp.asarray(values[k]) for k in Kernel._fields))


def load(path):
    """Read an equation-trained radial tanh table, returning kernel, metadata and original hash."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != {"metadata_json", "nodes", "weights"}:
            raise ValueError("unexpected isolated spin checkpoint arrays")
        raw = f["metadata_json"]
        if raw.dtype != np.uint8 or raw.ndim != 1:
            raise ValueError("invalid isolated spin metadata")
        meta = json.loads(raw.tobytes())
        if (meta.get("format") != FORMAT or meta.get("radial_units") != "bare_mass"
                or meta.get("chi") != "S/target_ADM_mass^2"
                or meta.get("schema_version", 1) != 1):
            raise ValueError("incompatible isolated spin convention")
        spec = meta["spec"]
        count, degree = spec["count"], spec["lmax"]
        if (spec["envelope"] != "hypot" or spec["hidden"] != "tanh"
                or type(count) is not int or count < 2 or type(degree) is not int
                or degree < 2 or degree % 2 or type(spec.get("factor_spin", False)) is not bool):
            raise ValueError("expected the regular Kelvin-invariant radial tanh decoder")
        if f["weights"].ndim != 2 or f["weights"].shape[1] != (degree // 2 + 1) * (count + 2):
            raise ValueError("declared isolated spin angular bandwidth disagrees with the weights")
        kernel = unpack(dict(
            nodes=f["nodes"], weights=f["weights"],
            centers=np.linspace(spec["start"], spec["stop"], count, dtype=np.float64),
            slopes=np.full(count, spec["slope"], dtype=np.float64),
            spin_factor=np.asarray(float(spec.get("factor_spin", False)), dtype=np.float64),
        ))
    return kernel, meta, checkpoint.sha256(path)


def spin_coordinate(chi):
    """Compact spin-squared coordinate with a cancellation-free zero-spin limit."""
    return chi**2 / ((1 + jnp.sqrt((1 - chi) * (1 + chi))) * TAU_MAX)


@jax.jit
def interpolate_spin_table(nodes, values, chi):
    """Barycentric interpolation in the compact spin coordinate, including at a node."""
    tau = spin_coordinate(chi)
    diff = tau[..., None] - nodes
    count = len(nodes)
    signs = (-1.0) ** jnp.arange(count)
    signs = signs.at[0].set(0.5).at[-1].set(0.5 * (-1.0) ** (count - 1))
    idx = jnp.argmin(jnp.abs(diff), axis=-1, keepdims=True)
    near = jnp.arange(count) == idx
    closest = jnp.take_along_axis(diff, idx, axis=-1)
    # Remove the nearest-node pole algebraically. This preserves the branch derivative at that node.
    scaled = signs * jnp.where(near, 1.0, closest / jnp.where(near, 1.0, diff))
    return (scaled / scaled.sum(axis=-1, keepdims=True)) @ values


@jax.jit
def spin_weights(kernel, chi):
    """Contract one or more aligned spin inputs, including derivatives at interpolation nodes."""
    readout = interpolate_spin_table(kernel.nodes, kernel.weights, chi)
    return readout * jnp.where(kernel.spin_factor == 1, chi[..., None] ** 2, 1.0)


@jax.jit
def signed_mass_deficit(chi, nodes, focal_coefficients):
    """Signed square root of the normalized isolated bare-mass deficit, smooth at zero."""
    coeff = interpolate_spin_table(nodes, focal_coefficients, chi)
    umax = MAX_SPIN**2 * interpolate_spin_table(nodes, focal_coefficients, jnp.asarray(MAX_SPIN))
    mapped = chi * jnp.sqrt(coeff / ((1 + chi**2 * coeff) * (umax / (1 + umax))))
    # Correct endpoint rounding without changing the derivative of the analytic expression.
    endpoint_error = jnp.where(jnp.abs(chi) == MAX_SPIN, chi / MAX_SPIN - mapped, 0.)
    return mapped + jax.lax.stop_gradient(endpoint_error)


def radial_columns(radii, ell, centers, slopes, *, xp):
    """Physical field, radial derivative and spherical-Laplacian columns in unit bare-mass coordinates."""
    a = HALF_BARE
    r = xp.atleast_1d(radii)[:, None]
    hypot = xp.hypot(r, a)
    z = 4 * a * r / (r + a)**2
    dz = 4 * a * (a - r) / (r + a)**3
    ddz = 8 * a * (r - 2 * a) / (r + a)**4
    tanh = xp.tanh((z - centers) * slopes)
    dh = (1 - tanh**2) * slopes
    h = xp.concatenate((xp.ones_like(r), tanh), axis=1)
    first = xp.concatenate((xp.zeros_like(r), dh), axis=1)
    second = xp.concatenate((xp.zeros_like(r), -2 * tanh * dh * slopes), axis=1)
    k = 2 if ell == 0 else 1
    f = xp.concatenate((xp.ones_like(r), z**k * h), axis=1)
    df = xp.concatenate((xp.zeros_like(r), k * z**(k-1) * h + z**k * first), axis=1)
    ddf = xp.concatenate((xp.zeros_like(r), (2 * h if k == 2 else 0.0)
                          + 2 * k * z**(k-1) * first + z**k * second), axis=1)
    g = (a / hypot)**(ell + 1) * (r / hypot)**ell
    safe = xp.where(r > 0, r, 1.0)
    grad = g * ((ell / safe - (2 * ell + 1) * r / hypot**2) * f + dz * df)
    lap = g * (-(2 * ell + 1) * (2 * ell + 3) * (a / hypot**2)**2 * f
               + dz**2 * ddf + (ddz + 2 * ((ell + 1) / safe - (2 * ell + 1) * r / hypot**2) * dz) * df)
    # At r=0 the monopole's r² Taylor coefficient supplies its Cartesian Laplacian.
    origin = xp.concatenate((-3 * xp.ones_like(r), 96 * h), axis=1) / a**2 if ell == 0 else 0.0
    return g * f, grad, xp.where(r == 0, origin, lap)


@jax.jit
def radial_jets(radii, weights, centers, slopes):
    """Return arrays indexed by radius and even harmonic for the field, derivative and Laplacian."""
    readouts = weights.reshape(-1, len(centers) + 2)
    parts = []
    for i, w in enumerate(readouts):
        columns = radial_columns(radii, 2 * i, centers, slopes, xp=jnp)
        parts.append(tuple(x @ w for x in columns))
    return tuple(jnp.stack(col, axis=1) for col in zip(*parts, strict=True))


class BinaryWeights(NamedTuple):
    readouts: jax.Array
    background: jax.Array
    radial_scale: jax.Array
    centers: jax.Array
    slopes: jax.Array


@partial(jax.jit, static_argnames=("rings",))
def cartesian_meridian(weights, distances, rho, phi, *, rings):
    """Evaluate both pure-spin components around solver y, using stable distances to the two z foci."""
    shape = (len(rho), len(phi)) if rings else (len(rho),)
    u, laplacian = jnp.zeros(shape), jnp.zeros(shape)
    for i in (0, 1):
        r = distances[:, i]
        transverse = rho / jnp.where(r > 0, r, 1.0)
        mu = transverse[:, None] * jnp.sin(phi)[None, :] if rings else transverse * jnp.sin(phi)
        val, _, lap = radial_jets(r * weights.radial_scale[i], weights.readouts[i], weights.centers, weights.slopes)
        modes = [jnp.ones_like(mu), mu]
        for ell in range(1, 2 * (val.shape[1] - 1)):
            modes.append(((2 * ell + 1) * mu * modes[-1] - ell * modes[-2]) / (ell + 1))
        even = jnp.stack(modes[::2], axis=-1)
        u += weights.background[i] * jnp.sum((val[:, None, :] if rings else val) * even, axis=-1)
        laplacian += weights.background[i] * weights.radial_scale[i]**2 * jnp.sum(
            (lap[:, None, :] if rings else lap) * even, axis=-1)
    return u, laplacian


@partial(jax.jit, static_argnames=("geometry", "rings"))
def _native(weights, separation, geometry, x, t, phi, *, rings):
    dist, _, rho = pn_core._radii(x, t, separation, geometry)
    return cartesian_meridian(weights, dist, rho, phi, rings=rings)


@partial(jax.jit, static_argnames=("geometry",))
def _robin(weights, separation, geometry, x, t, phi):
    _, z, rho = pn_core._radii(x, t, separation, geometry)
    centers = jnp.array([separation / 2, -separation / 2])
    def scaled(s):
        dist = jnp.hypot(s * rho[:, None], s * z[:, None] - centers)
        return cartesian_meridian(weights, dist, s * rho, phi, rings=True)[0]
    u, du = jax.jvp(scaled, (jnp.asarray(1.),), (jnp.asarray(1.),))
    return (1 + jnp.hypot(rho, z)[:, None]) * (u + du)


@dataclass(frozen=True)
class Prefix:
    pack: BinaryWeights
    separation: float
    geo: object

    def rings(self, x, t, phi):
        return _native(self.pack, self.separation, self.geo, x, t, phi, rings=True)[0]

    def point(self, x, t, phi):
        return _native(self.pack, self.separation, self.geo, x, t, phi, rings=False)[0]

    def focus(self):
        return self.point(*jnp.asarray(pn_model.FOCI).T)

    def grid_state(self, grid):
        p, b, phi = grid["pde"], grid["rob"], grid["xx2_1d"]
        x, t = p["xx0"], p["xx1"]
        u, lap = _native(self.pack, self.separation, self.geo, x, t, phi, rings=True)
        jac = coordinates.volume_element_from_xx(x, t, self.geo, xp=jnp)
        return u, jac[:, None] * lap, _robin(self.pack, self.separation, self.geo, b["xx0"], b["xx1"], phi)


@partial(jax.jit, static_argnames=("background",))
def binary_weights(kernel, q, separation, heavy_light_spins, *, background="companion"):
    """Prepare the two spatial readouts on device for one already-validated aligned binary."""
    targets = pn_model.target_masses(q)
    w = spin_weights(kernel, heavy_light_spins)
    bare_fraction = 1 / (1 + w[:, 0])
    if background == "companion":
        baseline = pn_model.bare_masses(targets, jnp.zeros(2), separation)
        constant = 1 + baseline[::-1] / (2 * separation)
    elif background == "unit":
        constant = jnp.ones(2)
    else:
        raise ValueError("unknown companion background for the binary spin kernel")
    return BinaryWeights(w, constant, constant**2 / (targets * bare_fraction), kernel.centers, kernel.slopes)


def prepare(cfg, kernel, inputs, *, background="companion"):
    """Prepare the heavy/light branches without loading PN momenta or reference fields."""
    row = pn_model.validate_query(cfg, inputs)
    if any(row[i] != 0 for i in (2, 3, 5, 6)) or max(abs(row[4]), abs(row[7])) > MAX_SPIN:
        raise ValueError("isolated kernel requires aligned dimensionless spins within [-0.9, 0.9]")
    weights = binary_weights(kernel, row[0], row[1], jnp.asarray(row[[7, 4]]), background=background)
    return Prefix(weights, float(row[1]), pn_model.geometry_for_input(cfg, row))
