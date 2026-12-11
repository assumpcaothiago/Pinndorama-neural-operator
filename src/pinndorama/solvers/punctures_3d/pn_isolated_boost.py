"""First-order momentum response of an isolated Bowen–York spinning puncture.

The trunk multiplies the local unit-bare P×S direction by an even-spin
response learned from the linearized Hamiltonian. It uses the full radial
half-line because a boosted puncture loses the pure-spin inversion symmetry.
"""
from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import checkpoint, config, coordinates, pn_inputs, pn_isolated_spin, pn_model

FORMAT = "isolated_bowen_york_linear_momentum_v1"
CONVENTIONS = dict(radial_units="bare_mass", radius_map="r/(r+1/2)", spin="S/target_ADM_mass^2",
                   response="unit_bare_P_cross_S", angular="odd_degree_legendre_derivative_about_spin")


class Kernel(NamedTuple):
    nodes: jax.Array
    weights: jax.Array
    centers: jax.Array
    slopes: jax.Array


def pack(kernel):
    """Copy the standalone float64 parameter arrays for embedding in another checkpoint."""
    return {k: np.asarray(v).copy() for k, v in kernel._asdict().items()}


def unpack(arrays):
    """Validate the packed nodes, radial bank and odd-degree readouts."""
    config.enable_jax_x64()
    if set(arrays) != set(Kernel._fields):
        raise ValueError("unexpected isolated boost arrays")
    values = [np.asarray(arrays[k]) for k in Kernel._fields]
    if any(x.dtype != np.float64 or not np.isfinite(x).all() for x in values):
        raise ValueError("isolated boost arrays must be finite float64")
    nodes, weights, centers, slopes = values
    if nodes.ndim != 1 or len(nodes) < 2:
        raise ValueError("invalid isolated boost spin nodes")
    expected = 0.5 * (1 - np.cos(np.pi * np.arange(len(nodes)) / (len(nodes) - 1)))
    if not np.allclose(nodes, expected, rtol=0, atol=2e-15) or np.any(np.diff(nodes) <= 0):
        raise ValueError("expected Chebyshev–Lobatto spin nodes")
    if (centers.ndim != 1 or len(centers) < 2 or np.any(np.diff(centers) <= 0)
            or slopes.shape != centers.shape or np.any(slopes <= 0)):
        raise ValueError("invalid boost radial tanh bank")
    if (weights.ndim != 3 or weights.shape[0] != len(nodes) or weights.shape[1] < 1
            or weights.shape[2] != 2 + len(centers)):
        raise ValueError("invalid odd multipole readout layout")
    return Kernel(*(jnp.asarray(v) for v in values))


def load(path):
    """Return the response kernel, its pure-spin source provenance, and the file SHA-256."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != {"metadata_json", *Kernel._fields}:
            raise ValueError("unexpected isolated boost checkpoint layout")
        raw = f["metadata_json"]
        if raw.dtype != np.uint8 or raw.ndim != 1:
            raise ValueError("invalid isolated boost metadata")
        info = json.loads(raw.tobytes())
        if (info.get("format") != FORMAT or info.get("schema_version") != 1
                or info.get("conventions") != CONVENTIONS):
            raise ValueError("incompatible isolated boost checkpoint")
        for k in ("config_sha256", "isolated_sha256"):
            digest = info.get(k)
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
                raise ValueError(f"invalid isolated boost provenance {k}")
        kernel = unpack({k: f[k] for k in Kernel._fields})
    return kernel, info, checkpoint.sha256(path)


@jax.jit
def response_weights(kernel, chi):
    """Evaluate the even-spin branch. Signed angular momenta enter the binary embedding."""
    diff = pn_isolated_spin.spin_coordinate(chi)[..., None] - kernel.nodes
    idx = jnp.argmin(jnp.abs(diff), axis=-1, keepdims=True)
    near = jnp.arange(len(kernel.nodes)) == idx
    # Cancel the nearest pole to retain the derivative at an interpolation node.
    distance = jnp.take_along_axis(diff, idx, axis=-1)
    signs = (-1.0) ** jnp.arange(len(kernel.nodes))
    signs = signs.at[0].multiply(0.5).at[-1].multiply(0.5)
    bary = signs * jnp.where(near, 1.0, distance / jnp.where(near, 1.0, diff))
    return jnp.einsum('...n,nlh->...lh', bary / bary.sum(axis=-1, keepdims=True), kernel.weights)


def radial_columns(s, ell, centers, slopes, *, xp):
    """Values and r²Δ of a degree-ell multipole at s=r/(r+1/2), including both radial limits."""
    s = s[:, None]
    one = xp.ones_like(s)
    tanh = xp.tanh((s - centers) * slopes)
    dt = slopes * (1 - tanh**2)
    ddt = -2 * slopes * tanh * dt
    h = xp.concatenate((one, tanh), axis=1)
    dh = xp.concatenate((0 * one, dt), axis=1)
    ddh = xp.concatenate((0 * one, ddt), axis=1)
    # The first column has no r^(ell+1) term at the center. The other columns start at r^(ell+2).
    v = xp.concatenate((1 + (2 * ell + 1) * s, s**2 * h), axis=1)
    d = xp.concatenate(((2 * ell + 1) * one, 2 * s * h + s**2 * dh), axis=1)
    dd = xp.concatenate((0 * one, 2 * h + 4 * s * dh + s**2 * ddh), axis=1)
    prefactor = s**ell * (1 - s)**(ell + 1)
    product = s * (1 - s)
    lap = product * (-(2 * ell + 1) * (2 * ell + 2) * v + 2 * (ell + 1) * (1 - 2 * s) * d + product * dd)
    return prefactor * v, prefactor * lap


class BinaryWeights(NamedTuple):
    readouts: jax.Array
    radial_scale: jax.Array
    amplitude_vectors: jax.Array
    centers: jax.Array
    slopes: jax.Array


@jax.jit
def binary_weights(kernel, isolated_pack, target_masses, momenta, angular_momenta, chis):
    """Prepare both response fields using heavy/light ordering and solver Cartesian P and S."""
    bare_fraction = 1 / (1 + isolated_pack.readouts[:, 0])
    unit_mass = target_masses * bare_fraction
    C = isolated_pack.background
    P = momenta / (unit_mass * C**2)[:, None]
    S = angular_momenta / unit_mass[:, None]**2
    return BinaryWeights(response_weights(kernel, chis), isolated_pack.radial_scale,
                         C[:, None] * jnp.cross(P, S), kernel.centers, kernel.slopes)


@partial(jax.jit, static_argnames=("rings",))
def meridian(pack, rho, dz, phi, *, rings):
    """Physical value and Cartesian Laplacian. dz contains the signed z offsets from both foci."""
    u, lap = 0., 0.
    for i in range(2):
        distance = jnp.hypot(rho, dz[:, i])
        safe = jnp.where(distance > 0, distance, 1.)
        r = distance * pack.radial_scale[i]
        s = r / (r + 0.5)
        cylindrical, axial = rho / safe, dz[:, i] / safe
        if rings:
            cylindrical, axial = cylindrical[:, None], axial[:, None]
        nx = cylindrical * jnp.cos(phi)
        mu = cylindrical * jnp.sin(phi)
        vector = pack.amplitude_vectors[i]
        amplitude = nx * vector[0] + mu * vector[1] + axial * vector[2]
        polys = [jnp.ones_like(mu), mu]
        ds = [jnp.zeros_like(mu), jnp.ones_like(mu)]
        for ell in range(1, 2 * pack.readouts.shape[1] - 1):
            polys.append(((2 * ell + 1) * mu * polys[-1] - ell * polys[-2]) / (ell + 1))
            ds.append((2 * ell + 1) * polys[ell] + ds[ell - 1])
        for j, readout in enumerate(pack.readouts[i]):
            ell = 2 * j + 1
            v, L = radial_columns(s, ell, pack.centers, pack.slopes, xp=jnp)
            val, linear = v @ readout, (L @ readout) / safe**2
            if rings:
                val, linear = val[:, None], linear[:, None]
            angular = amplitude * ds[ell]
            u = u + angular * val
            lap = lap + angular * linear
    return u, lap


def _meridian_coords(geo, sep, x, t):
    aa = coordinates.aa_from_xx0(x, geo, xp=jnp)
    b = sep / 2
    hyp = jnp.hypot(aa, b)
    # Avoid loss of relative accuracy in z±b near either puncture.
    base = aa**2 / (hyp + b) * jnp.cos(t)
    dz = jnp.stack((base - 2*b*jnp.sin(t/2)**2, base + 2*b*jnp.cos(t/2)**2), axis=1)
    return aa * jnp.sin(t), dz, hyp * jnp.cos(t)


@dataclass(frozen=True)
class Prefix:
    pack: BinaryWeights
    separation: float
    geometry: object

    def _values(self, x, t, p, rings):
        rho, dz, _ = _meridian_coords(self.geometry, self.separation, x, t)
        return meridian(self.pack, rho, dz, p, rings=rings)

    def rings(self, x, t, p):
        return self._values(x, t, p, True)[0]

    def point(self, x, t, p):
        return self._values(x, t, p, False)[0]

    def focus(self):
        return self.point(*jnp.asarray(pn_model.FOCI).T)

    def grid_state(self, grid):
        p, b, phi = grid['pde'], grid['rob'], grid['xx2_1d']
        x, t = p['xx0'], p['xx1']
        u, lap = self._values(x, t, phi, True)
        jac = coordinates.volume_element_from_xx(x, t, self.geometry, xp=jnp)
        rho, dz, z = _meridian_coords(self.geometry, self.separation, b['xx0'], b['xx1'])
        def scaled(scale):
            return meridian(self.pack, scale * rho, dz + (scale - 1) * z[:, None], phi, rings=True)[0]
        v, dv = jax.jvp(scaled, (jnp.asarray(1.),), (jnp.asarray(1.),))
        return u, jac[:, None] * lap, (1 + jnp.hypot(rho, z)[:, None]) * (v + dv)


def prepare(cfg, kernel, isolated_prefix, case):
    """Attach the first-order response to the supplied isolated field with actual NRPyPN momenta."""
    if not isinstance(case, pn_inputs.PNCase):
        raise ValueError("the isolated boost requires the query's PNCase with momenta")
    row = pn_model.validate_query(cfg, case.inputs)
    geometry = pn_model.geometry_for_input(cfg, row)
    # A prepared field also carries both isolated target scales through C²/(M b).
    state = isolated_prefix.pack
    targets = np.asarray(state.background**2 * (1 + state.readouts[:, 0]) / state.radial_scale)
    if (np.any(row[[2, 3, 5, 6]] != 0) or np.max(np.abs(row[[4, 7]])) > pn_isolated_spin.MAX_SPIN
            or geometry != isolated_prefix.geo or row[1] != isolated_prefix.separation
            or not np.allclose(case.targets, targets, rtol=2e-14, atol=0)):
        raise ValueError("incompatible aligned-spin isolated field geometry or input")
    params = case.source_parameters()
    def vectors(name):
        return jnp.array([[params[f'{name}{i}_{axis}'] for axis in 'xyz'] for i in (0, 1)])
    pack = binary_weights(kernel, isolated_prefix.pack, jnp.asarray(case.targets), vectors('P'), vectors('S'),
                          jnp.asarray(row[[7, 4]]))
    return Prefix(pack, row[1], geometry)
