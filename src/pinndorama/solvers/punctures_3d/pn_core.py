"""Regular target-mass-scaled radial and quadrupolar features for aligned binaries.

For each hole the physical field channels are a/d and a³(3 y²-r_i²)/(2 d⁵),
where d² = a²+r_i² and the target ADM mass sets each width a. The regular raw
channels under the standard inverse-radius transform are these fields times
sqrt(1+r²). Analytic physical-field jets avoid outer-boundary cancellation.
The z axis separates the punctures and the orbital angular momentum is along
solver y. Either sign of the individual aligned spin has the same quadrupole axis.
"""
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
import tomllib

import jax
import jax.numpy as jnp
import numpy as np

from . import config, coordinates, pn_model


@dataclass(frozen=True)
class CoreSpec:
    widths_over_mass: tuple[float, ...]
    grid_stage: int
    max_iterations: int

    @property
    def size(self):
        return 4 * len(self.widths_over_mass)


def load_config(path):
    with Path(path).open("rb") as stream:
        raw = tomllib.load(stream)
    config._exact_keys(raw, section="aligned PN core bank", required={
        "schema_version", "axis", "multipoles", "width_min_over_target_mass",
        "width_max_over_target_mass", "width_count", "grid_stage", "max_iterations"})
    if (raw["schema_version"] != 1 or raw["axis"] != "orbital_angular_momentum_y"
            or raw["multipoles"] != [0, 2]):
        raise ValueError("expected aligned PN core monopoles and solver-y quadrupoles")
    lo, hi = raw["width_min_over_target_mass"], raw["width_max_over_target_mass"]
    if not np.isfinite([lo, hi]).all() or not 0 < lo < hi:
        raise ValueError("core widths must be positive, finite and increasing")
    for key in ("width_count", "grid_stage", "max_iterations"):
        if type(raw[key]) is not int or raw[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    return CoreSpec(tuple(np.geomspace(lo, hi, raw["width_count"])), raw["grid_stage"], raw["max_iterations"])


def _radii(x0, x1, separation, geometry):
    aa = coordinates.aa_from_xx0(jnp.atleast_1d(x0), geometry, xp=jnp)
    theta = jnp.atleast_1d(x1)
    b = separation / 2
    hyp = jnp.hypot(aa, b)
    base = aa**2 / (hyp + b)
    r_heavy = base + 2*b*jnp.sin(theta / 2)**2
    r_light = base + 2*b*jnp.cos(theta / 2)**2
    return jnp.stack((r_heavy, r_light), axis=1), hyp*jnp.cos(theta), (aa*jnp.sin(theta))**2


def _components(spec, q, separation, distances, z, rho2):
    """Meridional coefficients of 1 and cos(2φ) for (u, Δu, u+x·∇u)."""
    widths = (pn_model.target_masses(q)[:, None] * jnp.asarray(spec.widths_over_mass)).ravel()
    centers = jnp.repeat(jnp.array([separation/2, -separation/2]), len(spec.widths_over_mass))
    rr = jnp.repeat(distances, len(spec.widths_over_mass), axis=1)
    d = jnp.hypot(rr, widths)
    value = widths / d
    lap = -3*value**3 / d**2
    dz = z[:, None] - centers
    robin = value * (widths**2 - centers*dz) / d**2

    # Y₂ solid harmonic about y. Only its azimuthal mean and cosine second harmonic survive.
    h0 = .75*rho2[:, None] - .5*rr**2
    h2 = jnp.broadcast_to(-.75*rho2[:, None], rr.shape)
    factor = value**3/d**2
    q0, q2 = factor*h0, factor*h2
    lap_scale = -35 * (widths/d**2)**2
    radial = 3. - 5*(rr**2 + centers*dz)/d**2

    def channels(monopoles, quad0, quad2):
        return jnp.stack((jnp.concatenate((monopoles, quad0), axis=1),
                          jnp.concatenate((jnp.zeros_like(monopoles), quad2), axis=1)), axis=1)

    return (channels(value, q0, q2), channels(lap, lap_scale*q0, lap_scale*q2),
            channels(robin, radial*q0 - factor*centers*dz, radial*q2))


def _apply(components, weights, phi, rings):
    a = components @ weights
    harmonic = jnp.cos(2*phi)
    if rings:
        return a[:, :1] + a[:, 1:2]*harmonic[None, :]
    return a[:, 0] + a[:, 1]*harmonic


@partial(jax.jit, static_argnames=("spec", "geometry", "rings"))
def field(spec, weights, q, separation, geometry, x0, x1, phi, *, rings=False):
    """Evaluate dimensionless u with coefficients ordered radial H/L then quadrupolar H/L."""
    phi = jnp.atleast_1d(phi)
    parts = _components(spec, q, separation, *_radii(x0, x1, separation, geometry))
    return _apply(parts[0], weights, phi, rings)


def _focus_basis(spec, q, separation):
    centers = jnp.array([separation/2, -separation/2])
    distances = jnp.stack((jnp.array([0., separation]), jnp.array([separation, 0.])))
    return _components(spec, q, separation, distances, centers, jnp.zeros(2))[0][:, 0, :]


@partial(jax.jit, static_argnames=("spec",))
def focus(spec, weights, q, separation):
    return _focus_basis(spec, q, separation) @ weights


def bare(spec, weights, q, separation):
    return pn_model.bare_masses(pn_model.target_masses(q), focus(spec, weights, q, separation), separation)


@partial(jax.jit, static_argnames=("spec", "geometry"))
def _grid_columns(spec, q, separation, geometry, x0, x1, outer_x0, outer_x1):
    query_geometry = replace(geometry, bScale=separation/2)
    distances, z, rho2 = _radii(x0, x1, separation, geometry)
    val, lap, _ = _components(spec, q, separation, distances, z, rho2)
    distances_outer = _radii(outer_x0, outer_x1, separation, geometry)
    robin = _components(spec, q, separation, *distances_outer)[2]
    jac = coordinates.volume_element_from_xx(x0, x1, query_geometry, xp=jnp)
    radius = coordinates.spherical_radius_from_xx(outer_x0, outer_x1, query_geometry, xp=jnp)
    return .5/distances, val, jac[:,None,None]*lap, (1+radius[:,None,None])*robin


def grid_state(spec, weights, q, separation, geometry, grid):
    """Return (u, J Δu, (1+r)(u+r u_r)) on either the NumPy or device grid."""
    _, *columns = _grid_columns(spec, q, separation, geometry,
                                grid["pde"]["xx0"], grid["pde"]["xx1"],
                                grid["rob"]["xx0"], grid["rob"]["xx1"])
    return tuple(_apply(a, weights, grid["xx2_1d"], True) for a in columns)


@dataclass(frozen=True)
class Prefix:
    spec: CoreSpec
    weights: object
    q: float
    separation: float
    geometry: config.Geometry

    def grid_state(self, grid):
        return grid_state(self.spec, self.weights, self.q, self.separation, self.geometry, grid)

    def focus(self):
        return focus(self.spec, self.weights, self.q, self.separation)
