"""Regular target-mass-scaled radial and quadrupolar features for aligned binaries.

For each hole the physical field channels are a/d and a³(3 y²-r_i²)/(2 d⁵),
where d² = a²+r_i² and the target ADM mass sets each width a. The regular raw
channels under the standard inverse-radius transform are these fields times
sqrt(1+r²). Analytic physical-field jets avoid outer-boundary cancellation.
The z axis separates the punctures and the orbital angular momentum is along
solver y. Either sign of the individual aligned spin has the same quadrupole axis.
Schema two adds orbital-plane dipoles, the degree-four spin harmonic, and a
second set of shorter monopole and quadrupole widths.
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
    short_widths_over_mass: tuple[float, ...] = ()
    reference_target_mass_ratio: float | None = None
    sample_horizon: bool = False
    fourier_sampling: str | None = None

    @property
    def size(self):
        if self.short_widths_over_mass:
            return 10 * len(self.widths_over_mass) + 4 * len(self.short_widths_over_mass)
        return 4 * len(self.widths_over_mass)


def load_config(path):
    with Path(path).open("rb") as stream:
        raw = tomllib.load(stream)
    version = raw.get("schema_version")
    if type(version) is not int or version not in (1, 2):
        raise ValueError("expected schema 1 or 2 for the aligned PN core bank")
    required = {"schema_version", "axis", "multipoles", "width_min_over_target_mass",
                "width_max_over_target_mass", "width_count", "grid_stage", "max_iterations"}
    if version == 2:
        required.update({"short_widths_over_target_mass", "dipole_axes", "sampling", "reference_target_mass_ratio"})
    config._exact_keys(raw, section="aligned PN core bank", required=required,
                       optional={"fourier_sampling"} if version == 2 else set())
    degrees = [0, 2] if version == 1 else [0, 2, 1, 4]
    if raw["axis"] != "orbital_angular_momentum_y" or raw["multipoles"] != degrees:
        raise ValueError("unexpected core axis or multipole layout")
    extra, qref = (), None
    if version == 2:
        samplings = ("mass_scaled", "single_hole_horizon")
        if (raw["dipole_axes"] != ["x", "z"] or raw["sampling"] not in samplings
                or raw.get("fourier_sampling", raw["sampling"]) not in samplings):
            raise ValueError("expected orbital-plane x,z dipoles and an explicit puncture sampling rule")
        widths = raw["short_widths_over_target_mass"]
        if (not isinstance(widths, list) or not widths or any(type(w) not in (int, float) for w in widths)
                or not np.isfinite(widths).all() or min(widths) <= 0 or np.any(np.diff(widths) <= 0)):
            raise ValueError("short core widths must be finite, positive and strictly increasing")
        extra = tuple(float(w) for w in widths)
        qref = float(raw["reference_target_mass_ratio"])
        if not np.isfinite(qref) or qref < 1:
            raise ValueError("reference target mass ratio must be finite and >= 1")
    lo, hi = raw["width_min_over_target_mass"], raw["width_max_over_target_mass"]
    if not np.isfinite([lo, hi]).all() or not 0 < lo < hi:
        raise ValueError("core widths must be positive, finite and increasing")
    for key in ("width_count", "grid_stage", "max_iterations"):
        if type(raw[key]) is not int or raw[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    return CoreSpec(tuple(np.geomspace(lo, hi, raw["width_count"])), raw["grid_stage"],
                    raw["max_iterations"], extra, qref, raw.get("sampling") == "single_hole_horizon",
                    raw.get("fourier_sampling"))


def single_hole_horizon_radius(mass, chi):
    """Usual quasi-isotropic Kerr horizon radius, used solely as a radial sampling scale."""
    if not np.isfinite(mass) or mass <= 0 or not abs(chi) < 1:
        raise ValueError("single-hole horizon sampling requires positive finite mass and |spin| < 1")
    return .5*mass*np.sqrt((1-abs(chi))*(1+abs(chi)))


def sampling_patch(spec, patch, case, *, fourier=False):
    """Apply the configured core or Fourier quadrature to this binary."""
    if spec.reference_target_mass_ratio is None:
        return patch
    from . import global_sampling, pn_spatial_control
    scaled = pn_spatial_control.sampling_patch(patch, case, spec.reference_target_mass_ratio, "mass_scaled")
    use_horizon = spec.sample_horizon
    if fourier and spec.fourier_sampling is not None:
        use_horizon = spec.fourier_sampling == "single_hole_horizon"
    if not use_horizon:
        return scaled
    # NRPyPN inputs list the light spin first, while the positive-z chart is heavy.
    heavy, light = case.targets
    return global_sampling.HorizonSampling(
        scaled.geometry, scaled.physics, scaled.loss,
        (heavy, single_hole_horizon_radius(heavy, case.inputs[7])),
        (light, single_hole_horizon_radius(light, case.inputs[4])),
    )


def _radii(x0, x1, separation, geometry):
    aa = coordinates.aa_from_xx0(jnp.atleast_1d(x0), geometry, xp=jnp)
    theta = jnp.atleast_1d(x1)
    b = separation / 2
    hyp = jnp.hypot(aa, b)
    base = aa**2 / (hyp + b)
    r_heavy = base + 2*b*jnp.sin(theta / 2)**2
    r_light = base + 2*b*jnp.cos(theta / 2)**2
    return jnp.stack((r_heavy, r_light), axis=1), hyp*jnp.cos(theta), aa*jnp.sin(theta)


def _radial_data(scales, q, separation, distances, z):
    widths = (pn_model.target_masses(q)[:, None] * jnp.asarray(scales)).ravel()
    centers = jnp.repeat(jnp.array([separation/2, -separation/2]), len(scales))
    rr = jnp.repeat(distances, len(scales), axis=1)
    return widths, centers, rr, jnp.hypot(rr, widths), z[:, None] - centers


def _low_multipoles(radial, rho2):
    """Monopole and spin-symmetric quadrupole, expressed in 1 and cos(2φ)."""
    widths, centers, rr, d, dz = radial
    value = widths / d
    lap = -3*value**3 / d**2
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


def _four_modes(a):
    zero = jnp.zeros_like(a[:, 0])
    return jnp.stack((a[:, 0], zero, a[:, 1], zero), axis=1)


def _higher_multipoles(radial, rho):
    """Orbital-plane x,z dipoles and the solver-y degree-four solid harmonic."""
    widths, centers, rr, d, dz = radial
    r2 = rr**2
    rho = jnp.broadcast_to(rho[:, None], rr.shape)
    zero = jnp.zeros_like(rr)
    one = jnp.ones_like(rr)
    y20, y22 = .5*rho**2, -.5*rho**2
    # r⁴ P₄(y/r) = (35 y⁴ − 30 y²r² + 3 r⁴)/8.
    mean = (35*3*rho**4/8 - 30*y20*r2 + 3*r2**2)/8
    second = (-35*rho**4/2 - 30*y22*r2)/8
    fourth = 35*rho**4/64
    solids = (
        (1, (zero, rho, zero, zero), (zero, zero, zero, zero)),
        (1, (dz, zero, zero, zero), (one, zero, zero, zero)),
        (4, (mean, zero, second, fourth),
         ((-60*y20+12*r2)*dz/8, zero, -60*y22*dz/8, zero)),
    )
    fields, laps, robins = [], [], []
    for degree, solid, dsolid_dz in solids:
        # For a harmonic polynomial H_l, u = H_l a^(l+1) / d^(2l+1).
        factor = (widths/d)**(degree+1)/d**degree
        field = factor[:, None] * jnp.stack(solid, axis=1)
        radial_factor = degree+1 - (2*degree+1)*(r2+centers*dz)/d**2
        fields.append(field)
        laps.append(field * (-(2*degree+1)*(2*degree+3)*(widths/d**2)**2)[:, None])
        robins.append(radial_factor[:, None]*field
                      + (centers*factor)[:, None]*jnp.stack(dsolid_dz, axis=1))
    return tuple(jnp.concatenate(parts, axis=2) for parts in (fields, laps, robins))


def _components(spec, q, separation, distances, z, rho):
    base = _radial_data(spec.widths_over_mass, q, separation, distances, z)
    low = _low_multipoles(base, rho**2)
    if not spec.short_widths_over_mass:
        return low
    short = _radial_data(spec.short_widths_over_mass, q, separation, distances, z)
    tail = _low_multipoles(short, rho**2)
    high = _higher_multipoles(base, rho)
    return tuple(jnp.concatenate((_four_modes(a), b, _four_modes(c)), axis=2)
                 for a,b,c in zip(low, high, tail, strict=True))


def _phase(spec, phi):
    modes = (0, 1, 2, 4) if spec.short_widths_over_mass else (0, 2)
    return jnp.cos(phi[:, None]*jnp.asarray(modes))


def _apply(components, weights, phase, rings):
    amplitudes = components @ weights
    if phase.shape[1] == 2:
        if rings:
            return amplitudes[:, :1] + amplitudes[:, 1:2]*phase[None, :, 1]
        return amplitudes[:, 0] + amplitudes[:, 1]*phase[:, 1]
    if rings:
        return amplitudes @ phase.T
    return jnp.sum(amplitudes * phase, axis=-1)


@partial(jax.jit, static_argnames=("spec", "geometry", "rings"))
def field(spec, weights, q, separation, geometry, x0, x1, phi, *, rings=False):
    """Evaluate u. Each channel groups all heavy-hole widths then all light-hole widths.

    Schema 1 orders the monopole then quadrupole. Schema 2 follows these with
    x dipole, z dipole, spin degree four, short monopole and short quadrupole.
    """
    phi = jnp.atleast_1d(phi)
    parts = _components(spec, q, separation, *_radii(x0, x1, separation, geometry))
    return _apply(parts[0], weights, _phase(spec, phi), rings)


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
    distances, z, rho = _radii(x0, x1, separation, geometry)
    val, lap, _ = _components(spec, q, separation, distances, z, rho)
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
    phase = _phase(spec, grid["xx2_1d"])
    return tuple(_apply(a, weights, phase, True) for a in columns)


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
