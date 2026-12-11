"""C06's trainable even-tanh radial trunk and real angular tensor on three balls.

Each mode has C06's exact low-/high-polar radial support and ordering. Solid
Chebyshev numerators and complex Cartesian powers regularize the spherical
basis at each chart center. All azimuths are measured about the same z-axis.
"""

from __future__ import annotations

import math
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from ..punctures_3d import model as c06_model
from ..punctures_3d.multistage import init_stage_trunk
from . import config, jax_operator


def init_trunk(
    seed, rank, *, n_core, n_outer, m_max, k_full, k_max, core_max, omega, zero_head
):
    """Initialize C06's overlap trunk separately per patch, followed by its learned rank readout."""
    spec = dict(
        arch="azimuthal_fourier_rf_tanh",
        radial_basis="overlap",
        n_core=n_core,
        n_outer=n_outer,
        m_phi_max=m_max,
        k_full=k_full,
        k_max=k_max,
        core_max=core_max,
        omega=omega,
    )
    layout = c06_model.azimuthal_mode_layout(spec)
    seeds = np.random.SeedSequence(seed).generate_state(4)
    theta = np.stack([init_stage_trunk(spec, int(s)) for s in seeds[:3]])
    w, b = np.split(theta, 2, axis=1)
    params = {"c06_w": jnp.asarray(w), "c06_b": jnp.asarray(b)}
    rng = np.random.default_rng(seeds[3])
    for m, trig, kf, km, nrf, nrc in layout:
        for part, nk, nr in (("low", kf + 1, nrf), ("high", km - kf, nrc)):
            if nk:
                shape = (3, nk, nr, rank)
                matrix = (
                    np.zeros(shape)
                    if zero_head
                    else rng.normal(size=shape) / math.sqrt(nr * (km + 1))
                )
                params[f"c06_m{m}_{trig}_{part}"] = jnp.asarray(matrix)
    return params


def modes(params):
    """Ascending nonnegative azimuthal frequencies encoded in this checkpoint."""
    return tuple(
        range(sum(k.startswith("c06_m") and k.endswith("_cos_low") for k in params))
    )


def _channels(params):
    for m in modes(params):
        yield m, "cos"
        if m:
            yield m, "sin"


def _parts(params, m, trig):
    prefix = f"c06_m{m}_{trig}"
    yield prefix + "_low"
    high = prefix + "_high"
    if high in params:
        yield high


def _branch_for_physics(params, physics):
    from . import jax_model

    return jax_model._branch(params, jax_model._physical_input(physics))


def effective_coefficients(params, physics):
    """Each learned fixed-case readout has shape [3*Fm], chart-major, radial index fastest."""
    branch = _branch_for_physics(params, physics)
    branch = branch / math.sqrt(branch.shape[-1])
    result = {}
    for m, trig in _channels(params):
        blocks = []
        for key in _parts(params, m, trig):
            coeff = jnp.einsum("pijr,pr->pij", params[key], branch)
            blocks.append(coeff.reshape(3, -1))
        result[m, trig] = jnp.concatenate(blocks, axis=1).reshape(-1)
    return result


def add_readout(params, physics, delta_by_mode):
    """Lift desired singleton coefficient changes into the rank head with minimum norm."""
    branch = _branch_for_physics(params, physics)
    norm2 = jnp.sum(branch * branch, axis=1)
    if np.any(np.asarray(norm2) <= np.finfo(np.float64).tiny):
        raise ValueError("cannot update a C06 readout with zero branch vector")
    direction = branch * (math.sqrt(branch.shape[-1]) / norm2)[:, None]
    result = dict(params)
    for (m, trig), delta in delta_by_mode.items():
        block = jnp.asarray(delta).reshape(3, -1)
        offset = 0
        for key in _parts(params, m, trig):
            _, nk, nr, _ = params[key].shape
            change = block[:, offset : offset + nk * nr].reshape(3, nk, nr, 1)
            result[key] = params[key] + change * direction[:, None, None, :]
            offset += nk * nr
        if offset != block.shape[1]:
            raise ValueError(f"incorrect C06 readout size for {(m, trig)}")
    return result


def _radial(r2, map_widths, map_units, slopes, offsets):
    # Invert the native chart sinh map. At a center the feature is analytic
    # in r², although the factors sqrt(r²), asinh(sqrt(q)) separately are not.
    q = r2 / (map_units * map_units)
    small = q < 1.0e-12
    xx0 = map_widths * jnp.arcsinh(jnp.sqrt(jnp.where(small, 1.0, q)))
    argument = slopes * xx0[:, None]
    radial = 0.5 * (jnp.tanh(offsets + argument) + jnp.tanh(offsets - argument))
    t = jnp.tanh(offsets)
    # For t=tanh(b), even tanh(b +/- w*s) has coefficient -t*(1-t²)
    # at (w*s)² and t*(1-t²)*(2/3-t²) at (w*s)^4.
    s2 = (map_widths * map_widths * q * (1.0 - q / 3.0))[:, None]
    a2 = slopes * slopes * s2
    expansion = t + t * (1.0 - t * t) * a2 * (-1.0 + (2.0 / 3.0 - t * t) * a2)
    radial = jnp.where(small[:, None], expansion, radial)
    return jnp.column_stack((jnp.ones(3, dtype=r2.dtype), radial))


@lru_cache(maxsize=32)
def _constants(geometry, physics):
    widths = (geometry.sinhw_0, geometry.sinhw_1, geometry.sinhw_ext)
    coverage_radii = (geometry.R2_0, geometry.R2_1, geometry.AMAX)
    units = tuple(r / math.sinh(1.0 / w) for r, w in zip(coverage_radii, widths))
    return (
        (geometry.R0_0, geometry.R0_1, geometry.R0_ext),
        widths,
        units,
        (physics.zPunc, -physics.zPunc, 0.0),
    )


def _geometry_features(params, xyz, geometry, physics, k_max, m_max):
    lengths, widths, units, centers = map(jnp.asarray, _constants(geometry, physics))
    partition = jax_operator.partition_weights(xyz, geometry, physics.zPunc)
    return geometry_features(params, xyz, lengths, widths, units, centers, partition, k_max, m_max)


def geometry_features(params, xyz, lengths, widths, units, centers, partition, k_max, m_max, *, lift_lengths=None):
    """Build the smooth shared-azimuth trunk with per-binary numerical chart scales."""
    x, y, z = xyz
    dz = z - centers
    r2 = x * x + y * y + dz * dz
    inv = jax.lax.rsqrt(lengths * lengths + r2)
    radial = _radial(r2, widths, units, params["c06_w"], params["c06_b"])
    # h^k cos(k theta), h=r_local/sqrt(L²+r_local²). This homogeneous
    # polynomial recurrence lifts cos(k theta) smoothly through the chart origin.
    polar = [jnp.ones_like(inv)]
    if k_max:
        zhat = dz * inv
        h2 = r2 * inv * inv
        polar.append(zhat)
        for _ in range(2, k_max + 1):
            polar.append(2.0 * zhat * polar[-1] - h2 * polar[-2])
    real, imag = jnp.ones_like(inv), jnp.zeros_like(inv)
    azimuth = {(0, "cos"): real}
    for m in range(1, m_max + 1):
        real, imag = inv * (x * real - y * imag), inv * (x * imag + y * real)
        azimuth[m, "cos"] = real
        azimuth[m, "sin"] = imag
    reciprocal = lengths * inv
    # Retain the two-center radial gate from the preceding neural experiments.
    lift_factors = reciprocal[:2] if lift_lengths is None else lift_lengths * jax.lax.rsqrt(lift_lengths**2 + r2[:2])
    lift = jnp.mean(lift_factors) * jnp.sqrt((1 + xyz @ xyz) / (1 + centers[0]**2))
    weight = partition * lift
    return radial, jnp.stack(polar, axis=1), azimuth, reciprocal, weight


def _polar_count(params, m):
    return sum(params[key].shape[1] for key in _parts(params, m, "cos"))


def _columns(params, m, trig, features, scale):
    radial, polar, azimuth, reciprocal, coverage = features
    # An extra inverse radius for nonconstant angular factors gives a unique
    # isotropic leading 1/r tail. The shared output transform is applied later.
    base = coverage * azimuth[m, trig] * scale
    angular = base[:, None] * polar * reciprocal[:, None]
    if m == 0:
        angular = angular.at[:, 0].set(base)
    offset = 0
    blocks = []
    for key in _parts(params, m, trig):
        _, count, nr, _ = params[key].shape
        block = angular[:, offset : offset + count, None] * radial[:, None, :nr]
        blocks.append(block.reshape(3, -1))
        offset += count
    return jnp.concatenate(blocks, axis=1).reshape(-1)


def raw_field(params, coefficients, xyz, geometry, physics, scale):
    """Contract physical branch coefficients with blended C06 trunk features."""
    active_modes = modes(params)
    nk = max(_polar_count(params, m) for m in active_modes)
    features = _geometry_features(
        params, xyz, geometry, physics, nk - 1, active_modes[-1]
    )
    return sum(
        jnp.dot(c, _columns(params, m, trig, features, scale))
        for (m, trig), c in coefficients.items()
    )


@lru_cache(maxsize=64)
def make_basis_functions(geometry, physics, scale, m):
    """Batched (value, (value, Laplacian), Robin) for every column of one cosine mode.

    At (rho,0,z), these are meridian amplitudes for both real quadratures.
    Rotating the point multiplies each by cos(m*phi) or sin(m*phi). The vector
    derivatives include the 3D angular term even though samples lie on y=0.
    """
    config.enable_jax_x64()

    def raw(params, xyz):
        nk = _polar_count(params, m)
        features = _geometry_features(params, xyz, geometry, physics, nk - 1, m)
        return _columns(params, m, "cos", features, scale)

    def value(params, xyz):
        return raw(params, xyz) * jax.lax.rsqrt(1.0 + xyz @ xyz)

    def jets(params, xyz):
        # Forward differentiation scales with the three spatial directions,
        # independently of the number of learned readout columns.
        f = lambda p: raw(params, p)
        val, push = jax.linearize(f, xyz)
        directions = jnp.eye(3, dtype=xyz.dtype)
        grad = jax.vmap(push)(directions)

        def second(direction):
            first = lambda p: jax.jvp(f, (p,), (direction,))[1]
            return jax.jvp(first, (xyz,), (direction,))[1]

        trace = jnp.sum(jax.vmap(second)(directions), axis=0)
        env = jax.lax.rsqrt(1.0 + xyz @ xyz)
        return env * val, env * trace - 2.0 * env**3 * (xyz @ grad) - 3.0 * env**5 * val

    def robin(params, xyz):
        return jax_operator.robin(lambda p: raw(params, p), xyz)

    return tuple(jax.jit(jax.vmap(f, in_axes=(None, 0))) for f in (value, jets, robin))
