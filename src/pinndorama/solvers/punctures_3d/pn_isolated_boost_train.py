"""Fit an isolated puncture's first momentum derivative from its differentiated Hamiltonian."""
import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import tomllib

import jax
import jax.numpy as jnp
import numpy as np
from numpy.polynomial.legendre import Legendre, leggauss, legvander

from ...reproducibility.compare import atomic_json
from . import checkpoint, config, pn_isolated_boost as boost, pn_isolated_spin as spin


@dataclass(frozen=True)
class Design:
    spin_nodes: int
    max_degree: int
    hidden_count: int
    center_start: float
    center_stop: float
    slope: float
    train_radial: int
    train_polar: int
    guard_radial: int
    guard_polar: int
    guard_offset: float
    rcond: float

    def __post_init__(self):
        sizes = (self.spin_nodes, self.hidden_count, self.train_radial, self.train_polar, self.guard_radial, self.guard_polar)
        if any(type(v) is not int or v < 2 for v in sizes):
            raise ValueError("expected positive isolated-response counts")
        if type(self.max_degree) is not int or self.max_degree < 1 or self.max_degree % 2 != 1:
            raise ValueError("boost maximum degree must be odd")
        if min(self.train_radial, self.guard_radial) < self.hidden_count + 2 or min(self.train_polar, self.guard_polar) <= self.max_degree:
            raise ValueError("boost collocation does not resolve the requested readout")
        settings = (self.center_start, self.center_stop, self.slope, self.guard_offset, self.rcond)
        if (any(type(v) not in (int, float) or not np.isfinite(v) for v in settings) or self.slope <= 0
                or self.center_start >= self.center_stop or not 0 < self.guard_offset < 1 or not 0 < self.rcond < 1):
            raise ValueError("invalid boost tanh features, guard offset or singular-value cutoff")


def load_design(path):
    with Path(path).open('rb') as stream:
        data = tomllib.load(stream)
    if data.pop('schema_version', None) != 1 or set(data) != set(Design.__dataclass_fields__):
        raise ValueError("unexpected isolated boost training design")
    return Design(**data)


def _grid(design, nr, nt, offset, centers, slopes, isolated):
    s = (np.arange(nr) + offset) / nr
    r = 0.5 * s / (1 - s)
    mu, w = leggauss(nt)
    values, lap = [], []
    for ell in range(1, design.max_degree + 1, 2):
        angular = Legendre.basis(ell).deriv()(mu)[None, :, None]
        v, linear = boost.radial_columns(s, ell, centers, slopes, xp=np)
        values.append(v[:, None, :] * angular)
        lap.append(linear[:, None, :] * angular)
    # The azimuthal m=1 factor contributes the same constant to all squared residuals.
    # The angular factor (1−mu²) and native radial Jacobian dr/ds weight the r² equation.
    row_weight = (0.5 / (1 - s)**2)[:, None] * np.sqrt(w * (1 - mu**2))[None, :]
    even_lmax = 2 * (isolated.weights.shape[1] // (len(isolated.centers) + 2) - 1)
    even_angular = legvander(mu, even_lmax)[:, ::2]
    return tuple(jnp.asarray(x) for x in (r, mu, even_angular, np.concatenate(values, axis=-1),
                                         np.concatenate(lap, axis=-1), row_weight))


@jax.jit
def _linear_system(isolated, chi, grid):
    r, mu, even_angular, columns, lap, weight = grid
    background_weights = spin.spin_weights(isolated, chi)
    amplitudes, _, _ = spin.radial_jets(r, background_weights, isolated.centers, isolated.slopes)
    psi = 1 + 0.5 / r[:, None] + amplitudes @ even_angular.T
    spin_bare = chi * (1 + background_weights[0])**2
    # Unit spin–momentum cross product is factored out of the right-hand side.
    # The corresponding first-order self-field at the focus vanishes by odd parity.
    potential = -7 * 2.25 * spin_bare**2 * (1 - mu[None, :]**2) / (r[:, None]**4 * psi**8)
    cross = 2.25 / (r[:, None]**3 * psi**7)
    operator = (lap + potential[:, :, None] * columns) * weight[:, :, None]
    return operator.reshape(-1, columns.shape[-1]), -(cross * weight).ravel()


@jax.jit
def _fit(isolated, chi, grid, cutoff):
    a, rhs = _linear_system(isolated, chi, grid)
    scale = jnp.linalg.norm(a, axis=0)
    q, r = jnp.linalg.qr(a / scale, mode='reduced')
    u, singular, vt = jnp.linalg.svd(r, full_matrices=False)
    keep = singular > cutoff * singular[0]
    scaled = jnp.where(keep, (u.T @ (q.T @ rhs)) / jnp.where(keep, singular, 1.), 0.)
    readout = (vt.T @ scaled) / scale
    return readout, jnp.sum(keep), jnp.linalg.norm(a @ readout - rhs) / jnp.linalg.norm(rhs)


@jax.jit
def _ratio(isolated, chi, grid, w):
    a, rhs = _linear_system(isolated, chi, grid)
    return jnp.linalg.norm(a @ w.ravel() - rhs) / jnp.linalg.norm(rhs)


def train(config_path, isolated_checkpoint, output_dir):
    config.enable_jax_x64()
    design = load_design(config_path)
    isolated, _, source_sha = spin.load(isolated_checkpoint)
    start = perf_counter()
    centers = np.linspace(design.center_start, design.center_stop, design.hidden_count)
    slopes = np.full(design.hidden_count, design.slope, dtype=np.float64)
    train_grid = _grid(design, design.train_radial, design.train_polar, .5, centers, slopes, isolated)
    guard = _grid(design, design.guard_radial, design.guard_polar, design.guard_offset, centers, slopes, isolated)
    nodes = .5 * (1 - np.cos(np.pi * np.arange(design.spin_nodes) / (design.spin_nodes - 1)))
    def chi_from_node(z):
        t = z * spin.TAU_MAX
        return np.sqrt(t * (2 - t))
    weights, samples = [], []
    for x in chi_from_node(nodes):
        chi = jnp.asarray(x)
        w, rank, ratio = _fit(isolated, chi, train_grid, design.rcond)
        weights.append(np.asarray(w).reshape((design.max_degree + 1) // 2, design.hidden_count + 2))
        samples.append(dict(spin=float(x), rank=int(rank), train_ratio=float(ratio),
                            guard_ratio=float(_ratio(isolated, chi, guard, w))))
    kernel = boost.unpack(dict(nodes=nodes, weights=np.stack(weights), centers=centers, slopes=slopes))
    checks = []
    for chi in chi_from_node((nodes[:-1] + nodes[1:]) / 2):
        checks.append(float(_ratio(isolated, chi, guard, boost.response_weights(kernel, chi))))
    info = dict(format=boost.FORMAT, schema_version=1, conventions=boost.CONVENTIONS,
                config_sha256=checkpoint.sha256(config_path), isolated_sha256=source_sha,
                training=samples, midpoint_guard=checks)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    dst = out / 'checkpoint_final.npz'
    sha = checkpoint._atomic_write_npz(dst, dict(metadata_json=np.frombuffer(checkpoint._json_bytes(info), np.uint8),
                                                 **boost.pack(kernel)))
    atomic_json(out / 'training.json', dict(checkpoint_sha256=sha, elapsed_seconds=perf_counter() - start, **info))
    return dst


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--isolated-checkpoint', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args(argv)
    print(train(args.config, args.isolated_checkpoint, args.output_dir))


if __name__ == '__main__':
    main()
