"""Train the auxiliary axisymmetric Bowen--York isolated-spin readout against its equation."""
import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import tomllib

import jax
import jax.numpy as jnp
import numpy as np

from ...reproducibility.compare import atomic_json
from . import checkpoint, config, pn_isolated_spin as spin


@dataclass(frozen=True)
class Design:
    count: int
    max_degree: int
    slope: float
    center_start: float
    center_stop: float
    spin_nodes: int
    radial_count: int
    polar_count: int
    outer_radius: float
    sinh_width: float
    max_iterations: int

    def __post_init__(self):
        counts = (self.count, self.max_degree, self.spin_nodes, self.radial_count, self.polar_count, self.max_iterations)
        if any(type(n) is not int or n < 2 for n in counts) or self.max_degree % 2:
            raise ValueError("expected positive counts and an even maximum angular degree")
        sizes = (self.slope, self.center_start, self.center_stop, self.outer_radius, self.sinh_width)
        if any(type(v) not in (int, float) or not np.isfinite(v) for v in sizes):
            raise ValueError("isolated kernel settings must be finite")
        if min(self.slope, self.outer_radius, self.sinh_width) <= 0 or self.center_start >= self.center_stop:
            raise ValueError("invalid isolated kernel widths or radial domain")
        if self.polar_count <= self.max_degree or self.radial_count < self.count + 2:
            raise ValueError("angular and radial grids must resolve the requested features")


def load_design(path):
    with Path(path).open("rb") as f:
        doc = tomllib.load(f)
    if doc.pop("schema_version", None) != 1 or set(doc) != set(Design.__dataclass_fields__):
        raise ValueError("unexpected isolated training design")
    return Design(**doc)


def _grid(design, nr, nt, offset, radius):
    s = (np.arange(nr) + offset) / nr
    theta = np.pi * (np.arange(nt) + offset) / nt
    mu = np.cos(theta)
    sh = np.sinh(1 / design.sinh_width)
    r = radius * np.sinh(s / design.sinh_width) / sh
    dr = radius * np.cosh(s / design.sinh_width) / (design.sinh_width * sh)
    centers = np.linspace(design.center_start, design.center_stop, design.count)
    slopes = np.full(design.count, design.slope, dtype=np.float64)
    angular = np.polynomial.legendre.legvander(mu, design.max_degree)
    values, lap, robin = [], [], []
    for ell in range(0, design.max_degree + 1, 2):
        v, _, linear = spin.radial_columns(r, ell, centers, slopes, xp=np)
        vo, dv, _ = spin.radial_columns(np.array([radius]), ell, centers, slopes, xp=np)
        p = angular[:, ell, None]
        values.append((v[:, None, :] * p).reshape(nr * nt, -1))
        lap.append((linear[:, None, :] * p).reshape(nr * nt, -1))
        robin.append((1 + radius) * p * (vo + radius * dv))
    # The native spherical Jacobian is r² dr/ds sin(theta). Each row includes its cell normalization.
    weight = (r**2 * dr)[:, None] * np.sin(theta) / np.sqrt(nr * nt)
    source = 2.25 * (1 - mu**2)[None, :] / r[:, None]**6
    return tuple(jnp.asarray(x) for x in (
        np.column_stack(values), np.column_stack(lap) * weight.ravel()[:, None],
        np.column_stack(robin) / np.sqrt(nt), np.repeat(1 + spin.HALF_BARE / r, nt), (source * weight).ravel(),
    ))


def _residual(w, chi2, data):
    value, lap, robin, background, force = data
    psi = background + value @ w
    # Unit bare mass implies puncture-end ADM mass 1+w[0], hence S²=χ²(1+w[0])⁴.
    source = chi2 * (1 + w[0])**4 * force * psi**-7
    return jnp.where(jnp.all(psi > 0) & (1 + w[0] > 0), jnp.concatenate((lap @ w + source, robin @ w)), jnp.inf)


@jax.jit
def _merit(w, chi2, data):
    return jnp.linalg.norm(_residual(w, chi2, data))


@jax.jit
def _directions(w, chi2, data):
    value, lap, robin, background, force = data
    psi = background + value @ w
    source = chi2 * (1 + w[0])**4 * force * psi**-7
    jac = (lap + (-7 * source / psi)[:, None] * value).at[:, 0].add(4 * source / (1 + w[0]))
    jac = jnp.vstack((jac, robin))
    scale = jnp.maximum(jnp.linalg.norm(jac, axis=0), 1e-15)
    q, r = jnp.linalg.qr(jac / scale, mode="reduced")
    u, s, vt = jnp.linalg.svd(r, full_matrices=False)
    rhs = u.T @ (q.T @ _residual(w, chi2, data))
    damping = jnp.array([1e-11, 1e-8, 1e-5, 1e-3, 0.05]) * s[0]
    steps = vt.T @ ((s * rhs)[:, None] / (s[:, None]**2 + damping**2))
    return -(steps / scale[:, None]).T


def _weak_limit(data):
    _, lap, robin, bg, f = map(np.asarray, data)
    a = np.vstack((lap, robin))
    rhs = np.r_[f / bg**7, np.zeros(len(robin))]
    scale = np.linalg.norm(a, axis=0)
    if np.any(scale == 0):
        raise ValueError("zero radial column in the isolated training design")
    return np.linalg.lstsq(a / scale, -rhs, rcond=5e-14)[0] / scale


def _fit_one(w, chi2, train, guard, max_iterations):
    def norms(x):
        return np.array([float(_merit(x, chi2, d)) for d in (train, guard)])
    start = norms(np.zeros_like(w))
    old = norms(w)
    accepted = 0
    for _ in range(max_iterations):
        best, best_norms = w, old
        for direction in np.asarray(_directions(w, chi2, train)):
            for h in (1.0, 0.5, 0.25, 0.125, 0.0625):
                trial = w + h * direction
                metric = norms(trial)
                if np.all(metric < old):
                    if np.linalg.norm(metric) < np.linalg.norm(best_norms):
                        best, best_norms = trial, metric
                    break
        if best is w:
            break
        improvement = np.linalg.norm(old - best_norms) / max(1.e-30, np.linalg.norm(old))
        w, old = best, best_norms
        accepted += 1
        if improvement < 1.e-12:
            break
    return w, dict(chi=float(np.sqrt(chi2)), bare_fraction=float(1 / (1 + w[0])),
                   relative_norms=(old / np.maximum(start, 1.e-30)).tolist(), steps=accepted)


def train(config_path, output_dir):
    """Fit normalized spin readouts, with no binary parameters, numerical fields or reference data."""
    config.enable_jax_x64()
    design = load_design(config_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    nr, nt, radius = design.radial_count, design.polar_count, design.outer_radius
    train_grid = _grid(design, nr, nt, 0.5, radius)
    guard = _grid(design, round(1.16 * nr), round(1.21 * nt), 0.37, radius)
    confirm = _grid(design, round(1.85 * nr), round(1.70 * nt), 0.67, 1.3 * radius)
    nodes = (1 - np.cos(np.pi * np.arange(design.spin_nodes) / (design.spin_nodes - 1))) / 2
    t = nodes * spin.TAU_MAX
    spins_squared = t * (2 - t)
    w = np.zeros(train_grid[0].shape[1], dtype=np.float64)
    weights, records = [], []
    for i, chi2 in enumerate(spins_squared):
        w, info = _fit_one(w, chi2, train_grid, guard, design.max_iterations)
        weights.append(w / chi2 if i else _weak_limit(train_grid))
        records.append(info)
    weights = np.stack(weights)
    kernel = spin.unpack(dict(
        nodes=nodes, weights=weights, centers=np.linspace(design.center_start, design.center_stop, design.count),
        slopes=np.full(design.count, design.slope, dtype=np.float64), spin_factor=np.array(1.0),
    ))
    hold = (t[1:] + t[:-1]) / 2
    ratios = []
    for chi2 in hold * (2 - hold):
        v = spin.spin_weights(kernel, jnp.asarray(np.sqrt(chi2)))
        ratios.append(float(_merit(v, chi2, confirm) / _merit(np.zeros_like(w), chi2, confirm)))
    metadata = dict(format=spin.FORMAT, schema_version=1, radial_units="bare_mass", chi="S/target_ADM_mass^2",
                    spec=dict(envelope="hypot", hidden="tanh", count=design.count, lmax=design.max_degree,
                              slope=design.slope, start=design.center_start, stop=design.center_stop, factor_spin=True),
                    config_sha256=checkpoint.sha256(config_path), train_grid=[nr, nt], outer_radius=radius,
                    physics_nodes=records, heldout_midpoint_max_eq_ratio=max(ratios))
    dst = out / "checkpoint_final.npz"
    digest = checkpoint._atomic_write_npz(dst, dict(nodes=nodes, weights=weights,
                                          metadata_json=np.frombuffer(checkpoint._json_bytes(metadata), np.uint8)))
    atomic_json(out / "training.json", dict(checkpoint_sha256=digest, elapsed_seconds=perf_counter()-started,
                                           midpoint_equation_ratios=ratios, **metadata))
    return dst


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    print(train(args.config, args.output_dir))


if __name__ == "__main__":
    main()
