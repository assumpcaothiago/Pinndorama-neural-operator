"""Three-parameter aligned-spin design and shared spatial-readout projection."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np

from . import config


ACTIVE = (0, 4, 7)


@dataclass(frozen=True)
class WideBranch:
    q_range: tuple[float, float]
    light_spin_range: tuple[float, float]
    heavy_spin_range: tuple[float, float]
    separation: float
    degree: int
    design_count: int
    design_seed: int

    @property
    def bounds(self):
        return np.array([self.q_range, self.light_spin_range, self.heavy_spin_range])

    @property
    def rank(self):
        return len(powers(self.degree))


def settings(raw):
    box = []
    for name in ("q_range", "light_spin_range", "heavy_spin_range"):
        pair = np.asarray(raw[name], dtype=np.float64)
        if pair.shape != (2,) or not np.isfinite(pair).all() or pair[0] >= pair[1]:
            raise ValueError(f"{name} needs two finite increasing bounds")
        box.append(tuple(pair.tolist()))
    if box[0][0] < 1 or any(lo < -1 or hi > 1 for lo, hi in box[1:]):
        raise ValueError("aligned family requires q>=1 and signed spins in [-1,1]")
    if type(raw["design_seed"]) is not int or raw["design_seed"] < 0:
        raise ValueError("design_seed must be a nonnegative integer")
    branch = WideBranch(*box, config._positive(raw["separation"], "separation"),
                        config._positive_int(raw["branch_degree"], "branch_degree"),
                        config._positive_int(raw["design_count"], "design_count"), raw["design_seed"])
    if branch.design_count + 27 < branch.rank:
        raise ValueError("the joint design needs at least as many inputs as branch functions")
    return branch


@lru_cache(maxsize=16)
def powers(degree):
    """Graded total-degree Legendre multi-indices in (log q, light spin, heavy spin)."""
    return tuple((i, j, total - i - j) for total in range(degree + 1)
                 for i in range(total + 1) for j in range(total - i + 1))


def expand(branch, compact):
    values = np.asarray(compact, dtype=np.float64)
    if values.shape[-1:] != (3,):
        raise ValueError("aligned inputs are q, light signed spin and heavy signed spin")
    full = np.zeros((*values.shape[:-1], 8), dtype=np.float64)
    full[..., 1] = branch.separation
    full[..., ACTIVE] = values
    return full


def training_inputs(branch):
    """27 tensor anchors followed by a PCG64 Latin hypercube sampled uniformly in log q and spins."""
    count = branch.design_count
    rng = np.random.Generator(np.random.PCG64(branch.design_seed))
    ranks = np.column_stack([rng.permutation(count) for _ in range(3)])
    interior = (ranks + rng.random((count, 3))) / count
    unit = np.concatenate((list(product((0., .5, 1.), repeat=3)), interior))
    bounds = branch.bounds
    log_bounds = bounds.copy()
    log_bounds[0] = np.log(bounds[0])
    values = log_bounds[:, 0] + unit * (log_bounds[:, 1] - log_bounds[:, 0])
    values[:, 0] = np.exp(values[:, 0])
    # Preserve exact physical endpoints, including 10.0 after log -> exp.
    values = np.where(unit == 0, bounds[:, 0], np.where(unit == 1, bounds[:, 1], values))
    return expand(branch, values)


def validate_table_design(branch, rows):
    """Allow platform differences in log/exp for interior q only. The table supplies the physics."""
    expected = training_inputs(branch)
    rows = np.asarray(rows, dtype=np.float64)
    if rows.shape != expected.shape or not np.array_equal(rows[:, 1:], expected[:, 1:]):
        raise ValueError("case table parameters or ordering differ from the training design")
    q = expected[:, 0]
    interior = (q > branch.q_range[0]) & (q < branch.q_range[1])
    tolerance = np.where(interior, 4 * np.spacing(q), 0.)
    if not np.all(np.abs(rows[:, 0] - q) <= tolerance):
        raise ValueError("case table mass ratios or ordering differ from the training design")


@lru_cache(maxsize=16)
def _kernel(branch):
    bounds = branch.bounds
    bounds[0] = np.log(bounds[0])
    indices = np.asarray(powers(branch.degree)).T

    @jax.jit
    def evaluate(inputs):
        compact = inputs[..., jnp.array(ACTIVE)]
        x = compact.at[..., 0].set(jnp.log(compact[..., 0]))
        x = 2*(x - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0]) - 1
        polys = [jnp.ones_like(x), x]
        for k in range(2, branch.degree + 1):
            polys.append(((2*k-1)*x*polys[-1] - (k-1)*polys[-2]) / k)
        values = jnp.stack(polys, axis=-1)
        physical = ((inputs[..., 1] == branch.separation)
                    & jnp.all(inputs[..., jnp.array([2, 3, 5, 6])] == 0, axis=-1)
                    & jnp.all((compact >= branch.bounds[:, 0]) & (compact <= branch.bounds[:, 1]), axis=-1))
        basis = values[..., 0, indices[0]] * values[..., 1, indices[1]] * values[..., 2, indices[2]]
        return jnp.where(physical[..., None], basis, jnp.nan)
    return evaluate


def branch_values(branch, values):
    return _kernel(branch)(values)


def project(branch, physical_readouts, design=None):
    """Fit each spatial coefficient using the same overdetermined physical design."""
    config.enable_jax_x64()
    if design is None:
        design = branch_values(branch, jnp.asarray(training_inputs(branch)))
    head, _, rank, _ = jnp.linalg.lstsq(design, jnp.asarray(physical_readouts), rcond=None)
    if int(rank) != branch.rank or not np.isfinite(np.asarray(head)).all():
        raise ValueError("nonfinite or rank-deficient aligned readout projection")
    return np.asarray(head)
