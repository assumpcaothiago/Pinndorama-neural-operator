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
class ParameterRefinement:
    count_per_face: int
    low_spin_count: int
    low_spin_abs_max: float
    seed: int


@dataclass(frozen=True)
class WideBranch:
    q_range: tuple[float, float]
    light_spin_range: tuple[float, float]
    heavy_spin_range: tuple[float, float]
    separation: float
    degree: int
    design_count: int
    design_seed: int
    refinement: ParameterRefinement | None = None

    @property
    def bounds(self):
        return np.array([self.q_range, self.light_spin_range, self.heavy_spin_range])

    @property
    def rank(self):
        return len(powers(self.degree))

    @property
    def training_count(self):
        extra = 0 if self.refinement is None else 6*self.refinement.count_per_face + self.refinement.low_spin_count
        return 27 + self.design_count + extra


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
    refinement = None
    if "parameter_refinement" in raw:
        r = raw["parameter_refinement"]
        if not isinstance(r, dict) or set(r) != {"count_per_face", "low_spin_count", "low_spin_abs_max", "seed"}:
            raise ValueError("expected six face groups and a centered low-spin training group")
        lim = config._positive(r["low_spin_abs_max"], "low_spin_abs_max")
        if any(lo >= -lim or hi <= lim for lo, hi in box[1:]):
            raise ValueError("the low-spin interval must lie strictly inside both spin ranges")
        if type(r["seed"]) is not int or r["seed"] < 0:
            raise ValueError("parameter refinement seed must be a nonnegative integer")
        refinement = ParameterRefinement(config._positive_int(r["count_per_face"], "count_per_face"),
                                         config._positive_int(r["low_spin_count"], "low_spin_count"),
                                         lim, r["seed"])
    branch = WideBranch(*box, config._positive(raw["separation"], "separation"),
                        config._positive_int(raw["branch_degree"], "branch_degree"),
                        config._positive_int(raw["design_count"], "design_count"), raw["design_seed"], refinement)
    if branch.training_count < branch.rank:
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
    """Preserve the original anchors and Latin hypercube prefix, then append configured strata."""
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
    if branch.refinement is not None:
        values = np.vstack((values, _additional_inputs(branch)))
    return expand(branch, values)


def _additional_inputs(branch):
    spec = branch.refinement
    rng = np.random.Generator(np.random.PCG64(spec.seed))
    bounds = branch.bounds
    log_bounds = bounds.copy()
    log_bounds[0] = np.log(bounds[0])

    def latin_box(box, count):
        ranks = np.column_stack([rng.permutation(count) for _ in box])
        unit = (ranks + rng.random(ranks.shape)) / count
        return box[:, 0] + unit*(box[:, 1] - box[:, 0])

    groups = []
    for fixed in range(3):
        free = [i for i in range(3) if i != fixed]
        for bound in bounds[fixed]:
            points = np.empty((spec.count_per_face, 3))
            points[:, free] = latin_box(log_bounds[free], spec.count_per_face)
            if fixed != 0:
                points[:, 0] = np.exp(points[:, 0])
            points[:, fixed] = bound
            groups.append(points)
    weak_box = log_bounds.copy()
    weak_box[1:] = [-spec.low_spin_abs_max, spec.low_spin_abs_max]
    weak = latin_box(weak_box, spec.low_spin_count)
    weak[:, 0] = np.exp(weak[:, 0])
    return np.vstack((*groups, weak))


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
