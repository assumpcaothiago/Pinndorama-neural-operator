"""Target-ADM-mass branch–trunk operator conditioned on NRPyPN inputs.

The original eight-input branch is cardinal at its physics training nodes.
The wide aligned-spin branch projects full spatial readouts onto Legendre
features in log mass ratio and the two signed spins. The spatial features
and their order must be identical at every training node. Bare masses follow
from the predicted regular field at the two punctures.
"""
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations
import hashlib
import io
import json
from pathlib import Path
import re
import tomllib
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import checkpoint, config, coordinates, model, pn_inputs, pn_wide

if TYPE_CHECKING:
    from . import pn_core


PARAMETER_NAMES = pn_inputs.INPUT_ORDER
N_INPUTS = len(PARAMETER_NAMES)
LEARNED_STAGE_FORMAT = "pn_trained_parameter_stage"
# Pinndorama +z (heavy) first and -z (light) second. Azimuth is immaterial.
FOCI = ((0., 0., 0.), (0., np.pi, 0.))


class Prediction(NamedTuple):
    field: jax.Array
    bare_masses: jax.Array


@dataclass(frozen=True)
class PNConfig:
    path: Path
    run: config.RunConfig
    name: str
    center: tuple[float, ...]
    half_width: tuple[float, ...]
    branch_slope: float
    mixed_pairs: tuple[tuple[int, int], ...]
    nrpypn_revision: str
    table_path: Path
    wide: pn_wide.WideBranch | None = None
    core: "pn_core.CoreSpec | None" = None
    core_path: Path | None = None
    fourier_projection: str = "uniform"
    binary_prior: str | None = None

    @property
    def rank(self):
        return self.wide.rank if self.wide else 1 + 2*N_INPUTS + len(self.mixed_pairs)

    @property
    def stage_count(self):
        return len(self.run.architecture.stages) + int(self.core is not None)


def _digest(value, length):
    return isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{length}}}", value) is not None


def _pairs(raw):
    if raw == "all":
        return tuple(combinations(range(N_INPUTS), 2))
    if not isinstance(raw, list):
        raise ValueError("mixed_pairs must be 'all' or a list of axis pairs")
    result = []
    for pair in raw:
        if (not isinstance(pair, list) or len(pair) != 2 or any(type(i) is not int for i in pair)
                or not 0 <= pair[0] < pair[1] < N_INPUTS or tuple(pair) in result):
            raise ValueError("mixed_pairs requires distinct pairs with 0 <= i < j < 8")
        result.append(tuple(pair))
    return tuple(result)


def load_config(path):
    path = Path(path).expanduser().resolve()
    with path.open("rb") as stream:
        raw = tomllib.load(stream)
    common = {"schema_version", "base_config", "name", "nrpypn_revision", "pn_table"}
    wide = None
    slope, pairs = 0., ()
    core, core_path = None, None
    if raw.get("schema_version") in (7, 8):
        hybrid = raw["schema_version"] == 8
        config._exact_keys(raw, section="wide PN operator", required=common | {
            "q_range", "light_spin_range", "heavy_spin_range", "separation", "branch_degree",
            "design_count", "design_seed"} | ({"core_config"} if hybrid else set()),
            optional={"fourier_projection", "parameter_refinement", "binary_prior"} if hybrid else set())
        if "binary_prior" in raw and raw["binary_prior"] != "isolated_spin_boost_orbit":
            raise ValueError("unrecognized binary_prior in the wide PN operator configuration")
        if raw.get("fourier_projection", "uniform") not in ("uniform", "relative_total_field"):
            raise ValueError("unknown wide Fourier readout projection")
        wide = pn_wide.settings(raw)
        center = pn_wide.expand(wide, wide.bounds.mean(axis=1))
        width = np.zeros(N_INPUTS)
        width[list(pn_wide.ACTIVE)] = np.diff(wide.bounds, axis=1)[:, 0]/2
        if hybrid:
            from . import pn_core
            if not isinstance(raw["core_config"], str) or not raw["core_config"].strip():
                raise ValueError("core_config must identify the spatial profile configuration")
            core_path = (path.parent / raw["core_config"]).resolve()
            core = pn_core.load_config(core_path)
    elif raw.get("schema_version") == 6:
        config._exact_keys(raw, section="PN operator",
                           required=common | {"center", "half_width", "branch_slope"}, optional={"mixed_pairs"})
        center = np.asarray(raw["center"], dtype=np.float64)
        width = np.asarray(raw["half_width"], dtype=np.float64)
        if (center.shape != (N_INPUTS,) or width.shape != (N_INPUTS,)
                or not np.isfinite(center).all() or not np.isfinite(width).all() or np.any(width <= 0)):
            raise ValueError("center and positive half_width need eight finite entries in NRPyPN order")
        if np.any(center + width == center) or np.any(center - width == center):
            raise ValueError("PN domain endpoints coincide at float64 precision")
        if (center[0] - width[0] < 1 or center[1] - width[1] <= 0
                or any(np.linalg.norm(abs(center[s]) + width[s]) > 1 for s in (slice(2,5), slice(5,8)))):
            raise ValueError("the whole configured rectangle must have q>=1, D>0 and both spin norms<=1")
        slope, pairs = config._positive(raw["branch_slope"], "branch_slope"), _pairs(raw.get("mixed_pairs", []))
    else:
        raise ValueError("expected a schema-6, -7 or -8 target-mass operator config")
    if not isinstance(raw["name"], str) or not raw["name"].strip():
        raise ValueError("expected a named target-mass operator config")
    if not _digest(raw["nrpypn_revision"], 40):
        raise ValueError("nrpypn_revision must be a full lowercase Git SHA")
    if not isinstance(raw["pn_table"], str) or not raw["pn_table"].strip():
        raise ValueError("pn_table must identify the explicit training momentum table")
    run = config.load(path.parent / raw["base_config"])
    if (run.global_operator is None or run.global_operator.sampling != "three_patch"
            or any(s["arch"] != "azimuthal_fourier_rf_tanh" or not s["freeze_trunk"]
                   for s in run.architecture.stages)):
        raise ValueError("the PN target operator requires three-patch sampling and frozen spatial Fourier trunks")
    return PNConfig(path, run, raw["name"], tuple(center.tolist()), tuple(width.tolist()),
                    slope, pairs, raw["nrpypn_revision"], (path.parent / raw["pn_table"]).resolve(),
                    wide, core, core_path, raw.get("fourier_projection", "uniform"), raw.get("binary_prior"))


def training_inputs(cfg):
    """Center, both axis endpoints, then a (+,+) node for each chosen mixed term."""
    if cfg.wide:
        return pn_wide.training_inputs(cfg.wide)
    directions = np.zeros((cfg.rank, N_INPUTS), dtype=np.float64)
    for axis in range(N_INPUTS):
        directions[1 + 2*axis, axis] = -1
        directions[2 + 2*axis, axis] = 1
    for index, axes in enumerate(cfg.mixed_pairs, start=1 + 2*N_INPUTS):
        directions[index, list(axes)] = 1
    return np.asarray(cfg.center) + np.asarray(cfg.half_width) * directions


def load_training_table(cfg):
    if cfg.wide:
        cases, provenance = pn_inputs.load_table(cfg.table_path)
        pn_wide.validate_table_design(cfg.wide, [case.inputs for case in cases])
        return cases, provenance
    return pn_inputs.load_table(cfg.table_path, expected_inputs=training_inputs(cfg))


def authenticated_case(cfg, meta, table_path, index):
    """Bind both tables to the same NRPyPN scientific source without sharing held-out rows."""
    cases, query = pn_inputs.load_table(table_path)
    trained, training = load_training_table(cfg)
    source = meta["source_provenance"]
    if (checkpoint.sha256(cfg.table_path) != source["pn_table_sha256"]
            or training["nrpypn_revision"] != cfg.nrpypn_revision
            or query["nrpypn_revision"] != cfg.nrpypn_revision
            or query != training):
        raise ValueError("momentum tables and checkpoint must identify the same pinned NRPyPN source")
    if not 0 <= index < len(cases):
        raise ValueError("case-index is zero-based and must identify a row of the PN table")
    case = cases[index]
    validate_query(cfg, case.inputs)
    anchor = next((node for node in trained if node.inputs == case.inputs), None)
    if anchor is not None and anchor != case:
        raise ValueError("evaluation and training momentum tables disagree at a shared parameter node")
    return case, anchor is not None


def validate_query(cfg, inputs):
    """Validate one public forward query and its physical training domain."""
    if cfg.wide and np.shape(inputs) == (3,):
        inputs = pn_wide.expand(cfg.wide, inputs)
    values = np.asarray(pn_inputs.validate_inputs(inputs), dtype=np.float64)
    if cfg.wide:
        compact = values[list(pn_wide.ACTIVE)]
        if (np.any(compact < cfg.wide.bounds[:, 0]) or np.any(compact > cfg.wide.bounds[:, 1])
                or not np.array_equal(values, pn_wide.expand(cfg.wide, compact))):
            raise ValueError("NRPyPN input outside the aligned family's domain or fixed separation")
        return values
    low = np.asarray(cfg.center) - cfg.half_width
    high = np.asarray(cfg.center) + cfg.half_width
    if np.any(values < low) or np.any(values > high):
        raise ValueError("NRPyPN input outside this checkpoint's training domain")
    return values


def target_masses(q):
    """Return the individual puncture-end masses in (+z heavy, −z light) order, M=1."""
    q = jnp.asarray(q, dtype=config.jax_dtype())
    return jnp.stack((q / (1. + q), 1. / (1. + q)), axis=-1)


def bare_masses(targets, focus_u, separation):
    """Eliminate both bare masses from M_i=(1+u_i)m_i + m0*m1/(2D).

    For a_i=1+u_i, x_i=a_i*m_i, c=2D*a0*a1 and s_i=c+M_j-M_i,
    the physical root solves x_i^2+s_i*x_i-c*M_i=0. Use its rationalized
    form for nonnegative s_i. Nonphysical trial fields/targets yield NaNs,
    allowing the residual and line search to reject them.
    """
    target = jnp.asarray(targets, dtype=config.jax_dtype())
    a = 1. + jnp.asarray(focus_u, dtype=jnp.float64)
    d = jnp.asarray(separation, dtype=jnp.float64)
    if target.shape[-1:] != (2,) or a.shape[-1:] != (2,):
        raise ValueError("targets and focus_u need a final length-two axis")
    c = (2. * d * a[..., 0] * a[..., 1])[..., None]
    s = c + (target[..., ::-1] - target)
    root = jnp.hypot(s, 2. * jnp.sqrt(jnp.maximum(c * target, 0.)))
    x = jnp.where(s >= 0., 2. * c * target / (root + jnp.maximum(s, 0.)), (root - s) / 2.)
    valid = (d > 0.) & jnp.all((a > 0.) & (target > 0.), axis=-1)
    return jnp.where(valid[..., None], x / a, jnp.nan)


@lru_cache(maxsize=16)
def _branch_kernel(center, half_width, slope, pairs):
    @jax.jit
    def evaluate(inputs):
        midpoint = jnp.asarray(center)
        width = jnp.asarray(half_width)
        lo, hi = midpoint - width, midpoint + width
        x = (inputs - midpoint) / width
        t = jnp.tanh(slope * x) / jnp.tanh(slope)
        # Endpoints were generated in physical coordinates. Keep the nodal
        # identity exact after subtracting a much larger center and rescaling.
        t = jnp.where(inputs == lo, -1., jnp.where(inputs == hi, 1., t))
        minus = 0.5 * t * (t - 1.)
        plus = 0.5 * t * (t + 1.)
        mixed = t[..., :0]
        if pairs:
            left, right = np.asarray(pairs).T
            mixed = t[..., left] * t[..., right]
            plus = plus.at[..., left].add(-mixed).at[..., right].add(-mixed)
        singles = jnp.stack((minus, plus), axis=-1).reshape((*inputs.shape[:-1], 2*N_INPUTS))
        outer = jnp.concatenate((singles, mixed), axis=-1)
        result = jnp.concatenate((1. - jnp.sum(outer, axis=-1, keepdims=True), outer), axis=-1)
        inside = jnp.all((inputs >= lo) & (inputs <= hi), axis=-1)
        return jnp.where(inside[..., None], result, jnp.nan)
    return evaluate


def branch_values(cfg, inputs):
    """Nodal coordinates of all configured constant, linear, square and mixed tanh features."""
    values = jnp.asarray(inputs, dtype=config.jax_dtype())
    if values.shape[-1:] != (N_INPUTS,):
        raise ValueError("branch inputs must have eight components")
    if cfg.wide:
        return pn_wide.branch_values(cfg.wide, values)
    return _branch_kernel(cfg.center, cfg.half_width, cfg.branch_slope, cfg.mixed_pairs)(values)


def geometry_for_input(cfg, inputs):
    """Native foci at ±D/2, retaining the configured outer radius and radial stretch."""
    values = validate_query(cfg, inputs)
    return replace(cfg.run.geometry, bScale=float(values[1]) / 2.)


def _float_array(array, shape, key):
    value = np.asarray(array)
    if value.dtype != np.float64 or value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"invalid float64 target-mass operator array {key}, expected shape {shape}")
    return value


def projection_probes():
    """Deterministic native field probes used for parameter-projection diagnostics."""
    rng = np.random.default_rng(15517)
    return np.vstack((FOCI, rng.uniform([0., 0., -np.pi], [1., np.pi, np.pi], (61, 3))))


def fourier_field_probes(cfg, index, theta, weights):
    """Evaluate common Fourier readouts, including the physical output transform."""
    geo = geometry_for_input(cfg, cfg.center)
    x0, x1, phi = jnp.asarray(projection_probes()).T
    env = 1 / jnp.hypot(1.0, coordinates.spherical_radius_from_xx(x0, x1, geo, xp=jnp))
    spatial = cfg.run.architecture.stages[index]

    def physical(w):
        return env * model.eval_stage_contracted(x0, x1, phi, w, theta, spatial, geo, xp=jnp)

    return np.asarray(jax.jit(jax.vmap(physical))(weights))


def core_field_probes(cfg, case_inputs, case_weights):
    """Evaluate the physical field using each binary's own mass-scaled bank at shared probes."""
    from . import pn_core
    if cfg.core is None:
        raise ValueError("the operator configuration has no spatial core")
    rows = np.stack([validate_query(cfg, row) for row in case_inputs])
    weights = _float_array(case_weights, (len(rows), cfg.core.size), "core spatial proposals")
    geometry = replace(cfg.run.geometry, bScale=cfg.wide.separation/2)
    x0, x1, phi = jnp.asarray(projection_probes()).T

    def evaluate(case, local_weights):
        return pn_core.field(cfg.core, local_weights, case[0], case[1], geometry, x0, x1, phi)

    return jax.jit(jax.vmap(evaluate))(jnp.asarray(rows), jnp.asarray(weights))


def core_field_norms(cfg, case_inputs, case_weights):
    return np.asarray(jnp.linalg.norm(core_field_probes(cfg, case_inputs, case_weights), axis=1))


def pack_core(cfg, case_weights, *, design, field_norms=None):
    """Regress the local mass-scaled profile amplitudes on the authenticated case design."""
    if cfg.core is None:
        raise ValueError("the operator configuration has no spatial core")
    count = cfg.wide.training_count
    weights = _float_array(case_weights, (count, cfg.core.size), "core spatial proposals")
    design = _float_array(design, (count, cfg.rank), "core parameter design")
    if field_norms is not None:
        norms = _float_array(field_norms, (count,), "core field norms")
        if np.any(norms < 0):
            raise ValueError("core field norms must be nonnegative")
        nonzero = norms[norms > 0]
        if nonzero.size:
            # A zero proposal carries the weight of the weakest measured update.
            # Common scaling of the LS objective has no effect on its solution.
            factors = nonzero.min() / np.maximum(norms, nonzero.min())
            design, weights = factors[:, None]*design, factors[:, None]*weights
    return {"head": pn_wide.project(cfg.wide, weights, design=design), "eps": np.array(1.)}


def core_candidates(cfg, case_inputs, case_weights, *, design):
    """Compute reference-free shared heads to compare on the original nonlinear equation."""
    uniform = pack_core(cfg, case_weights, design=design)
    norms = core_field_norms(cfg, case_inputs, case_weights)
    relative = pack_core(cfg, case_weights, design=design, field_norms=norms)
    candidates = {"uniform": uniform, "relative_field": relative}
    # The runtime checks the authenticated parameter design before calling this
    # routine. Its leading 3^3 rows are the parameter box's tensor anchors.
    anchor_count = 27
    if cfg.rank < anchor_count:
        return candidates
    design = jnp.asarray(design)
    target = jnp.asarray(case_weights)
    u, s, vt = jnp.linalg.svd(design[:anchor_count], full_matrices=True)
    if float(s[-1]) <= float(s[0]) * max(design.shape) * np.finfo(np.float64).eps:
        return candidates
    # Particular solution at anchors plus an unconstrained fit in their null
    # space. Consequently every accepted full-scale anchor head reproduces its
    # original local fit even if the mass-scaled basis changes between binaries.
    head = vt[:anchor_count].T @ ((u.T @ target[:anchor_count]) / s[:, None])
    if cfg.rank > anchor_count:
        free = vt[anchor_count:].T
        interior = design[anchor_count:]
        delta, _, rank, _ = jnp.linalg.lstsq(interior @ free, target[anchor_count:] - interior @ head)
        if int(rank) != free.shape[1]:
            raise ValueError("rank-deficient core parameter design subject to the anchor constraints")
        head = head + free @ delta
    if not np.allclose(design[:anchor_count] @ head, target[:anchor_count],
                       atol=1e-10*max(1., float(jnp.max(jnp.abs(target)))), rtol=1e-10):
        raise ValueError("anchor-constrained core projection failed to reproduce its physical coefficients")
    candidates["exact_anchors"] = {"head": np.asarray(head), "eps": np.array(1.)}
    return candidates


def effective_core(cfg, packed_core, inputs):
    """Contract the shared bank using the geometry and masses of the requested binary."""
    from . import pn_core
    if cfg.core is None:
        raise ValueError("the operator configuration has no spatial core")
    values = validate_query(cfg, inputs)
    weights = packed_core["eps"] * (branch_values(cfg, values) @ packed_core["head"])
    return pn_core.Prefix(cfg.core, weights, values[0], values[1], geometry_for_input(cfg, values))


def pack_stage(cfg, index, node_stages, *, design=None):
    """Form a shared readout; nodal variable-projection scales are absorbed in its rows."""
    if len(node_stages) != len(training_inputs(cfg)):
        raise ValueError("a packed PN stage needs a readout from every training node")
    spec = cfg.run.architecture.stages[index]
    weights = model.readout_param_size(spec)
    trunk = model.trunk_param_size(spec)
    theta = _float_array(node_stages[0]["theta"], (trunk,), "theta")
    heads = []
    for stage in node_stages:
        if not np.array_equal(theta, _float_array(stage["theta"], (trunk,), "theta")):
            raise ValueError("all nodes of a PN stage must share the identical spatial trunk")
        eps = _float_array(stage["eps"], (), "eps")
        heads.append(eps * _float_array(stage["W"], (weights,), "W"))
    head = np.stack(heads)
    if cfg.wide:
        # All cases share the same D, native spatial basis, ordering and envelope.
        # A left projection along the case axis commutes with contraction against
        # every column of that common basis, including derivatives and focal values.
        head = pn_wide.project(cfg.wide, head, design=design)
    return {"theta": theta, "eps": np.array(1., dtype=np.float64), "head": head}


def node_stage(cfg, index, packed, node_index):
    """Extract the exact nodal prefix for a continued fit at a training node."""
    if cfg.wide:
        rows = training_inputs(cfg)
        if not 0 <= node_index < len(rows):
            raise ValueError("PN training node index is outside the design")
        branch = _query_branch(cfg, [packed], rows[node_index])
        return _effective([cfg.run.architecture.stages[index]], [packed], branch)[0]
    if not 0 <= node_index < cfg.rank:
        raise ValueError("PN training node index is outside the design")
    return {**cfg.run.architecture.stages[index], "theta": packed["theta"],
            "eps": packed["eps"], "W": packed["head"][node_index]}


def _effective(specs, stages, branch):
    return [{**sp, "theta": p["theta"], "eps": p["eps"], "W": branch @ p["head"]}
            for sp, p in zip(specs, stages, strict=True)]


def effective_stages(cfg, stages, inputs):
    """Contract all Fourier corrections; the optional mass-scaled bank uses effective_core."""
    corrections = stages[1:] if cfg.core is not None else stages
    return _effective(cfg.run.architecture.stages[:len(corrections)], corrections,
                      _query_branch(cfg, stages, validate_query(cfg, inputs)))


def _query_branch(cfg, stages, values):
    if stages and "hidden" in stages[0]:
        from . import pn_learned_branch
        return pn_learned_branch.branch_values(cfg, stages[0], jnp.asarray(values))
    return branch_values(cfg, values)


@lru_cache(maxsize=32)
def _kernel(base_geometry, descriptors, rings, core=None):
    specs = tuple(dict(items) for items in descriptors)
    if core is not None:
        from . import pn_core

    @jax.jit
    def forward(stages, branch, q, d, x0, x1, x2):
        geometry = replace(base_geometry, bScale=0.5*d)
        if core is not None:
            packed, stages = stages[0], stages[1:]
            core_weights = packed["eps"] * (branch @ packed["head"])
        effective = _effective(specs, stages, branch)
        if rings:
            field = model._multistage_meridian({"stages": effective}, x0, x1, x2, geometry, xp=jnp)
            if core is not None:
                field += pn_core.field(core, core_weights, q, d, base_geometry, x0, x1, x2, rings=True)
            return field
        # Include both foci in the same trunk call as the requested points.
        x0 = jnp.concatenate((x0, jnp.array([0., 0.])))
        x1 = jnp.concatenate((x1, jnp.array([0., jnp.pi])))
        x2 = jnp.concatenate((x2, jnp.array([0., 0.])))
        raw = jnp.zeros_like(x0)
        for stage in effective:
            raw += model.eval_stage_contracted(x0, x1, x2, stage["eps"] * stage["W"],
                                               stage["theta"], stage, geometry, xp=jnp)
        r = coordinates.spherical_radius_from_xx(x0, x1, geometry, xp=jnp)
        u = raw / jnp.sqrt(1. + r*r)
        if core is not None:
            u += pn_core.field(core, core_weights, q, d, base_geometry, x0, x1, x2)
        return Prediction(u[:-2], bare_masses(target_masses(q), u[-2:], d))
    return forward


def _predict(cfg, stages, inputs, x0, x1, phi, rings):
    values = validate_query(cfg, inputs)
    if not 0 < len(stages) <= cfg.stage_count:
        raise ValueError("prediction requires at least one saved PN stage")
    specs = cfg.run.architecture.stages[:len(stages) - int(cfg.core is not None)]
    descriptors = tuple(tuple(sorted(spec.items())) for spec in specs)
    x0, x1, phi = [jnp.asarray(x, dtype=config.jax_dtype()) for x in (x0, x1, phi)]
    if x0.ndim != 1 or x0.shape != x1.shape or phi.ndim != 1:
        raise ValueError("expected radial and polar vectors of equal length and a vector of azimuths")
    geometry = (replace(cfg.run.geometry, bScale=cfg.wide.separation/2)
                if cfg.core is not None else cfg.run.geometry)
    return _kernel(geometry, descriptors, rings, cfg.core)(
        stages, _query_branch(cfg, stages, values), values[0], values[1], x0, x1, phi)


def predict(cfg, stages, inputs, points):
    """Evaluate the regular u and both bare masses at a new PN input in one pass.

    Spatial inputs are native coordinates (xx0, polar, azimuth). The masses
    are ordered (+z heavy, -z light), in units M_target_0+M_target_1=1.
    """
    points = jnp.asarray(points, dtype=config.jax_dtype())
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("native points must have shape (N, 3)")
    return _predict(cfg, stages, inputs, points[:, 0], points[:, 1], points[:, 2], False)


def predict_rings(cfg, stages, inputs, xx0, xx1, phi):
    """Evaluate only u on the native meridian-by-azimuth grid for field scoring and flux."""
    return _predict(cfg, stages, inputs, xx0, xx1, phi, True)


def _family(cfg):
    family = {
        "input_order": list(PARAMETER_NAMES), "total_target_mass": 1.,
        "labels": "PN object 1=light(-z), object 2=heavy(+z); PN (x,y,z)=(-z,-x,+y) of solver",
        "mass_equation": "M_i=(1+u_i)*m_i+m0*m1/(2*D)",
        "bare_mass_order": ["heavy_plus_z", "light_minus_z"],
        "geometry_rule": "case zPunc=bScale=D/2; fixed AMAX and SINHWAA",
        "source": "NRPyPN quasicircular P_t,P_r; S_i=M_i^2*chi_i, rotated to solver frame",
        "nrpypn_revision": cfg.nrpypn_revision, "branch": "sparse_cardinal_tanh_degree_two_v1",
        "center": list(cfg.center), "half_width": list(cfg.half_width),
        "branch_slope": cfg.branch_slope, "mixed_pairs": [list(p) for p in cfg.mixed_pairs],
    }
    if cfg.wide:
        br = cfg.wide
        del family["branch_slope"], family["mixed_pairs"]
        family.update(branch="aligned_total_degree_legendre_log_q_v1",
                      active_inputs=[PARAMETER_NAMES[i] for i in pn_wide.ACTIVE],
                      q_range=list(br.q_range), light_spin_range=list(br.light_spin_range),
                      heavy_spin_range=list(br.heavy_spin_range), fixed_separation=br.separation,
                      degree=br.degree, joint_design="27_tensor_anchors_plus_pcg64_latin_hypercube_v1",
                      design_count=br.design_count, design_seed=br.design_seed)
        if br.refinement is not None:
            family.update(joint_design="anchors_latin_hypercube_plus_faces_and_low_spin_v1",
                          parameter_refinement=vars(br.refinement).copy())
    if cfg.core is not None:
        layout = ("mass_scaled_short_scale_multipoles_v2" if cfg.core.short_widths_over_mass
                  else "mass_scaled_puncture_profiles_v1")
        family.update(spatial_prefix=layout, core_readout_size=cfg.core.size)
    return family


def _scientific_settings(cfg):
    meta = cfg.run.metadata_sections()
    # The schema-4 science config supplies the trunk, physical frame and
    # grid template. Its fixed-case masses/spins are not training labels.
    meta["template_physics"] = meta.pop("physics")
    return meta


def _stage_shapes(cfg, index):
    if cfg.core is not None and index == 0:
        return {"head": (cfg.rank, cfg.core.size), "eps": ()}
    spec = cfg.run.architecture.stages[index - int(cfg.core is not None)]
    return {"head": (cfg.rank, model.readout_param_size(spec)),
            "theta": (model.trunk_param_size(spec),), "eps": ()}


def _check_provenance(cfg, provenance):
    if not isinstance(provenance, dict) or not _digest(provenance.get("pn_table_sha256"), 64):
        raise ValueError("checkpoint requires an authenticated pn_table_sha256")
    if provenance.get("nrpypn_revision", cfg.nrpypn_revision) != cfg.nrpypn_revision:
        raise ValueError("checkpoint NRPyPN revision disagrees with the source table provenance")


def save(cfg, path, stages, history, parent, *, source_provenance=None):
    """Save a completed shared prefix with the exact nodal design and source provenance."""
    if not 0 < len(stages) <= cfg.stage_count or len(history) != len(stages):
        raise ValueError("PN checkpoint history must describe each completed stage")
    _check_provenance(cfg, source_provenance)
    if parent is not None and not _digest(parent, 64):
        raise ValueError("parent checkpoint SHA-256 is invalid")
    base = cfg.run.source_path
    global_opts = cfg.run.global_operator
    meta = {**_scientific_settings(cfg), "family": _family(cfg), "source_provenance": source_provenance,
            "format": "pn_target_adm_deeponet", "schema_version": 1, "stage_count": len(stages),
            "history": history, "parent_checkpoint_sha256": parent,
            "config_sha256": checkpoint.sha256(cfg.path), "base_config_sha256": checkpoint.sha256(base),
            "science_config_sha256": checkpoint.sha256(base.parent / global_opts.science_config),
            "patch_config_sha256": checkpoint.sha256(base.parent / global_opts.patch_config)}
    if cfg.core is not None:
        meta["core_config_sha256"] = checkpoint.sha256(cfg.core_path)
    arrays = {"metadata_json": np.frombuffer(checkpoint._json_bytes(meta), dtype=np.uint8)}
    for i, stage in enumerate(jax.device_get(stages)):
        shapes = _stage_shapes(cfg, i)
        if set(stage) != set(shapes):
            raise ValueError("unexpected PN operator stage arrays")
        for key, shape in shapes.items():
            arrays[f"stage_{i}_{key}"] = _float_array(stage[key], shape, key)
    destination = Path(path)
    destination.parent.mkdir(exist_ok=True, parents=True)
    return checkpoint._atomic_write_npz(destination, arrays)


def load(cfg, path, *, for_resume=False):
    """Reload the operator without a PN installation or momentum table at inference."""
    config.enable_jax_x64()
    with np.load(path, allow_pickle=False) as archive:
        raw = archive["metadata_json"]
        if raw.ndim != 1 or raw.dtype != np.uint8:
            raise ValueError("invalid PN checkpoint metadata")
        meta = json.loads(raw.tobytes())
        if meta.get("format") == LEARNED_STAGE_FORMAT:
            from . import pn_learned_branch
            stages = pn_learned_branch.load_arrays(cfg, meta, archive, for_resume=for_resume)
            return stages, meta, (hashlib.sha256(path.getbuffer()).hexdigest()
                                  if isinstance(path, io.BytesIO) else checkpoint.sha256(path))
        if meta.get("format") != "pn_target_adm_deeponet" or meta.get("schema_version") != 1:
            raise ValueError("incompatible PN checkpoint format")
        current = _scientific_settings(cfg)
        if (meta.get("family") != _family(cfg)
                or any(meta.get(k) != current[k] for k in ("dtype", "geometry", "template_physics", "ansatz"))):
            raise ValueError("incompatible PN domain, geometry or ansatz")
        _check_provenance(cfg, meta.get("source_provenance"))
        if cfg.core is not None and meta.get("core_config_sha256") != checkpoint.sha256(cfg.core_path):
            raise ValueError("incompatible mass-scaled core profile configuration")
        if for_resume and checkpoint.sha256(cfg.table_path) != meta["source_provenance"]["pn_table_sha256"]:
            raise ValueError("incompatible training momentum table for PN restart")
        count = meta.get("stage_count")
        if (type(count) is not int or not 1 <= count <= cfg.stage_count
                or not isinstance(meta.get("history"), list) or len(meta["history"]) != count
                or meta.get("parent_checkpoint_sha256") is not None and not _digest(meta["parent_checkpoint_sha256"], 64)):
            raise ValueError("invalid PN checkpoint progress or lineage")
        old = meta.get("architecture", {}).get("stages", [])
        core_count = int(cfg.core is not None)
        if len(old) < count - core_count:
            raise ValueError("missing PN spatial architecture")
        stages, expected = [], {"metadata_json"}
        for i in range(count):
            j = i - core_count
            if j >= 0 and not checkpoint._stage_immutable_match(old[j], cfg.run.architecture.stages[j]):
                raise ValueError("incompatible PN spatial architecture")
            stage = {}
            for key, shape in _stage_shapes(cfg, i).items():
                name = f"stage_{i}_{key}"
                if name not in archive:
                    raise ValueError(f"missing PN parameter {name}")
                expected.add(name)
                stage[key] = _float_array(archive[name], shape, name)
            stages.append(stage)
        if set(archive.files) != expected:
            raise ValueError("unexpected PN checkpoint arrays")
    return stages, meta, (hashlib.sha256(path.getbuffer()).hexdigest()
                          if isinstance(path, io.BytesIO) else checkpoint.sha256(path))
