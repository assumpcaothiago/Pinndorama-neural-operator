"""An aligned-spin DeepONet branch conditioned on its frozen core's Hamiltonian defect."""

from dataclasses import dataclass, replace
from functools import partial
import json
from pathlib import Path
import tomllib

import jax
import jax.numpy as jnp
import numpy as np

from . import checkpoint, config, model, pn_core, pn_model, pn_wide_fit

FORMAT = "pinndorama_residual_sensor_branch_v1"
ANGLES = np.array([(0.44, 0.37), (0.98, 1.27), (1.61, 2.19), (2.19, 3.53), (2.73, 5.18)])
_theta, _phi = ANGLES.T
_directions = np.stack(
    (np.sin(_theta) * np.cos(_phi), np.sin(_theta) * np.sin(_phi), np.cos(_theta)), axis=-1
)
OFFSETS = np.concatenate([r * _directions for r in (0.13, 0.30, 0.65, 1.5, 3.0, 7.0)])
SENSORS = 2 * len(OFFSETS)


@dataclass(frozen=True)
class Settings:
    rank: int
    relative_ridge: float

    def __post_init__(self):
        if type(self.rank) is not int or not 0 < self.rank <= SENSORS:
            raise ValueError("residual sensor rank must be in [1, 60]")
        if (
            type(self.relative_ridge) not in (float, int)
            or not np.isfinite(self.relative_ridge)
            or self.relative_ridge <= 0
        ):
            raise ValueError("residual sensor ridge must be positive and finite")


def load_settings(path):
    with Path(path).open("rb") as stream:
        data = tomllib.load(stream)
    if data.pop("schema_version", None) != 1 or set(data) != {"rank", "relative_ridge"}:
        raise ValueError("expected a schema-one residual sensor branch design")
    return Settings(**data)


@partial(jax.jit, static_argnames=("spec",))
def residual(spec, inputs, weights, pt, pr):
    """Return M_i² times Δu + A²/(8ψ⁷) on fixed target-mass-scaled Cartesian probes."""
    q, separation = inputs[:2]
    masses = pn_model.target_masses(q)
    centers = jnp.array([[0.0, 0.0, separation / 2], [0.0, 0.0, -separation / 2]])
    xyz = (centers[:, None, :] + masses[:, None, None] * OFFSETS[None, :, :]).reshape((-1, 3))
    radii = jnp.linalg.norm(xyz[:, None, :] - centers, axis=-1)
    n = (xyz[:, None, :] - centers) / radii[:, :, None]
    x, y, z = xyz.T
    value, laplacian, _ = pn_core._components(spec, q, separation, radii, z, jnp.hypot(x, y))
    phase = pn_core._phase(spec, jnp.arctan2(y, x))
    u = pn_core._apply(value, weights, phase, False)
    lap = pn_core._apply(laplacian, weights, phase, False)
    # NRPyPN light -z momentum is (-p_t,0,p_r) in the solver frame.
    light_p = jnp.array([-pt, 0.0, pr])
    momenta = jnp.stack((-light_p, light_p))
    spins = jnp.stack((jnp.zeros(2), masses**2 * inputs[jnp.array([7, 4])], jnp.zeros(2)), axis=-1)
    nn = n[:, :, :, None] * n[:, :, None, :]
    np_outer = n[:, :, :, None] * momenta[None, :, None, :]
    tensor = (1.5 / radii**2)[:, :, None, None] * (
        np_outer + np_outer.swapaxes(-2, -1) - (n * momenta).sum(-1)[:, :, None, None] * (jnp.eye(3) - nn)
    )
    spin_outer = jnp.cross(spins, n)[:, :, :, None] * n[:, :, None, :]
    tensor += (3 / radii**3)[:, :, None, None] * (spin_outer + spin_outer.swapaxes(-2, -1))
    bare = pn_core.bare(spec, weights, q, separation)
    psi = 1 + u + (0.5 / radii) @ bare
    source = (tensor.sum(axis=1) ** 2).sum(axis=(-1, -2)) / (8 * psi**7)
    return jnp.repeat(masses**2, len(OFFSETS)) * (lap + source)


@partial(jax.jit, static_argnames=("spec",))
def features(spec, branch, row, legendre):
    eta = row[0] / (1 + row[0]) ** 2
    pt, pr = (legendre @ branch["momenta"]) * jnp.array([eta, eta**2])
    weights = branch["core_eps"] * (legendre @ branch["core_head"])
    defect = residual(spec, row, weights, pt, pr)
    compressed = ((defect - branch["mean"]) / branch["dev"]) @ branch["pca"]
    return jnp.concatenate((legendre, compressed))


def design_matrix(cfg, branch, rows):
    legendre = pn_model.branch_values(cfg, rows)
    return jax.vmap(lambda row, poly: features(cfg.core, branch, row, poly))(jnp.asarray(rows), legendre)


def read(cfg, path, *, for_training=False):
    """Validate geometry, configuration hashes and array shapes without requiring NRPyPN for prediction."""
    config.enable_jax_x64()
    if cfg.core is None or cfg.wide is None:
        raise ValueError("the residual branch requires a wide aligned family with a spatial core")
    with np.load(path, allow_pickle=False) as f:
        raw = f["metadata_json"]
        if raw.dtype != np.uint8 or raw.ndim != 1:
            raise ValueError("invalid residual branch metadata")
        meta = json.loads(raw.tobytes())
        if meta.get("format") != FORMAT or meta.get("schema_version") != 1:
            raise ValueError("unrecognized residual sensor checkpoint")
        settings = Settings(**meta["branch"])
        count = meta["stage_count"]
        if type(count) is not int or not 2 <= count <= cfg.stage_count or len(meta["history"]) != count:
            raise ValueError("invalid residual sensor stage count")
        table = meta["identity"]["pn_table"]
        if not all(
            pn_model._digest(v, 64)
            for v in (table, meta["source_core_sha256"], meta["parent_checkpoint_sha256"])
        ):
            raise ValueError("missing residual branch provenance")
        if for_training:
            table = checkpoint.sha256(cfg.table_path)
        if meta["identity"] != pn_wide_fit.identity(cfg, table):
            raise ValueError("residual branch checkpoint has incompatible scientific settings")
        shapes = dict(
            core_head=(cfg.rank, cfg.core.size),
            core_eps=(),
            momenta=(cfg.rank, 2),
            mean=(SENSORS,),
            dev=(SENSORS,),
            pca=(SENSORS, settings.rank),
        )
        branch = {k: pn_model._float_array(f[k], shape, k) for k, shape in shapes.items()}
        if np.any(branch["dev"] <= 0):
            raise ValueError("invalid residual feature scale")
        stages = []
        keys = set(branch) | {"metadata_json"}
        for i, spec in enumerate(cfg.run.architecture.stages[: count - 1]):
            layout = {
                "theta": (model.trunk_param_size(spec),),
                "eps": (),
                "head": (cfg.rank + settings.rank, model.readout_param_size(spec)),
            }
            stages.append(
                {k: pn_model._float_array(f[f"s{i}_{k}"], shape, k) for k, shape in layout.items()}
            )
            keys.update(f"s{i}_{k}" for k in layout)
        if keys != set(f.files):
            raise ValueError("unexpected residual checkpoint arrays")
    return branch, stages, meta, checkpoint.sha256(path)


def write(path, branch, stages, meta):
    if len(stages) + 1 != meta["stage_count"] or meta["format"] != FORMAT:
        raise ValueError("inconsistent residual checkpoint metadata")
    arrays = {**branch, "metadata_json": np.frombuffer(checkpoint._json_bytes(meta), np.uint8)}
    for i, stage in enumerate(stages):
        arrays.update({f"s{i}_{k}": np.asarray(v) for k, v in stage.items()})
    return checkpoint._atomic_write_npz(Path(path), arrays)


def prepare(cfg, branch, stages, inputs):
    """Evaluate the residual features once for this input, then reuse the contracted spatial readouts."""
    row = pn_model.validate_query(cfg, inputs)
    legendre = pn_model.branch_values(cfg, row)
    core = {"eps": branch["core_eps"], "head": (legendre @ branch["core_head"])[None, :]}
    if not stages:
        return [core], row
    active = features(cfg.core, branch, jnp.asarray(row), legendre)
    fourier = [
        {"eps": s["eps"], "theta": s["theta"], "head": (active @ s["head"])[None, :]} for s in stages
    ]
    return [core, *fourier], row


def forward(cfg, prepared, x0, x1, phi, *, rings=False):
    stages, row = prepared
    spec = cfg.run.architecture.stages[: len(stages) - 1]
    descriptors = tuple(tuple(sorted(s.items())) for s in spec)
    geometry = replace(cfg.run.geometry, bScale=cfg.wide.separation / 2)
    x0, x1, phi = (jnp.asarray(a, dtype=jnp.float64) for a in (x0, x1, phi))
    if x0.ndim != 1 or x1.shape != x0.shape or phi.ndim != 1 or not rings and phi.shape != x0.shape:
        raise ValueError("incompatible point or ring coordinates")
    return pn_model._kernel(geometry, descriptors, rings, cfg.core)(
        stages, jnp.ones(1, dtype=jnp.float64), row[0], row[1], x0, x1, phi
    )


def predict(cfg, branch, stages, inputs, points):
    points = jnp.asarray(points)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("expected a native coordinate array with shape (N,3)")
    return forward(cfg, prepare(cfg, branch, stages, inputs), *points.T)


def load_for_scoring(cfg, path):
    branch, stages, meta, sha = read(cfg, path)
    pin = meta["identity"]
    info = {
        "source_provenance": {"pn_table_sha256": pin["pn_table"]},
        "config_sha256": pin["cfg"],
        "base_config_sha256": pin["base"],
        "science_config_sha256": pin["science"],
        "patch_config_sha256": pin["patch"],
        "core_config_sha256": pin["core"],
    }
    return [branch, *stages], info, sha


def score_functions(cfg, prefix, inputs):
    prepared = prepare(cfg, prefix[0], prefix[1:], inputs)
    return (lambda points: forward(cfg, prepared, *points.T), partial(forward, cfg, prepared, rings=True))


def audit_case(cfg, prefix, case, axes):
    from . import pn_residual_audit

    packed, row = prepare(cfg, prefix[0], prefix[1:], case.inputs)
    geometry = pn_model.geometry_for_input(cfg, row)
    core = pn_core.Prefix(cfg.core, packed[0]["eps"] * packed[0]["head"][0], row[0], row[1], geometry)
    spatial = pn_model._effective(cfg.run.architecture.stages[: len(packed) - 1], packed[1:], jnp.ones(1))
    direct = forward(cfg, (packed, row), *np.asarray(pn_model.FOCI).T)
    return pn_residual_audit._measure_effective(cfg, spatial, case, axes, direct, core=core)
