"""Three-patch spatial readout of a nonlinear-equation correction to the signed PN field."""

import argparse
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
from pathlib import Path
import time
import tomllib
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..punctures_3d_multipatch import config as patch_config
from ..punctures_3d_multipatch import jax_c06_basis as basis, jax_operator
from . import checkpoint, coordinates, pn_model, pn_inputs
from . import pn_newton_student as student
from . import pn_signed_spin_orbit, pn_spin_orbit
from .fourier_pilot_field import PilotInterpolator


@dataclass(frozen=True)
class Trunk:
    seed: int
    n_core: int
    n_outer: int
    m_max: int
    k_full: int
    k_max: int
    core_max: float
    omega: float


class Windows(NamedTuple):
    R1_0: float
    R2_0: float
    R1_1: float
    R2_1: float


def chart_scales(cfg, case, arm):
    """Separate smooth blending supports from those setting physical neural feature lengths."""
    cfg_patch = patch_config.load(cfg.run.source_path.parent / cfg.run.global_operator.patch_config)
    _, scaled = pn_inputs.case_configs(cfg.run, cfg_patch, case)
    g = scaled.geometry
    lengths, widths, units, centers = map(np.array, basis._constants(g, scaled.physics))
    lift_lengths = lengths[:2].copy()
    if arm == "mass":
        ref_q = cfg.core.reference_target_mass_ratio
        lengths_ratio = np.r_[np.asarray(case.targets) / np.asarray(pn_model.target_masses(ref_q)), 1.]
        units = units * lengths_ratio
        lengths = lengths * lengths_ratio
    elif arm != "stock":
        raise ValueError("expected stock or mass chart scales")
    if g.R2_0 + g.R2_1 >= case.inputs[1]:
        raise ValueError("the two local chart supports must be disjoint")
    return (lengths, widths, units, centers, Windows(g.R1_0, g.R2_0, g.R1_1, g.R2_1), lift_lengths)


@lru_cache(maxsize=8)
def _template(spec):
    return basis.init_trunk(**asdict(spec), rank=1, zero_head=True)


def _features(params, xyz, scales, nk, m_max):
    lengths, widths, units, centers, windows, lift_lengths = scales
    partition = jax_operator.partition_weights(xyz, windows, centers[0])
    return basis.geometry_features(params, xyz, lengths, widths, units, centers, partition, nk-1, m_max,
                                   lift_lengths=lift_lengths)


@lru_cache(maxsize=96)
def _column_kernel(spec, m):
    template = _template(spec)
    nk = basis._polar_count(template, m)

    def columns(slopes, offsets, scales, xyz):
        params = {**template, "c06_w": slopes, "c06_b": offsets}
        features = _features(params, xyz, scales, nk, m)
        return basis._columns(params, m, "cos", features, 1.) * jax.lax.rsqrt(1. + xyz @ xyz)

    return jax.jit(jax.vmap(columns, in_axes=(None, None, None, 0)))


def _xyz(x, t, geo, xp=np):
    aa = coordinates.aa_from_xx0(x, geo, xp=xp)
    return xp.stack((aa*xp.sin(t), xp.zeros_like(x), xp.hypot(aa, geo.bScale)*xp.cos(t)), axis=-1)


def _batched_columns(fn, params, scales, xyz):
    # Use one compiled meridian tile for every binary and each angular mode.
    tile = 512
    result = []
    for first in range(0, len(xyz), tile):
        data = xyz[first:first+tile]
        padded = np.pad(data, ((0, tile-len(data)), (0, 0)), mode="edge")
        result.append(np.asarray(fn(params["c06_w"], params["c06_b"], scales, padded))[:len(data)])
    return np.concatenate(result)


@lru_cache(maxsize=8)
def _forward_kernel(spec):
    template = _template(spec)
    nk = max(basis._polar_count(template, m) for m in range(spec.m_max+1))

    def meridian(slopes, offsets, scales, weights, xyz):
        params = {**template, "c06_w": slopes, "c06_b": offsets}
        features = _features(params, xyz, scales, nk, spec.m_max)
        outputs = []
        for m in range(spec.m_max+1):
            cols = basis._columns(params, m, "cos", features, 1.)
            outputs.append(cols @ weights[m])
        return jnp.concatenate(outputs) * jax.lax.rsqrt(1. + xyz @ xyz)

    return jax.jit(jax.vmap(meridian, in_axes=(None, None, None, None, 0)))


@dataclass
class Readout:
    spec: Trunk
    geometry: object
    scales: tuple
    slopes: object
    offsets: object
    weights: tuple

    def modes(self, x, t):
        xyz = _xyz(jnp.asarray(x), jnp.asarray(t), self.geometry, jnp)
        return _forward_kernel(self.spec)(self.slopes, self.offsets, self.scales, self.weights, xyz)

    def rings(self, x, t, phi):
        angles = jnp.arange(1, self.spec.m_max+1)[:, None] * jnp.asarray(phi)
        phase = jnp.stack((jnp.cos(angles), jnp.sin(angles)), axis=1).reshape(-1, len(phi))
        return self.modes(x, t) @ jnp.vstack((jnp.ones((1, len(phi))), phase))


def fit(cfg, case, spec, arm, teacher):
    if teacher.m_max < spec.m_max:
        raise ValueError("teacher bandwidth must cover the requested student modes")
    params = _template(spec)
    scales = chart_scales(cfg, case, arm)
    samples = [student._samples(cfg, case, teacher, shifted, cfg.core.grid_stage-1) for shifted in (False, True)]
    norms = [student._norms(s) for s in samples]
    train, guard = samples
    points = [_xyz(s["x"], s["t"], s["geometry"]) for s in samples]
    n = train["n"]
    weights = []
    for m in range(spec.m_max+1):
        kernel = _column_kernel(spec, m)
        matrix = _batched_columns(kernel, params, scales, points[0])
        channels = slice(0, 1) if m == 0 else slice(2*m-1, 2*m+1)
        target = train["field"][:, channels]
        constraints = (student._constraints(train, matrix), student._constraints(train, target)) if m == 0 else ()
        coeff = student._fit(train["weight"][:, None]*matrix[:n], train["weight"][:, None]*target[:n], *constraints)
        train["field"][:, channels] -= matrix @ coeff
        del matrix
        guard["field"][:, channels] -= _batched_columns(kernel, params, scales, points[1]) @ coeff
        weights.append(coeff)
    return weights, student._report(samples, norms)


def load(cfg, parent, case, path):
    """Reload the single-binary forward correction using only the saved weights and physical input."""
    with np.load(path, allow_pickle=False) as data:
        if data["metadata_json"].dtype != np.uint8:
            raise ValueError("patch checkpoint metadata must be uint8")
        meta = json.loads(data["metadata_json"].tobytes())
        if (meta["format"] != "pinndorama_local_patch_newton_readout_v2" or meta["parent_sha256"] != parent.sha256
                or meta["config_sha256"] != checkpoint.sha256(cfg.path) or not np.array_equal(meta["inputs"], case.inputs)):
            raise ValueError("incompatible patch correction, config, frozen parent or PN query")
        spec = Trunk(**meta["trunk"])
        if set(data.files) != {"metadata_json", "c06_w", "c06_b", *(f"m{m}" for m in range(spec.m_max+1))}:
            raise ValueError("unexpected patch readout arrays")
        params = _template(spec)
        arrays = {key: pn_model._float_array(data[key], params[key].shape, key) for key in ("c06_w", "c06_b")}
        weights = []
        for m in range(spec.m_max+1):
            size = sum(np.prod(params[k].shape[:3]) for k in basis._parts(params, m, "cos"))
            weights.append(pn_model._float_array(data[f"m{m}"], (size, 1 if m == 0 else 2), f"m{m}"))
    return Readout(spec, pn_model.geometry_for_input(cfg, case.inputs), chart_scales(cfg, case, meta["arm"]),
                   arrays["c06_w"], arrays["c06_b"], tuple(weights))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "parent-checkpoint", "settings", "pn-table", "teacher", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--arm", choices=("stock", "mass"), required=True)
    parser.add_argument("--case-index", type=int, required=True)
    args = parser.parse_args(argv)
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    _, identity, _ = pn_spin_orbit._score_record(parent)
    case, _ = pn_model.authenticated_case(cfg, identity, args.pn_table, args.case_index)
    with args.settings.open("rb") as stream:
        spec = Trunk(**tomllib.load(stream))
    with np.load(args.teacher, allow_pickle=False) as saved:
        meta = json.loads(saved["metadata_json"].tobytes())
        if (meta["format"] not in ("pinndorama_pn_newton_teacher_v1", "pinndorama_pn_newton_richardson_review_v1")
                or meta["parent_sha256"] != parent.sha256 or meta["pn_table_sha256"] != checkpoint.sha256(args.pn_table)
                or meta["case_index"] != args.case_index or not np.array_equal(meta["inputs"], case.inputs)):
            raise ValueError("teacher and query have different origins")
        pilot = PilotInterpolator(saved)
    started = time.monotonic()
    weights, diagnostics = fit(cfg, case, spec, args.arm, pilot)
    info = dict(format="pinndorama_local_patch_newton_readout_v2", config_sha256=checkpoint.sha256(cfg.path),
                inputs=case.inputs, arm=args.arm, trunk=asdict(spec), parent_sha256=parent.sha256,
                pn_table_sha256=meta["pn_table_sha256"], case_index=args.case_index, teacher_sha256=checkpoint.sha256(args.teacher),
                direction_relative_errors=diagnostics, fit_seconds=time.monotonic()-started)
    template = _template(spec)
    arrays = {f"m{m}": w for m, w in enumerate(weights)}
    arrays.update({key: np.asarray(template[key]) for key in ("c06_w", "c06_b")})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    digest = checkpoint._atomic_write_npz(args.output, dict(**arrays, metadata_json=np.frombuffer(checkpoint._json_bytes(info), np.uint8)))
    load(cfg, parent, case, args.output)
    print(json.dumps(dict(sha256=digest, **info)), flush=True)


if __name__ == "__main__":
    main()
