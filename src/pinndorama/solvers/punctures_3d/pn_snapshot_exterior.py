"""Fit a compact axisymmetric correction on the exterior chart of a frozen POD DeepONet."""

import argparse
from dataclasses import asdict, dataclass, replace
from functools import partial
import json
from pathlib import Path
import tomllib

import jax
import jax.numpy as jnp
import numpy as np

from . import checkpoint, global_sampling, pn_model, pn_native_map, pn_patch_student as patch
from . import pn_signed_spin_orbit, pn_snapshot_branch as branch, pn_snapshot_patch as decoder
from . import pn_snapshot_sensors as sensors
from .pn_snapshot_overlap import _fit

FORMAT = "pinndorama_snapshot_exterior_v1"


@dataclass(frozen=True)
class Spec:
    inner_radius: float
    radial_count: int
    polar_degree: int
    radial_cells: int
    polar_nodes: int
    ridge: float

    def __post_init__(self):
        if not (self.inner_radius > 0 and 4 <= self.radial_count < self.radial_cells
                and 0 <= self.polar_degree < self.polar_nodes and 0 < self.ridge < 1):
            raise ValueError("invalid exterior field basis or sampling dimensions")

    @property
    def count(self):
        return self.radial_count * (self.polar_degree + 1)


def columns(spec, outer_radius, xyz):
    if outer_radius <= spec.inner_radius:
        raise ValueError("the exterior interval must have a positive width")
    radius = jnp.sqrt(jnp.maximum(xyz @ xyz, (.5*spec.inner_radius)**2))
    mu = xyz[2] / radius
    s = ((spec.radial_count - 1) * jnp.log(radius / spec.inner_radius)
         / np.log(outer_radius / spec.inner_radius))
    d = jnp.minimum(jnp.abs(s - jnp.arange(spec.radial_count)), 2.)
    # Cardinal cubic splines and the quintic tapers give a C2 continuation by zero.
    radial = jnp.where(d < 1., (4 - 6*d*d + 3*d**3)/6, (2-d)**3/6)
    t = jnp.clip(jnp.minimum(s, spec.radial_count-1-s), 0., 1.)
    taper = t**3 * (10. - 15.*t + 6.*t*t)
    polar = [jnp.ones_like(mu)]
    if spec.polar_degree:
        polar.append(mu)
    for degree in range(2, spec.polar_degree + 1):
        polar.append(((2*degree-1)*mu*polar[-1] - (degree-1)*polar[-2])/degree)
    return (taper * radial[:, None] * jnp.stack(polar)).ravel()


@partial(jax.jit, static_argnums=(0, 1))
def design(spec, outer_radius, xyz):
    return jax.vmap(lambda pt: columns(spec, outer_radius, pt))(xyz)


@dataclass(frozen=True)
class Stage:
    spec: Spec
    outer_radius: float
    weights: object

    def raw(self, xyz, scales):
        return (columns(self.spec, self.outer_radius, xyz) @ self.weights)[None, :]

    def prepare(self, predictor, amplitudes):
        return replace(predictor, patch=ExteriorReadout(predictor.patch, self,
                                                        jnp.asarray(self.weights) @ amplitudes))


class ExteriorReadout(patch.Readout):
    def __init__(self, previous, stage, weights):
        self.previous = previous
        self.spec = previous.spec
        self.geometry = previous.geometry
        self.stage = stage
        self.exterior_weights = weights

    def modes(self, x, t):
        xyz = patch._xyz(jnp.asarray(x), jnp.asarray(t), self.geometry, jnp)
        extra = design(self.stage.spec, self.stage.outer_radius, xyz) @ self.exterior_weights
        return self.previous.modes(x, t).at[:, 0].add(extra / jnp.sqrt(1 + jnp.sum(xyz**2, axis=1)))


def load(cfg, parent, decoder_path, sensor_path, stage_path):
    with np.load(stage_path, allow_pickle=False) as f:
        if set(f.files) != {"metadata_json", "weights"} or f["metadata_json"].dtype != np.uint8:
            raise ValueError("invalid exterior stage layout")
        meta = json.loads(bytes(f["metadata_json"]))
        if (meta["format"] != FORMAT or meta["parent_sha256"] != parent.sha256
                or meta["config_sha256"] != checkpoint.sha256(cfg.path)
                or meta["decoder_sha256"] != checkpoint.sha256(decoder_path)
                or meta["sensor_head_sha256"] != checkpoint.sha256(sensor_path)):
            raise ValueError("exterior stage and frozen prefix are incompatible")
        spec = Spec(**meta["spec"])
        outer = float(meta["outer_radius"])
        if not np.isfinite(outer) or outer <= spec.inner_radius:
            raise ValueError("invalid exterior checkpoint radius")
        weights = pn_model._float_array(f["weights"], (spec.count, branch.RANK), "exterior weights")
    return Stage(spec, outer, weights)


def fit(cfg, case, net, pilots, spec):
    geom = pn_model.geometry_for_input(cfg, case.inputs)
    scales = patch.chart_scales(cfg, case, "stock")
    support = float(scales[3][0]) + max(scales[4].R2_0, scales[4].R2_1)
    if spec.inner_radius <= support:
        raise ValueError("exterior correction overlaps the puncture charts")
    mu, angular_weights = np.polynomial.legendre.leggauss(spec.polar_nodes)
    fraction = (np.arange(spec.radial_cells) + .5) / spec.radial_cells
    radii = spec.inner_radius * (geom.AMAX / spec.inner_radius)**fraction
    r, u = [a.ravel() for a in np.meshgrid(radii, mu, indexing="ij")]
    xyz = np.column_stack((r * np.sqrt(1-u*u), np.zeros_like(r), r*u))
    x, t = global_sampling.native_meridian(xyz[:, 0], xyz[:, 2], geom)
    target = np.column_stack([pilot.modes(x, t)[:, 0] for pilot in pilots])
    previous_columns = patch._batched_columns(patch._column_kernel(net.spec, 0),
                      dict(c06_w=net.slopes, c06_b=net.offsets), scales, xyz)
    residual = target - (previous_columns @ net.modes[0][:, 0]) * np.hypot(1., r)[:, None]
    # Exact field-volume weight r^2 dr dmu for cell centers in log(r), with the raw output envelope.
    w = (np.sqrt(r**3 * np.tile(angular_weights, len(radii))) / np.hypot(1, r))[:, None]
    a = np.asarray(design(spec, geom.AMAX, xyz)) * w
    rhs = residual * w
    weights = np.asarray(_fit(jnp.asarray(a), jnp.asarray(rhs), spec.ridge))
    ratios = np.linalg.norm(rhs - a @ weights, axis=0) / np.linalg.norm(rhs, axis=0)
    print("remaining axisymmetric shell RMS fractions", np.round(ratios, 5), flush=True)
    return Stage(spec, geom.AMAX, weights)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "parent-checkpoint", "decoder", "sensor-head", "mode-input", "settings", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args(argv)
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    net, info = decoder.load(cfg, parent, args.decoder)
    sensors.read(args.sensor_head, cfg, parent, args.decoder)
    with args.settings.open("rb") as stream:
        spec = Spec(**tomllib.load(stream))
    with np.load(args.mode_input, allow_pickle=False) as f:
        identity = json.loads(bytes(f["metadata_json"]))
        coordinate_map = identity.get("common_coordinate_map")
        expected = "pinndorama_mapped_pod_training_modes_v1" if coordinate_map else "pinndorama_native_pod_training_modes_v1"
        if (identity["format"] != expected or coordinate_map != info.get("common_coordinate_map")
                or any(identity[k] != info[k] for k in ("config_sha256", "parent_sha256", "table_sha256",
                                                        "manifest_sha256", "branch_sha256"))):
            raise ValueError("exterior targets differ from frozen spatial modes")
        raw = pn_model._float_array(f["raw_modes"], (branch.RANK, 21, 161, 160), "fine POD")
        pilots = pn_native_map.spatial_pilots(raw, f["xx0"], f["xx1"], coordinate_map)
    cases, _ = pn_model.load_training_table(cfg)
    stage = fit(cfg, branch.corner(cases, 10.), net, pilots, spec)
    meta = dict(format=FORMAT, spec=asdict(spec), outer_radius=stage.outer_radius, parent_sha256=parent.sha256,
                config_sha256=checkpoint.sha256(cfg.path), decoder_sha256=checkpoint.sha256(args.decoder),
                sensor_head_sha256=checkpoint.sha256(args.sensor_head), settings_sha256=checkpoint.sha256(args.settings),
                mode_input_sha256=checkpoint.sha256(args.mode_input))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    digest = checkpoint._atomic_write_npz(args.output, dict(weights=stage.weights,
                            metadata_json=np.frombuffer(checkpoint._json_bytes(meta), np.uint8)))
    load(cfg, parent, args.decoder, args.sensor_head, args.output)
    print("Reloaded exterior stage", digest, flush=True)


if __name__ == "__main__":
    main()
