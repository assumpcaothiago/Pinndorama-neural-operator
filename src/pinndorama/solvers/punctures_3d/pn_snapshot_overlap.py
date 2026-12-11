"""Train and replay a compact, branch-conditioned correction in both chart overlaps."""

import argparse
from dataclasses import asdict, dataclass, replace
import json
from functools import partial
from pathlib import Path
import tomllib

import jax
import jax.numpy as jnp
import numpy as np

from . import checkpoint, pn_model, pn_native_map, pn_newton_student as student, pn_patch_student as patch
from . import pn_signed_spin_orbit, pn_snapshot_branch as branch, pn_snapshot_patch as decoder
from . import pn_snapshot_sensors as sensors

FORMAT = "pinndorama_snapshot_overlap_v1"


@dataclass(frozen=True)
class Spec:
    radial_count: int
    polar_degree: int
    azimuthal_degree: int
    ridge: float

    def __post_init__(self):
        if not (2 <= self.radial_count <= 64 and 0 <= self.polar_degree <= 32
                and 0 <= self.azimuthal_degree <= 10 and 0 < self.ridge < 1):
            raise ValueError("invalid overlap basis or regularization")

    @property
    def shape(self):
        return (2 * self.radial_count * (1+self.polar_degree), 1+2*self.azimuthal_degree, branch.RANK)


def columns(spec, xyz, scales):
    """Raw-field columns at the phi=0 meridian, one matrix per real Fourier component."""
    rho, _, z = xyz
    windows = scales[4]
    left = jnp.array([windows.R1_0, windows.R1_1])
    right = jnp.array([windows.R2_0, windows.R2_1])
    dz = z - jnp.asarray(scales[3])[:2]
    # The continuation inside each shell's inner radius is multiplied by an exact zero.
    radius = jnp.sqrt(jnp.maximum(rho*rho + dz*dz, (0.5*left)**2))
    t = jnp.clip((radius-left)/(right-left), 0., 1.)
    gate = (4*t*(1-t))**4
    centers = jnp.linspace(0., 1., spec.radial_count)
    radial = jnp.exp(-0.5*((t[:, None]-centers)*(spec.radial_count-1))**2)
    mu = dz / radius
    polar = [jnp.ones_like(mu)]
    if spec.polar_degree:
        polar.append(mu)
    for _ in range(2, spec.polar_degree+1):
        polar.append(2*mu*polar[-1]-polar[-2])
    angular = jnp.stack(polar, axis=1)
    # Multiplied by cos(m phi) or sin(m phi), rho^m is the regular solid azimuth factor.
    harmonics = [jnp.ones_like(mu)]
    for m in range(1, spec.azimuthal_degree+1):
        factor = (rho/radius)**m
        harmonics.extend((factor, factor))
    features = (gate[:, None, None] * radial[:, :, None] * angular[:, None, :])
    return (features[..., None] * jnp.stack(harmonics, axis=1)[:, None, None, :]).reshape(spec.shape[:2])


@dataclass(frozen=True)
class Stage:
    spec: Spec
    weights: object

    def raw(self, xyz, scales):
        return jnp.einsum("fc,fcj->cj", columns(self.spec, xyz, scales), self.weights)

    def prepare(self, predictor, amplitudes):
        field = predictor.patch
        readout = OverlapReadout(field.spec, field.geometry, field.scales, field.slopes,
                                 field.offsets, field.weights, self.spec,
                                 jnp.tensordot(self.weights, amplitudes, axes=1))
        return replace(predictor, patch=readout)


@partial(jax.jit, static_argnums=(0,))
def _modes(spec, xyz, scales, weights):
    def at_point(p):
        raw = jnp.sum(columns(spec, p, scales)*weights, axis=0)
        return raw * jax.lax.rsqrt(1.+p@p)
    return jax.vmap(at_point)(xyz)


@dataclass
class OverlapReadout(patch.Readout):
    overlap_spec: Spec
    overlap_weights: object

    def modes(self, x, t):
        base = super().modes(x, t)
        xyz = patch._xyz(jnp.asarray(x), jnp.asarray(t), self.geometry, jnp)
        extra = _modes(self.overlap_spec, xyz, self.scales, self.overlap_weights)
        return base.at[:, :extra.shape[1]].add(extra)


def load(cfg, parent, decoder_path, sensor_path, stage_path):
    with np.load(stage_path, allow_pickle=False) as f:
        if set(f.files) != {"weights", "metadata_json"} or f["metadata_json"].dtype != np.uint8:
            raise ValueError("invalid overlap checkpoint layout")
        meta = json.loads(bytes(f["metadata_json"]))
        if (meta["format"] != FORMAT or meta["parent_sha256"] != parent.sha256
                or meta["config_sha256"] != checkpoint.sha256(cfg.path)
                or meta["decoder_sha256"] != checkpoint.sha256(decoder_path)
                or meta["sensor_head_sha256"] != checkpoint.sha256(sensor_path)):
            raise ValueError("overlap stage and frozen prefix are incompatible")
        spec = Spec(**meta["spec"])
        return Stage(spec, pn_model._float_array(f["weights"], spec.shape, "overlap weights"))


@jax.jit
def _fit(matrix, rhs, ridge):
    """Minimum-norm Tikhonov readout on normalized residuals in physical-field units."""
    norms = jnp.maximum(jnp.linalg.norm(rhs, axis=0), 1.e-30)
    u, s, vt = jnp.linalg.svd(matrix, full_matrices=False)
    gain = s/(s**2+(ridge*s[0])**2)
    return (vt.T @ (gain[:, None]*(u.T @ (rhs/norms)))) * norms


def train(cfg, net, cases, pilots, spec):
    samples = [student._samples(cfg, case, branch.UnitRawField(), False, cfg.core.grid_stage-1)
               for case in cases]
    scales = patch.chart_scales(cfg, cases[0], "stock")
    points, weights, targets, features = [], [], [], []
    batched = jax.jit(jax.vmap(lambda pt: columns(spec, pt, scales)))
    for case, sample in zip(cases, samples, strict=True):
        if not all(np.array_equal(a, b) for a,b in zip(scales, patch.chart_scales(cfg, case, "stock"), strict=True)):
            raise ValueError("shared overlap readout requires a common physical map")
        n = sample["n"]
        xyz = patch._xyz(sample["x"][:n], sample["t"][:n], sample["geometry"])
        delta_z = xyz[:, 2, None] - np.asarray(scales[3])[:2]
        r = np.hypot(xyz[:, 0, None], delta_z)
        lo = np.array((scales[4].R1_0, scales[4].R1_1))
        hi = np.array((scales[4].R2_0, scales[4].R2_1))
        active = np.any((r > lo) & (r < hi), axis=1) & (sample["weight"] > 0)
        points.append(xyz[active])
        weights.append(sample["weight"][active])
        targets.append(decoder._spatial_targets(sample, pilots)[:n][active])
        features.append(np.asarray(batched(points[-1])) / np.hypot(1.,sample["radius"][:n][active])[:,None,None])
    xyz = np.concatenate(points)
    w = np.concatenate(weights)[:,None]
    goal = np.concatenate(targets)
    design = np.concatenate(features)
    coeff = np.zeros(spec.shape)
    params = dict(c06_w=net.slopes, c06_b=net.offsets)
    for m in range(1+spec.azimuthal_degree):
        channels = slice(0,1) if m==0 else slice(2*m-1,2*m+1)
        parent_columns = patch._batched_columns(patch._column_kernel(net.spec,m), params, scales, xyz)
        delta = goal[:,channels]-np.tensordot(parent_columns, net.modes[m], axes=1)
        a = design[:,:,channels.start]*w
        rhs = delta.reshape(len(delta), -1)*w
        if not np.any(a):
            raise ValueError("no nonzero overlap training samples")
        result = np.asarray(_fit(jnp.asarray(a), jnp.asarray(rhs), spec.ridge))
        coeff[:,channels] = result.reshape(coeff[:,channels].shape)
        print(f"m={m} points={len(a)} remaining_weighted_rms_ratio={np.linalg.norm(rhs-a@result)/np.linalg.norm(rhs):.6g}",flush=True)
    return coeff


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config","parent-checkpoint","decoder","sensor-head","mode-input","settings","output"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args(argv)
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg,args.parent_checkpoint,for_training=True)
    net, info = decoder.load(cfg,parent,args.decoder)
    sensors.read(args.sensor_head,cfg,parent,args.decoder)
    with args.settings.open("rb") as stream:
        spec = Spec(**tomllib.load(stream))
    if spec.azimuthal_degree > net.spec.m_max:
        raise ValueError("overlap bandwidth exceeds the frozen stage")
    with np.load(args.mode_input,allow_pickle=False) as f:
        identity = json.loads(bytes(f["metadata_json"]))
        coordinate_map = identity.get("common_coordinate_map")
        expected = "pinndorama_mapped_pod_training_modes_v1" if coordinate_map else "pinndorama_native_pod_training_modes_v1"
        if (identity["format"] != expected or coordinate_map != info.get("common_coordinate_map") or
                any(identity[k] != info[k] for k in ("config_sha256","parent_sha256","table_sha256",
                                                      "manifest_sha256","branch_sha256"))):
            raise ValueError("overlap targets do not match the saved spatial decoder")
        raw = pn_model._float_array(f["raw_modes"],(branch.RANK,21,161,160),"fine POD modes")
        pilots = pn_native_map.spatial_pilots(raw, f["xx0"], f["xx1"], coordinate_map)
    cases,_ = pn_model.load_training_table(cfg)
    weights = train(cfg,net,[branch.corner(cases,q) for q in (1.,10.)],pilots,spec)
    meta = dict(format=FORMAT, spec=asdict(spec), parent_sha256=parent.sha256,
                config_sha256=checkpoint.sha256(args.config), decoder_sha256=checkpoint.sha256(args.decoder),
                sensor_head_sha256=checkpoint.sha256(args.sensor_head),
                mode_input_sha256=checkpoint.sha256(args.mode_input), settings_sha256=checkpoint.sha256(args.settings))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    digest = checkpoint._atomic_write_npz(args.output,dict(weights=weights,
                 metadata_json=np.frombuffer(checkpoint._json_bytes(meta),np.uint8)))
    load(cfg,parent,args.decoder,args.sensor_head,args.output)
    print(f"Reloaded overlap correction {digest}",flush=True)


if __name__ == "__main__":
    main()
