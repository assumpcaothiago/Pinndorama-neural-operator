"""Learn each equation-mode restriction independently before blending three spline trunks."""

import argparse
from dataclasses import asdict, dataclass, replace
from functools import lru_cache, partial
import json
from pathlib import Path
import tomllib

import jax
import jax.numpy as jnp
import numpy as np

from . import checkpoint, global_sampling, pn_core, pn_model, pn_native_map, pn_patch_student as patch
from . import pn_signed_spin_orbit, pn_snapshot_branch as branch, pn_snapshot_patch as decoder
from . import pn_snapshot_sensors as sensors

FORMAT = "pinndorama_snapshot_chart_restrictions_v1"


@dataclass(frozen=True)
class Spec:
    radial_count: int
    polar_count: int
    azimuthal_degree: int
    radial_samples: int
    polar_samples: int
    horizon_fraction: float
    outer_scale_fraction: float
    ridge: float
    fit_inactive_exterior: bool = False
    outer_taper_count: int | None = None

    def __post_init__(self):
        if not (4 <= self.radial_count <= self.radial_samples and 4 <= self.polar_count <= self.polar_samples
                and 0 <= self.azimuthal_degree <= 10 and 0 < self.horizon_fraction <= 1
                and 0 < self.outer_scale_fraction < 1 and 0 < self.ridge < 1):
            raise ValueError("invalid three-chart spline specification")
        if self.outer_taper_count is not None and self.outer_taper_count < 4:
            raise ValueError("outer taper scale requires at least four radial knots")

    @property
    def taper_count(self):
        return self.radial_count if self.outer_taper_count is None else self.outer_taper_count

    @property
    def shape(self):
        return (3, self.radial_count, self.polar_count, 2*self.azimuthal_degree+1, branch.RANK)


@lru_cache(maxsize=16)
def knots(n, polar):
    inner = np.linspace(0., 1., n-2)[1:-1]
    if polar:
        inner = (1 - np.cos(np.pi*inner))/2
    return np.r_[np.zeros(4), inner, np.ones(4)]


def spline(x, n, polar=False):
    """Active indices and values of the four clamped cubic B-splines."""
    k = jnp.asarray(knots(n, polar))
    x = jnp.clip(x, 0., 1.)
    i = jnp.clip(jnp.searchsorted(k, x, side="right")-1, 3, n-1)
    values = [jnp.ones_like(x)]
    for degree in (1, 2, 3):
        new = []
        saved = 0.
        for j in range(degree):
            left = k[i+1-degree+j]
            right = k[i+j+1]
            ratio = values[j] / (right-left)
            new.append(saved + (right-x)*ratio)
            saved = (x-left)*ratio
        values = new + [saved]
    return i-3+jnp.arange(4), jnp.stack(values)


def basis_matrix(x, count, polar=False):
    indices, values = jax.vmap(lambda z: spline(z, count, polar))(jnp.asarray(x))
    return (jax.nn.one_hot(indices, count) * values[..., None]).sum(axis=1)


def taper(t):
    t = jnp.clip(t, 0., 1.)
    return t**3 * (10 - 15*t + 6*t*t)


def shell_factors(radius, scale, maximum, n, outer):
    t = jnp.log1p((radius/scale)**2) / jnp.log1p((maximum/scale)**2)
    # Angular coordinates can be continued arbitrarily in this constant-zero central ball.
    central = taper((radius - .01*scale)/(.01*scale))
    return t, central * jnp.where(outer, taper((1-t)*(n-1)), 1.)


def geometry(cfg, case, spec):
    q0, q1 = cfg.wide.q_range
    mass = (q0/(1+q0), 1/(1+q1))
    spin = (max(map(abs, cfg.wide.heavy_spin_range)), max(map(abs, cfg.wide.light_spin_range)))
    scales = patch.chart_scales(cfg, case, "stock")
    physical = pn_model.geometry_for_input(cfg, case.inputs)
    radii = np.array((scales[4].R2_0, scales[4].R2_1, physical.AMAX))
    units = np.array([*(spec.horizon_fraction*pn_core.single_hole_horizon_radius(m, s)
                        for m, s in zip(mass, spin, strict=True)), spec.outer_scale_fraction*case.inputs[1]])
    return scales, radii, units


def interpolate(spec, xyz, scales, radii, units, weights):
    window = patch.jax_operator.partition_weights(xyz, scales[4], scales[3][0])
    def local(center, maximum, unit, outer, w):
        dz = xyz[2] - center
        # Signed rho at the phi=0 meridian is the regular Fourier numerator here.
        rho = xyz[0]
        radius = jnp.sqrt(jnp.maximum(rho*rho + dz*dz, (.005*unit)**2))
        t, gate = shell_factors(radius, unit, maximum, spec.taper_count, outer)
        ir, br = spline(t, spec.radial_count)
        ia, ba = spline((1+dz/radius)/2, spec.polar_count, True)
        values = jnp.einsum("r,a,ra...->...", br, ba, w[ir[:,None], ia[None,:]])
        power = jnp.ones_like(rho)
        factors = [power]
        for _ in range(spec.azimuthal_degree):
            power = power * (rho / radius)
            factors.extend((power, power))
        harmonics = jnp.stack(factors)
        return gate * (harmonics.reshape((-1,) + (1,)*(values.ndim-1))) * values
    local_modes = jax.vmap(local)(jnp.asarray(scales[3]), radii, units, jnp.array([False,False,True]), weights)
    return jnp.tensordot(window, local_modes, axes=1)


@partial(jax.jit, static_argnums=(0,))
def physical_modes(spec, xyz, scales, radii, units, weights):
    def point(p):
        return interpolate(spec,p,scales,radii,units,weights)*jax.lax.rsqrt(1+p@p)
    return jax.vmap(point)(xyz)


@dataclass(frozen=True)
class Stage:
    spec: Spec
    radii: object
    units: object
    weights: object

    def raw(self, xyz, scales):
        return interpolate(self.spec, xyz, scales, self.radii, self.units, self.weights)

    def prepare(self, predictor, amplitudes):
        return replace(predictor, patch=ChartReadout(predictor.patch, self,
                                                     jnp.tensordot(self.weights, amplitudes, axes=1)))


class ChartReadout(patch.Readout):
    def __init__(self, previous, stage, weights):
        self.previous = previous
        self.spec = previous.spec
        self.geometry = previous.geometry
        self.scales = previous.scales
        self.stage = stage
        self.chart_weights = weights

    def modes(self, x, t):
        xyz = patch._xyz(jnp.asarray(x), jnp.asarray(t), self.geometry, jnp)
        s = self.stage
        delta = physical_modes(s.spec, xyz, self.scales, s.radii, s.units, self.chart_weights)
        return self.previous.modes(x,t).at[:, :delta.shape[1]].add(delta)


def load(cfg, parent, decoder_path, sensor_path, stage_path):
    with np.load(stage_path, allow_pickle=False) as f:
        if set(f.files) != {"metadata_json","weights","radii","units"} or f["metadata_json"].dtype != np.uint8:
            raise ValueError("invalid chart-restriction checkpoint layout")
        meta = json.loads(bytes(f["metadata_json"]))
        if (meta["format"] != FORMAT or meta["parent_sha256"] != parent.sha256
                or meta["config_sha256"] != checkpoint.sha256(cfg.path)
                or meta["decoder_sha256"] != checkpoint.sha256(decoder_path)
                or meta["sensor_head_sha256"] != checkpoint.sha256(sensor_path)):
            raise ValueError("chart restriction and frozen prefix differ")
        spec = Spec(**meta["spec"])
        radii, units = [pn_model._float_array(f[k], (3,), k) for k in ("radii","units")]
        if np.any(units <= 0) or np.any(radii <= units):
            raise ValueError("invalid chart radii or scales")
        return Stage(spec,radii,units,pn_model._float_array(f["weights"],spec.shape,"chart weights"))


@jax.jit
def ridge_fit(a, rhs, ridge):
    u, singular, vt = jnp.linalg.svd(a, full_matrices=False)
    gain = singular / (singular**2 + (ridge * singular[0])**2 + 1.e-40)
    return (vt.T * gain) @ (u.T @ rhs)


def fit(cfg, case, net, pilots, spec):
    physical = pn_model.geometry_for_input(cfg, case.inputs)
    scales, radii, units = geometry(cfg, case, spec)
    centers = np.asarray(scales[3])
    t = (np.arange(spec.radial_samples)+.5)/spec.radial_samples
    angle = (np.arange(spec.polar_samples)+.5)*np.pi/spec.polar_samples
    mu, sn = np.cos(angle), np.sin(angle)
    radial_basis = basis_matrix(t, spec.radial_count)
    polar_basis = basis_matrix((1+mu)/2, spec.polar_count, True)
    # Shared factorization across all right-hand sides on a given chart radial ring.
    angular_fit = jax.jit(jax.vmap(ridge_fit, in_axes=(0,0,None)))
    weights = np.zeros(spec.shape)
    params = dict(c06_w=net.slopes,c06_b=net.offsets)
    partition = jax.jit(jax.vmap(lambda pt: patch.jax_operator.partition_weights(pt,scales[4],centers[0])))
    for i, (center, maximum, unit) in enumerate(zip(centers,radii,units,strict=True)):
        radii_used = unit * np.sqrt(np.expm1(t*np.log1p((maximum/unit)**2)))
        r = radii_used[:,None]
        xyz = np.column_stack(((r*sn).ravel(), np.zeros(r.size*sn.size), (center+r*mu).ravel()))
        x, theta = global_sampling.native_meridian(xyz[:,0],xyz[:,2],physical)
        env = np.sqrt(1+np.sum(xyz**2,axis=1))
        # Learn raw regular fields; the original raw/sqrt(1+r^2) transform is applied after blending.
        target = np.stack([pilot.modes(x,theta)[:,:1+2*spec.azimuthal_degree] for pilot in pilots],axis=-1)
        share = np.asarray(partition(xyz))[:,i].reshape(len(t),len(angle))
        # Each active chart sees the full restricted field. Omit interior parts hidden from the exterior.
        active = np.ones_like(share) if i == 2 and spec.fit_inactive_exterior else (share > 1.e-10)
        w = np.sqrt(sn[None,:] * active)
        gate = shell_factors(jnp.asarray(radii_used),unit,maximum,spec.taper_count,i==2)[1]
        radial = radial_basis * gate[:,None]
        for m in range(spec.azimuthal_degree+1):
            sl = slice(0,1) if m==0 else slice(2*m-1,2*m+1)
            old = patch._batched_columns(patch._column_kernel(net.spec,m),params,scales,xyz)
            pred = np.tensordot(old,net.modes[m],axes=1)
            residual = (target[:,sl]-pred*env[:,None,None]).reshape(len(t),len(angle),-1)
            norm = np.maximum(np.sqrt(np.mean(residual**2,axis=(0,1))),1.e-30)
            a = polar_basis[None,:,:] * jnp.asarray(w * sn[None,:]**m)[:,:,None]
            b = jnp.asarray((residual/norm)*w[:,:,None])
            polar_coeff = angular_fit(a,b,spec.ridge)
            answer = ridge_fit(radial,polar_coeff.reshape(len(t),-1),spec.ridge)
            answer = np.asarray(answer).reshape(spec.radial_count,spec.polar_count,-1)*norm
            weights[i,:,:,sl] = answer.reshape(weights[i,:,:,sl].shape)
        print("learned chart",i,"max coefficient",np.max(abs(weights[i])),flush=True)
    return Stage(spec,radii,units,weights)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config","parent-checkpoint","decoder","sensor-head","mode-input","settings","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    args = parser.parse_args(argv)
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg,args.parent_checkpoint,for_training=True)
    net, info = decoder.load(cfg,parent,args.decoder)
    sensors.read(args.sensor_head,cfg,parent,args.decoder)
    with args.settings.open("rb") as stream:
        spec = Spec(**tomllib.load(stream))
    with np.load(args.mode_input,allow_pickle=False) as f:
        identity=json.loads(bytes(f["metadata_json"]))
        coordinate_map=identity.get("common_coordinate_map")
        expected="pinndorama_mapped_pod_training_modes_v1" if coordinate_map else "pinndorama_native_pod_training_modes_v1"
        if (identity["format"] != expected or coordinate_map != info.get("common_coordinate_map")
                or any(identity[k]!=info[k] for k in ("config_sha256","parent_sha256","table_sha256",
                                                      "manifest_sha256","branch_sha256"))):
            raise ValueError("chart targets differ from the frozen network")
        modes=pn_model._float_array(f["raw_modes"],(branch.RANK,21,161,160),"fine POD")
        pilots=pn_native_map.spatial_pilots(modes,f["xx0"],f["xx1"],coordinate_map)
    cases,_=pn_model.load_training_table(cfg)
    stage=fit(cfg,branch.corner(cases,10.),net,pilots,spec)
    meta=dict(format=FORMAT,spec=asdict(spec),parent_sha256=parent.sha256,config_sha256=checkpoint.sha256(cfg.path),
              decoder_sha256=checkpoint.sha256(args.decoder),sensor_head_sha256=checkpoint.sha256(args.sensor_head),
              settings_sha256=checkpoint.sha256(args.settings),mode_input_sha256=checkpoint.sha256(args.mode_input))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    digest=checkpoint._atomic_write_npz(args.output,dict(weights=stage.weights,radii=stage.radii,units=stage.units,
                      metadata_json=np.frombuffer(checkpoint._json_bytes(meta),np.uint8)))
    load(cfg,parent,args.decoder,args.sensor_head,args.output)
    print("Reloaded three spline restrictions",digest,flush=True)


if __name__ == "__main__":
    main()
