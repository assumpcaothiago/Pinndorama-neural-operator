"""Fit an additive near-puncture radial stage with frozen shared POD amplitudes."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import tomllib

import jax.numpy as jnp
import numpy as np

from . import checkpoint, pn_core, pn_model, pn_newton_student as student, pn_patch_student as patch
from . import pn_signed_spin_orbit, pn_snapshot_branch as branch, pn_snapshot_device as device
from . import pn_snapshot_patch as decoder, pn_snapshot_sensors as sensors
from .fourier_pilot_field import PilotInterpolator


def family_features(cfg, scales, settings):
    lo_q, hi_q = cfg.wide.q_range
    masses = (lo_q / (1 + lo_q), 1 / (1 + hi_q))
    spins = (max(map(abs, cfg.wide.heavy_spin_range)), max(map(abs, cfg.wide.light_spin_range)))
    width, unit = scales[1:3]
    n = settings["radial_count"]
    if n < 3 or not 0 < settings["min_horizon_fraction"] < settings["max_horizon_fraction"]:
        raise ValueError("radial stage requires ordered, positive scales and at least three knots")
    slopes, offsets = np.ones((3, n)), np.zeros((3, n))
    for i in range(2):
        horizon = pn_core.single_hole_horizon_radius(masses[i], spins[i])
        radii = horizon * np.geomspace(settings["min_horizon_fraction"], settings["max_horizon_fraction"], n)
        knots = width[i] * np.arcsinh(radii / unit[i])
        slopes[i] = 1 / np.gradient(knots)
        offsets[i] = -slopes[i] * knots
    return slopes, offsets


def layout(spec, m):
    params = patch._template(spec)
    return [params[key].shape[1:3] for key in patch.basis._parts(params, m, "cos")]


def active_columns(layouts):
    # The existing basis already contains a constant for every polar block.
    one = np.concatenate([np.tile(np.arange(nr) > 0, nk) for nk, nr in layouts])
    return np.r_[one, one, np.zeros_like(one)]


def joined(old, extra, original, addition, m):
    """Merge weights into the original logical order (constant, all core, all outer)."""
    first = old.reshape(3, -1, *old.shape[1:])
    more = extra.reshape(3, -1, *extra.shape[1:])
    blocks = []
    i = j = 0
    for (nk, nr), (new_nk, nb) in zip(layout(original, m), layout(addition, m), strict=True):
        if nk != new_nk or nb != addition.n_core + 1:
            raise ValueError("radial stage changed the polar or outer basis")
        a = first[:, i : i + nk * nr].reshape(3, nk, nr, *old.shape[1:])
        b = more[:, j : j + nk * nb].reshape(3, nk, nb, *extra.shape[1:])
        if np.any(b[:, :, 0] != 0.0) or np.any(b[2] != 0.0):
            raise ValueError("additive stage must leave original constants and exterior untouched")
        cut = original.n_core + 1
        blocks.append(
            np.concatenate((a[:, :, :cut], b[:, :, 1:], a[:, :, cut:]), axis=2).reshape(3, -1, *old.shape[1:])
        )
        i += nk * nr
        j += nk * nb
    return np.concatenate(blocks, axis=1).reshape(-1, *old.shape[1:])


def train(cfg, cases, net, pilots, settings):
    corners = [branch.corner(cases, q) for q in (1.0, 10.0)]
    samples = [student._samples(cfg, c, branch.UnitRawField(), False, cfg.core.grid_stage - 1) for c in corners]
    scales = patch.chart_scales(cfg, corners[0], "stock")
    targets = [decoder._spatial_targets(s, pilots) for s in samples]
    points = [patch._xyz(s["x"], s["t"], s["geometry"]) for s in samples]
    add = replace(net.spec, n_core=settings["radial_count"], n_outer=0)
    ws, bs = family_features(cfg, scales, settings)
    if settings["modes"] != [0, 2]:
        raise ValueError("registered GWJ-072 correction requires modes zero and two")
    old_params = dict(c06_w=net.slopes, c06_b=net.offsets)
    new_params = dict(c06_w=ws, c06_b=bs)
    merged, amplitudes = {}, {}
    for m, old in enumerate(net.modes):
        active = active_columns(layout(add, m))
        full = np.zeros((len(active), *old.shape[1:]))
        if m in settings["modes"]:
            cols, rhs = [], []
            constraints = ()
            channels = slice(0, 1) if m == 0 else slice(2 * m - 1, 2 * m + 1)
            for i, s in enumerate(samples):
                n = s["n"]
                oldmat = patch._batched_columns(patch._column_kernel(net.spec, m), old_params, scales, points[i])
                residual = (targets[i][:, channels] - np.tensordot(oldmat, old, axes=1)).reshape(len(oldmat), -1)
                del oldmat
                a = patch._batched_columns(patch._column_kernel(add, m), new_params, scales, points[i])[:, active]
                if i == 0 and m == 0:
                    # The chart partition vanishes identically at the outer sphere.
                    constraints = (jnp.asarray(a[n : n + 2]), jnp.zeros((2, residual.shape[1])))
                w = s["weight"][:, None]
                cols.append(w * a[:n])
                rhs.append(w * residual[:n])
            target = np.concatenate(rhs)
            scale = np.linalg.norm(target, axis=0)
            scale = np.where(scale > 0.0, scale, 1.0)
            weights = (
                np.asarray(device.fit(jnp.asarray(np.concatenate(cols)), jnp.asarray(target / scale), *constraints))
                * scale
            )
            full[active] = weights.reshape(-1, *old.shape[1:])
            amplitudes[str(m)] = scale.tolist()
        merged[f"m{m}"] = joined(old, full, net.spec, add, m)
    spec = replace(net.spec, n_core=net.spec.n_core + add.n_core)

    def join(a, b):
        return np.concatenate((a[:, : net.spec.n_core], b, a[:, net.spec.n_core :]), axis=1)

    merged.update(c06_w=join(net.slopes, ws), c06_b=join(net.offsets, bs))
    return spec, merged, amplitudes


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "parent-checkpoint", "decoder", "sensor-head", "mode-input", "settings", "output-dir"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args(argv)
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    net, meta = decoder.load(cfg, parent, args.decoder)
    head, head_meta = sensors.read(args.sensor_head, cfg, parent, args.decoder)
    with np.load(args.mode_input, allow_pickle=False) as f:
        source = json.loads(bytes(f["metadata_json"]))
        if source["format"] != "pinndorama_native_pod_training_modes_v1" or any(
            meta[k] != source[k]
            for k in ("branch_sha256", "manifest_sha256", "config_sha256", "parent_sha256", "table_sha256")
        ):
            raise ValueError("residual stage and frozen spatial modes have different sources")
        raw = pn_model._float_array(f["raw_modes"], (branch.RANK, 21, 161, 160), "fine POD")
        pilots = [PilotInterpolator(dict(xx0=f["xx0"], xx1=f["xx1"], raw_modes=v)) for v in raw]
    cases, _ = pn_model.load_training_table(cfg)
    with args.settings.open("rb") as stream:
        settings = tomllib.load(stream)
    spec, weights, amplitudes = train(cfg, cases, net, pilots, settings)
    info = dict(
        meta,
        trunk=asdict(spec),
        frozen_decoder_sha256=checkpoint.sha256(args.decoder),
        radial_stage=dict(
            settings_sha256=checkpoint.sha256(args.settings),
            amplitude_scales=amplitudes,
            mode_input_sha256=checkpoint.sha256(args.mode_input),
        ),
    )
    for arm, (hidden, coeff) in net.heads.items():
        weights[arm + "_hidden"] = hidden
        weights[arm + "_head"] = coeff
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "checkpoint.npz"
    digest = checkpoint._atomic_write_npz(
        path, dict(**weights, metadata_json=np.frombuffer(checkpoint._json_bytes(info), np.uint8))
    )
    decoder.load(cfg, parent, path)
    info = dict(head_meta, decoder_sha256=digest, frozen_sensor_head_sha256=checkpoint.sha256(args.sensor_head))
    path2 = args.output_dir / "sensor_head.npz"
    head_hash = checkpoint._atomic_write_npz(
        path2, dict(**head, metadata_json=np.frombuffer(checkpoint._json_bytes(info), np.uint8))
    )
    sensors.read(path2, cfg, parent, path)
    print(f"Reloaded radial stage {digest} and unchanged branch weights {head_hash}", flush=True)


if __name__ == "__main__":
    main()
