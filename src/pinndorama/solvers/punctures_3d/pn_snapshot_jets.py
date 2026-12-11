"""Fit a frozen-feature spatial correction to mapped physical fields, Laplacians and outer Robin values."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import tomllib

import jax
import jax.numpy as jnp
import numpy as np

from ...reproducibility.compare import atomic_json
from ..punctures_3d_multipatch import config as patch_config
from . import checkpoint, global_sampling, operator, pn_model, pn_native_map
from . import pn_newton_branch_train, pn_patch_student as patch, pn_signed_spin_orbit
from . import pn_snapshot_audit as audit, pn_snapshot_branch as branch, pn_snapshot_device as device
from . import pn_snapshot_patch as decoder, pn_snapshot_sensors as sensors, pn_train
from .fourier_pilot_physics import _correction_operator_modes, _robin_modes


def jet_nodes(cfg, cases, count):
    chart = patch_config.load(cfg.run.source_path.parent / cfg.run.global_operator.patch_config)
    entries = []
    for q in (1., 10.):
        run, sampling = pn_train._case_grid(cfg, chart, branch.corner(cases, q))
        i = cfg.core.grid_stage - 1
        grid = global_sampling.build_global_patch_grid(run, run.architecture.stages[i], sampling,
                                                       run.global_operator.patch_counts[i], shifted=True)
        n = len(grid["w_int_2d"])
        if count < 2 or count + count // 4 > n:
            raise ValueError("insufficient distinct meridians for disjoint jet fitting and verification")
        # Deterministic, disjoint coverage of each ordered three-patch grid. Grid indices are spatial only.
        starts = np.arange(count) * n / count
        fit = (starts + .25 * n / count).astype(int)
        check = (starts[::4] + .75 * n / count).astype(int)
        idx = np.r_[fit, check]
        if np.unique(idx).size != len(idx):
            raise ValueError("jet fitting and check nodes overlap")
        entries.append(dict(x=grid["pde"]["xx0"][idx], t=grid["pde"]["xx1"][idx],
                            w=grid["w_int_2d"][idx] * np.sqrt(n / count), selected=np.arange(len(idx)) < count))
    interior = {key: np.concatenate([e[key] for e in entries]) for key in entries[0]}
    boundary = dict(x=grid["rob"]["xx0"], t=grid["rob"]["xx1"], w=grid["w_bc_1d"])
    return interior, boundary, run.geometry


def fingerprints(args, cfg, parent):
    return dict(format="pinndorama_mapped_physical_jet_targets_v1", settings_sha256=checkpoint.sha256(args.settings),
                manifest_sha256=checkpoint.sha256(args.manifest), branch_sha256=checkpoint.sha256(args.branch),
                config_sha256=checkpoint.sha256(cfg.path), table_sha256=checkpoint.sha256(cfg.table_path),
                parent_sha256=parent.sha256)


def prepare(args, cfg, parent, cases, settings):
    manifest = json.loads(args.manifest.read_text())
    sampling = branch.sampling_settings(manifest)
    identity = fingerprints(args, cfg, parent)
    if sampling is None or len(manifest["cases"]) != len(cases):
        raise ValueError("expected all 283 mapped target fields")
    with np.load(args.branch, allow_pickle=False) as f:
        meta = json.loads(bytes(f["metadata_json"]))
        if any(meta[key] != identity[key] for key in ("manifest_sha256", "parent_sha256", "config_sha256", "table_sha256")):
            raise ValueError("branch does not match the mapped target manifest")
        if not np.array_equal(f["rows"], np.arange(len(cases))):
            raise ValueError("jet modes require the full-design branch")
        mix = pn_model._float_array(f["mix"], (len(cases), branch.RANK), "mixtures")
    interior, boundary, geometry = jet_nodes(cfg, cases, settings["meridians_per_chart_grid"])
    pde = operator.precompute_2d_meridian_coefficients(interior["x"], interior["t"], geometry, compute_source=False)
    robin = operator.precompute_outer_robin_2d_coefficients(boundary["x"], boundary["t"], geometry)
    jlap = np.zeros((len(interior["x"]), 21, branch.RANK))
    bc = np.zeros((len(boundary["x"]), 21, branch.RANK))
    for i, (case, row) in enumerate(zip(cases, manifest["cases"], strict=True)):
        path = args.manifest.parent / f"node_{i:04d}.npz"
        pilot, digest = pn_newton_branch_train._teacher(cfg, parent, path, case, identity["table_sha256"], i,
                 grid_shape=manifest["grid_shape"], sampling_settings=sampling, settings_sha256=manifest["settings_sha256"])
        if row["index"] != i or row["inputs"] != list(case.inputs) or digest != row["sha256"]:
            raise ValueError(f"unverified equation source at row {i}")
        _, lap = _correction_operator_modes(pilot, pde)
        jlap += lap[:, :, None] * mix[i]
        bc += _robin_modes(pilot, robin)[:, :, None] * mix[i]
        if (i+1) % 50 == 0:
            print(f"Differentiated {i+1} mapped equation targets", flush=True)
    arrays = dict(jlap=jlap, robin=bc, jacobian=pde["J"], metadata_json=np.frombuffer(checkpoint._json_bytes(identity), np.uint8))
    for name, data in (("interior", interior), ("boundary", boundary)):
        arrays.update({name+"_"+key: value for key, value in data.items()})
    args.jet_data.parent.mkdir(parents=True, exist_ok=True)
    print("Prepared physical targets", checkpoint._atomic_write_npz(args.jet_data, arrays), flush=True)


def cartesian_columns(net, scales, geometry, x, t, m):
    params = {**patch._template(net.spec), "c06_w": net.slopes, "c06_b": net.offsets}
    polar = patch.basis._polar_count(params, m)

    def raw(rz):
        xyz = jnp.array([rz[0], 0., rz[1]])
        features = patch._features(params, xyz, scales, polar, m)
        return patch.basis._columns(params, m, "cos", features, 1.)

    kernel = jax.jit(jax.vmap(lambda rz: audit.cylindrical_ops(raw, rz, m)[1:]))
    points = patch._xyz(x, t, geometry)[:, (0, 2)]
    laps, boundaries = [], []
    for start in range(0, len(points), 96):
        block = points[start:start+96]
        tile = np.pad(block, ((0, 96-len(block)), (0, 0)), mode="edge")
        lap, robin = kernel(tile)
        laps.append(np.asarray(lap)[:len(block)])
        boundaries.append(np.asarray(robin)[:len(block)])
    return np.concatenate(laps), np.concatenate(boundaries)


def solve(args, cfg, parent, cases, settings):
    net, meta = decoder.load(cfg, parent, args.decoder)
    head, head_meta = sensors.read(args.sensor_head, cfg, parent, args.decoder)
    identity = fingerprints(args, cfg, parent)
    with np.load(args.jet_data, allow_pickle=False) as f:
        if json.loads(bytes(f["metadata_json"])) != identity:
            raise ValueError("incompatible physical jet data")
        data = {key: f[key] for key in f.files if key != "metadata_json"}
    with np.load(args.mode_input, allow_pickle=False) as f:
        source = json.loads(bytes(f["metadata_json"]))
        if (source["format"] != "pinndorama_mapped_pod_training_modes_v1"
                or any(meta[k] != source[k] or meta[k] != identity[k] for k in
                       ("branch_sha256", "manifest_sha256", "config_sha256", "parent_sha256", "table_sha256"))
                or meta["mode_input_sha256"] != checkpoint.sha256(args.mode_input)):
            raise ValueError("frozen stage does not use the supplied spatial and jet targets")
        modes, x, t = f["raw_modes"], f["xx0"], f["xx1"]
    common_map = source["common_coordinate_map"]
    corner = branch.corner(cases, 10.)
    scales = patch.chart_scales(cfg, corner, "stock")
    geo = pn_model.geometry_for_input(cfg, corner.inputs)
    sel = data["interior_selected"]
    n = len(sel)
    x_eval = np.r_[data["interior_x"], data["boundary_x"]]
    t_eval = np.r_[data["interior_t"], data["boundary_t"]]
    records = {}

    def correct(m, field, field_target, limits):
        base = jnp.asarray(net.modes[m]).reshape(field.shape[1], -1)
        delta_field = field_target - field @ base
        lap, rb = cartesian_columns(net, scales, geo, x_eval, t_eval, m)
        channels = slice(0, 1) if m == 0 else slice(2*m-1, 2*m+1)
        lap = jnp.asarray(lap[:n] * (data["jacobian"] * data["interior_w"])[:, None])
        rb = jnp.asarray(rb[n:] * data["boundary_w"][:, None])
        lt = jnp.asarray(data["jlap"][:, channels].reshape(n, -1) * data["interior_w"][:, None])
        rt = jnp.asarray(data["robin"][:, channels].reshape(len(rb), -1) * data["boundary_w"][:, None])
        residuals = (delta_field, lt-lap @ base, rt-rb @ base)
        fnorm, lnorm, rnorm = map(float, (jnp.linalg.norm(delta_field), jnp.linalg.norm(residuals[1][sel]),
                                         jnp.linalg.norm(residuals[2])))
        if not np.isfinite([fnorm, lnorm, rnorm]).all() or min(fnorm, lnorm, rnorm) <= 0:
            raise ValueError(f"zero or nonfinite physical residual scale for harmonic {m}")
        lw = settings["laplacian_relative_weight"] * fnorm / lnorm
        rw = settings["robin_relative_weight"] * fnorm / rnorm
        a = jnp.concatenate((field, lw*lap[sel], rw*rb))
        b = jnp.concatenate((residuals[0], lw*residuals[1][sel], rw*residuals[2]))
        c = (limits[0], jnp.zeros_like(limits[1])) if limits else ()
        delta = device.fit(a, b, *c)

        def ratio(residual, design):
            return float(jnp.linalg.norm(residual-design @ delta) / jnp.linalg.norm(residual))
        records[m] = dict(laplacian_scale=lw, robin_scale=rw, field=ratio(residuals[0], field),
                          train_jlap=ratio(residuals[1][sel], lap[sel]), check_jlap=ratio(residuals[1][~sel], lap[~sel]),
                          robin=ratio(residuals[2], rb))
        if c:
            records[m]["max_constraint_change"] = float(jnp.max(jnp.abs(c[0] @ delta)))
        print("Physical correction", m, records[m], flush=True)
        return base + delta

    start = perf_counter()
    weights = device.train(cfg, cases, net.spec, modes, x, t, net.slopes, net.offsets, common_map, corrector=correct)
    elapsed = perf_counter() - start
    with np.load(args.decoder, allow_pickle=False) as f:
        weights.update({name: f[name] for name in f.files if name not in weights and name != "metadata_json"})
    provenance = dict(frozen_decoder_sha256=checkpoint.sha256(args.decoder), jet_data_sha256=checkpoint.sha256(args.jet_data),
                      settings_sha256=identity["settings_sha256"])
    meta = dict(meta, jet_stage=provenance)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "checkpoint.npz"
    digest = checkpoint._atomic_write_npz(path, dict(**weights, metadata_json=np.frombuffer(checkpoint._json_bytes(meta), np.uint8)))
    decoder.load(cfg, parent, path)
    new_head_meta = dict(head_meta, decoder_sha256=digest, frozen_sensor_head_sha256=checkpoint.sha256(args.sensor_head))
    head_path = args.output_dir / "sensor_head.npz"
    checkpoint._atomic_write_npz(head_path, dict(**head, metadata_json=np.frombuffer(checkpoint._json_bytes(new_head_meta), np.uint8)))
    sensors.read(head_path, cfg, parent, path)
    atomic_json(args.output_dir/"fit.json", dict(records=records, train_seconds=elapsed, **provenance, decoder_sha256=digest))
    print("Reloaded physical-jet correction", digest, elapsed, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "train"))
    for key in ("config", "parent-checkpoint", "branch", "manifest", "settings", "jet-data"):
        p.add_argument("--"+key, type=Path, required=True)
    for key in ("decoder", "sensor-head", "mode-input", "output-dir"):
        p.add_argument("--"+key, type=Path)
    args = p.parse_args(argv)
    if args.action == "train" and any(a is None for a in (args.decoder, args.sensor_head, args.mode_input, args.output_dir)):
        p.error("training requires decoder, sensor head, mode input and output directory")
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    cases, _ = pn_model.load_training_table(cfg)
    with args.settings.open("rb") as f:
        settings = tomllib.load(f)
    if (settings["schema_version"] != 1 or len(cases) != 283 or settings["laplacian_relative_weight"] <= 0
            or settings["robin_relative_weight"] <= 0):
        raise ValueError("invalid physical jet specification or binary design")
    (prepare if args.action == "prepare" else solve)(args, cfg, parent, cases, settings)


if __name__ == "__main__":
    main()
