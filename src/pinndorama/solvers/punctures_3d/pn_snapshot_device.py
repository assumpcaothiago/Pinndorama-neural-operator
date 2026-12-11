"""Train the three-patch spatial decoder using device-resident float64 designs and QR/SVD solves."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
import tomllib

import jax
import jax.numpy as jnp
import numpy as np

from . import checkpoint, pn_model, pn_native_map, pn_newton_student as student, pn_patch_student as patch
from . import pn_signed_spin_orbit, pn_snapshot_branch as branch, pn_snapshot_patch as decoder


@jax.jit
def fit(matrix, targets, rows=None, values=None):
    """Reduce the tall augmented design by QR, then solve its constrained SVD on device."""
    scale = jnp.maximum(jnp.linalg.norm(matrix, axis=0), 1e-30)
    nc = matrix.shape[1]
    reduced = jnp.linalg.qr(jnp.column_stack((matrix/scale, targets)), mode="r")
    a, b = reduced[:, :nc], reduced[:, nc:]
    if rows is not None:
        c = rows/scale
        norm = jnp.linalg.norm(c, axis=1, keepdims=True)
        u, s, vt = jnp.linalg.svd(c/norm, full_matrices=True)
        particular = vt[:len(s)].T @ ((u.T @ (values/norm))/s[:, None])
        null = vt[len(s):].T
        b = b - a @ particular
        a = a @ null
    u, s, vt = jnp.linalg.svd(a, full_matrices=False)
    keep = s > 1.e-10*s[0]
    inv = jnp.where(keep, 1./jnp.where(keep, s, 1.), 0.)
    result = (vt.T*inv) @ (u.T @ b)
    if rows is not None:
        result = particular + null @ result
    return result/scale[:, None]


def train(cfg, cases, spec, modes, x, t, slopes, offsets, coordinate_map=None, *, corrector=None):
    c = [branch.corner(cases, q) for q in (1., 10.)]
    samples = [student._samples(cfg, case, branch.UnitRawField(), False, cfg.core.grid_stage-1) for case in c]
    scales = patch.chart_scales(cfg, c[0], "stock")
    if not all(np.array_equal(a, b) for a, b in zip(scales, patch.chart_scales(cfg, c[1], "stock"), strict=True)):
        raise ValueError("device decoder requires common chart geometry")
    pilots = pn_native_map.spatial_pilots(modes, x, t, coordinate_map)
    targets = [jnp.asarray(decoder._spatial_targets(s, pilots)) for s in samples]
    xyz = [jnp.asarray(patch._xyz(s["x"], s["t"], s["geometry"])) for s in samples]
    weights = {}
    for m in range(spec.m_max+1):
        fn = patch._column_kernel(spec, m)
        channels = slice(0, 1) if m == 0 else slice(2*m-1, 2*m+1)
        designs, rhs = [], []
        limits = ()
        for i, s in enumerate(samples):
            # Maps on all meridians stay on device through normalization and the dense solve.
            mat = fn(slopes, offsets, scales, xyz[i])
            vals = targets[i][:, channels].reshape(mat.shape[0], -1)
            n = s["n"]
            if i == 0 and m == 0:
                def constraint(a):
                    return jnp.vstack((a[n:n+2], jnp.asarray(s["quadrature"]) @ a[n+2:]))
                limits = (constraint(mat), constraint(vals))
            w = jnp.asarray(s["weight"][:, None])
            designs.append(w*mat[:n])
            rhs.append(w*vals[:n])
        start = perf_counter()
        matrix, target = jnp.concatenate(designs), jnp.concatenate(rhs)
        answer = np.asarray(fit(matrix, target, *limits) if corrector is None else corrector(m, matrix, target, limits))
        if not np.isfinite(answer).all():
            raise FloatingPointError("invalid constrained three-patch solution")
        weights[f"m{m}"] = answer.reshape(len(answer), 1 if m == 0 else 2, len(modes))
        print(f"mode={m} device_fit_seconds={perf_counter()-start:.3f}", flush=True)
    return weights


def verify_modes(cfg, cases, reference, candidate):
    """Compare every spatial output on shifted points before any branch amplitude can mask an error."""
    if (candidate.spec != reference.spec or not np.array_equal(candidate.slopes, reference.slopes)
            or not np.array_equal(candidate.offsets, reference.offsets)):
        raise ValueError("expected the same GWJ-065 tanh features")
    case = branch.corner(cases, 10.)
    sample = student._samples(cfg, case, branch.UnitRawField(), True)
    xyz = patch._xyz(sample["x"], sample["t"], sample["geometry"])
    scales = patch.chart_scales(cfg, case, "stock")
    params = {"c06_w": candidate.slopes, "c06_b": candidate.offsets}
    error, energy = np.zeros(branch.RANK), np.zeros(branch.RANK)
    focus_max = 0.
    n = sample["n"]
    for m, (w0, w1) in enumerate(zip(reference.modes, candidate.modes, strict=True)):
        fn = patch._column_kernel(candidate.spec, m)
        columns = patch._batched_columns(fn, params, scales, xyz)
        a, b = [np.tensordot(columns, w, axes=1) for w in (w0, w1)]
        if m == 0:
            focus_max = float(np.abs(a[n:n+2]-b[n:n+2]).max())
        w = sample["weight"][:, None, None] / (np.sqrt(2.) if m else 1.)
        error += np.sum((w*(a[:n]-b[:n]))**2, axis=(0, 1))
        energy += np.sum((w*a[:n])**2, axis=(0, 1))
    return dict(shifted_mode_relative=np.sqrt(error/energy).tolist(), focal_max_absolute=focus_max)


def align_branch(original, retrained, metric_path):
    """Express a freshly trained branch in the physical basis used by the compact mode tensor."""
    with (np.load(original, allow_pickle=False) as src, np.load(retrained, allow_pickle=False) as new,
          np.load(metric_path, allow_pickle=False) as metric):
        if (bytes(src["metadata_json"]) != bytes(new["metadata_json"])
                or bytes(src["metadata_json"]) != bytes(metric["metadata_json"])
                or not np.array_equal(src["rows"], new["rows"])):
            raise ValueError("retrained branch and fixed-mode tensor require the same full training problem")
        a, b = src["mix"], new["mix"]
        gram = metric["gram"]
        change = b.T @ gram @ a
        eye = np.eye(a.shape[1])
        for overlap in (a.T @ gram @ a, b.T @ gram @ b, change.T @ change):
            np.testing.assert_allclose(overlap, eye, rtol=0, atol=2e-8,
                                       err_msg="the two POD bases do not span the same physical subspace")
        heads = {}
        for arm in branch.ARMS:
            heads[arm+"_hidden"] = new[arm+"_hidden"]
            heads[arm+"_head"] = new[arm+"_head"] @ change
    return heads


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "train"))
    for key in ("config", "parent-checkpoint", "branch", "manifest", "mode-input"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--trunk-settings", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--reference-decoder", type=Path, help="compare all spatial modes to the matched CPU checkpoint")
    p.add_argument("--prior-band-decoder", type=Path, help="reuse the first POD band's exact spatial features")
    p.add_argument("--retrained-branch", type=Path, help="use the independently trained parameter branch of this allocation")
    p.add_argument("--physical-metric", type=Path, help="physical snapshot Gram for aligning two trained POD bases")
    args = p.parse_args(argv)
    if (args.retrained_branch is None) != (args.physical_metric is None):
        p.error("--retrained-branch and --physical-metric must be supplied together")
    cfg = pn_model.load_config(args.config)
    cases, _ = pn_model.load_training_table(cfg)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    identity = dict(format="pinndorama_native_pod_training_modes_v1", branch_sha256=checkpoint.sha256(args.branch),
                    manifest_sha256=checkpoint.sha256(args.manifest), parent_sha256=parent.sha256,
                    config_sha256=checkpoint.sha256(cfg.path), table_sha256=checkpoint.sha256(cfg.table_path))
    manifest = json.loads(args.manifest.read_text())
    sampling = branch.sampling_settings(manifest)
    if sampling is not None:
        common = pn_native_map.axes(branch.corner(cases, 10.), sampling)
        identity.update(format="pinndorama_mapped_pod_training_modes_v1", common_coordinate_map=pn_native_map.map_record(common))
    if args.action == "prepare":
        modes, x, t, _, _ = decoder.collect(cfg, parent, args.branch, args.manifest, cases)
        args.mode_input.parent.mkdir(parents=True, exist_ok=True)
        digest = checkpoint._atomic_write_npz(args.mode_input, dict(xx0=x, xx1=t, raw_modes=modes,
                                              metadata_json=np.frombuffer(checkpoint._json_bytes(identity), np.uint8)))
        print(f"Prepared training mode tensor {digest}", flush=True)
        return
    if args.trunk_settings is None or args.output is None:
        p.error("train requires --trunk-settings and --output")
    nr, nt, _ = manifest.get("grid_shape", (96, 96, 32))
    with np.load(args.mode_input, allow_pickle=False) as f:
        if json.loads(bytes(f["metadata_json"])) != identity:
            raise ValueError("POD training tensor does not match the spatial modes, sources or parent")
        modes = pn_model._float_array(f["raw_modes"], (branch.RANK, 21, nr+1, nt), "modes")
        x = pn_model._float_array(f["xx0"], (nr,), "xx0")
        t = pn_model._float_array(f["xx1"], (nt,), "xx1")
        np.testing.assert_allclose(x, (np.arange(nr)+.5)/nr, rtol=0, atol=2e-15)
        np.testing.assert_allclose(t, (np.arange(nt)+.5)*np.pi/nt, rtol=0, atol=2e-15)
    with np.load(args.branch, allow_pickle=False) as f:
        info = json.loads(bytes(f["metadata_json"]))
        if any(info[k] != identity[k] for k in ("config_sha256", "parent_sha256", "manifest_sha256", "table_sha256")):
            raise ValueError("incompatible parameter branch source")
        weights = {key: f[key] for arm in branch.ARMS for key in (arm+"_hidden", arm+"_head")}
    if args.retrained_branch is not None:
        weights = align_branch(args.branch, args.retrained_branch, args.physical_metric)
        info["parameter_branch_sha256"] = checkpoint.sha256(args.retrained_branch)
        info["physical_metric_sha256"] = checkpoint.sha256(args.physical_metric)
    with args.trunk_settings.open("rb") as stream:
        spec = patch.Trunk(**tomllib.load(stream))
    if spec.m_max != 10 or not jax.config.x64_enabled:
        raise ValueError("the device replay requires all ten azimuthal harmonics and JAX float64")
    print(f"backend={jax.default_backend()} x64={jax.config.x64_enabled}", flush=True)
    control = None
    if args.prior_band_decoder is not None:
        if args.reference_decoder is not None:
            p.error("specify one source for the frozen radial features")
        prior, meta = decoder.load(cfg, parent, args.prior_band_decoder)
        if (prior.spec != spec or info.get("mode_offset") != branch.RANK
                or info.get("prior_branch_sha256") != meta["branch_sha256"]):
            raise ValueError("spatial tail is bound to a different first POD band")
        slopes, offsets = prior.slopes, prior.offsets
        info["frozen_features_decoder_sha256"] = checkpoint.sha256(args.prior_band_decoder)
    elif args.reference_decoder is not None:
        control, meta = decoder.load(cfg, parent, args.reference_decoder)
        if control.spec != spec or meta["branch_sha256"] != identity["branch_sha256"]:
            raise ValueError("reference decoder requires the same trunk and POD amplitudes")
        # A fixed-feature comparison needs the realized weights, including their last bits.
        # Even with the same seed, CPU and GPU arithmetic can round the offsets differently.
        slopes, offsets = control.slopes, control.offsets
        info["frozen_features_decoder_sha256"] = checkpoint.sha256(args.reference_decoder)
    else:
        params = patch._template(spec)
        slopes, offsets = params["c06_w"], params["c06_b"]
    start = perf_counter()
    coordinate_map = identity.get("common_coordinate_map")
    weights.update(train(cfg, cases, spec, modes, x, t, jnp.asarray(slopes), jnp.asarray(offsets), coordinate_map))
    if coordinate_map:
        info["common_coordinate_map"] = coordinate_map
    weights.update(c06_w=np.asarray(slopes), c06_b=np.asarray(offsets))
    info = dict(info, format=decoder.FORMAT, trunk=asdict(spec), branch_sha256=identity["branch_sha256"],
                hidden_width=weights["learned_hidden"].shape[0], linear_algebra="float64_augmented_qr_svd",
                mode_input_sha256=checkpoint.sha256(args.mode_input))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    digest = checkpoint._atomic_write_npz(args.output, dict(**weights, metadata_json=np.frombuffer(checkpoint._json_bytes(info), np.uint8)))
    net, _ = decoder.load(cfg, parent, args.output)
    print(f"reloaded={digest} fit_and_save_seconds={perf_counter()-start:.3f}", flush=True)
    if control is not None:
        print(json.dumps(verify_modes(cfg, cases, control, net)), flush=True)


if __name__ == "__main__":
    main()
