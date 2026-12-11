"""Stream horizon-adapted equation targets directly into the five frozen GWJ-074 POD frames."""

import argparse
import hashlib
import json
from pathlib import Path
import tomllib

import numpy as np

from . import checkpoint, config, pn_inputs, pn_model, pn_native_map, pn_native_sampling, pn_native_stencil
from . import (
    pn_newton_branch,
    pn_newton_branch_train,
    pn_newton_full_train,
    pn_newton_student,
    pn_newton_teacher,
)
from . import pn_signed_spin_orbit, pn_snapshot_branch as branch

FOLDS = ("fold_0", "fold_1", "fold_2", "fold_3", "full")
SAMPLES = ("x", "t", "radius", "weight", "quadrature")
SHAPES = dict(inputs=(8,), amplitudes=(5, 24), sensors=(96,), energy=(), foci=(2,), baseline=(2,), outer=())
TEMPLATE = "pinndorama_g74_stream_basis_v1"
ROW = "pinndorama_g74_stream_row_v1"
COLLECTION = "pinndorama_g74_stream_collection_v1"


def metadata(value):
    return np.frombuffer(checkpoint._json_bytes(value), dtype=np.uint8)


def read_metadata(data):
    item = data["metadata_json"]
    if item.dtype != np.uint8 or item.ndim != 1:
        raise ValueError("invalid streaming checkpoint metadata")
    return json.loads(bytes(item))


def prepare(args, cfg, parent, old_cases, source):
    manifest = json.loads(args.original_manifest.read_bytes())
    sampling = branch.sampling_settings(manifest)
    metric_path = args.original_snapshot / "metric.npz"
    sources = dict(
        config_sha256=checkpoint.sha256(cfg.path),
        parent_sha256=parent.sha256,
        table_sha256=checkpoint.sha256(cfg.table_path),
        manifest_sha256=checkpoint.sha256(args.original_manifest),
    )
    if (
        sampling is None
        or manifest["config_sha256"] != sources["config_sha256"]
        or manifest["parent_sha256"] != parent.sha256
        or manifest["pn_table_sha256"] != sources["table_sha256"]
        or manifest["settings_sha256"] != source["target_settings_sha256"]
        or len(manifest["cases"]) != len(old_cases)
    ):
        raise ValueError("original mapped equation sources differ")
    with np.load(metric_path, allow_pickle=False) as data:
        meta = read_metadata(data)
        if any(meta.get(k) != v for k, v in sources.items()) or meta.get("rank") != 24:
            raise ValueError("old physical metric does not match the supplied inputs")
        gram = pn_model._float_array(data["gram"], (283, 283), "original physical metric")
    sample = pn_newton_student._samples(cfg, branch.corner(old_cases, 10), branch.UnitRawField(), False)
    features = []
    for i, (case, rec) in enumerate(zip(old_cases, manifest["cases"], strict=True)):
        if rec["index"] != i or not np.array_equal(case.inputs, rec["inputs"]):
            raise ValueError("source manifest order differs from the original binary table")
        path = args.original_manifest.parent / f"node_{i:04d}.npz"
        field, sha = pn_newton_branch_train._teacher(
            cfg,
            parent,
            path,
            case,
            sources["table_sha256"],
            i,
            grid_shape=manifest["grid_shape"],
            sampling_settings=sampling,
            settings_sha256=manifest["settings_sha256"],
        )
        if sha != rec["sha256"]:
            raise ValueError(f"original target checksum mismatch at row {i}")
        features.append(branch.features(sample, field.modes(sample["x"], sample["t"]))[0])
    features = np.stack(features)
    np.testing.assert_allclose(features @ features.T, gram, rtol=2e-11, atol=1e-12)
    labels = pn_newton_full_train.labels(np.array([c.inputs for c in old_cases]))
    frame, fold_sha = [], []
    for i, name in enumerate(FOLDS):
        path = args.original_snapshot / (name + ".npz")
        rows = np.arange(283) if name == "full" else np.flatnonzero(labels != i)
        with np.load(path, allow_pickle=False) as data:
            if read_metadata(data) != meta or not np.array_equal(rows, data["rows"]):
                raise ValueError(f"unmatched original physical mode orientation at {name}")
            mix = pn_model._float_array(data["mix"], (len(rows), 24), "mode mixtures")
        modes = mix.T @ features[rows]
        np.testing.assert_allclose(features @ modes.T, gram[:, rows] @ mix, rtol=2e-7, atol=3e-12)
        frame.append(modes)
        fold_sha.append(checkpoint.sha256(path))
    values = {k: np.asarray(sample[k], dtype=np.float64) for k in SAMPLES}
    info = dict(
        source,
        format=TEMPLATE,
        metric_sha256=checkpoint.sha256(metric_path),
        fold_sha256=fold_sha,
        fold_order=list(FOLDS),
        original_manifest_sha256=sources["manifest_sha256"],
    )
    args.templates.parent.mkdir(parents=True, exist_ok=True)
    print(
        "templates",
        checkpoint._atomic_write_npz(
            args.templates, dict(values, modes=np.stack(frame), metadata_json=metadata(info))
        ),
        flush=True,
    )


def payload_sha256(arrays):
    digest = hashlib.sha256()
    for name in sorted(SHAPES):
        digest.update(np.ascontiguousarray(arrays[name], dtype="<f8"))
    return digest.hexdigest()


def check_row(path, common, i, case):
    with np.load(path, allow_pickle=False) as f:
        info = read_metadata(f)
        expected = dict(common, format=ROW, index=i)
        if any(info.get(k) != v for k, v in expected.items()) or set(f.files) != set(SHAPES) | {
            "metadata_json"
        }:
            raise ValueError(f"incompatible compact equation row {i}")
        raw_sha = bytes.fromhex(info["raw_modes_sha256"])
        if len(raw_sha) != 32 or not 0 <= info["source_verification"] <= 1e-9:
            raise ValueError("missing native target digest")
        arrays = {
            k: np.array(pn_model._float_array(f[k], shape, k), copy=True) for k, shape in SHAPES.items()
        }
    if (
        payload_sha256(arrays) != info["payload_sha256"]
        or not np.array_equal(arrays["inputs"], case.inputs)
        or arrays["energy"] <= 0
        or max(np.sum(arrays["amplitudes"] ** 2, axis=1)) > arrays["energy"] * (1 + 1e-6)
    ):
        raise ValueError(f"invalid physical projection or binary ordering at row {i}")
    return arrays, raw_sha


def generation(args, cfg, parent, cases, settings, sample, frame, common):
    stop = len(cases) if args.stop is None else args.stop
    if not 0 <= args.start < stop <= len(cases):
        raise ValueError("invalid compact target interval")
    for i in range(args.start, stop):
        path = args.output_dir / f"node_{i:05d}.npz"
        case = cases[i]
        if not path.exists():
            maps = pn_native_map.axes(case, settings)
            frozen = pn_signed_spin_orbit.prepare(cfg, parent, case.inputs)
            state, _, _ = pn_native_sampling.mapped_state(
                cfg, parent, case, settings["fine"], maps, prepared=frozen
            )
            x, t, raw, diag = next(
                pn_newton_teacher.native_steps(
                    state, settings["m_max"], 1, mode_matrix=pn_native_stencil.matrix
                )
            )
            pilot = pn_native_map.MappedPilot(dict(xx0=x, xx1=t, raw_modes=raw), maps)
            signal, focus = branch.features(sample, pilot.modes(sample["x"], sample["t"]))
            info = dict(
                common,
                format=ROW,
                index=i,
                raw_modes_sha256=hashlib.sha256(np.ascontiguousarray(raw, dtype="<f8")).hexdigest(),
                source_verification=diag["source_relative_difference"],
            )
            arrays = dict(
                inputs=np.array(case.inputs),
                amplitudes=frame @ signal,
                energy=np.asarray(signal @ signal),
                foci=focus,
                outer=np.asarray(signal[-1]),
                baseline=np.asarray(frozen.focus()),
                sensors=np.asarray(pn_newton_branch.signature(cfg, parent, case.inputs, frozen)),
            )
            info["payload_sha256"] = payload_sha256(arrays)
            checkpoint._atomic_write_npz(path, dict(arrays, metadata_json=metadata(info)))
        check_row(path, common, i, case)
        if (i - args.start) % 16 == 0 or i + 1 == stop:
            print("verified compact row", i, "of", stop, flush=True)


def collect(args, cases, common):
    result = {k: np.empty((len(cases), *shape)) for k, shape in SHAPES.items()}
    raw = np.empty((len(cases), 32), dtype=np.uint8)
    digests = []
    for i, case in enumerate(cases):
        path = args.output_dir / f"node_{i:05d}.npz"
        arrays, digest = check_row(path, common, i, case)
        for k, values in arrays.items():
            result[k][i] = values
        raw[i] = np.frombuffer(digest, dtype=np.uint8)
        digests.append(checkpoint.sha256(path))
    result.update(
        indices=np.arange(len(cases), dtype=np.int64),
        raw_sha256=raw,
        metadata_json=metadata(dict(common, format=COLLECTION, row_sha256=digests, count=len(cases))),
    )
    print(
        "collected",
        len(cases),
        checkpoint._atomic_write_npz(args.output_dir / "collected.npz", result),
        flush=True,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "generate", "collect"))
    for key in ("config", "parent-checkpoint", "target-settings", "templates"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("original-snapshot", "original-manifest", "extra-table", "output-dir"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    args = parser.parse_args(argv)
    config.enable_jax_x64()
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    original, orbit = pn_model.load_training_table(cfg)
    source = dict(
        config_sha256=checkpoint.sha256(cfg.path),
        parent_sha256=parent.sha256,
        original_table_sha256=checkpoint.sha256(cfg.table_path),
        target_settings_sha256=checkpoint.sha256(args.target_settings),
    )
    settings = tomllib.loads(args.target_settings.read_text())
    if (
        len(original) != 283
        or settings.get("comparison") != "horizon_sampling"
        or settings["fine"] != [160, 160, 40]
        or settings["m_max"] != 10
        or settings["identity_spin"] != 0.9
        or settings["endpoint_power"] != 8
    ):
        raise ValueError("streamed targets require the original G74 mapped generation contract")
    if args.action == "prepare":
        if args.original_snapshot is None or args.original_manifest is None:
            parser.error("prepare requires --original-snapshot and --original-manifest")
        prepare(args, cfg, parent, original, source)
        return
    if args.extra_table is None or args.output_dir is None:
        parser.error("generate and collect require --extra-table and --output-dir")
    cases, extra_orbit = pn_inputs.load_table(args.extra_table)
    if extra_orbit != orbit or set(c.inputs for c in cases).intersection(c.inputs for c in original):
        raise ValueError("additional orbital physics differs or overlaps the original design")
    with np.load(args.templates, allow_pickle=False) as data:
        info = read_metadata(data)
        if (
            info["format"] != TEMPLATE
            or info["fold_order"] != list(FOLDS)
            or any(info.get(k) != v for k, v in source.items())
        ):
            raise ValueError("frozen projection templates do not match the target configuration")
        common = dict(
            info,
            templates_sha256=checkpoint.sha256(args.templates),
            extra_table_sha256=checkpoint.sha256(args.extra_table),
        )
        if args.action == "generate":
            sample = {k: data[k] for k in SAMPLES}
            sample["n"] = len(sample["weight"])
            frame = pn_model._float_array(
                data["modes"], (5, 24, 21 * sample["n"] + 3), "physical projection modes"
            )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.action == "generate":
        generation(args, cfg, parent, cases, settings, sample, frame, common)
    else:
        if args.start or args.stop is not None:
            parser.error("collect requires the entire additional table")
        collect(args, cases, common)


if __name__ == "__main__":
    main()
