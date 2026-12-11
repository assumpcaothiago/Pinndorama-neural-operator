"""Paired equation targets on a disjoint subset of the 10,000-binary design."""
import argparse
import hashlib
from pathlib import Path
import tomllib

import numpy as np
from scipy.spatial import cKDTree

from . import checkpoint, config, pn_inputs, pn_model, pn_native_map, pn_native_sampling, pn_native_stencil
from . import pn_newton_teacher, pn_signed_spin_orbit, pn_snapshot_branch as branch
from . import pn_snapshot_charts, pn_snapshot_patch, pn_snapshot_sensors, pn_snapshot_stream as stream


def select_panel(rows, settings):
    """Farthest-point designs in five predeclared spin bands, split before solving."""
    values = np.asarray(rows)[:, [0, 4, 7]]
    x = np.column_stack((2*np.log10(values[:, 0])-1, values[:, 1:]/.9))
    light, heavy = np.abs(values[:, 1:]).T
    peak = np.maximum(light, heavy)
    weak, edge = settings["weak_limit"], settings["strong_limit"]
    masks = (peak <= weak, (weak < peak) & (peak <= edge), (light > edge) & (heavy <= edge),
             (heavy > edge) & (light <= edge), (light > edge) & (heavy > edge))
    rng = np.random.default_rng(settings["seed"])
    train, omitted, bands = [], [], np.full(len(x), -1, dtype=np.int64)
    for band, (mask, n_fit, n_omit) in enumerate(zip(masks, settings["fit"], settings["omit"], strict=True)):
        ids = np.flatnonzero(mask)
        if not 0 < n_fit + n_omit <= len(ids):
            raise ValueError("insufficient binaries in the requested band")
        candidates = x[ids]
        point = np.argmin(np.sum((candidates - candidates.mean(axis=0))**2, axis=1))
        distance = np.full(len(ids), np.inf)
        chosen = []
        for _ in range(n_fit+n_omit):
            chosen.append(ids[point])
            distance = np.minimum(distance, np.sum((candidates - candidates[point])**2, axis=1))
            distance[point] = -np.inf
            point = int(np.argmax(distance))
        members = rng.permutation(chosen)
        train.extend(members[:n_fit])
        omitted.extend(members[n_fit:])
        bands[members] = band
    indices = np.array(train + omitted)
    return indices, np.arange(len(indices)) < len(train), bands[indices]


def project(frame, signal):
    """Minimum physical-metric defect in the deployed chart span with both true foci fixed."""
    gram = frame @ frame.T
    if np.linalg.cond(gram) > 1.e8:
        raise ValueError("ill-conditioned deployed spatial Gram matrix")
    foci = frame[:, -3:-1]
    lift = np.linalg.solve(gram, foci)
    constrained = foci.T @ lift
    if np.linalg.cond(constrained) > 1.e8:
        raise ValueError("deployed spatial frame cannot distinguish the two foci")
    amplitude = np.linalg.solve(gram, frame @ signal)
    amplitude += lift @ np.linalg.solve(constrained, signal[-3:-1] - amplitude @ foci)
    np.testing.assert_allclose(amplitude @ foci, signal[-3:-1], rtol=1.e-11, atol=1.e-14)
    return amplitude


def deployed_frame(cfg, parent, decoder, head, chart, case, sample):
    net, _ = pn_snapshot_patch.load(cfg, parent, decoder)
    spatial = pn_snapshot_charts.load(cfg, parent, decoder, head, chart)
    frozen = pn_signed_spin_orbit.prepare(cfg, parent, case.inputs)
    frame = []
    for vector in np.eye(branch.RANK):
        field = pn_snapshot_patch.prepare_amplitudes(cfg, parent, net, case.inputs, vector, case, frozen)
        field = spatial.prepare(field, vector)
        physical = np.asarray(field.patch.modes(sample["x"], sample["t"]))
        raw = physical * np.hypot(1., sample["radius"])[:, None]
        frame.append(branch.features(sample, raw)[0])
    return np.stack(frame)


def geometry_key(cfg, case):
    scales = pn_snapshot_patch.patch.chart_scales(cfg, case, "stock")
    return np.concatenate([np.ravel(s) for s in scales] + [np.array([case.inputs[1]])])


def prepare(args, cfg, parent, cases, orbit, settings):
    rows = np.array([c.inputs for c in cases])
    indices, fit, bands = select_panel(rows, settings)
    unique = cKDTree(rows[:, [0, 4, 7]])
    if unique.query_pairs(1.e-12):
        raise ValueError("duplicated parameters in additional 9717-binary design")
    for table in args.exclusion_table:
        excluded, other = pn_inputs.load_table(table)
        xyz = np.array([c.inputs for c in excluded])[:, [0, 4, 7]]
        if other != orbit or np.any(unique.query(xyz)[0] <= 1.e-12):
            raise ValueError("reserved reference parameter or NRPyPN convention mismatch")
    original, other = pn_model.load_training_table(cfg)
    if other != orbit or np.any(unique.query(np.array([c.inputs for c in original])[:, [0, 4, 7]])[0] <= 1.e-12):
        raise ValueError("additional design overlaps the original 283 or uses different physics")
    common_geometry = geometry_key(cfg, cases[indices[0]])
    for i in indices:
        np.testing.assert_array_equal(geometry_key(cfg, cases[i]), common_geometry)
    with np.load(args.templates, allow_pickle=False) as data:
        source = stream.read_metadata(data)
        if source["parent_sha256"] != parent.sha256 or source["config_sha256"] != checkpoint.sha256(cfg.path):
            raise ValueError("G86 metric and fixed prior differ")
        sample = {k: data[k] for k in stream.SAMPLES}
        sample["n"] = len(sample["weight"])
        original_frame = data["modes"][-1]
    pack, meta = pn_snapshot_sensors.read(args.head, cfg, parent, args.decoder)
    if meta["stage_count"] != 4 or meta["extra_table_sha256"] != checkpoint.sha256(args.extra_table):
        raise ValueError("expected the matching 10,000-binary fourth-stage prefix")
    with np.load(args.collection, allow_pickle=False) as data:
        if checkpoint.sha256(args.collection) != meta["target_sha256"]:
            raise ValueError("fourth-stage parent is bound to a different coarse equation collection")
        np.testing.assert_array_equal(rows[indices], data["inputs"][indices])
        reading = data["sensors"][indices]
        base = data["baseline"][indices]
        coarse = data["amplitudes"][indices, -1]
        focus = data["foci"][indices]
    prefix = np.asarray(pn_snapshot_sensors.predict_amplitudes("conditioned", pack, rows[indices], reading))
    frame = deployed_frame(cfg, parent, args.decoder, args.head, args.chart, cases[indices[0]], sample)
    paths = ("config", "parent_checkpoint", "settings", "decoder", "head", "chart", "extra_table", "templates",
             "collection")
    info = {k: checkpoint.sha256(getattr(args, k)) for k in paths}
    info["exclusion_tables"] = [checkpoint.sha256(p) for p in args.exclusion_table]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint._atomic_write_npz(args.output_dir/"design.npz", dict(
        indices=indices, fit=fit, bands=bands, inputs=rows[indices], frame=frame, original_frame=original_frame,
        baseline=base, coarse=coarse, coarse_foci=focus, prefix=prefix, sensor_values=reading,
        **{k:sample[k] for k in stream.SAMPLES}, metadata_json=stream.metadata(info)))


def finite_estimate(coarse, fine, n_coarse, n_fine, n_target, power):
    """Predict the field on a specified finer mesh with the signed paired difference."""
    factor = (1. - (n_fine/n_target)**power) / ((n_fine/n_coarse)**power - 1.)
    return fine + factor * (fine-coarse)


def solve_pair(cfg, parent, case, sample, settings, check_target):
    frozen = pn_signed_spin_orbit.prepare(cfg, parent, case.inputs)
    maps = pn_native_map.axes(case, settings)
    signals, diagnostics = {}, {}
    # When the coarse mesh is one member of the high-order estimate, reuse its first step.
    meshes = settings["target_meshes"]
    n_target = settings["prediction_mesh"]
    for n in sorted({*meshes, *([n_target] if check_target else [])}):
        count = settings["target_steps"]
        state, _, _ = pn_native_sampling.mapped_state(cfg, parent, case, (n, n, 40), maps, prepared=frozen)
        for step, (x, t, raw, diag) in enumerate(pn_newton_teacher.native_steps(
                state, 10, count, mode_matrix=pn_native_stencil.matrix), start=1):
            pilot = pn_native_map.MappedPilot(dict(xx0=x, xx1=t, raw_modes=raw), maps)
            signals[n, step] = branch.features(sample, pilot.modes(sample["x"], sample["t"]))[0]
            diagnostics[f"{n}_{step}"] = dict(source_relative_difference=diag["source_relative_difference"],
                raw_sha256=hashlib.sha256(np.ascontiguousarray(raw, dtype="<f8")).hexdigest())
        del state
    step = settings["target_steps"]
    high = finite_estimate(signals[meshes[0], step], signals[meshes[1], step],
                           *meshes, n_target, settings["extrapolation_power"])
    return signals, high, diagnostics


def generate(args, cfg, parent, cases, settings):
    path = args.output_dir/"design.npz"
    design_sha = checkpoint.sha256(path)
    with np.load(path, allow_pickle=False) as data:
        info = stream.read_metadata(data)
        if any(info[name] != checkpoint.sha256(getattr(args, name))
               for name in ("config", "settings", "extra_table", "parent_checkpoint")):
            raise ValueError("generation inputs differ from the registered design")
        indices, frame, original = data["indices"], data["frame"], data["original_frame"]
        fit, bands, base = data["fit"], data["bands"], data["baseline"]
        coarse, focus = data["coarse"], data["coarse_foci"]
        sample = {k:data[k] for k in stream.SAMPLES}
        sample["n"] = len(sample["weight"])
    if not 0 <= args.start < args.stop <= len(indices):
        raise ValueError("invalid target worker range")
    audits = {np.flatnonzero((~fit) & (bands == k))[0] for k in settings["audit_omitted_bands"]}
    for j in range(args.start, args.stop):
        dest = args.output_dir/f"node_{j:04d}.npz"
        if not dest.exists():
            case = cases[indices[j]]
            signals, high, diag = solve_pair(cfg, parent, case, sample, settings, j in audits)
            controls = {}
            for (mesh, step), signal in signals.items():
                controls[f"mesh{mesh}_step{step}_amp"] = project(frame, signal)
                controls[f"mesh{mesh}_step{step}_foci"] = signal[-3:-1]
            if j in audits:
                actual = signals[settings["prediction_mesh"], settings["target_steps"]]
                def masses(signal):
                    return np.asarray(pn_model.bare_masses(case.targets, base[j] + signal[-3:-1], case.inputs[1]))
                controls["audit_relative_field"] = np.linalg.norm(high-actual)/np.linalg.norm(actual)
                controls["audit_relative_masses"] = np.abs(masses(high)/masses(actual)-1)
            low = signals[160, 1]
            np.testing.assert_allclose(original @ low, coarse[j], rtol=8.e-7, atol=2.e-10)
            np.testing.assert_allclose(low[-3:-1], focus[j], rtol=1.e-8, atol=2.e-10)
            hi, lo = project(frame, high), project(frame, low)
            checkpoint._atomic_write_npz(dest, dict(**controls, hi=hi, lo=lo, high_foci=high[-3:-1], low_foci=low[-3:-1],
                high_energy=np.asarray(high @ high), high_rhs=frame @ high,
                projection_relative=np.linalg.norm(high-hi @ frame)/np.linalg.norm(high),
                metadata_json=stream.metadata(dict(design_sha256=design_sha, index=int(indices[j]), meshes=diag))))
        with np.load(dest, allow_pickle=False) as data:
            meta = stream.read_metadata(data)
            if meta["index"] != indices[j] or meta["design_sha256"] != design_sha:
                raise ValueError("incompatible existing fidelity target")
        print("verified equation pair", j, "original extra index", indices[j], flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "generate"))
    for key in ("config", "parent-checkpoint", "extra-table", "settings", "output-dir"):
        parser.add_argument("--"+key, type=Path, required=True)
    for key in ("decoder", "head", "chart", "collection", "templates"):
        parser.add_argument("--"+key, type=Path)
    parser.add_argument("--exclusion-table", type=Path, action="append", default=[])
    parser.add_argument("--start", type=int)
    parser.add_argument("--stop", type=int)
    args = parser.parse_args(argv)
    config.enable_jax_x64()
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    cases, orbit = pn_inputs.load_table(args.extra_table)
    settings = tomllib.loads(args.settings.read_text())
    if (len(cases) != 9717 or settings["target_steps"] != 2 or settings["target_meshes"] != [160, 256]
            or settings["prediction_mesh"] != 512 or settings["extrapolation_power"] != 2.5
            or set(settings["audit_omitted_bands"]) != {2, 4}):
        raise ValueError("invalid fidelity target design")
    if args.action == "prepare":
        if (any(getattr(args, k) is None for k in ("decoder","head","chart","templates","collection"))
                or len(set(args.exclusion_table)) != 3):
            parser.error("prepare requires four-stage weights, templates, collection and the three exclusion tables")
        prepare(args, cfg, parent, cases, orbit, settings)
    else:
        if args.start is None or args.stop is None:
            parser.error("generate requires an explicit panel interval")
        generate(args, cfg, parent, cases, settings)


if __name__ == "__main__":
    main()
