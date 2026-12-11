"""Train and combine a second 24-mode POD correction while preserving the first band."""

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from ...reproducibility.compare import atomic_json
from . import checkpoint, pn_learned_branch as learned, pn_model, pn_newton_full_train, pn_signed_spin_orbit
from . import pn_snapshot_branch as branch, pn_snapshot_patch as decoder, pn_snapshot_sensors as sensors


def next_band(gram, train, first):
    """Remove the resolved frozen span and normalize the next modes in physical units."""
    n = branch.RANK
    g = gram[np.ix_(train, train)]
    np.testing.assert_allclose(first.T @ g @ first, np.eye(n), rtol=0, atol=1.e-6)
    both, _ = branch.pod(gram, train, rank=2*n)
    overlap = first.T @ g @ both[:, :n]
    np.testing.assert_allclose(overlap.T @ overlap, np.eye(n), rtol=0, atol=1.e-6)
    tail = both[:, n:] - first @ (first.T @ g @ both[:, n:])
    metric = tail.T @ g @ tail
    eig, vec = np.linalg.eigh(.5*(metric+metric.T))
    if np.min(eig) < .99:
        raise ValueError("second equation band is unresolved")
    tail = tail @ ((vec / np.sqrt(eig)) @ vec.T)
    np.testing.assert_allclose(tail.T @ g @ tail, np.eye(n), rtol=0, atol=2.e-6)
    np.testing.assert_allclose(first.T @ g @ tail, 0., rtol=0, atol=2.e-6)
    return tail


def load_pair(cfg, parent, first_net, first_info, tail_path, head_path):
    tail, info = decoder.load(cfg, parent, tail_path)
    heads, _ = sensors.read(head_path, cfg, parent, tail_path)
    if (info.get("mode_offset") != branch.RANK or info.get("prior_branch_sha256") != first_info["branch_sha256"]
            or first_info.get("mode_offset", 0) != 0 or first_net.spec != tail.spec
            or info["manifest_sha256"] != first_info["manifest_sha256"]
            or info.get("common_coordinate_map") != first_info.get("common_coordinate_map")
            or not np.array_equal(first_net.slopes, tail.slopes)
            or not np.array_equal(first_net.offsets, tail.offsets)):
        raise ValueError("the two POD bands must share the same frozen spatial features and sources")
    combined = tuple(np.concatenate((a, b), axis=-1) for a, b in zip(first_net.modes, tail.modes, strict=True))
    return replace(first_net, modes=combined), (tail, heads)


@dataclass(frozen=True)
class SeparateChartBands:
    """Two shared-azimuth chart restrictions with independent meridional spline grids."""
    first: object
    second: object

    def raw(self, xyz, scales):
        return jnp.concatenate((self.first.raw(xyz, scales), self.second.raw(xyz, scales)), axis=-1)

    def prepare(self, predictor, amplitudes):
        a, b = jnp.split(amplitudes, 2)
        return self.second.prepare(self.first.prepare(predictor, a), b)


def join_charts(first, second):
    if (not np.array_equal(first.units, second.units) or not np.array_equal(first.radii, second.radii)
            or first.spec.taper_count != second.spec.taper_count
            or first.spec.azimuthal_degree != second.spec.azimuthal_degree):
        raise ValueError("spatial bands use different physical charts, tapers or Fourier orders")
    if first.spec == second.spec:
        return replace(first, weights=np.concatenate((first.weights, second.weights), axis=-1))
    return SeparateChartBands(first, second)


def load_chart_pair(cfg, parent, net, info, prefix_head, prefix_chart, stage, directory):
    """Bind a second spatial decoder and readout to the exact frozen first-band field."""
    from . import pn_snapshot_charts
    second, head, chart = (directory / name for name in ("checkpoint.npz", "full.npz", "chart.npz"))
    if stage is None:
        raise ValueError("the two-band field requires both first-band chart weights and sensor head")
    combined, tail = load_pair(cfg, parent, net, info, second, head)
    with np.load(head, allow_pickle=False) as f:
        meta = json.loads(bytes(f["metadata_json"]))
    if (meta.get("first_head_sha256") != checkpoint.sha256(prefix_head)
            or meta.get("first_chart_sha256") != checkpoint.sha256(prefix_chart)):
        raise ValueError("second band was trained for a different first-band checkpoint")
    other = pn_snapshot_charts.load(cfg, parent, second, head, chart)
    joint = join_charts(stage, other)
    digests = {k: checkpoint.sha256(path) for k,path in
               (("tail_decoder",second),("tail_head",head),("tail_chart",chart))}
    return combined, tail, joint, digests


def prepare(cfg, parent, combined, first_heads, tail_heads, row, chart=None):
    row = pn_model.validate_query(cfg, row)
    base = pn_signed_spin_orbit.prepare(cfg, parent, row)
    reading = sensors.sensors.signature(cfg, parent, row, base)
    coeff = jnp.concatenate([sensors.predict_amplitudes("conditioned", h, row, reading)
                             for h in (first_heads, tail_heads)])
    case = pn_signed_spin_orbit.momentum_case(parent, row)
    prediction = decoder.prepare_amplitudes(cfg, parent, combined, row, coeff, case, base)
    return prediction if chart is None else chart.prepare(prediction, coeff)


def run(args):
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    cases, _ = pn_model.load_training_table(cfg)
    rows = np.asarray([c.inputs for c in cases])
    labels = pn_newton_full_train.labels(rows)
    settings = learned.load_settings(args.settings)
    _, info = decoder.load(cfg, parent, args.first_decoder)
    path = args.first_snapshot / "metric.npz"
    with np.load(path, allow_pickle=False) as f:
        source = json.loads(bytes(f["metadata_json"]))
        if (any(info.get(k) != v for k,v in source.items()) or info.get("mode_offset", 0)
                or source["settings_sha256"] != checkpoint.sha256(args.settings)
                or info["branch_sha256"] != checkpoint.sha256(args.first_snapshot / "full.npz")):
            raise ValueError("incorrect first POD band, settings or physical metric")
        gram = pn_model._float_array(f["gram"], (len(cases),len(cases)), "physical Gram")
        foci, baseline = (pn_model._float_array(f[key], (len(cases),2),key) for key in ("foci","baseline"))
    identity = dict(source, mode_offset=branch.RANK, prior_branch_sha256=info["branch_sha256"])
    metadata = np.frombuffer(checkpoint._json_bytes(identity), np.uint8)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.action == "train":
        checkpoint._atomic_write_npz(args.output_dir / "metric.npz",
                                     dict(gram=gram, foci=foci, baseline=baseline, metadata_json=metadata))
    else:
        if args.sensor_bank is None:
            raise ValueError("combined fold evaluation requires the original sensor bank")
        bank_hash = checkpoint.sha256(args.sensor_bank)
        with np.load(args.sensor_bank, allow_pickle=False) as f:
            readings = pn_model._float_array(f["sensors"], (len(cases),96), "residual sensors")
        report = {}
    for fold in (0, 1, 2, 3, -1):
        train = np.arange(len(cases)) if fold < 0 else np.flatnonzero(labels != fold)
        name = "full" if fold < 0 else f"fold_{fold}"
        with np.load(args.first_snapshot / (name+".npz"), allow_pickle=False) as f:
            if json.loads(bytes(f["metadata_json"])) != source or not np.array_equal(f["rows"], train):
                raise ValueError("the frozen POD fold has incompatible training rows")
            first = pn_model._float_array(f["mix"], (len(train),branch.RANK), "first modes")
        if args.action == "train":
            tail = next_band(gram, train, first)
            target = gram[np.ix_(train,train)] @ tail
            pack = dict(rows=train, mix=tail, metadata_json=metadata)
            for arm in branch.ARMS:
                hidden, head, _ = branch.train_head(cfg, settings, rows[train], target, arm)
                pack[arm+"_hidden"], pack[arm+"_head"] = hidden, head
            checkpoint._atomic_write_npz(args.output_dir/(name+".npz"), pack)
            print("trained second band", name, flush=True)
        elif fold >= 0:
            test = np.flatnonzero(labels == fold)
            with np.load(args.output_dir/(name+".npz"), allow_pickle=False) as f:
                if json.loads(bytes(f["metadata_json"])) != identity or not np.array_equal(f["rows"],train):
                    raise ValueError("second physical POD fold differs")
                tail = f["mix"]
            amps = []
            for directory, expected in ((args.first_snapshot,source), (args.output_dir,identity)):
                with np.load(directory/"sensors"/(name+".npz"), allow_pickle=False) as f:
                    meta = json.loads(bytes(f["metadata_json"]))
                    if (any(meta.get(k) != v for k,v in expected.items()) or meta["fold"] != fold
                            or meta["sensor_bank_sha256"] != bank_hash):
                        raise ValueError("residual readout and held-out equation target differ")
                    amps.append(sensors.predict_amplitudes("conditioned", f, rows[test], readings[test]))
            combined = np.column_stack((first,tail))
            record = {}
            for k,mix,pred in (("first",first,amps[0]), ("both",combined,np.column_stack(amps))):
                record[k] = branch.score(rows,gram,train,test,mix,gram[:,train]@mix,pred,foci,baseline)
            report[name] = record
    if args.action == "score":
        atomic_json(args.output_dir/"combined_folds.json",report)
        for arm in ("first","both"):
            err=np.concatenate([r[arm]["relative"] for r in report.values()])
            masses=np.concatenate([r[arm]["bare_relative"] for r in report.values()])
            print(arm,"omitted RMS",np.sqrt(np.mean(err**2)),np.sqrt(np.mean(masses**2,axis=0)),flush=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("train","score"))
    for key in ("config","parent-checkpoint","first-decoder","first-snapshot","settings","output-dir"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--sensor-bank",type=Path)
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
