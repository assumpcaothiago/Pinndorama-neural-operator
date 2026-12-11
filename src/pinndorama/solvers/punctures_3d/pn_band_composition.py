"""Package independently trained spatial bands with a verified alternative first readout or chart."""

import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from ...reproducibility.compare import atomic_json
from . import checkpoint, config, pn_large_multistage, pn_model, pn_signed_spin_orbit
from . import pn_snapshot_charts, pn_snapshot_patch, pn_snapshot_rank, pn_snapshot_sensors


def build(args):
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint)
    net, decoder_meta = pn_snapshot_patch.load(cfg, parent, args.decoder)
    old_head = args.trained_stage_dir / "full.npz"
    old_chart = args.trained_stage_dir / "chart.npz"
    prefix, meta = pn_snapshot_sensors.read(old_head, cfg, parent, args.decoder)
    new_prefix, new_meta = pn_snapshot_sensors.read(args.first_head, cfg, parent, args.decoder)
    old = pn_snapshot_charts.load(cfg, parent, args.decoder, old_head, old_chart)
    chosen = pn_snapshot_charts.load(cfg, parent, args.decoder, old_head, args.first_chart)
    orig = args.second_band_dir
    _, (_, original_heads), _, hashes = pn_snapshot_rank.load_chart_pair(
        cfg, parent, net, decoder_meta, old_head, old_chart, old, orig
    )
    if meta["training_count"] != 10000 or meta["stage_count"] != 3:
        raise ValueError("expected the full three-stage first-band training parent")
    original_hash = checkpoint.sha256(old_head)
    head_hash = checkpoint.sha256(args.first_head)
    if head_hash != original_hash and (
        new_meta["stage_count"] != 4 or new_meta["stage_parent_sha256"] != original_hash
    ):
        raise ValueError("the new first-band head must be a direct continuation of the trained prefix")
    for key in ("training_count", "target_sha256", "extra_table_sha256", "sensor_bank_sha256"):
        if new_meta[key] != meta[key]:
            raise ValueError("first-band continuation changed the equation training data")
    for key, tensor in prefix.items():
        np.testing.assert_array_equal(tensor, new_prefix[key])
    tail = pn_snapshot_charts.load(cfg, parent, orig / "checkpoint.npz", orig / "full.npz", orig / "chart.npz")
    pn_snapshot_rank.join_charts(chosen, tail)
    sources = dict(
        decoder=checkpoint.sha256(args.decoder), parent=parent.sha256, trained_head=original_hash,
        trained_chart=checkpoint.sha256(old_chart), first_head=head_hash,
        first_chart=checkpoint.sha256(args.first_chart), **hashes
    )
    out = args.output_dir
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        record = json.loads((out / "composition.json").read_text())
        if record["sources"] != sources or any(
            checkpoint.sha256(out / k) != v for k, v in record["weights"].items()
        ):
            raise ValueError("existing composition differs from the requested weights")
        return
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        bundle = Path(temp) / "bundle"
        other = bundle / "second"
        other.mkdir(parents=True)
        shutil.copyfile(args.first_head, bundle / "full.npz")
        pn_large_multistage.bind_chart(args.first_chart, bundle / "full.npz", bundle / "chart.npz")
        shutil.copyfile(orig / "checkpoint.npz", other / "checkpoint.npz")
        with np.load(orig / "full.npz", allow_pickle=False) as f:
            tail_meta = json.loads(bytes(f["metadata_json"]))
        # The second readout was fitted to projections on fixed complementary modes.
        # Preserve the identities used in training as well as the new inference prefix.
        tail_meta.update(
            trained_first_head_sha256=original_hash, trained_first_chart_sha256=sources["trained_chart"],
            source_second_head_sha256=hashes["tail_head"], first_head_sha256=head_hash,
            first_chart_sha256=checkpoint.sha256(bundle / "chart.npz"),
        )
        checkpoint._atomic_write_npz(
            other / "full.npz", dict(original_heads, metadata_json=pn_large_multistage.encode(tail_meta))
        )
        pn_large_multistage.bind_chart(orig / "chart.npz", other / "full.npz", other / "chart.npz")
        rebound = pn_snapshot_charts.load(cfg, parent, args.decoder, bundle / "full.npz", bundle / "chart.npz")
        _, (_, reloaded), _, _ = pn_snapshot_rank.load_chart_pair(
            cfg, parent, net, decoder_meta, bundle / "full.npz", bundle / "chart.npz", rebound, other
        )
        for key, tensor in original_heads.items():
            np.testing.assert_array_equal(tensor, reloaded[key])
        for stage, restored in (
            (chosen, rebound), (tail, pn_snapshot_charts.load(
                cfg, parent, other / "checkpoint.npz", other / "full.npz", other / "chart.npz"
            )),
        ):
            for key in ("radii", "units", "weights"):
                np.testing.assert_array_equal(getattr(stage, key), getattr(restored, key))
        files = ("full.npz", "chart.npz", "second/checkpoint.npz", "second/full.npz", "second/chart.npz")
        atomic_json(bundle / "composition.json", dict(sources=sources, weights={k: checkpoint.sha256(bundle / k) for k in files}))
        bundle.rename(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "parent-checkpoint", "decoder", "trained-stage-dir", "first-head",
                "first-chart", "second-band-dir", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args(argv)
    config.enable_jax_x64()
    build(args)


if __name__ == "__main__":
    main()
