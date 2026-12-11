"""Generate equation-derived targets on the selected or complete G23 training design."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
from time import monotonic
import tomllib

import numpy as np

from ...reproducibility.compare import atomic_json
from . import checkpoint, pn_model, pn_native_map, pn_newton_branch_train, pn_newton_teacher, pn_signed_spin_orbit
from .fourier_pilot_field import PilotInterpolator


def _generate(cfg, parent, case, index, settings_path, settings, size, path, *, pn_table=None):
    shape, m_max = settings[size], settings["m_max"]
    expected = dict(format="pinndorama_pn_newton_teacher_v1", config_sha256=checkpoint.sha256(cfg.path),
                    parent_sha256=parent.sha256, pn_table_sha256=checkpoint.sha256(cfg.table_path if pn_table is None else pn_table),
                    inputs=list(case.inputs), case_index=index, settings_sha256=checkpoint.sha256(settings_path),
                    stage_count=1, grid_shape=shape, m_max=m_max)
    adapted = settings.get("comparison") == "horizon_sampling"
    if adapted:
        maps = pn_native_map.axes(case, settings)
        expected.update(format=pn_native_map.TARGET_FORMAT, coordinate_map=pn_native_map.map_record(maps),
                        spatial_order=4)
    if path.exists():
        with np.load(path, allow_pickle=False) as f:
            if set(f.files) != {"metadata_json", "xx0", "xx1", "raw_modes"} or f["metadata_json"].dtype != np.uint8:
                raise ValueError(f"invalid cached teacher arrays at {path}")
            info = json.loads(bytes(f["metadata_json"]))
            if any(info.get(k) != v for k, v in expected.items()):
                raise ValueError(f"cached teacher has incompatible identity at {path}")
            n0, n1, _ = shape
            for key, count, extent in (("xx0", n0, 1.), ("xx1", n1, np.pi)):
                axis = pn_model._float_array(f[key], (count,), key)
                np.testing.assert_allclose(axis, (np.arange(count)+.5)*extent/count, rtol=0, atol=2e-15)
            pn_model._float_array(f["raw_modes"], (2*m_max+1, n0+1, n1), "raw_modes")
        return checkpoint.sha256(path)
    start = monotonic()
    if adapted:
        from . import pn_native_sampling, pn_native_stencil
        state, _, sampling = pn_native_sampling.mapped_state(cfg, parent, case, shape, maps)
        x, t, modes, diag = next(pn_newton_teacher.native_steps(state, m_max, 1, mode_matrix=pn_native_stencil.matrix))
        diag = dict(diag, **sampling)
    else:
        x, t, modes, diag = pn_newton_teacher.solve(cfg, parent, case, shape, m_max)
    elapsed = monotonic()-start
    info = dict(**expected, diagnostics=diag, solve_seconds=elapsed)
    digest = checkpoint._atomic_write_npz(path, dict(xx0=x, xx1=t, raw_modes=modes,
                                           metadata_json=np.frombuffer(checkpoint._json_bytes(info), np.uint8)))
    print(f"teacher {index} {size} {elapsed:.2f}s {digest}", flush=True)
    return digest


def _complete_design(cfg, parent, cases, args, settings):
    if len(cases) != 283:
        raise ValueError("the complete G23 design requires 283 training binaries")
    if args.reuse_dir is not None and not args.reuse_dir.is_dir():
        raise ValueError(f"missing reuse directory {args.reuse_dir}")
    start = monotonic()
    records = []
    for index, case in enumerate(cases):
        destination = args.output_dir/f"node_{index:04d}.npz"
        source = args.reuse_dir/destination.name if args.reuse_dir is not None else None
        source_hash = None
        if source is not None and source.is_file():
            source_hash = _generate(cfg, parent, case, index, args.settings, settings, args.size, source)
            if not destination.exists():
                with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
                    temporary = Path(stream.name)
                try:
                    shutil.copyfile(source, temporary)
                    if checkpoint.sha256(temporary) != source_hash:
                        raise ValueError(f"teacher changed while copying {source}")
                    os.replace(temporary, destination)
                finally:
                    temporary.unlink(missing_ok=True)
        digest = _generate(cfg, parent, case, index, args.settings, settings, args.size, destination)
        if source_hash is not None and source_hash != digest:
            raise ValueError(f"two distinct teachers at index {index}")
        records.append(dict(index=index, inputs=case.inputs, sha256=digest, reused=source_hash is not None))
        print(f"verified {index+1}/{len(cases)} elapsed={monotonic()-start:.2f}s", flush=True)
    mapping = {}
    if settings.get("comparison") == "horizon_sampling":
        mapping = dict(target_format=pn_native_map.TARGET_FORMAT, sampling_settings={
            k: settings[k] for k in ("identity_spin", "endpoint_power")})
    atomic_json(args.output_dir/"manifest.json", dict(**mapping, config_sha256=checkpoint.sha256(cfg.path),
                parent_sha256=parent.sha256, pn_table_sha256=checkpoint.sha256(cfg.table_path),
                settings_sha256=checkpoint.sha256(args.settings), grid_shape=settings[args.size],
                cases=records, elapsed_seconds=monotonic()-start))


def generate(args):
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    if parent.corrections:
        raise ValueError("expected the frozen G23 first-stage field")
    with args.settings.open("rb") as f:
        settings = tomllib.load(f)
    if settings.get("comparison") == "horizon_sampling":
        if (not args.all_training or args.size != "fine" or settings.get("schema_version") != 1
                or settings.get("m_max") != 10 or settings.get("fine") != [160, 160, 40]
                or settings.get("identity_spin") != .9 or settings.get("endpoint_power") != 8):
            raise ValueError("expected the registered complete GWJ-071 horizon grid")
    elif settings != dict(m_max=10, base=[96, 96, 32], fine=[160, 160, 40]):
        raise ValueError("unexpected diagnostic teacher resolution or azimuthal bandwidth")
    cases, _ = pn_model.load_training_table(cfg)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.all_training:
        _complete_design(cfg, parent, cases, args, settings)
        return
    if args.reuse_dir is not None or args.size != "base":
        raise ValueError("changing the target size or specifying --reuse-dir requires --all-training")
    plan = pn_newton_branch_train._plan(cfg)
    indices = [r["index"] for r in plan]
    extras = args.output_dir/"resolution"
    extras.mkdir(exist_ok=True)
    # A spinning, independent weak training row checks resolution where maximin omits low spins.
    weak = next(i for i, c in enumerate(cases) if i >= 27 and i not in indices
                and .1 < max(abs(c.inputs[4]), abs(c.inputs[7])) <= .3)
    medium = next(i for i in indices[27:] if .3 < max(abs(cases[i].inputs[4]), abs(cases[i].inputs[7])) < .7)
    checks = []
    for index in (weak, medium):
        base_path = (args.output_dir if index in indices else extras)/f"node_{index:04d}.npz"
        fine_path = extras/f"node_{index:04d}_fine.npz"
        source = []
        for size, path in (("base", base_path), ("fine", fine_path)):
            source.append(_generate(cfg, parent, cases[index], index, args.settings, settings, size, path))
        with np.load(base_path, allow_pickle=False) as base, np.load(fine_path, allow_pickle=False) as fine:
            lo, hi = PilotInterpolator(base), PilotInterpolator(fine)
        c = cases[index]
        from . import pn_newton_student as student
        s = student._samples(cfg, c, hi, True, cfg.core.grid_stage-1)
        norms = student._norms(s)
        low = lo.modes(s["x"], s["t"]) / np.hypot(1, s["radius"][:, None])
        n = s["n"]
        focal_diff = (low-s["field"])[n:n+2, 0]
        f = np.asarray(pn_signed_spin_orbit.prepare(cfg, parent, c.inputs).focus())
        def masses(delta):
            return np.asarray(pn_model.bare_masses(c.targets, f+delta, c.inputs[1]))
        mass_diff = np.abs(masses(low[n:n+2, 0])/masses(s["field"][n:n+2, 0])-1)
        s["field"] -= low
        rel = student._norms(s)/norms
        checks.append(dict(index=index, inputs=c.inputs, in_shared_training=index in indices, source=source,
                           relative_correction=rel.tolist(), focal_absolute_difference=np.abs(focal_diff).tolist(),
                           relative_mass_change=mass_diff.tolist()))
    atomic_json(extras/"comparison.json", checks)
    print("resolution", checks, flush=True)
    starts = monotonic()
    for k, index in enumerate(indices, start=1):
        _generate(cfg, parent, cases[index], index, args.settings, settings, "base",
                  args.output_dir/f"node_{index:04d}.npz")
        print(f"verified {k}/{len(indices)} elapsed={monotonic()-starts:.2f}s", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "parent-checkpoint", "settings", "output-dir"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--all-training", action="store_true", help="generate a target at each original training row")
    parser.add_argument("--size", choices=("base", "fine"), default="base", help="named resolution in the GWJ058 settings")
    parser.add_argument("--reuse-dir", type=Path, help="verify and copy matching base targets from an earlier fit")
    generate(parser.parse_args(argv))


if __name__ == "__main__":
    main()
