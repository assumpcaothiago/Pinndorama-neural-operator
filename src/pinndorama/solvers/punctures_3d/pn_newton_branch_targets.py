"""Generate the prescribed GWJ-060 equation-derived targets with one frozen G23 process."""
import argparse
import json
from pathlib import Path
from time import monotonic
import tomllib

import numpy as np

from ...reproducibility.compare import atomic_json
from . import checkpoint, pn_model, pn_newton_branch_train, pn_newton_teacher, pn_signed_spin_orbit
from .fourier_pilot_field import PilotInterpolator


def _generate(cfg, parent, case, index, settings_path, settings, size, path):
    shape, m_max = settings[size], settings["m_max"]
    expected = dict(format="pinndorama_pn_newton_teacher_v1", config_sha256=checkpoint.sha256(cfg.path),
                    parent_sha256=parent.sha256, pn_table_sha256=checkpoint.sha256(cfg.table_path),
                    inputs=list(case.inputs), case_index=index, settings_sha256=checkpoint.sha256(settings_path),
                    stage_count=1, grid_shape=shape, m_max=m_max)
    if path.exists():
        with np.load(path, allow_pickle=False) as f:
            info = json.loads(bytes(f["metadata_json"]))
            if any(info.get(k) != v for k, v in expected.items()):
                raise ValueError(f"cached teacher has incompatible identity at {path}")
            n0, n1, _ = shape
            pn_model._float_array(f["raw_modes"], (2*m_max+1, n0+1, n1), "raw_modes")
        return checkpoint.sha256(path)
    start = monotonic()
    x, t, modes, diag = pn_newton_teacher.solve(cfg, parent, case, shape, m_max)
    elapsed = monotonic()-start
    info = dict(**expected, diagnostics=diag, solve_seconds=elapsed)
    digest = checkpoint._atomic_write_npz(path, dict(xx0=x, xx1=t, raw_modes=modes,
                                           metadata_json=np.frombuffer(checkpoint._json_bytes(info), np.uint8)))
    print(f"teacher {index} {size} {elapsed:.2f}s {digest}", flush=True)
    return digest


def generate(args):
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.parent_checkpoint, for_training=True)
    if parent.corrections:
        raise ValueError("expected the frozen G23 first-stage field")
    with args.settings.open("rb") as f:
        settings = tomllib.load(f)
    if settings != dict(m_max=10, base=[96, 96, 32], fine=[160, 160, 40]):
        raise ValueError("unexpected diagnostic teacher resolution or azimuthal bandwidth")
    cases, _ = pn_model.load_training_table(cfg)
    plan = pn_newton_branch_train._plan(cfg)
    indices = [r["index"] for r in plan]
    args.output_dir.mkdir(parents=True, exist_ok=True)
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
    generate(parser.parse_args(argv))


if __name__ == "__main__":
    main()
