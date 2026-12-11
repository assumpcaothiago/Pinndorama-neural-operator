"""Match second- and fourth-order one-step native targets on the same equation and grid."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import tomllib

import numpy as np

from ...reproducibility.compare import atomic_json
from . import checkpoint, config, pn_model, pn_native_newton, pn_native_stencil, pn_newton_teacher
from . import pn_signed_spin_orbit, pn_spin_orbit
from .defect_pilot import _raw_mode_matrix
from .fourier_pilot_field import PilotInterpolator

FORMAT = "pinndorama_pn_native_order_v1"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "checkpoint", "pn-table", "settings", "one-step-control", "output-dir"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--resolution", choices=("base", "fine", "refined"), required=True)
    parser.add_argument("--case-index", type=int, required=True)
    args = parser.parse_args(argv)
    config.enable_jax_x64()
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.checkpoint, for_training=True)
    _, meta, _ = pn_spin_orbit._score_record(parent)
    case, _ = pn_model.authenticated_case(cfg, meta, args.pn_table, args.case_index)
    with args.settings.open("rb") as f:
        settings = tomllib.load(f)
    if (settings.get("schema_version") != 1 or settings.get("comparison") != "stencil_order"
            or settings.get("orders") != [2, 4]):
        raise ValueError("expected the matched native stencil control")
    shape, m = settings[args.resolution], settings["m_max"]
    if len(shape) != 3 or any(type(n) is not int for n in shape) or min(shape[:2]) < 5 or not 0 <= 2*m < shape[2]:
        raise ValueError("fourth-order grid or Fourier resolution is invalid")
    common = dict(parent_sha256=parent.sha256, config_sha256=checkpoint.sha256(cfg.path), inputs=list(case.inputs),
                  pn_table_sha256=checkpoint.sha256(args.pn_table), case_index=args.case_index)
    fixed = dict(common)
    with np.load(args.one_step_control, allow_pickle=False) as f:
        old = json.loads(bytes(f["metadata_json"]))
    # The strong A 96 control comes from its matching original training anchor.
    if common["pn_table_sha256"] != old["pn_table_sha256"]:
        if old["pn_table_sha256"] != checkpoint.sha256(cfg.table_path):
            raise ValueError("reference control comes from an unknown PN table")
        prior_case, _ = pn_model.authenticated_case(cfg, meta, cfg.table_path, old["case_index"])
        if prior_case != case:
            raise ValueError("control table row has different inputs or NRPyPN momenta")
        fixed.update(pn_table_sha256=old["pn_table_sha256"], case_index=old["case_index"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    native = pn_newton_teacher.initial_state(cfg, parent, case, shape)
    setup_seconds = perf_counter()-start
    previous = None
    records, paths = [], []
    for order, build in ((2, _raw_mode_matrix), (4, pn_native_stencil.matrix)):
        start = perf_counter()
        x, t, raw, diagnostics = next(pn_newton_teacher.native_steps(native, m, 1, mode_matrix=build))
        elapsed = perf_counter()-start
        if order == 2:
            control = pn_native_newton.verify_control(args.one_step_control, fixed, shape, m, x, t, raw)
        info = dict(**common, format=FORMAT, spatial_order=order, previous_output_sha256=previous, cumulative=True,
                    steps=1, grid_shape=shape, m_max=m, settings_sha256=checkpoint.sha256(args.settings),
                    one_step_control=control, diagnostics=diagnostics)
        path = args.output_dir/f"order_{order:02d}.npz"
        previous = checkpoint._atomic_write_npz(path, dict(xx0=x, xx1=t, raw_modes=raw,
                                                 metadata_json=np.frombuffer(checkpoint._json_bytes(info), np.uint8)))
        paths.append(path)
        records.append(dict(sha256=previous, solve_seconds=elapsed, **info))
        print(order, previous, elapsed, diagnostics["nonlinear_JR_H_rms_after"], flush=True)
    pilots = []
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            pilots.append(PilotInterpolator(f))
    result = pn_native_newton.audit(cfg, parent, case, pilots, settings["audit_shape"], settings["audit_offsets"])
    atomic_json(args.output_dir/"equation.json", dict(orders=records, setup_seconds=setup_seconds, independent=result))


if __name__ == "__main__":
    main()
