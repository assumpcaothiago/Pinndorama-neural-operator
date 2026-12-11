"""Continue a native GWJ-058 equation target for a second coupled Newton step."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter
import tomllib

import numpy as np

from ...reproducibility.compare import atomic_json
from . import checkpoint, config, multistage, pn_model, pn_newton_teacher
from . import pn_residual_audit, pn_signed_spin_orbit, pn_spin_orbit
from .fourier_pilot import real_fourier_basis
from .fourier_pilot_field import PilotInterpolator
from .fourier_pilot_physics import _correction_field_operator, _robin_modes

FORMAT = "pinndorama_pn_newton_two_step_v1"


def verify_control(path, source, shape, bandwidth, x, t, raw):
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(bytes(f["metadata_json"]))
        required = {**source, "format":"pinndorama_pn_newton_teacher_v1", "grid_shape":shape, "m_max":bandwidth}
        if any(meta.get(k) != value for k, value in required.items()):
            raise ValueError("independent one-step control differs in PN case, parent, or native grid")
        np.testing.assert_array_equal(f["xx0"], x)
        np.testing.assert_array_equal(f["xx1"], t)
        archived = pn_model._float_array(f["raw_modes"], raw.shape, "archived one-step coefficients")
    relative = float(np.linalg.norm(raw-archived)/np.linalg.norm(archived))
    if relative > 2e-12:
        raise ValueError(f"one-step replay differs from fixed historical control: {relative}")
    return dict(sha256=checkpoint.sha256(path), raw_relative=relative, raw_max_absolute=float(np.max(abs(raw-archived))))


def audit(cfg, state, case, interpolators, shape, offsets, *, prepared=None):
    """Differentiate cumulative interpolants on a separate grid and recompute the full nonlinear source."""
    base = pn_signed_spin_orbit.prepare(cfg, state, case.inputs) if prepared is None else prepared
    run = replace(cfg.run, geometry=base.geometry, physics=replace(cfg.run.physics, **case.source_parameters()))
    x, t, p = [(np.arange(n)+d)*extent/n+lo for n, d, extent, lo in
               zip(shape, offsets, [1., np.pi, 2*np.pi], [0., 0., -np.pi], strict=True)]
    foci = np.array(pn_model.FOCI)
    fields = [None, *interpolators]
    focus = np.asarray(base.focus())
    masses = [np.asarray(pn_model.bare_masses(case.targets, focus + (
        0. if f is None else f.field(*foci[:, :2].T, [0.], run.geometry)[:, 0]), case.inputs[1])) for f in fields]
    sums = np.zeros((len(fields), 5))
    counts = np.zeros(5, dtype=int)
    for xx in np.array_split(x, (len(x)+9)//10):
        grid = multistage._precompute_3d_grid_system(xx, t, p, xx0_max=1., geometry=run.geometry,
                                                     physics=run.physics, loss_cfg=run.loss)
        u, lap, boundary = map(np.asarray, base.grid_state(grid))
        source, green = pn_residual_audit._cartesian_source(grid, run)
        dh, dl = (.5/green).T
        radius2 = (dh**2+dl**2)/2 - (case.inputs[1]/2)**2
        mask = np.array([np.ones(len(dh), bool), dh < 3*case.targets[0], dl < 3*case.targets[1],
                         radius2 < 15**2, radius2 >= 15**2])
        counts += mask.sum(axis=1)*len(p)
        for i, (f, m) in enumerate(zip(fields, masses, strict=True)):
            du, dlop = (0., 0.) if f is None else _correction_field_operator(f, grid["pde"], p)
            psi = 1+u+du+(green@m)[:, None]
            if np.min(psi) <= 0 or not np.isfinite(psi).all():
                raise ValueError("nonphysical conformal factor on the independent grid")
            residual = lap+dlop+source*psi**-7
            sums[i] += mask@np.sum(residual**2, axis=1)
    result = []
    for i, f in enumerate(fields):
        robin = boundary if f is None else boundary+_robin_modes(f, grid["rob"]) @ real_fourier_basis(p, f.m_max)
        result.append(dict(native_jrh_rms=dict(zip(("all", "heavy3M", "light3M", "inner", "outer"),
                                              np.sqrt(sums[i]/counts).tolist(), strict=True)),
                           robin_rms=float(np.sqrt(np.mean(robin**2))), bare=masses[i].tolist()))
    return dict(shape=shape, offsets=offsets, fields=result)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "checkpoint", "settings", "pn-table", "one-step-control", "output-dir"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--case-index", type=int, required=True)
    p.add_argument("--resolution", choices=("fine", "refined"), required=True)
    args = p.parse_args(argv)
    config.enable_jax_x64()
    with args.settings.open("rb") as f:
        settings = tomllib.load(f)
    if settings.get("schema_version") != 1 or settings["steps"] != 2:
        raise ValueError("unsupported native continuation settings")
    shape, m_max = settings[args.resolution], settings["m_max"]
    audit_shape, offsets = settings["audit_shape"], settings["audit_offsets"]
    if (len(shape) != 3 or len(audit_shape) != 3 or any(type(n) is not int or n < 4 for n in [*shape, *audit_shape])
            or type(m_max) is not int or not 0 <= 2*m_max < min(shape[2], audit_shape[2])
            or len(offsets) != 3 or not all(0 < offset < 1 for offset in offsets)):
        raise ValueError("invalid Fourier bandwidth, native grid, or staggered audit settings")
    cfg = pn_model.load_config(args.config)
    state = pn_signed_spin_orbit.read(cfg, args.checkpoint, for_training=True)
    _, meta, _ = pn_spin_orbit._score_record(state)
    case, _ = pn_model.authenticated_case(cfg, meta, args.pn_table, args.case_index)
    source = dict(parent_sha256=state.sha256, pn_table_sha256=checkpoint.sha256(args.pn_table),
                  config_sha256=checkpoint.sha256(cfg.path), inputs=list(case.inputs), case_index=args.case_index)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths, report = [], []
    prior = None
    t0 = perf_counter()
    for step, (x, t, raw, fields) in enumerate(pn_newton_teacher.iterates(cfg, state, case, shape, m_max, 2), 1):
        if step == 1:
            control = verify_control(args.one_step_control, source, shape, m_max, x, t, raw)
        else:
            np.testing.assert_allclose(report[0]["diagnostics"]["nonlinear_JR_H_rms_after"],
                                       fields["nonlinear_JR_H_rms_before"], rtol=1e-10, atol=2e-15)
            np.testing.assert_allclose(report[0]["diagnostics"]["bare_after"], fields["bare_before"], rtol=0, atol=0)
        note = dict(**source, format=FORMAT, grid_shape=shape, m_max=m_max, steps=step, cumulative=True,
                    settings_sha256=checkpoint.sha256(args.settings), one_step_control=control,
                    previous_output_sha256=prior, diagnostics=fields)
        path = args.output_dir/f"step_{step:02d}.npz"
        prior = checkpoint._atomic_write_npz(path, dict(xx0=x, xx1=t, raw_modes=raw,
                                                 metadata_json=np.frombuffer(checkpoint._json_bytes(note), np.uint8)))
        paths.append(path)
        report.append(dict(sha256=prior, **note, seconds=perf_counter()-t0))
        print(step, prior, fields["nonlinear_JR_H_rms_before"], fields["nonlinear_JR_H_rms_after"], flush=True)
        t0 = perf_counter()
    pilots = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            pilots.append(PilotInterpolator(data))
    independent = audit(cfg, state, case, pilots, audit_shape, offsets)
    atomic_json(args.output_dir/"equation.json", dict(steps=report, independent=independent))


if __name__ == "__main__":
    main()
