"""Compute an offline equation-derived correction to a frozen PN operator at one binary."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from typing import NamedTuple
import time
import tomllib

import jax
import numpy as np

from . import checkpoint, multistage, pn_model, pn_residual_audit, pn_signed_spin_orbit, pn_spin_orbit
from .defect_pilot import _raw_mode_matrix
from .fourier_pilot import real_fourier_basis
from .fourier_pilot_field import PilotInterpolator
from .pn_newton_modes import solve_modes


def _parent_data(run, prepared, axes):
    """Bound intermediate JAX field and Cartesian source tensors by radial slabs."""
    x, t, phi = axes

    def build(radial):
        return multistage._precompute_3d_grid_system(
            radial, t, phi, xx0_max=run.collocation.xx0_max,
            geometry=run.geometry, physics=run.physics, loss_cfg=run.loss,
        )

    grid = build(x)
    fields, laplacians, sources, greens = [], [], [], []
    for radial in np.array_split(x, (len(x) + 7) // 8):
        slab = build(radial)
        u, lap, boundary = map(np.asarray, prepared.grid_state(slab))
        source, green = pn_residual_audit._cartesian_source(slab, run)
        fields.append(u)
        laplacians.append(lap)
        sources.append(source)
        greens.append(green)
    return (grid, np.concatenate(fields), np.concatenate(laplacians), boundary,
            np.concatenate(sources), np.concatenate(greens))


def focal_response(modes, x, t, geometry):
    """Physical focal values for each independent solution, in heavy/light order."""
    foci = np.asarray(pn_model.FOCI)
    columns = []
    for field in modes:
        interpolator = PilotInterpolator(dict(xx0=x, xx1=t, raw_modes=field[:1]))
        columns.append(interpolator.field(*foci[:, :2].T, [0.0], geometry)[:, 0])
    return np.column_stack(columns)


def mass_response(closure_jacobian, focus_columns):
    """Close both focal equations after the three fixed-mass solves."""
    schur = np.eye(2) - closure_jacobian @ focus_columns[:, 1:]
    dm = np.linalg.solve(schur, closure_jacobian @ focus_columns[:, 0])
    return dm, float(np.linalg.cond(schur))


class NativeState(NamedTuple):
    x: np.ndarray
    t: np.ndarray
    phi: np.ndarray
    geometry: object
    grid: dict
    u: np.ndarray
    lap: np.ndarray
    boundary: np.ndarray
    coefficient: np.ndarray
    green: np.ndarray
    targets: np.ndarray
    separation: float
    focus: np.ndarray
    masses: np.ndarray


def initial_state(cfg, state, case, shape, *, meridional_axes=None, prepared=None):
    """Sample the analytic frozen field and exact source just once on this native grid."""
    col = cfg.run.collocation
    bounds = [(col.xx0_min, col.xx0_max), (col.xx1_min, col.xx1_max), (col.xx2_min, col.xx2_max)]
    if not np.allclose(bounds, [(0., 1.), (0., np.pi), (-np.pi, np.pi)], rtol=0, atol=1e-14):
        raise ValueError("the teacher requires the full native SinhSymTP grid")
    x, t, phi = [multistage._cell_centers_1d(lo, hi, n) for (lo, hi), n in zip(bounds, shape, strict=True)]
    if meridional_axes is not None:
        x, t = (np.asarray(a, dtype=np.float64) for a in meridional_axes)
        if any(a.shape != (n,) or not np.isfinite(a).all() or np.any(np.diff(a) <= 0) or not lo < a[0] <= a[-1] < hi
               for a, n, (lo, hi) in zip((x, t), shape[:2], bounds[:2], strict=True)):
            raise ValueError("invalid physical meridional sampling coordinates")
    if prepared is None:
        prepared = pn_signed_spin_orbit.prepare(cfg, state, case.inputs)
    base_focus = np.asarray(prepared.focus())
    masses = np.asarray(prepared.masses())
    targets, separation = np.asarray(case.targets), case.inputs[1]
    run = replace(cfg.run, geometry=prepared.geometry,
                  physics=replace(cfg.run.physics, **case.source_parameters(masses)))
    grid, u, lap, boundary, coefficient, green = _parent_data(run, prepared, (x, t, phi))
    return NativeState(x, t, phi, run.geometry, grid, u, lap, boundary, coefficient, green,
                       targets, separation, base_focus, masses)


def native_steps(initial, m_max, count, *, mode_matrix=_raw_mode_matrix):
    """Yield cumulative raw fields using successive exact actions of the same discrete stencil."""
    if count not in (1, 2, 3):
        raise ValueError("expected one, two or three native Newton steps")
    total_raw = None
    current = initial
    for step in range(count):
        raw, du, delta_lap, final_robin, delta_focus, masses, diagnostics = _step(
            *current, m_max, mode_matrix=mode_matrix)
        total_raw = raw if total_raw is None else total_raw + raw
        yield current.x, current.t, total_raw, diagnostics
        if step + 1 < count:
            current = current._replace(u=current.u+du, lap=current.lap+delta_lap, boundary=final_robin,
                                       focus=current.focus+delta_focus, masses=masses)


def iterates(cfg, state, case, shape, m_max, count, *, mode_matrix=_raw_mode_matrix):
    return native_steps(initial_state(cfg, state, case, shape), m_max, count, mode_matrix=mode_matrix)


def _step(x, t, phi, geometry, grid, u, lap, boundary, coefficient, green,
          targets, separation, base_focus, masses, m_max, *, mode_matrix=_raw_mode_matrix):
    jac = np.asarray(jax.jacfwd(pn_model.bare_masses, 1)(targets, base_focus, separation))
    psi = 1.0 + (green @ masses)[:, None] + u
    if not np.isfinite(psi).all() or np.min(psi) <= 0:
        raise ValueError("nonphysical initial conformal factor")
    source = coefficient * psi**-7
    relative_source_difference = np.linalg.norm((grid["src_3d"] - coefficient)*psi**-7) / np.linalg.norm(source)
    if not np.isfinite(relative_source_difference) or relative_source_difference > 1.e-9:
        raise ValueError(f"Cartesian and native sources disagree: {relative_source_difference}")
    residual = lap + source
    reaction = -7.0 * source / psi
    rhs = np.concatenate((residual[:, :, None], reaction[:, :, None] * green[:, None, :]), axis=2)
    robin_rhs = np.zeros((*boundary.shape, 3))
    robin_rhs[:, :, 0] = boundary
    modes, linear_columns, robin_columns, history = solve_modes(
        grid, x[1]-x[0], t[1]-t[0], reaction, rhs, robin_rhs, m_max,
        mode_matrix=mode_matrix,
    )
    focal = focal_response(modes, x, t, geometry)
    dm, condition = mass_response(jac, focal)
    combination = np.r_[1., dm]
    raw = np.einsum("c,cmij->mij", combination, modes)
    du = raw[:, :-1].reshape(len(raw), -1).T @ real_fourier_basis(phi, m_max)
    du *= np.asarray(grid["pde"]["inv_s"])[:, None]
    delta_lap = linear_columns @ combination
    delta_focus = focal @ combination
    corrected_masses = np.asarray(pn_model.bare_masses(targets, base_focus + delta_focus, separation))
    dpsi = du + (green @ (corrected_masses - masses))[:, None]
    if not np.isfinite(dpsi).all() or np.min(psi + dpsi) <= 0:
        raise ValueError("nonphysical nonlinear closure after the Newton correction")
    final = residual + delta_lap + source * np.expm1(-7*np.log1p(dpsi / psi))
    linear_residual = residual + delta_lap + reaction*(du + (green @ dm)[:, None])
    final_robin = boundary + robin_columns @ combination

    def rms(v):
        return float(np.sqrt(np.mean(v**2)))

    diagnostics = dict(
        projected_solve_relative_residuals=history, schur_condition=condition,
        tangent_closure_defect=float(np.linalg.norm(jac @ delta_focus - dm)),
        source_relative_difference=float(relative_source_difference), bare_before=masses.tolist(),
        bare_after=corrected_masses.tolist(), tangent_mass_change=dm.tolist(), focus_change=delta_focus.tolist(),
        nonlinear_JR_H_rms_before=rms(residual), nonlinear_JR_H_rms_after=rms(final),
        linear_JR_H_rms_after=rms(linear_residual), robin_rms_before=rms(boundary),
        robin_rms_after=rms(final_robin), min_corrected_psi=float(np.min(psi + dpsi)),
    )
    return raw, du, delta_lap, final_robin, delta_focus, corrected_masses, diagnostics


def solve(cfg, state, case, shape, m_max):
    """Preserve the single-step GWJ-058 interface and checkpoint schema."""
    return next(iterates(cfg, state, case, shape, m_max, 1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "checkpoint", "pn-table", "settings", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--case-index", type=int, required=True)
    p.add_argument("--resolution", choices=("base", "fine"), required=True)
    args = p.parse_args(argv)
    started = time.monotonic()
    cfg = pn_model.load_config(args.config)
    state = pn_signed_spin_orbit.read(cfg, args.checkpoint, for_training=True)
    _, meta, _ = pn_spin_orbit._score_record(state)
    case, _ = pn_model.authenticated_case(cfg, meta, args.pn_table, args.case_index)
    with args.settings.open("rb") as stream:
        settings = tomllib.load(stream)
    shape, m_max = settings[args.resolution], settings["m_max"]
    if len(shape) != 3 or any(type(n) is not int or n < 4 for n in shape) or type(m_max) is not int:
        raise ValueError("expected three integer cell counts and an integer Fourier bandwidth")
    x, t, raw, diagnostics = solve(cfg, state, case, shape, m_max)
    metadata = dict(format="pinndorama_pn_newton_teacher_v1", parent_sha256=state.sha256,
                    pn_table_sha256=checkpoint.sha256(args.pn_table), inputs=case.inputs, case_index=args.case_index,
                    config_sha256=checkpoint.sha256(args.config), settings_sha256=checkpoint.sha256(args.settings),
                    stage_count=1 + len(state.corrections), grid_shape=shape, m_max=m_max, diagnostics=diagnostics,
                    solve_seconds=time.monotonic() - started)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    digest = checkpoint._atomic_write_npz(args.output, dict(
        xx0=x, xx1=t, raw_modes=raw, metadata_json=np.frombuffer(checkpoint._json_bytes(metadata), dtype=np.uint8),
    ))
    print(json.dumps(dict(sha256=digest, **metadata), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
