"""Reference-free off-grid PDE, Robin and source–flux audit of a Fourier pilot field."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from ...reproducibility.compare import atomic_json
from ..punctures_3d_multipatch import config as patch_config, jax_config
from . import checkpoint, config, coordinates, multistage, operator
from .c06_sweep_score import _native_flux
from .fourier_pilot_field import PilotInterpolator, real_harmonics
from .global_score import _flux_grid


def _robin_modes(interp, ops):
    x, t = ops["xx0"], ops["xx1"]
    return (ops["rob_c0"][:, None] * interp.modes(x, t, dx=1)
            + ops["rob_c1"][:, None] * interp.modes(x, t, dy=1)
            + ops["rob_cf"][:, None] * interp.modes(x, t))


def _correction_operator_modes(interp, ops):
    x, t = ops["xx0"], ops["xx1"]
    raw = interp.modes(x, t)
    wavenumber = (np.arange(raw.shape[1]) + 1) // 2
    linear = ((ops["k_f"][:, None] - ops["k22"][:, None] * wavenumber**2) * raw
              + ops["k00"][:, None] * interp.modes(x, t, dx=2)
              + ops["k0"][:, None] * interp.modes(x, t, dx=1)
              + ops["k11"][:, None] * interp.modes(x, t, dy=2)
              + ops["k1"][:, None] * interp.modes(x, t, dy=1))
    return raw * ops["inv_s"][:, None], linear


def _correction_field_operator(interp, ops, phi):
    field, linear = _correction_operator_modes(interp, ops)
    harmonics = real_harmonics(phi, interp.m_max)
    return field @ harmonics, linear @ harmonics


def _surface_increment(interp, geometry, xx0, xx1, phi, radius, weights):
    # -(r² u_r) = r u - r B[u]/(1+r), with B the scaled physical Robin operator.
    ops = operator.precompute_outer_robin_2d_coefficients(xx0, xx1, geometry)
    robin = _robin_modes(interp, ops) @ real_harmonics(phi, interp.m_max)
    field = interp.field(xx0, xx1, phi, geometry)
    amp = float(radius * np.sum(weights[:, None] * field))
    flux = amp - radius / (1.0 + radius) * np.sum(weights[:, None] * robin)
    return amp, float(flux)


def _residual_metrics(grid, u, linear, robin, inner):
    background = grid["pde"]["psi_background"][:, None]
    minimum = float(np.min(background + u))
    if not np.isfinite(minimum) or minimum <= 0:
        raise ValueError("nonpositive or nonfinite conformal factor on audit grid")
    residual = linear + operator.nonlinear_source(u, background, grid["src_3d"])
    if not np.isfinite(residual).all() or not np.isfinite(robin).all():
        raise ValueError("nonfinite residual on audit grid")
    interior_merit = np.linalg.norm(grid["w_int_2d"][:, None] * residual)
    outer_merit = np.linalg.norm(grid["w_bc_1d"][:, None] * robin)
    return {"rms_JR_H": float(np.sqrt(np.mean(residual**2))),
            "inner_rms_JR_H": float(np.sqrt(np.mean(residual[inner]**2))) if inner.any() else None,
            "max_abs_JR_H": float(np.max(np.abs(residual))),
            "outer_robin_rms": float(np.sqrt(np.mean(robin**2))),
            "weighted_physics_norm": float(np.hypot(interior_merit, outer_merit)), "min_psi": minimum}


def audit(run, params, interp, shape=(129, 127, 49)):
    """Differentiate the scored cubic field at independent native cell centers."""
    col = run.collocation
    x, t, phi = (multistage._cell_centers_1d(lo, hi, n) for lo, hi, n in
                 ((col.xx0_min, col.xx0_max, shape[0]), (col.xx1_min, col.xx1_max, shape[1]),
                  (col.xx2_min, col.xx2_max, shape[2])))
    grid = multistage._precompute_3d_grid_system(x, t, phi, xx0_max=col.xx0_max, geometry=run.geometry,
                                                physics=run.physics, loss_cfg=run.loss)
    base = multistage._base_state_for_grid(params["stages"], grid)
    ops = grid["pde"]
    inner = coordinates.spherical_radius_from_xx(ops["xx0"], ops["xx1"], run.geometry) < 15
    delta_u, delta_lin = _correction_field_operator(interp, ops, phi)
    delta_bc = _robin_modes(interp, grid["rob"]) @ real_harmonics(phi, interp.m_max)
    u, lin, bc = base["u_base"], base["lin_base"], base["bc_base"]
    return {"cell_centered_grid_shape": list(shape),
            "parent": _residual_metrics(grid, u, lin, bc, inner),
            "corrected": _residual_metrics(grid, u + delta_u, lin + delta_lin, bc + delta_bc, inner)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "checkpoint", "pilot", "region-config", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args(argv)
    from .fourier_pilot_run import load_pilot

    run = config.load(args.config)
    region = jax_config.load(args.region_config)
    if (region.geometry.AMAX != run.geometry.AMAX or
            patch_config.source_parameter_dict(region.physics) != config.source_parameter_dict(run.physics)):
        parser.error("native pilot and flux grid must have matching physical parameters and outer radius")
    config.enable_jax_x64()
    params, _, digest = checkpoint.load_for_run(run, args.checkpoint)
    interp = PilotInterpolator(load_pilot(args.pilot, run, digest))
    diagnostics = audit(run, params, interp)
    grid, counts = _flux_grid(region)
    diagnostics["flux"] = {
        "kind": "one_third_cell_offset", "collocation": counts, "radius": run.geometry.AMAX,
        "parent": _native_flux(run, params, grid, counts),
        "corrected": _native_flux(run, params, grid, counts, field_increment=interp.field,
                                  surface_increment=partial(_surface_increment, interp)),
    }
    diagnostics.update(parent_sha256=digest, config_sha256=checkpoint.sha256(args.config),
                       region_config_sha256=checkpoint.sha256(args.region_config),
                       pilot_sha256=checkpoint.sha256(args.pilot))
    atomic_json(args.output, diagnostics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
