"""Measure the zero-field and checkpoint-prefix equations on the same shifted native grid."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from ...reproducibility.compare import atomic_json
from . import checkpoint, coordinates, model, multistage, pn_model


# The native tensor grid is independent of both three-patch training grids.
# Keep it fixed across models and prefixes, including the zero-field baseline.
COUNTS = (83, 73, 43)
OFFSETS = (.273, .613, .357)


def _axes():
    radial, polar, azimuth = [(np.arange(n) + offset) / n
                              for n, offset in zip(COUNTS, OFFSETS, strict=True)]
    return radial, np.pi * polar, 2 * np.pi * azimuth - np.pi


def _cartesian_source(grid, run):
    """Return J*A_ij*A^ij/8 and 1/(2*r_i), independently of the five-angle source."""
    meridian = grid["pde"]
    aa = coordinates.aa_from_xx0(meridian["xx0"], run.geometry)
    theta = meridian["xx1"]
    phi = grid["xx2_1d"]
    b = run.physics.zPunc
    rho = aa * np.sin(theta)
    x = rho[:, None] * np.cos(phi)
    y = rho[:, None] * np.sin(phi)
    # Stable z±b near either focus on the prolate chart.
    dz0 = aa**2 / (np.hypot(aa, b) + b) * np.cos(theta)
    z_offsets = (dz0 - 2*b*np.sin(.5*theta)**2, dz0 + 2*b*np.cos(.5*theta)**2)
    tensor = np.zeros((*x.shape, 3, 3))
    greens = []
    for i, dz in enumerate(z_offsets):
        distance = np.hypot(rho, dz)
        greens.append(.5 / distance)
        direction = np.stack((x, y, np.broadcast_to(dz[:, None], x.shape)), axis=-1)
        direction /= distance[:, None, None]
        p = np.array([getattr(run.physics, f"P{i}_{axis}") for axis in "xyz"])
        spin = np.array([getattr(run.physics, f"S{i}_{axis}") for axis in "xyz"])
        nn = direction[..., :, None] * direction[..., None, :]
        r = distance[:, None, None, None]
        tensor += (1.5 / r**2) * (direction[..., :, None]*p + p[:, None]*direction[..., None, :]
                                 - (direction @ p)[..., None, None]*(np.eye(3) - nn))
        cross = np.cross(spin, direction)
        tensor += (3 / r**3) * (cross[..., :, None]*direction[..., None, :]
                               + direction[..., :, None]*cross[..., None, :])
    return meridian["J"][:, None]*np.sum(tensor*tensor, axis=(-1, -2))/8, np.column_stack(greens)


def _masses(targets, focus, separation):
    """Independently recover both masses through the light-hole quadratic."""
    ampl = 1 + focus
    if np.any(ampl <= 0) or not np.isfinite(ampl).all():
        raise ValueError("invalid focus field for ADM mass inversion")
    heavy, light = targets
    delta = heavy - light
    c = 2 * separation * np.prod(ampl)
    # x_i = m_i(1+u_i). Subtracting the ADM identities gives x_H−x_L=delta.
    x_light = 2*c*light / (np.hypot(c + delta, 2*np.sqrt(c*light)) + c + delta)
    return np.array([delta + x_light, x_light]) / ampl


def _interior_distribution(weighted, greens, targets):
    """Partition the squared PDE norm by azimuth and by distance in individual mass units."""
    # Parseval for an odd or even real, uniformly sampled periodic azimuth.
    modes = np.fft.rfft(weighted, axis=1, norm="ortho")
    power = np.sum(np.abs(modes)**2, axis=0)
    power[1:] *= 2.
    if weighted.shape[1] % 2 == 0:
        power[-1] *= .5
    meridian_power = np.sum(weighted**2, axis=1)
    total = meridian_power.sum()
    if total == 0:
        return {"azimuthal_fractions": np.zeros_like(power).tolist(), "mass_shell_fractions": {}}
    # Divide shared exterior rows at r_H/M_H=r_L/M_L so every row counts exactly once.
    distance = .5 / (greens * np.asarray(targets))
    nearest = np.argmin(distance, axis=1)
    shells = {}
    for i, label in enumerate(("heavy", "light")):
        near = nearest == i
        for lo, hi in ((0, 1), (1, 3), (3, np.inf)):
            shell = near & (distance[:, i] >= lo) & (distance[:, i] < hi)
            shells[f"{label}_{lo}_{hi}"] = float(meridian_power[shell].sum()/total)
    return {"azimuthal_fractions": (power/total).tolist(), "mass_shell_fractions": shells}


def _measure(cfg, stages, case, axes):
    effective = pn_model.effective_stages(cfg, stages, case.inputs)
    direct = pn_model.predict(cfg, stages, case.inputs, np.asarray(pn_model.FOCI))
    core = pn_model.effective_core(cfg, stages[0], case.inputs) if cfg.core is not None else None
    return _measure_effective(cfg, effective, case, axes, direct, core=core)


def _measure_effective(cfg, effective, case, axes, direct, *, core=None, extra_cores=()):
    run = replace(cfg.run, geometry=replace(cfg.run.geometry, bScale=case.inputs[1]/2),
                  physics=replace(cfg.run.physics, **case.source_parameters()))
    grid = multistage._precompute_3d_grid_system(
        *axes, xx0_max=1., geometry=run.geometry, physics=run.physics, loss_cfg=run.loss)
    source, greens = _cartesian_source(grid, run)
    wi = grid["w_int_2d"][:, None]
    wb = grid["w_bc_1d"][:, None]
    u = np.zeros_like(source)
    lap = np.zeros_like(source)
    robin = np.zeros((len(axes[1]), len(axes[2])))
    focus = np.zeros(2)
    foci = np.asarray(pn_model.FOCI)
    rows = []
    cores = (() if core is None else (core,)) + tuple(extra_cores)
    core_count = len(cores)
    for n in range(len(effective) + core_count + 1):
        if 0 < n <= core_count:
            component = cores[n - 1]
            field, linear, boundary = component.grid_state(grid)
            u += np.asarray(field)
            lap += np.asarray(linear)
            robin += np.asarray(boundary)
            focus += np.asarray(component.focus())
        elif n:
            stage = effective[n - 1 - core_count]
            state = multistage._base_state_for_grid([stage], grid)
            u += state["u_base"]
            lap += state["lin_base"]
            robin += state["bc_base"]
            focus += model.forward_numpy({"kind": "multistage", "stages": [stage]}, foci, run.geometry).ravel()
        bare = _masses(case.targets, focus, case.inputs[1])
        psi = 1 + (greens @ bare)[:, None] + u
        if np.any(psi <= 0) or not np.isfinite(psi).all():
            raise ValueError(f"nonpositive or nonfinite conformal factor at prefix {n}")
        nonlinear = psi**-7
        forcing = source * nonlinear
        source_difference = np.linalg.norm(wi*(grid["src_3d"] - source)*nonlinear) / np.linalg.norm(wi*forcing)
        if not np.isfinite(source_difference) or source_difference > 1e-9:
            raise ValueError(f"Cartesian and training source disagree at prefix {n}")
        weighted = wi*(lap + forcing)
        interior = float(np.linalg.norm(weighted))
        boundary = float(np.linalg.norm(wb*robin))
        combined = float(np.hypot(interior, boundary))
        if not np.isfinite(combined) or (n == 0 and combined <= 0):
            raise ValueError(f"invalid equation norm at prefix {n}")
        rows.append(dict(prefix=n, combined=combined, interior=interior, robin=boundary,
                         combined_over_zero=combined/rows[0]["combined"] if n else 1.,
                         min_psi=float(np.min(psi)), min_u=float(np.min(u)), max_u=float(np.max(u)),
                         focus=focus.tolist(), bare=bare.tolist(),
                         source_check_relative=float(source_difference),
                         interior_distribution=_interior_distribution(weighted, greens, case.targets)))

    # Verify the NumPy prefix accumulation and independent scalar inverse against the exported graph.
    focus_diff = float(np.max(np.abs(direct.field - focus)))
    mass_diff = float(np.max(np.abs(direct.bare_masses - bare)))
    if not np.isfinite([focus_diff, mass_diff]).all() or max(focus_diff, mass_diff) > 1e-9:
        raise ValueError("audit field and masses at the foci disagree with checkpoint forward inference")
    return dict(inputs=case.inputs, rows=rows, independent_focus_difference=focus_diff,
                independent_mass_difference=mass_diff)


def verified_config_hashes(cfg, meta):
    """Require the complete numerical configuration that produced a measured prefix."""
    base = cfg.run.source_path
    opts = cfg.run.global_operator
    hashes = {key: checkpoint.sha256(path) for key, path in (
        ("config_sha256", cfg.path), ("base_config_sha256", base),
        ("science_config_sha256", base.parent / opts.science_config),
        ("patch_config_sha256", base.parent / opts.patch_config))}
    if cfg.core is not None:
        hashes["core_config_sha256"] = checkpoint.sha256(cfg.core_path)
    if any(value != meta[key] for key, value in hashes.items()):
        raise ValueError("audit requires the four recorded checkpoint configuration files")
    return hashes


def audit(config_path, checkpoint_path, table_path, indices, *, spatial_control=False):
    cfg = pn_model.load_config(config_path)
    if not indices or len(set(indices)) != len(indices):
        raise ValueError("supply one or more distinct case indices")
    cases = {}
    axes = _axes()
    if spatial_control:
        from . import pn_inputs, pn_spatial_control
        if len(indices) != 1:
            raise ValueError("a fixed-case checkpoint has exactly one physics query")
        index = indices[0]
        stages, meta, sha = pn_spatial_control.load(cfg, checkpoint_path, table_path, index)
        case = pn_inputs.load_table(table_path)[0][index]
        direct = pn_spatial_control.predict(cfg, stages, case, np.asarray(pn_model.FOCI))
        cases[str(index)] = {**_measure_effective(cfg, stages, case, axes, direct),
                             "is_training_input": True, "sampling": meta["sampling"]}
    else:
        stages, meta, sha = pn_model.load(cfg, checkpoint_path)
        for index in indices:
            case, is_training = pn_model.authenticated_case(cfg, meta, table_path, index)
            cases[str(index)] = {**_measure(cfg, stages, case, axes), "is_training_input": is_training}
    return {**verified_config_hashes(cfg, meta), "checkpoint_sha256": sha, "nrpypn_revision": cfg.nrpypn_revision,
            "query_pn_table_sha256": checkpoint.sha256(table_path),
            "training_pn_table_sha256": meta["source_provenance"]["pn_table_sha256"],
            "grid": {"N": COUNTS, "fractional_offsets": OFFSETS, "n_interior": int(np.prod(COUNTS)),
                     "n_outer": COUNTS[1]*COUNTS[2], "xx0_outer": 1.,
                     "weights": cfg.run.loss.residual_weighting, "interior_weight": cfg.run.loss.interior_weight,
                     "outer_robin_weight": cfg.run.loss.outer_robin_weight},
            "cases": cases}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("config", "checkpoint", "pn-table", "output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--case-index", type=int, nargs="+", required=True, help="Zero-based query-table indices")
    parser.add_argument("--spatial-control", action="store_true", help="Audit one independently fitted PN binary")
    args = parser.parse_args(argv)
    report = audit(args.config, args.checkpoint, args.pn_table, args.case_index, spatial_control=args.spatial_control)
    atomic_json(args.output, report)
    for index, case in report["cases"].items():
        print(f"Case {index}, residual / zero: " + ", ".join(f"{r['combined_over_zero']:.8g}" for r in case["rows"]))


if __name__ == "__main__":
    main()
