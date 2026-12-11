"""Measure how much of a PN Newton teacher a fixed forward spatial trunk can retain."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import lstsq, null_space

from ..punctures_3d_multipatch import config as patch_config
from . import checkpoint, coordinates, global_fit, global_sampling, model, multistage, operator
from . import pn_core, pn_model, pn_signed_spin_orbit, pn_spin_orbit, pn_train
from .fourier_pilot_field import PilotInterpolator


def _samples(cfg, case, pilot, shifted, grid_index=0):
    patch = patch_config.load(cfg.run.source_path.parent / cfg.run.global_operator.patch_config)
    run, scaled = pn_train._case_grid(cfg, patch, case)
    spec = run.architecture.stages[grid_index]
    grid = global_sampling.build_global_patch_grid(
        run, spec, scaled, run.global_operator.patch_counts[grid_index], shifted=shifted,
    )
    pde = grid["pde"]
    denominator = np.maximum(pde["tanh0"], 1e-4) * np.maximum(pde["sin1"], 1e-6)
    # Restore physical volume from the existing native residual quadrature.
    volume = grid["w_int_2d"]**2 * denominator * pde["J"]
    n = len(volume)
    # Add both foci and the outer spherical average, using Gauss nodes in cos(theta).
    mu, quadrature = np.polynomial.legendre.leggauss(32)
    x = np.r_[pde["xx0"], 0., 0., np.ones_like(mu)]
    t = np.r_[pde["xx1"], 0., np.pi, np.arccos(mu)]
    radius = coordinates.spherical_radius_from_xx(x, t, run.geometry)
    distances, z, rho = pn_core._radii(x, t, case.inputs[1], run.geometry)
    modes = pilot.modes(x, t) / np.hypot(1, radius[:, None])
    energy = np.sum(modes[:n, 1:]**2, axis=1)/2 + modes[:n, 0]**2
    # Relative physical field error in each near-hole region, inner domain and exterior.
    regions = [np.asarray(distances[:n, i]) < 3*mass for i, mass in enumerate(case.targets)]
    regions.extend([radius[:n] < 15, radius[:n] >= 15])
    weight = np.zeros(n)
    for region in regions:
        integrand = volume * region
        energy_sum = np.dot(integrand, energy)
        if energy_sum > 0:
            weight += integrand / energy_sum
    parts = np.asarray(pn_core._components(cfg.core, *case.inputs[:2], distances, z, rho)[0])
    return dict(x=x, t=t, n=n, quadrature=quadrature/2, field=modes, weight=np.sqrt(weight),
                radius=radius, geometry=run.geometry, core=parts, regions=regions, volume=volume)


def _constraints(sample, matrix):
    n = sample["n"]
    # Anchor the physical field at both foci and its asymptotic monopole at the outer boundary.
    return np.vstack((matrix[n:n+2], sample["quadrature"] @ matrix[n+2:]))


def _fit(matrix, rhs, constraints=None, values=None):
    scale = np.maximum(np.linalg.norm(matrix, axis=0), 1.e-30)
    design = matrix/scale
    if constraints is None:
        return lstsq(design, rhs, cond=1.e-10, lapack_driver="gelsd")[0] / scale[:, None]
    rows = constraints/scale
    norms = np.linalg.norm(rows, axis=1)
    if np.any(norms == 0):
        raise ValueError("a requested focal or monopole constraint has zero sensitivity")
    rows = rows/norms[:, None]
    particular = lstsq(rows, values/norms[:, None], cond=1.e-12)[0]
    kernel = null_space(rows, rcond=1.e-12)
    step = lstsq(design @ kernel, rhs-design @ particular, cond=1.e-10, lapack_driver="gelsd")[0]
    return (particular + kernel @ step) / scale[:, None]


def _core_fit(sample):
    n, weights = sample["n"], sample["weight"]
    parts, target = sample["core"], sample["field"]
    # The core stores real cos(0,1,2,4) in that order. Parseval halves nonzero-mode powers.
    channels = (0, 1, 3, 7)
    matrices, targets = [], []
    for j, channel in enumerate(channels):
        w = weights if channel == 0 else weights/np.sqrt(2.)
        matrices.append(w[:, None] * parts[:n, j])
        targets.append(w * target[:n, channel])
    return _fit(np.vstack(matrices), np.concatenate(targets)[:, None], _constraints(sample, parts[:, 0]),
                _constraints(sample, target[:, :1]))[:, 0]


def _subtract_core(sample, weights):
    for j, channel in enumerate((0, 1, 3, 7)):
        sample["field"][:, channel] -= sample["core"][:, j] @ weights


def _fourier_matrix(sample, theta, layout):
    x, t = sample["x"], sample["t"]
    m = layout[0]
    ki, ri = global_fit._feature_indices(*layout[1:])
    radial = model._radial_even_basis(x, *np.split(theta, 2))
    polar = np.cos(np.arange(max(ki)+1)[:, None]*t)
    aa = coordinates.aa_from_xx0(x, sample["geometry"])
    gamma = (aa / np.hypot(aa, sample["geometry"].bScale) * np.sin(t))**operator.parity_power(m)
    return (radial[ri] * polar[ki] * (gamma/np.hypot(1., sample["radius"]))).T


def _fourier_fit(cfg, samples, i):
    spec = cfg.run.architecture.stages[i]
    theta = multistage.init_stage_trunk(spec, cfg.run.training.seed + 1009*i)
    weights = np.zeros(model.readout_param_size(spec))
    train = samples[0]
    n = train["n"]
    for layout, slices in global_fit._mode_groups(spec):
        m = layout[0]
        channels = slice(0, 1) if m == 0 else slice(2*m-1, 2*m+1)
        mat = _fourier_matrix(train, theta, layout)
        target = train["field"][:, channels]
        constraints = (_constraints(train, mat), _constraints(train, target)) if m == 0 else (None, None)
        fit = _fit(train["weight"][:, None]*mat[:n], train["weight"][:, None]*target[:n], *constraints)
        for j, segment in enumerate(slices):
            weights[segment] = fit[:, j]
        train["field"][:, channels] -= mat @ fit
        for other in samples[1:]:
            other["field"][:, channels] -= _fourier_matrix(other, theta, layout) @ fit
    return weights, theta


def _norms(sample):
    coef = sample["field"][:sample["n"]]
    power = coef[:, 0]**2 + np.sum(coef[:, 1:]**2, axis=1)/2
    return np.sqrt([np.sum(sample["volume"]*region*power) for region in sample["regions"]])


def fit_case(cfg, case, teacher, stage=0):
    """Single-query core readout to a physical teacher. Return coefficients and shifted errors."""
    if stage != 0:
        raise ValueError("fit_case returns the independent, unscaled core readout")
    if teacher.m_max < 4 or not cfg.core.short_widths_over_mass:
        raise ValueError("the extended core requires both real quadratures through mode four")
    samples = [_samples(cfg, case, teacher, shifted, cfg.core.grid_stage-1) for shifted in (False, True)]
    before = [_norms(s) for s in samples]
    weights = _core_fit(samples[0])
    for s in samples:
        _subtract_core(s, weights)
    return weights, _report(samples, before)


def _report(samples, initial):
    return {k: np.divide(_norms(s), v, out=np.zeros_like(v), where=v>0).tolist()
            for k, s, v in zip(("train", "shifted"), samples, initial, strict=True)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "checkpoint", "pn-table", "teacher", "output-dir"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--case-index", type=int, required=True)
    parser.add_argument("--fourier-stages", type=int, default=1)
    parser.add_argument("--core-grid-stage", type=int, choices=(1, 2, 3, 4))
    parser.add_argument("--fourier-grid-stage", type=int, choices=(1, 2, 3, 4), default=1)
    args = parser.parse_args(argv)
    cfg = pn_model.load_config(args.config)
    parent = pn_signed_spin_orbit.read(cfg, args.checkpoint, for_training=True)
    _, identity, _ = pn_spin_orbit._score_record(parent)
    case, _ = pn_model.authenticated_case(cfg, identity, args.pn_table, args.case_index)
    if parent.corrections or not 0 <= args.fourier_stages <= len(cfg.run.architecture.stages):
        raise ValueError("the spatial control starts from the frozen signed first stage")
    with np.load(args.teacher, allow_pickle=False) as saved:
        meta = json.loads(saved["metadata_json"].tobytes())
        if (meta["format"] != "pinndorama_pn_newton_teacher_v1" or meta["parent_sha256"] != parent.sha256
                or meta["pn_table_sha256"] != checkpoint.sha256(args.pn_table)
                or meta["case_index"] != args.case_index or not np.array_equal(meta["inputs"], case.inputs)):
            raise ValueError("teacher and query have different origins")
        teacher = PilotInterpolator(saved)
    if teacher.m_max < 4 or not cfg.core.short_widths_over_mass:
        raise ValueError("this control uses the extended core trunk and both quadratures through mode four")
    for spec in cfg.run.architecture.stages[:args.fourier_stages]:
        if spec["m_phi_max"] > teacher.m_max:
            raise ValueError("teacher azimuthal bandwidth is below the requested student bandwidth")
    core_grid = args.core_grid_stage or cfg.core.grid_stage
    samples = [_samples(cfg, case, teacher, shifted, core_grid-1) for shifted in (False, True)]
    initial = [_norms(s) for s in samples]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    teacher_sha = checkpoint.sha256(args.teacher)
    for i in range(args.fourier_stages+1):
        if i == 0:
            weights = _core_fit(samples[0])
            core_weights = weights
            for s in samples:
                _subtract_core(s, weights)
            correction = {}
        else:
            if i == 1 and core_grid != args.fourier_grid_stage:
                samples = [_samples(cfg, case, teacher, shifted, args.fourier_grid_stage-1) for shifted in (False, True)]
                initial = [_norms(s) for s in samples]
                for s in samples:
                    _subtract_core(s, core_weights)
            weights, theta = _fourier_fit(cfg, samples, i-1)
            correction = dict(theta=theta)
        head = np.zeros((cfg.rank, len(weights)))
        head[0] = weights
        correction.update(head=head, eps=np.asarray(1.))
        history = dict(stage=i+2, single_case_inputs=case.inputs, teacher_sha256=teacher_sha, core_grid_stage=core_grid,
                       fourier_grid_stage=args.fourier_grid_stage,
                       loss="relative_volume_correction_field_four_regions_two_foci_outer_monopole",
                       direction_relative_errors=_report(samples, initial))
        path = args.output_dir/f"single_case_stage_{i+2:02}.npz"
        pn_signed_spin_orbit.write_next(cfg, parent, correction, history, parent.sha256, path)
        parent = pn_signed_spin_orbit.read(cfg, path, for_training=True)
        print(json.dumps(dict(**history, checkpoint_sha256=parent.sha256)), flush=True)


if __name__ == "__main__":
    main()
