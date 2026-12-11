"""Fit the shared correction head in physical fields, both mass tangents and the outer monopole."""
from dataclasses import replace

import numpy as np
from scipy.linalg import eigh, solve

from .fourier_pilot import real_fourier_basis
from . import pn_model, pn_newton_branch as branch, pn_newton_student as student


def _total_norms(sample, frozen, m_max):
    n = sample["n"]
    phi = 2*np.pi*np.arange(64)/64
    phases = real_fourier_basis(phi, m_max)
    chunk = 512
    energies = []
    for start in range(0, n, chunk):
        sl = slice(start, min(start+chunk, n))
        predicted = np.asarray(frozen.rings(sample["x"][sl], sample["t"][sl], phi))
        energies.extend(np.mean((predicted+sample["field"][sl] @ phases)**2, axis=1))
    return np.array([np.dot(sample["volume"]*mask, energies) for mask in sample["regions"]])


def metric(cfg, case, teacher, target_weights, frozen):
    """Return seven quadratic forms for perturbations of this case's 116 physical readouts."""
    sample = student._samples(cfg, case, teacher, False, cfg.core.grid_stage-1)
    n = sample["n"]
    columns = sample["core"]
    denominators = _total_norms(sample, frozen, teacher.m_max)
    jacobians = []
    # Integrate the square of each angular mode. Nonzero real cosine modes have half weight.
    for mask, denominator in zip(sample["regions"], denominators, strict=True):
        weight = sample["volume"]*mask/denominator
        cols = columns[:n][mask]
        w = weight[mask, None]
        gram = cols[:, 0].T @ (w*cols[:, 0])
        for m in (1, 2, 3):
            gram += .5*(cols[:, m].T @ (w*cols[:, m]))
        jacobians.append(gram)
    # Implicit equations are M_i = (1+u_i)m_i + m0*m1/(2D).
    focus_columns = columns[n:n+2, 0]
    # Per-query spatial fits enforce both focal values and this same outer mean.
    np.testing.assert_allclose(focus_columns @ target_weights, sample["field"][n:n+2, 0], rtol=1e-8, atol=1e-10)
    focus = np.asarray(frozen.focus()) + sample["field"][n:n+2, 0]
    mass = np.asarray(pn_model.bare_masses(case.targets, focus, case.inputs[1]))
    adm_jac = np.diag(1+focus) + np.tile(mass[::-1], (2, 1))/(2*case.inputs[1])
    relative_mass_jac = np.linalg.solve(adm_jac, -mass[:, None]*focus_columns) / mass[:, None]
    jacobians.extend(np.outer(v, v) for v in relative_mass_jac)
    # The same outer Gauss mean as the per-query student's hard monopole constraint.
    bound = slice(n+2, None)
    func = sample["quadrature"] @ columns[bound, 0]
    u_outer = np.asarray(frozen.rings(sample["x"][bound], sample["t"][bound], 2*np.pi*np.arange(64)/64))
    total_outer = sample["quadrature"] @ u_outer.mean(axis=1) + sample["quadrature"] @ sample["field"][bound, 0]
    jacobians.append(np.outer(func, func) / total_outer**2)
    result = np.asarray(jacobians)
    if result.shape != (7, cfg.core.size, cfg.core.size) or not np.isfinite(result).all():
        raise ValueError("invalid regional field, focal mass or boundary metric")
    return result


def fit(rows, sensors, targets, metrics, *, pde_tangent=None):
    """Solve the seven-objective regression with fold-local standardization and physical ridge."""
    rows, sensors, targets, metrics = map(np.asarray, (rows, sensors, targets, metrics))
    n, width = targets.shape
    if metrics.shape != (n, 7, width, width):
        raise ValueError("one seven-term readout metric is required per training case")
    original = branch.fit("residual_pca", rows, sensors, targets)
    x = branch._features(original.arm, rows, sensors, original.sensor_mean, original.sensor_std, original.basis)
    z = (x - original.feature_mean) / original.feature_std
    scale2 = np.mean(np.einsum("ni,nkij,nj->nk", targets, metrics, targets), axis=0)
    if np.any(scale2 <= 0) or not np.isfinite(scale2).all():
        raise ValueError("cannot normalize a zero baseline objective")
    g = np.einsum("k,nkij->nij", 1/(7*scale2), metrics)
    field_metric = g
    if pde_tangent is not None:
        hessian, gradient = map(np.asarray, pde_tangent)
        if hessian.shape != g.shape or gradient.shape != targets.shape:
            raise ValueError("expected one normalized Hamiltonian/Robin quadratic form per spatial readout")
        # The field objective is centered on the local readout. The equation is
        # linearized at zero increment and has its own, generally nonzero, affine term.
        g = g + hessian
    mean = np.mean(g, axis=0)
    # Whiten natural spatial column scales before solving the coupled parameter/space regression.
    # The floor affects the preconditioner only; all spatial directions remain in the data term.
    diagonal = np.sqrt(np.diag(mean))
    if np.any(diagonal <= 0):
        raise ValueError("unobserved spatial channel")
    values, vectors = eigh(mean/diagonal[:, None]/diagonal[None, :])
    if values.min() < -1e-11*values.max():
        raise ValueError("nonpositive aggregate spatial metric")
    floor = max(values.max()*1e-14, np.finfo(float).eps)
    whitening = (vectors/diagonal[:, None]) / np.sqrt(np.maximum(values, floor))
    whitened = whitening.T @ g @ whitening
    rank = z.shape[1]
    # K has row/column order (branch feature, spatial channel). Shared epsilon follows GWJ-060.
    products = np.einsum("ni,nj->nij", z, z).reshape(n, rank*rank)
    K = (products.T @ whitened.reshape(n, width*width)).reshape(rank, rank, width, width)
    K = K.transpose(0, 2, 1, 3).reshape(rank*width, rank*width)
    force = np.einsum("ni,nij,jk->nk", targets, field_metric, whitening)
    if pde_tangent is not None:
        force -= gradient @ whitening
    rhs = z.T @ force
    ridge = (branch.RIDGE*np.linalg.svd(z[:, 1:], compute_uv=False)[0])**2
    gbar = (whitened.mean(axis=0) + whitened.mean(axis=0).T)/2
    for j in range(1, rank):
        block = slice(j*width, (j+1)*width)
        K[block, block] += ridge*gbar
    K = (K + K.T)/2
    try:
        result = solve(K, rhs.ravel(), assume_a="pos")
    except np.linalg.LinAlgError:
        result = np.linalg.lstsq(K, rhs.ravel(), rcond=1e-14)[0]
    head = result.reshape(rank, width) @ whitening.T
    if not np.isfinite(head).all():
        raise ValueError("nonfinite physical projection")
    return replace(original, coefficient=head), dict(
        baseline_rms=np.sqrt(scale2).tolist(), spatial_spectrum_extrema=values[[0, -1]].tolist(),
        normal_relative_residual=float(np.linalg.norm(K@result-rhs.ravel())/np.linalg.norm(rhs)),
        ridge_squared=float(ridge))


def better_objective(candidate, original, parent):
    """Select solely on four omitted total-field norms and both exact masses."""
    decision = {}
    for key in ("total_relative", "bare_relative"):
        base = np.asarray(parent[key])
        for arm, record in (("A", original), ("B", candidate)):
            decision[f"{arm}_{key}"] = float(np.mean((np.asarray(record[key])/base)**2))
    use = all(decision["B_"+k] < decision["A_"+k] for k in ("total_relative", "bare_relative"))
    return use, decision
