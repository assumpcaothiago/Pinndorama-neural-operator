"""Off-grid finite-difference check of a converged spectral puncture field."""

from functools import partial

import numpy as np

from ..solvers.punctures_3d_multipatch.operator import evaluate_bowen_york_source_at_cartesian
from ..solvers.punctures_3d_multipatch.relative_l2_twopunctures import evaluate_tpspec01_cancellation_free


def laplacian4(field, points, spacing, center):
    """Centered fourth-order Cartesian Laplacian with a different spacing at each point."""
    lap = np.zeros(len(points))
    for axis in np.eye(3):
        dx = spacing[:, None] * axis
        lap += 16 * (field(points + dx) - center + field(points - dx) - center)
        lap -= field(points + 2 * dx) - center + field(points - 2 * dx) - center
    return lap / (12 * spacing**2)


def audit(tp, physics, targets, settings):
    """Compare two difference spacings on off-axis physical shells around both punctures and the origin."""
    n = int(settings["audit_direction_count"])
    index = np.arange(n) + 0.5
    mu = 1 - 2 * index / n
    phi = (np.sqrt(5) - 1) * np.pi * index
    ring = np.sqrt(1 - mu**2)
    dirs = np.column_stack((ring * np.cos(phi), ring * np.sin(phi), mu))
    groups = {}
    field = partial(evaluate_tpspec01_cancellation_free, tp.binary_path, batch_size=128)
    for name, origin, radii in (
        ("heavy", physics.zPunc, np.asarray(settings["audit_r_over_mass"]) * targets[0]),
        ("light", -physics.zPunc, np.asarray(settings["audit_r_over_mass"]) * targets[1]),
        ("exterior", 0.0, np.asarray(settings["audit_exterior_radius"])),
    ):
        points = np.concatenate([dirs * r + [0, 0, origin] for r in radii])
        scale = np.minimum(
            np.linalg.norm(points - [0, 0, physics.zPunc], axis=1),
            np.linalg.norm(points + [0, 0, physics.zPunc], axis=1),
        )
        value = field(points)
        bg, a2 = evaluate_bowen_york_source_at_cartesian(*points.T, physics)
        source = 0.125 * a2 * (bg + value) ** -7
        norm = np.linalg.norm(source)
        laps = [laplacian4(field, points, f * scale, value) for f in settings["audit_step_fractions"]]
        groups[name] = dict(
            count=len(points),
            residual_over_source=[float(np.linalg.norm(lap + source) / norm) for lap in laps],
            stencil_difference_over_source=float(np.linalg.norm(laps[1] - laps[0]) / norm),
            max_abs_scaled_residual=[float(np.max(scale**2 * np.abs(lap + source))) for lap in laps],
        )
    return groups
