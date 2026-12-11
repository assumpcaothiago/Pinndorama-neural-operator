"""A shared diagnostic readout for the equation-derived correction to a frozen G23 field."""
from dataclasses import dataclass, replace
import json

import jax.numpy as jnp
import numpy as np

from . import checkpoint, coordinates, global_sampling, operator, pn_core, pn_model
from . import pn_residual_audit, pn_signed_spin_orbit

FORMAT = "pinndorama_shared_newton_branch_v1"
ARMS = ("parameter_quadratic", "parameter_cubic_control", "residual_pca")
N_SENSOR = 96
RANK = 4
RIDGE = 1.e-3


def select_indices(rows):
    """Choose the prescribed 27 anchors and 32 farthest remaining points in normalized parameter space."""
    rows = np.asarray(rows)
    if rows.shape != (283, 8):
        raise ValueError("the GWJ-060 pilot requires the authenticated 283-row design")
    x = _coordinates(rows)
    chosen = list(range(27))
    dist2 = np.min(np.sum((x[:, None, :] - x[chosen][None, :, :])**2, axis=2), axis=1)
    for _ in range(32):
        dist2[chosen] = -1.
        new = int(np.argmax(dist2))
        chosen.append(new)
        dist2 = np.minimum(dist2, np.sum((x - x[new])**2, axis=1))
    return np.array(chosen, dtype=int)


def folds(rows):
    """Keep anchors throughout and stratify the selected interior rows among four fixed folds."""
    if len(rows) != 59:
        raise ValueError("expected the prescribed 27+32 inputs")
    rng = np.random.default_rng(150960)
    rows = np.asarray(rows)
    spin = np.max(abs(rows[:, [4, 7]]), axis=1)
    group = 3 * (np.log10(rows[:, 0]) >= .5) + np.digitize(spin, [.3, .7])
    labels = np.full(len(rows), -1)
    offset = 0
    for k in range(6):
        take = rng.permutation(np.where((np.arange(len(rows)) >= 27) & (group == k))[0])
        labels[take] = (np.arange(len(take)) + offset) % 4
        offset = (len(take) + offset) % 4
    return labels


def _coordinates(rows):
    x = np.asarray(rows, dtype=np.float64)[..., [0, 4, 7]].copy()
    x[..., 0] = 2 * np.log10(x[..., 0]) - 1
    x[..., 1:] /= .9
    return x


def _features(arm, rows, sensors, sensor_mean, sensor_std, basis):
    q, light, heavy = np.moveaxis(_coordinates(rows), -1, 0)
    terms = [np.ones_like(q), q, light, heavy, (3*q*q-1)/2, (3*light*light-1)/2,
             (3*heavy*heavy-1)/2, q*light, q*heavy, light*heavy]
    if arm == "parameter_cubic_control":
        terms.extend([(5*x*x*x-3*x)/2 for x in (q, light, heavy)])
        terms.append(q*light*heavy)
    matrix = np.stack(terms, axis=-1)
    if arm == "residual_pca":
        sensor_coords = ((sensors - sensor_mean) / sensor_std) @ basis
        matrix = np.concatenate((matrix, sensor_coords), axis=-1)
    return matrix


def signature(cfg, parent, row, prepared=None):
    """Sample mass-scaled Hamiltonian defects at 96 physical points from the input and frozen weights."""
    row = pn_model.validate_query(cfg, row)
    if prepared is None:
        prepared = pn_signed_spin_orbit.prepare(cfg, parent, row)
    case = pn_signed_spin_orbit.momentum_case(parent, row)
    masses = np.asarray(prepared.masses())
    targets = np.asarray(case.targets)
    mu = np.array([-.73, .07, .79])
    phi = np.array([.29, 1.9, 3.4, 5.1])
    b = row[1] / 2
    rho, z, scale = [], [], []
    for center, length, radii in ((b, targets[0], [.12, .5, 2.5]), (-b, targets[1], [.12, .5, 2.5]),
                                  (0., 1., [8., 22.])):
        r = length*np.array(radii)[:, None]
        rho.extend((r*np.sqrt(1.-mu**2)).ravel())
        z.extend((center+r*mu).ravel())
        # Each far sphere weights the physical Laplacian in its radius units.
        size = np.ones_like(r)*length if center != 0 else r
        scale.extend(np.repeat(size[:, 0]**2, len(mu)))
    x, theta = global_sampling.native_meridian(np.array(rho), np.array(z), prepared.geometry)
    physics = replace(cfg.run.physics, **case.source_parameters(masses))
    run = replace(cfg.run, geometry=prepared.geometry, physics=physics)
    pde = operator.precompute_2d_meridian_coefficients(x, theta, run.geometry, physics, compute_source=False)
    rob = operator.precompute_outer_robin_2d_coefficients(np.array([1.]), np.array([1.1]), run.geometry)
    grid = dict(xx2_1d=phi, pde=pde, rob=rob)
    u, jlap, _ = prepared.grid_state(grid)
    coefficient, green = pn_residual_audit._cartesian_source(grid, run)
    psi = 1. + np.asarray(u) + (green @ masses)[:, None]
    if np.min(psi) <= 0 or not np.isfinite(psi).all():
        raise ValueError("invalid conformal factor in frozen residual sensors")
    jr = np.asarray(jlap) + coefficient * psi**-7
    jac = coordinates.volume_element_from_xx(x, theta, run.geometry)
    result = ((np.array(scale) / jac)[:, None] * jr).ravel()
    if result.shape != (N_SENSOR,) or not np.isfinite(result).all():
        raise ValueError("invalid physical residual sensor vector")
    return result


@dataclass(frozen=True)
class Head:
    arm: str
    sensor_mean: np.ndarray
    sensor_std: np.ndarray
    basis: np.ndarray
    feature_mean: np.ndarray
    feature_std: np.ndarray
    coefficient: np.ndarray


def fit(arm, rows, sensors, targets):
    """Train PCA and ridge on the supplied training cases only, without a penalized intercept."""
    if arm not in ARMS:
        raise ValueError("unknown shared correction branch")
    rows, sensors, targets = [np.asarray(a, dtype=np.float64) for a in (rows, sensors, targets)]
    if rows.ndim != 2 or rows.shape[1] != 8 or sensors.shape != (len(rows), N_SENSOR):
        raise ValueError("invalid binary or sensor dimensions")
    if targets.ndim != 2 or targets.shape[0] != len(rows) or not all(np.isfinite(v).all() for v in (rows, sensors, targets)):
        raise ValueError("invalid proposal coefficient data")
    sensor_mean = sensors.mean(axis=0)
    sensor_std = sensors.std(axis=0)
    sensor_std = np.where(sensor_std > 1.e-14, sensor_std, 1.)
    if arm == "residual_pca":
        normalized = (sensors - sensor_mean) / sensor_std
        _, _, vt = np.linalg.svd(normalized, full_matrices=False)
        basis = vt[:RANK].T
    else:
        basis = np.empty((N_SENSOR, 0), dtype=np.float64)
    x = _features(arm, rows, sensors, sensor_mean, sensor_std, basis)
    mean, std = x.mean(axis=0), x.std(axis=0)
    mean[0] = 0.
    std = np.where(std > 1.e-14, std, 1.)
    z = (x-mean)/std
    u, s, vt = np.linalg.svd(z[:, 1:], full_matrices=False)
    target_mean = targets.mean(axis=0)
    slope = vt.T @ ((s/(s*s + (RIDGE*s[0])**2))[:, None] * (u.T @ (targets-target_mean)))
    return Head(arm, sensor_mean, sensor_std, basis, mean, std, np.vstack((target_mean, slope)))


def readout(head, rows, sensors):
    x = _features(head.arm, rows, sensors, head.sensor_mean, head.sensor_std, head.basis)
    return ((x-head.feature_mean)/head.feature_std) @ head.coefficient


def prepare(cfg, parent, head, row):
    """Evaluate one shared readout and add it to the parent for all subsequent physical queries."""
    row = pn_model.validate_query(cfg, row)
    frozen = pn_signed_spin_orbit.prepare(cfg, parent, row)
    sensors = signature(cfg, parent, row, frozen) if head.arm == "residual_pca" else None
    weights = readout(head, row, sensors)
    core = pn_core.Prefix(cfg.core, jnp.asarray(weights), *row[:2], frozen.geometry)
    return replace(frozen, cores=(*frozen.cores, core))


def write(path, head, *, parent_sha, provenance):
    arrays = {k: v for k, v in vars(head).items() if k != "arm"}
    meta = dict(format=FORMAT, arm=head.arm, parent_sha256=parent_sha, provenance=provenance,
                relative_ridge=RIDGE, principal_components=RANK)
    arrays["metadata_json"] = np.frombuffer(checkpoint._json_bytes(meta), np.uint8)
    return checkpoint._atomic_write_npz(path, arrays)


def read(path, *, parent_sha, size):
    """Require the same frozen prefix and exact head layout when restoring a diagnostic stage."""
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(bytes(f["metadata_json"]))
        arm = meta["arm"]
        if (meta.get("format") != FORMAT or arm not in ARMS or meta.get("parent_sha256") != parent_sha
                or meta.get("relative_ridge") != RIDGE or meta.get("principal_components") != RANK):
            raise ValueError("incompatible shared Newton branch or frozen parent")
        rank = 10 if arm == "parameter_quadratic" else 14
        shapes = dict(sensor_mean=(N_SENSOR,), sensor_std=(N_SENSOR,),
                      basis=(N_SENSOR, RANK if arm == "residual_pca" else 0),
                      feature_mean=(rank,), feature_std=(rank,), coefficient=(rank, size))
        if set(f.files) != {*shapes, "metadata_json"} or f["metadata_json"].dtype != np.uint8:
            raise ValueError("invalid shared branch archive layout")
        arrays = {k: pn_model._float_array(f[k], shape, k) for k, shape in shapes.items()}
        if np.any(arrays["sensor_std"] <= 0) or np.any(arrays["feature_std"] <= 0):
            raise ValueError("invalid shared branch feature scales")
        return Head(arm=arm, **arrays), meta
