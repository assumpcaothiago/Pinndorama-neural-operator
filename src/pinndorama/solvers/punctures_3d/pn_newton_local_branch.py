"""A convex Shepard readout of a fixed dictionary of equation-trained local corrections."""
from dataclasses import dataclass, replace
import json

import jax.numpy as jnp
import numpy as np
from scipy.spatial.distance import cdist

from . import checkpoint, pn_core, pn_model, pn_newton_branch as shared, pn_signed_spin_orbit

NAME = "local_shepard"
FORMAT = "pinndorama_local_shepard_newton_branch_v1"


@dataclass(frozen=True)
class Head:
    centers: np.ndarray
    coefficients: np.ndarray
    bandwidth: float


def fit(rows, coefficients):
    """Use the median fourth-nearest spacing of the training centers, independent of corrections."""
    centers = shared._coordinates(rows)
    weights = np.asarray(coefficients, dtype=np.float64)
    if (len(centers) < 5 or len(np.unique(centers, axis=0)) != len(centers)
            or weights.ndim != 2 or len(weights) != len(centers) or not np.isfinite(weights).all()):
        raise ValueError("a local dictionary needs five or more distinct finite training inputs")
    dist = cdist(centers, centers)
    np.fill_diagonal(dist, np.inf)
    bandwidth = float(np.median(np.partition(dist, 3, axis=1)[:, 3]))
    return Head(centers, weights.copy(), bandwidth)


def coefficients(head, rows):
    """Weights form a partition of unity and reproduce every stored center exactly."""
    x = shared._coordinates(rows)
    dist = np.sum((x[..., None, :] - head.centers)**2, axis=-1)
    at_center = dist == 0.
    # Gaussian localization times the classical inverse-square distance. Subtracting
    # the maximum avoids underflow without changing normalized weights.
    logw = -.5*dist/head.bandwidth**2 - np.log(np.where(at_center, 1., dist))
    w = np.exp(logw-logw.max(axis=-1, keepdims=True))
    w /= w.sum(axis=-1, keepdims=True)
    return np.where(np.any(at_center, axis=-1, keepdims=True), at_center, w)


def readout(head, rows, sensors=None):
    return coefficients(head, rows) @ head.coefficients


def prepare(cfg, parent, head, row):
    row = pn_model.validate_query(cfg, row)
    frozen = pn_signed_spin_orbit.prepare(cfg, parent, row)
    weights = readout(head, row)
    added = pn_core.Prefix(cfg.core, jnp.asarray(weights), *row[:2], frozen.geometry)
    return replace(frozen, cores=(*frozen.cores, added))


def write(path, head, *, parent_sha, provenance):
    meta = dict(format=FORMAT, arm=NAME, parent_sha256=parent_sha, provenance=provenance,
                bandwidth_rule="median_fourth_nearest_training_distance", inverse_distance_power=2)
    return checkpoint._atomic_write_npz(path, dict(
        centers=head.centers, coefficients=head.coefficients, bandwidth=np.array(head.bandwidth),
        metadata_json=np.frombuffer(checkpoint._json_bytes(meta), np.uint8)))


def read(path, *, parent_sha, size):
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != {"centers", "coefficients", "bandwidth", "metadata_json"} or f["metadata_json"].dtype != np.uint8:
            raise ValueError("invalid local correction archive")
        meta = json.loads(bytes(f["metadata_json"]))
        if (meta.get("format") != FORMAT or meta.get("parent_sha256") != parent_sha or meta.get("arm") != NAME
                or meta.get("inverse_distance_power") != 2 or meta.get("bandwidth_rule") != "median_fourth_nearest_training_distance"):
            raise ValueError("invalid local correction parent or coordinate convention")
        rows = np.array(meta["provenance"]["input_rows"])
        centers = pn_model._float_array(f["centers"], (len(rows), 3), "stored local coordinates")
        weight = pn_model._float_array(f["coefficients"], (len(rows), size), "stored local readouts")
        saved_h = pn_model._float_array(f["bandwidth"], (), "bandwidth")
        ref = fit(rows, weight)
        if not np.array_equal(centers, ref.centers) or not np.isclose(float(saved_h), ref.bandwidth, rtol=1e-14, atol=0):
            raise ValueError("local coordinate dictionary is inconsistent with stored inputs")
        return Head(centers, weight, float(saved_h)), meta
