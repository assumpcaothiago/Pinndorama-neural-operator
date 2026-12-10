"""Four aligned-orbit inputs and one learned Gauss-law amplitude on a frozen PN operator."""
import argparse
from itertools import product
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import checkpoint, config, coordinates, evaluate, pn_model, pn_residual_audit


INPUT_ORDER = ("target_mass_ratio", "separation_over_M", "chi_light_L", "chi_heavy_L")
ACTIVE = (0, 1, 4, 7)
TRAIN_SEED = 150914
VALIDATION_SEED = 150915
# Degree followed by lexicographic order within each degree is part of the checkpoint.
POWERS = np.array(sorted((p for p in product(range(4), repeat=4) if sum(p) <= 3),
                         key=lambda p: (sum(p), p)), dtype=int)


def expand_inputs(rows):
    """Map aligned spins in the PN orbital frame to the ordinary eight PN inputs."""
    rows = np.asarray(rows, dtype=np.float64)
    if rows.shape[-1:] != (4,) or not np.isfinite(rows).all():
        raise ValueError("expected four finite aligned inputs per case")
    full = np.zeros((*rows.shape[:-1], 8), dtype=np.float64)
    full[..., ACTIVE] = rows
    return full


def _bounds(cfg):
    center = np.asarray(cfg.center)
    width = np.asarray(cfg.half_width)
    if np.any(np.abs(center[[2, 3, 5, 6]]) > width[[2, 3, 5, 6]]):
        raise ValueError("parent domain does not contain the aligned-spin slice")
    return center[list(ACTIVE)], width[list(ACTIVE)]


def stratified_rows(cfg, count=256, seed=TRAIN_SEED):
    """A reproducible joint Latin hypercube with every marginal stratum visited once."""
    if type(count) is not int or count <= 0 or type(seed) is not int or seed < 0:
        raise ValueError("design requires a positive count and a nonnegative integer seed")
    center, width = _bounds(cfg)
    rng = np.random.Generator(np.random.PCG64(seed))
    ranks = np.column_stack([rng.permutation(count) for _ in range(4)])
    unit = (ranks + rng.random((count, 4))) / count
    return center + (2 * unit - 1) * width


def independent_validation_rows(cfg, count=32, seed=VALIDATION_SEED):
    if seed == TRAIN_SEED:
        raise ValueError("validation design must have its own seed")
    return stratified_rows(cfg, count, seed)


@jax.jit
def _features(x):
    values = jnp.stack((jnp.ones_like(x), x, (3*x*x - 1)/2, (5*x*x - 3)*x/2), axis=-1)
    return jnp.prod(values[..., jnp.arange(4), POWERS], axis=-1)


def _design(cfg, rows):
    config.enable_jax_x64()
    rows = np.asarray(rows, dtype=np.float64)
    center, width = _bounds(cfg)
    if (rows.shape[-1:] != (4,) or not np.isfinite(rows).all()
            or np.any(rows < center - width) or np.any(rows > center + width)):
        raise ValueError("expected four finite aligned inputs inside the frozen parent's domain")
    return _features(jnp.asarray((rows - center) / width))


def fit(cfg, rows, scales, *, seed=TRAIN_SEED):
    """Fit lambda−1 to independently computed nonlinear Gauss-law roots in design order."""
    rows = np.asarray(rows, dtype=np.float64)
    scales = np.asarray(scales, dtype=np.float64)
    if (rows.ndim != 2 or rows.shape[1] != 4 or len(rows) < len(POWERS)
            or scales.shape != (len(rows),) or not np.isfinite(scales).all() or np.any(scales <= 0)):
        raise ValueError("need a positive finite Gauss-law root for every training design row")
    if not np.array_equal(rows, stratified_rows(cfg, len(rows), seed)):
        raise ValueError("input rows disagree with the declared joint training design")
    coefficients, _, rank, _ = jnp.linalg.lstsq(_design(cfg, rows), jnp.asarray(scales - 1.), rcond=None)
    if int(rank) != len(POWERS):
        raise ValueError("aligned training design is rank deficient")
    return pn_model._float_array(coefficients, (len(POWERS),), "scale correction")


def amplitude(cfg, coefficients, four_inputs):
    """Evaluate the scalar for one aligned orbit or a batch of aligned orbits."""
    basis = _design(cfg, four_inputs)
    coeff = pn_model._float_array(coefficients, (len(POWERS),), "scale correction")
    return 1. + basis @ jnp.asarray(coeff)


def scaled_stages(cfg, stages, coefficients, four_inputs):
    if np.shape(four_inputs) != (4,):
        raise ValueError("predict one aligned orbit at a time")
    scale = amplitude(cfg, coefficients, four_inputs)
    if not np.isfinite(float(scale)) or float(scale) <= 0:
        raise ValueError("learned field amplitude must be finite and positive")
    return [{**s, "eps": scale * s["eps"]} for s in stages]


def predict(cfg, stages, coefficients, four_inputs, points):
    """Forward field and physical bare masses derived from the rescaled puncture values."""
    scaled = scaled_stages(cfg, stages, coefficients, four_inputs)
    return pn_model.predict(cfg, scaled, expand_inputs(four_inputs), points)


def _parent_identity(cfg, parent_meta, parent_sha):
    digests = pn_residual_audit.verified_config_hashes(cfg, parent_meta)
    return {**digests, "parent_checkpoint_sha256": parent_sha,
            "parent_source_provenance": parent_meta["source_provenance"], "nrpypn_revision": cfg.nrpypn_revision}


def _metadata(cfg, parent, training_pn_table_sha256, physics_roots_sha256, training_count, training_seed):
    if not all(pn_model._digest(v, 64) for v in (training_pn_table_sha256, physics_roots_sha256)):
        raise ValueError("aligned source and physics root provenance require SHA-256 digests")
    if (type(training_count) is not int or training_count < len(POWERS)
            or type(training_seed) is not int or training_seed < 0):
        raise ValueError("invalid aligned design count or seed")
    center, width = _bounds(cfg)
    return {**parent, "format": "pn_aligned_gauss_amplitude", "schema_version": 1, "dtype": "float64",
            "input_order": list(INPUT_ORDER), "center": center.tolist(), "half_width": width.tolist(),
            "branch": "lambda_minus_one_total_degree_3_legendre", "multi_indices": POWERS.tolist(),
            "bare_mass_rule": "parent_target_ADM_from_scaled_focal_fields", "design": "latin_hypercube_pcg64_v1",
            "training_seed": training_seed, "training_count": training_count,
            "training_pn_table_sha256": training_pn_table_sha256, "physics_roots_sha256": physics_roots_sha256}


def save(cfg, path, parent_path, coefficients, *, training_pn_table_sha256, physics_roots_sha256,
         training_count=256, training_seed=TRAIN_SEED):
    """Save only the amplitude coefficients and their provenance; parent weights stay frozen."""
    path = Path(path).resolve()
    if path == Path(parent_path).resolve():
        raise ValueError("aligned checkpoint and its frozen parent must have different paths")
    _, parent_meta, sha = pn_model.load(cfg, parent_path)
    metadata = _metadata(cfg, _parent_identity(cfg, parent_meta, sha), training_pn_table_sha256,
                         physics_roots_sha256, training_count, training_seed)
    coeff = pn_model._float_array(coefficients, (len(POWERS),), "scale correction")
    path.parent.mkdir(parents=True, exist_ok=True)
    return checkpoint._atomic_write_npz(path, {"coefficients": coeff,
                                       "metadata_json": np.frombuffer(checkpoint._json_bytes(metadata), np.uint8)})


def load(cfg, path, parent_path):
    stages, parent_meta, sha = pn_model.load(cfg, parent_path)
    identity = _parent_identity(cfg, parent_meta, sha)
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {"coefficients", "metadata_json"}:
            raise ValueError("invalid aligned checkpoint array names")
        raw = archive["metadata_json"]
        if raw.ndim != 1 or raw.dtype != np.uint8:
            raise ValueError("invalid aligned checkpoint metadata")
        meta = json.loads(raw.tobytes())
        if not isinstance(meta, dict):
            raise ValueError("invalid aligned checkpoint metadata")
        expected = _metadata(cfg, identity, meta.get("training_pn_table_sha256"), meta.get("physics_roots_sha256"),
                             meta.get("training_count"), meta.get("training_seed"))
        if meta != expected:
            raise ValueError("aligned checkpoint disagrees with its frozen parent, basis or input domain")
        coefficients = pn_model._float_array(archive["coefficients"], (len(POWERS),), "scale correction")
    return stages, coefficients, meta, checkpoint.sha256(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "parent", "checkpoint", "coords", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--inputs", type=float, nargs=4, metavar=("Q", "D", "CHI_LIGHT_L", "CHI_HEAVY_L"), required=True)
    parser.add_argument("--batch-size", type=int, default=65536)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    cfg = pn_model.load_config(args.config)
    stages, coefficients, _, _ = load(cfg, args.checkpoint, args.parent)
    native = evaluate.load_coordinates(args.coords)
    evaluate._validate_domain(*native, cfg.run.collocation)
    points = np.column_stack(native)
    inputs = expand_inputs(args.inputs)
    scaled = scaled_stages(cfg, stages, coefficients, args.inputs)
    geo = pn_model.geometry_for_input(cfg, inputs)
    cart = coordinates.xx_to_cart(*native, geo, xp=np)
    field = np.empty(len(points))
    for start in range(0, len(points), args.batch_size):
        batch = slice(start, start + args.batch_size)
        values, masses = jax.device_get(pn_model.predict(cfg, scaled, inputs, points[batch]))
        field[batch] = values
    if not np.isfinite(field).all() or not np.isfinite(masses).all() or np.any(masses <= 0):
        raise ValueError("nonfinite aligned field or inadmissible bare masses")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(args.output, np.column_stack((*native, *cart, field, np.broadcast_to(masses, (len(field), 2)))),
               fmt="%.17e", header="xx0 xx1 xx2 x_cartesian y_cartesian z_cartesian u_nn bare_mass_0 bare_mass_1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
