"""Fixed-case branch-conditioned JAX field with the original global C06 trunk."""
from functools import lru_cache
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ..punctures_3d_multipatch.jax_model import _physical_input
from . import checkpoint, config, coordinates, model


def _latent(params, mu):
    hidden = jnp.tanh(mu @ params["input_w"] + params["input_b"])
    return hidden @ params["latent_w"] + params["latent_b"]


def _seeded_branch(run, index):
    settings = run.global_operator
    rng = np.random.default_rng(run.training.seed + index)
    width, rank = settings.width, settings.rank
    return {
        "input_w": rng.normal(size=(15, width)) / np.sqrt(15),
        "input_b": rng.uniform(-0.1, 0.1, width),
        "latent_w": rng.normal(size=(width, rank)) / np.sqrt(width),
        "latent_b": rng.uniform(-0.1, 0.1, rank),
    }


def condition_readout(run, index, fitted):
    """Lift the identifiable fixed-input coefficient vector into a rank-R readout."""
    config.enable_jax_x64()
    params = {**_seeded_branch(run, index), "theta": jnp.asarray(fitted["theta"]),
              "eps": jnp.asarray(fitted["eps"], dtype=jnp.float64)}
    latent = _latent(params, _physical_input(run.physics))
    norm2 = latent @ latent
    if not bool(jax.device_get(jnp.isfinite(norm2) & (norm2 > jnp.finfo(jnp.float64).tiny))):
        raise ValueError("physical branch has no finite readout direction")
    params["head"] = jnp.outer(latent / norm2, fitted["W"])
    return params


def init_deeponet_stage(run, index, theta, eps):
    """Start at zero field with independent monopole features visible to the branch."""
    config.enable_jax_x64()
    spec = run.architecture.stages[index]
    branch = _seeded_branch(run, index)
    rank = run.global_operator.rank
    if rank < 2:
        raise ValueError("branch prefit requires rank >= 2")
    # The first channel supplies a readout direction at zero field. The other
    # channels have a nonzero trunk and zero branch output, hence nonzero branch
    # derivatives of the physical field from the very first training step.
    branch["latent_w"].fill(0.)
    branch["latent_b"].fill(0.)
    branch["latent_b"][0] = 1.
    head = np.zeros((rank, model.readout_param_size(spec)))
    n_radial = model.stage_channel_slices(spec)[0][4]
    count = min(rank - 1, n_radial)
    if run.global_operator.branch_hidden_start:
        pairs = min(count, run.global_operator.width // 2)
        if pairs == 0:
            raise ValueError("branch_hidden_start requires a width of at least two")
        # Paired hidden units have identical activations. Their exactly opposite
        # unit weights give zero signal but independent, nonzero derivatives
        # with respect to their two sets of trainable input weights and biases.
        for i in range(count):
            left = 2 * (i % pairs)
            right = left + 1
            branch["input_w"][:, right] = branch["input_w"][:, left]
            branch["input_b"][right] = branch["input_b"][left]
            branch["latent_w"][left, i + 1] = 1.
            branch["latent_w"][right, i + 1] = -1.
    columns = np.linspace(0, n_radial - 1, count, dtype=int)
    head[np.arange(1, count + 1), columns] = 1.
    return {**branch, "head": head, "eps": np.asarray(eps, dtype=np.float64),
            "theta": np.asarray(theta, dtype=np.float64)}


_branch_jacobian = jax.jit(jax.jacrev(_latent))


def branch_tangent(params, mu, signal_step):
    """Minimum-norm neural weight step for the active monopole latent outputs."""
    branch = {k: params[k] for k in ("input_w", "input_b", "latent_w", "latent_b")}
    n = len(signal_step)
    jac = {k: np.asarray(a)[1:n + 1].reshape(n, -1)
           for k, a in _branch_jacobian(branch, mu).items()}
    # Output biases ensure the latent Jacobian is full row rank.
    dual = np.linalg.solve(sum(a @ a.T for a in jac.values()), signal_step)
    return {k: (dual @ a).reshape(branch[k].shape) for k, a in jac.items()}


def _effective(spec, params, mu):
    return {**spec, "W": _latent(params, mu) @ params["head"],
            "eps": params["eps"], "theta": params["theta"]}


def device_effective_stages(run, stages):
    """Contract each branch and head for the current binary on the JAX device."""
    config.enable_jax_x64()
    mu = _physical_input(run.physics)
    return [_effective(spec, params, mu) for spec, params in zip(run.architecture.stages, stages)]


def effective_stages(run, stages):
    """Materialize coefficients for native checkpoint readers and independent audits."""
    host = jax.device_get(device_effective_stages(run, stages))
    return [{**stage, "W": np.asarray(stage["W"]), "theta": np.asarray(stage["theta"]),
             "eps": float(stage["eps"])} for stage in host]


@lru_cache(maxsize=32)
def _kernel(geometry, descriptors, rings):
    specs = [dict(items) for items in descriptors]

    @jax.jit
    def evaluate(stages, mu, x0, x1, phi):
        effective = [_effective(spec, p, mu) for spec, p in zip(specs, stages)]
        if rings:
            return model._multistage_meridian({"stages": effective}, x0, x1, phi, geometry, xp=jnp)
        raw = jnp.zeros_like(x0)
        for stage in effective:
            raw += model.eval_stage_contracted(x0, x1, phi, stage["eps"] * stage["W"],
                                               stage["theta"], stage, geometry, xp=jnp)
        radius = coordinates.spherical_radius_from_xx(x0, x1, geometry, xp=jnp)
        return raw / jnp.sqrt(1.0 + radius**2)

    return evaluate


def _predict(run, stages, x0, x1, phi, rings):
    config.enable_jax_x64()
    signature = tuple(tuple(sorted(spec.items())) for spec in run.architecture.stages[:len(stages)])
    return _kernel(run.geometry, signature, rings)(stages, _physical_input(run.physics),
            jnp.asarray(x0, dtype=jnp.float64), jnp.asarray(x1, dtype=jnp.float64),
            jnp.asarray(phi, dtype=jnp.float64))


def predict(run, stages, points):
    """Forward-only regular field at scattered native (xx0, xx1, phi) points."""
    points = jnp.asarray(points, dtype=config.jax_dtype())
    return _predict(run, stages, points[:, 0], points[:, 1], points[:, 2], False)


def predict_rings(run, stages, xx0, xx1, phi):
    """Evaluate every azimuth on each supplied meridian."""
    return _predict(run, stages, xx0, xx1, phi, True)


def _shapes(run, spec):
    w, r = run.global_operator.width, run.global_operator.rank
    return {"input_w": (15, w), "input_b": (w,), "latent_w": (w, r), "latent_b": (r,),
            "head": (r, model.readout_param_size(spec)), "theta": (model.trunk_param_size(spec),),
            "eps": ()}


def _validate(value, shape, key):
    value = np.asarray(value)
    if value.dtype != np.float64 or value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"invalid float64 operator parameter {key}")
    return value


def save(run, path, stages, history, parent):
    meta = {
        **run.metadata_sections(), "format": "global_c06_branch_trunk_v1", "schema_version": 1,
        "stage_count": len(stages), "history": history, "parent_checkpoint_sha256": parent,
        "config_sha256": checkpoint.sha256(run.source_path),
        "science_config_sha256": checkpoint.sha256(run.source_path.parent / run.global_operator.science_config),
    }
    if run.global_operator.patch_config:
        meta["patch_config_sha256"] = checkpoint.sha256(run.source_path.parent / run.global_operator.patch_config)
    arrays = {"metadata_json": np.frombuffer(checkpoint._json_bytes(meta), dtype=np.uint8)}
    for i, (params, spec) in enumerate(zip(jax.device_get(stages), run.architecture.stages)):
        for key, shape in _shapes(run, spec).items():
            arrays[f"stage_{i}_{key}"] = _validate(params[key], shape, key)
    return checkpoint._atomic_write_npz(Path(path), arrays)


def load(run, path):
    config.enable_jax_x64()
    with np.load(path, allow_pickle=False) as data:
        raw = data["metadata_json"]
        if raw.ndim != 1 or raw.dtype != np.uint8:
            raise ValueError("invalid operator metadata")
        meta = json.loads(raw.tobytes())
        if meta.get("schema_version") != 1 or meta.get("format") != "global_c06_branch_trunk_v1":
            raise ValueError("incompatible global operator checkpoint")
        current = run.metadata_sections()
        for key in ("dtype", "physics", "geometry", "ansatz"):
            if meta.get(key) != current[key]:
                raise ValueError(f"incompatible operator {key}")
        if any(meta["global_operator"][k] != current["global_operator"][k] for k in ("width", "rank")):
            raise ValueError("incompatible branch shape")
        count = meta["stage_count"]
        if not 1 <= count <= len(run.architecture.stages):
            raise ValueError("incompatible global stage count")
        stages = []
        keys = {"metadata_json"}
        for i, spec in enumerate(run.architecture.stages[:count]):
            if not checkpoint._stage_immutable_match(meta["architecture"]["stages"][i], spec):
                raise ValueError(f"incompatible trunk at stage {i + 1}")
            params = {}
            for key, shape in _shapes(run, spec).items():
                name = f"stage_{i}_{key}"
                if name not in data:
                    raise ValueError(f"missing operator parameter {name}")
                keys.add(name)
                params[key] = _validate(data[name], shape, name)
            stages.append(params)
        if keys != set(data.files):
            raise ValueError("unexpected operator parameters")
    return stages, meta, checkpoint.sha256(path)
