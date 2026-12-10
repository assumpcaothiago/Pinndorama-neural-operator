"""Verify the two-center lift and historical four-input checkpoint semantics."""

from dataclasses import replace
import json

import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d_multipatch import (
    jax_checkpoint,
    jax_config,
    jax_model,
)


def _case():
    return jax_config.load(solver_config_dir("punctures_3d_multipatch") / "GWJ01.toml")


def test_constant_two_center_readout_has_softened_coulomb_laplacian():
    run = _case()
    b = run.physics.zPunc
    params = jax_model.init_stage(31, 4, 1, depth=1, feature_map="two_center")
    assert params["trunk_0_w"].shape == (3, 6, 4)
    for key in ("trunk_1_w", "branch_1_w"):
        params[key] = np.zeros_like(params[key])
    for key in ("trunk_1_b", "branch_1_b"):
        params[key] = np.ones_like(params[key])

    xyz = np.array(
        [[0, 0, b], [0, 0, -b], [2.2, 0.3, b], [0, -2.6, -b], [5, 0, 0], [0, 6, 22]]
    )
    lengths = np.array([run.geometry.R0_0, run.geometry.R0_1])
    centers = np.array([[0, 0, b], [0, 0, -b]])
    radii_squared = np.sum((xyz[:, None, :] - centers) ** 2, axis=2)
    denominator = lengths**2 + radii_squared
    coefficient = lengths / (2 * np.sqrt(1 + b * b))
    expected = np.sum(coefficient / np.sqrt(denominator), axis=1)
    expected_laplacian = np.sum(
        -3 * coefficient * lengths**2 / denominator**2.5, axis=1
    )

    values, jets, _ = jax_model.make_stage_functions(run.geometry, run.physics)
    field, laplacian = jets(params, xyz)
    np.testing.assert_allclose(values(params, xyz), expected, rtol=2e-14)
    np.testing.assert_allclose(field, expected, rtol=2e-14)
    np.testing.assert_allclose(laplacian, expected_laplacian, rtol=1e-10, atol=3e-14)


def test_legacy_checkpoint_loads_only_for_local_prefix(tmp_path):
    run = _case()
    spec = run.stages[0]
    params = jax_model.init_stage(9, spec.width, spec.rank, depth=spec.depth)
    path = tmp_path / "local.npz"
    jax_checkpoint.save(run, [params], path, None, [])
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    meta = json.loads(data["metadata_json"].tobytes())
    del meta["stage_specs"][0]["feature_map"]
    data["metadata_json"] = np.frombuffer(json.dumps(meta).encode(), np.uint8)
    np.savez(path, **data)
    extended = replace(run, stages=(spec, replace(spec, feature_map="two_center")))
    prefix, _, _ = jax_checkpoint.load(extended, path)
    for key in params:
        np.testing.assert_array_equal(prefix[0][key], params[key])
    with pytest.raises(ValueError, match="incompatible"):
        jax_checkpoint.load(replace(run, stages=(extended.stages[1],)), path)


def test_configured_fresh_field_and_readout_gradient():
    import jax
    import jax.numpy as jnp

    from pinndorama.solvers.punctures_3d_multipatch import jax_train

    legacy = _case()
    assert legacy.zero_initial_field is False
    cold = jax_config.load(
        solver_config_dir("punctures_3d_multipatch") / "GWJ05_cold.toml"
    )
    assert cold.to_dict()["training"]["zero_initial_field"] is True
    points = np.asarray(
        [[0.1, 0.0, 5.2], [-0.1, 0.0, -5.3], [6.0, 0.3, 0.0]], dtype=np.float64
    )

    for run, index, expect_zero in (
        (cold, 0, True),
        (legacy, 0, False),
        (legacy, 1, True),
    ):
        stage = run.stages[index]
        params = jax_train._initial_stage(run, index)
        values, _, _ = jax_model.make_stage_functions(
            run.geometry, run.physics, stage.scale
        )
        field = np.asarray(values(params, points))
        if expect_zero:
            np.testing.assert_array_equal(field, np.zeros(len(points)))
            grads = jax.grad(lambda active: jnp.sum(values(active, points)))(params)
            assert np.linalg.norm(grads[f"branch_{stage.depth}_b"]) > 0
            np.testing.assert_array_equal(
                grads["trunk_0_w"], np.zeros_like(params["trunk_0_w"])
            )
        else:
            assert np.any(field != 0)
