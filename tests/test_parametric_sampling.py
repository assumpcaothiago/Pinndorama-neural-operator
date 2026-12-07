"""Parametric spatial sampling and compatibility with historical NPZ models."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from pinndorama.solvers.punctures_2d import coordinates as fixed_coordinates
from pinndorama.solvers.punctures_2d_parametric import checkpoint, config, coordinates
from pinndorama.solvers.punctures_2d_parametric.train import (
    _warn_on_sampling_change,
    build_training_points,
)

CONFIG = (
    Path(__file__).resolve().parents[1]
    / "configs/punctures_2d_parametric/P001_w40d4.toml"
)


@pytest.fixture
def cfg():
    return config.load_config(CONFIG)


@pytest.mark.parametrize("counts", [(1, 1), (4, 3), (8, 6)])
@pytest.mark.parametrize("bounds", [(0.0, 1.0, 0.0, np.pi), (0.1, 0.9, 0.2, 2.9)])
def test_spatial_samples_match_fixed_2d(counts, bounds):
    n0, n1 = counts
    lo0, hi0, lo1, hi1 = bounds
    cases = [
        (
            "native_collocation_grid",
            dict(Nxx0=n0, Nxx1=n1, xx0_min=lo0, xx0_max=hi0,
                 xx1_min=lo1, xx1_max=hi1),
        ),
        (
            "theta_inner_parity_samples",
            dict(Nxx0=n0, Ndelta=n1, xx0_min=lo0, xx0_max=hi0,
                 delta_min=0.0, delta_max=0.1),
        ),
        (
            "outer_robin_boundary_samples",
            dict(Nxx1=n1, xx0_value=hi0, xx1_min=lo1, xx1_max=hi1),
        ),
    ]
    for name, kwargs in cases:
        actual = getattr(coordinates, name)(**kwargs)
        expected = getattr(fixed_coordinates, name)(**kwargs)
        np.testing.assert_array_equal(actual, expected)

    xx0, xx1 = coordinates.native_collocation_grid(**cases[0][1])
    radial_cells = lo0 + (np.arange(n0) + 0.5) * ((hi0 - lo0) / n0)
    polar_cells = lo1 + (np.arange(n1) + 0.5) * ((hi1 - lo1) / n1)
    np.testing.assert_array_equal(xx0, np.repeat(radial_cells, n1))
    np.testing.assert_array_equal(xx1, np.tile(polar_cells, n0))
    assert np.all((lo0 < xx0) & (xx0 < hi0))
    assert np.all((lo1 < xx1) & (xx1 < hi1))
    radial, offsets = coordinates.theta_inner_parity_samples(**cases[1][1])
    assert np.all((lo0 < radial) & (radial < hi0))
    assert np.all((0.0 < offsets) & (offsets < 0.1))
    outer, angles = coordinates.outer_robin_boundary_samples(**cases[2][1])
    assert np.all(outer == hi0)
    assert np.all((lo1 < angles) & (angles < hi1))


@pytest.mark.parametrize("bad_count", [0, -1])
@pytest.mark.parametrize(
    "sampler,key",
    [
        (coordinates.native_collocation_grid, "Nxx0"),
        (coordinates.native_collocation_grid, "Nxx1"),
        (coordinates.theta_inner_parity_samples, "Nxx0"),
        (coordinates.theta_inner_parity_samples, "Ndelta"),
        (coordinates.outer_robin_boundary_samples, "Nxx1"),
    ],
)
def test_spatial_samples_require_positive_counts(sampler, key, bad_count):
    with pytest.raises(ValueError, match="positive"):
        sampler(**{key: bad_count})


@pytest.mark.parametrize("counts", [(1, 1, 1), (4, 3, 2)])
@pytest.mark.parametrize("polar_min", [0.0, 0.2])
def test_training_points_preserve_spin_product_and_parity_origin(
    cfg, counts, polar_min
):
    n0, n1, ns = counts
    cfg["collocation"].update(Nxx0=n0, Nxx1=n1, equal_spin_sz_points=ns)
    cfg["domain"]["xx1_min"] = polar_min
    config.validate_config(cfg)
    points = build_training_points(cfg, xp=np)
    spatial = [
        fixed_coordinates.native_collocation_grid(
            Nxx0=n0, Nxx1=n1, xx1_min=polar_min
        ),
        fixed_coordinates.theta_inner_parity_samples(
            Nxx0=n0, Ndelta=n1, delta_min=0.0
        ),
        fixed_coordinates.outer_robin_boundary_samples(
            Nxx1=n1, xx1_min=polar_min
        ),
    ]
    spin = -0.2 + (np.arange(ns, dtype=np.float64) + 0.5) * (0.4 / ns)
    for index, (a, b) in enumerate(spatial):
        np.testing.assert_array_equal(points[3 * index], np.repeat(a, ns))
        np.testing.assert_array_equal(points[3 * index + 1], np.repeat(b, ns))
        np.testing.assert_array_equal(points[3 * index + 2], np.tile(spin, a.size))
    assert np.all(points[6] == 1.0)
    assert np.all((0.0 < points[4]) & (points[4] < 0.1))


def test_defaults_and_runtime_parity_minimum(cfg):
    assert cfg["schema_version"] == 3
    assert cfg["collocation"] == dict(
        sampling="cell_centered", Nxx0=128, Nxx1=64, equal_spin_sz_points=80
    )
    assert cfg["domain"] == dict(
        xx0_min=0.0, xx0_max=1.0, xx1_min=0.0,
        xx1_max=np.pi, xx1_parity_delta_max=0.1
    )
    xx0, xx1 = coordinates.native_collocation_grid(Nxx0=1, Nxx1=1)
    np.testing.assert_array_equal([xx0[0], xx1[0]], [0.5, np.pi / 2])
    modified = copy.deepcopy(cfg)
    modified["domain"]["xx1_min"] = 0.2
    try:
        config.apply_runtime_config(modified)
        assert config.xx1_parity_delta_min == 0.0
    finally:
        config.apply_runtime_config(cfg)


@pytest.mark.parametrize(
    "section,key,value",
    [
        (None, "schema_version", 2),
        ("collocation", "sampling", "endpoint_inclusive"),
        ("collocation", "Nxx0", 0),
        ("collocation", "Nxx1", -1),
        ("collocation", "equal_spin_sz_points", 0),
        ("domain", "xx1_min", -1e-5),
        ("domain", "xx1_max", np.pi + 1e-5),
        ("domain", "xx1_max", 0.0),
        ("domain", "xx1_parity_delta_max", 0.0),
    ],
)
def test_invalid_sampling_configuration(cfg, section, key, value):
    target = cfg if section is None else cfg[section]
    target[key] = value
    with pytest.raises(config.ConfigError):
        config.validate_config(cfg)


def test_sampling_field_is_required(cfg):
    del cfg["collocation"]["sampling"]
    with pytest.raises(config.ConfigError, match="sampling"):
        config.validate_config(cfg)


@pytest.mark.parametrize("change", ["none", "missing", "endpoint_inclusive", "bounds"])
def test_continuation_sampling_warning(cfg, capsys, change):
    metadata = checkpoint.build_metadata(
        cfg, stage="ssbroyden", step=1, parent_checkpoint_sha256=None
    )
    if change == "missing":
        del metadata["collocation"]["sampling"]
    elif change == "endpoint_inclusive":
        metadata["collocation"]["sampling"] = change
    elif change == "bounds":
        metadata["domain"]["xx0_min"] = 9e-4
    checkpoint.validate_immutable_metadata(cfg, metadata)
    _warn_on_sampling_change(cfg, metadata)
    message = capsys.readouterr().out
    if change == "none":
        assert message == ""
    else:
        assert "WARNING:" in message
        assert "cell-centered grid, not an exact historical restart" in message


@pytest.mark.jax
def test_legacy_predictions_unchanged_and_new_checkpoint_provenance(cfg, tmp_path):
    from pinndorama.solvers.punctures_2d_parametric.evaluate import evaluate_checkpoint

    rng = np.random.default_rng(503)
    layers = cfg["architecture"]["layers"]
    params = [
        dict(W=0.1 * rng.normal(size=(n_out, n_in)), b=np.zeros(n_out))
        for n_in, n_out in zip(layers[:-1], layers[1:])
    ]
    old = checkpoint.build_metadata(
        cfg, stage="ssbroyden", step=10, parent_checkpoint_sha256=None
    )
    del old["collocation"]["sampling"]
    old["domain"].update(xx0_min=9e-4, xx1_min=1e-5, xx1_max=np.pi - 1e-5)
    parent = tmp_path / "legacy.npz"
    checkpoint.save_checkpoint(parent, params, old)
    parent_hash = checkpoint.file_sha256(parent)
    current = checkpoint.build_metadata(
        cfg, stage="ssbroyden", step=0, parent_checkpoint_sha256=parent_hash
    )
    child = tmp_path / "current.npz"
    checkpoint.save_checkpoint(child, params, current)
    _, recorded = checkpoint.load_checkpoint(child)
    assert recorded["schema_version"] == 1
    assert recorded["collocation"]["sampling"] == "cell_centered"
    assert recorded["domain"] == cfg["domain"]
    assert recorded["parent_checkpoint_sha256"] == parent_hash

    coords_path = tmp_path / "coords.txt"
    np.savetxt(coords_path, [[0.01, 0.1], [0.5, 1.0], [0.99, 3.0]])
    predictions = []
    for path in (parent, child):
        output = tmp_path / f"{path.stem}.txt"
        evaluate_checkpoint(cfg, path, 0.1, coords_path, output)
        predictions.append(np.loadtxt(output))
    assert np.all(np.isfinite(predictions))
    np.testing.assert_array_equal(*predictions)
    assert checkpoint.file_sha256(parent) == parent_hash
    assert checkpoint.load_checkpoint(parent)[1] == old
