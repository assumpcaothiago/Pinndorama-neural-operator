"""Integral signs, finite-radius Robin discrepancy, and overlapping-chart coverage."""

import json
import math
from dataclasses import asdict, replace

import jax.numpy as jnp
import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d_multipatch import (
    checkpoint, config, jax_checkpoint, jax_config, jax_flux, jax_grid, jax_train,
)


def test_diagnostic_grid_config_changes_only_quadrature_counts(tmp_path):
    folder = solver_config_dir("punctures_3d_multipatch")
    model_path = folder / "GWJ01.toml"
    grid_path = folder / "GWJ17_grid_sinh.toml"
    model = jax_config.load(model_path)
    donor = jax_config.load(grid_path)
    grid = jax_flux.evaluation_grid_run(model, grid_path)
    assert grid == replace(model, collocation=donor.collocation)
    assert model.stages != donor.stages and model.sampling_widths != donor.sampling_widths
    assert jax_flux.evaluation_grid_run(model, None) is model
    for other in (
        replace(model, geometry=replace(model.geometry, AMAX=model.geometry.AMAX / 2)),
        replace(model, physics=replace(model.physics, P0_y=0.01)),
    ):
        with pytest.raises(ValueError, match="geometry and physics"):
            jax_flux.evaluation_grid_run(other, grid_path)

    config.enable_jax_x64()
    params = [jax_train._initial_stage(model, 0)]
    saved, out = tmp_path / "checkpoint.npz", tmp_path / "flux.json"
    jax_checkpoint.save(model, params, saved, None, [])
    jax_flux.main([
        "--config", str(model_path), "--grid-config", str(grid_path),
        "--checkpoint", str(saved), "--output", str(out),
        "--Nxx0", "16", "--Nxx1", "11", "--Nxx2", "12",
    ])
    result = json.loads(out.read_text())
    expected = jax_config.with_overrides(grid, Nxx0=16, Nxx1=11, Nxx2=12)
    assert result["grid_config_sha256"] == checkpoint.sha256(grid_path)
    assert result["config_sha256"] == checkpoint.sha256(model_path)
    assert result["collocation"] == asdict(expected.collocation)
    assert expected.collocation.ball_n0 == 6 and expected.collocation.ball_n1 == 9
    metrics = jax_flux.measure(expected, params)
    assert result["source_integral_over_4pi"] == metrics["source_integral_over_4pi"]
    assert result["minus_outward_flux_over_4pi"] == metrics["minus_outward_flux_over_4pi"]


def test_manufactured_poisson_monopole_with_nonzero_robin_defect():
    # u = 1 - r²/6 + x. The angular mean of x vanishes and Δu = -1.
    # At R=2 the volume source and negative flux are both 8/3, whereas R〈u〉=2/3.
    config.enable_jax_x64()
    radius = 2.0
    xyz = radius * np.concatenate((np.eye(3), -np.eye(3)))
    robin, flux = jax_flux.surface_monopoles(
        lambda x: 1.0 - jnp.sum(x * x, axis=1) / 6.0 + x[:, 0],
        xyz, radius, np.full(6, 1.0 / 6.0),
    )
    # Exactly integrate r² with two radial Gauss points. Three overlapping
    # copies exhaust unit coverage, and a fictitious physical loss weight
    # must have no influence on the physical source integral.
    nodes, wr = np.polynomial.legendre.leggauss(2)
    radii = 0.5 * radius * (nodes + 1.0)
    radial_j = wr * radii**2 * 0.5 * radius
    patches = [
        {"p_coverage": np.full(2, frac), "J": radial_j, "dxi": 4.0 * math.pi / 6.0,
         "q": np.full(2, 100.0)}
        for frac in (0.2, 0.3, 0.5)
    ]
    source = jax_flux.source_monopole(patches, [np.ones((2, 6)) for _ in patches])
    np.testing.assert_allclose([source, flux, robin], [8 / 3, 8 / 3, 2 / 3], atol=2e-15, rtol=0)


def test_chunked_surface_flux_matches_all_cartesian_jvps():
    config.enable_jax_x64()
    theta = (np.arange(7) + 1 / 3) * math.pi / 7
    phi = (np.arange(6) + 1 / 3) * 2 * math.pi / 6
    radius = 2.5
    rho, z = radius * np.sin(theta), radius * np.cos(theta)
    weights = np.sin(theta) * math.pi / (2 * len(theta) * len(phi))

    def field(xyz):
        return xyz[:, 0] + jnp.exp(-0.1 * jnp.sum(xyz**2, axis=1)) * (1 + xyz[:, 2]**2)

    direct = jax_flux.surface_monopoles(
        field, jax_grid._cartesian(rho, z, phi), radius, np.repeat(weights, len(phi))
    )
    chunked = jax_flux._surface_rings(field, rho, z, phi, radius, weights, rings_per_block=2)
    np.testing.assert_allclose(chunked, direct, rtol=2e-15, atol=2e-15)
