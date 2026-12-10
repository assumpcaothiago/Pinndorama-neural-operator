"""Global physical moment normalization, linearization and prefix composition."""

from dataclasses import asdict, replace
import math

import jax.numpy as jnp
import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d_multipatch import (
    jax_config,
    jax_fit,
    jax_flux,
    jax_grid,
    jax_model,
    jax_moment,
    jax_readout,
    multistage,
)


def _run():
    run = jax_config.load(solver_config_dir("punctures_3d_multipatch") / "GWJ01.toml")
    specs = tuple(replace(spec, width=3, rank=2, depth=1) for spec in run.stages)
    return replace(run, stages=specs, collocation=jax_config.GridSizes(4, 5, 7, 6, 8))


def test_physical_volume_and_solid_angle_match_three_chart_rule():
    run = _run()
    volume, solid_angle = jax_moment.physical_quadrature(run, jax_grid.build_grid(run))
    grid = multistage.get_grid_system(
        **asdict(run.collocation),
        geometry=run.geometry,
        physics=run.physics,
        loss_cfg=run.loss,
    )
    count = run.collocation.n_phi
    expected = np.concatenate(
        [
            np.repeat(pg["p_coverage"] * pg["J"] * pg["dxi"] / (4 * math.pi), count)
            for pg in grid["patches"]
        ]
    )
    np.testing.assert_allclose(volume, expected, rtol=3e-12, atol=0)
    domega = (
        grid["rob"]["sin_theta"]
        * (math.pi / run.collocation.ext_n1)
        * grid["dphi"]
        / (4 * math.pi)
    )
    np.testing.assert_allclose(solid_angle, np.repeat(domega, count), rtol=3e-15)


def test_manufactured_flux_and_nonlinear_directional_derivative():
    # u=-a r²/6 solves Δu + a=0 on a sphere. The normalized source and
    # outward flux are exactly +aR³/3 and -aR³/3. Unit angular weights sum to 1.
    from pinndorama.solvers.punctures_3d_multipatch.config import enable_jax_x64

    enable_jax_x64()
    radius = 2.5
    values = lambda a, x: -a * jnp.sum(x * x, axis=1) / 6
    flux = jax_moment.outward_flux(values, radius)
    points = jnp.asarray(radius * np.eye(3))
    volume = np.array([radius**3 / 3])
    assert jax_moment.gauss_defect(
        volume, np.array([1.3]), float(np.mean(flux(1.3, points)))
    ) == pytest.approx(0, abs=1e-14)

    # Independently difference the nonlinear source and the finite-sphere
    # flux, including contributions from two fixed nonzero prefix values.
    bg, scale, prefactor = 1.5, 0.83, 0.22
    u0, du, frozen_flux = 0.04, -0.08, 0.32

    def defect(a):
        density = np.array([prefactor / (bg + scale * (u0 + a * du)) ** 7])
        return jax_moment.gauss_defect(
            volume, density, frozen_flux + float(np.mean(flux(a, points)))
        )

    a = 0.44
    dsource = -7 * scale * prefactor / (bg + scale * (u0 + a * du)) ** 8
    jac = jax_moment.gauss_defect(
        volume * dsource, np.array([du]), float(np.mean(flux(1.0, points)))
    )
    eps = 1e-5
    assert jac == pytest.approx(
        (defect(a + eps) - defect(a - eps)) / (2 * eps), rel=2e-10
    )


@pytest.mark.parametrize("weight", [0.0, 10000.0])
def test_exact_accepted_moment_including_prefix(weight):
    run = _run()
    first, second = run.stages
    run = replace(run, stages=(first, replace(second, gauss_moment_weight=weight)))
    a = jax_model.init_stage(11, first.width, first.rank, depth=first.depth)
    b = jax_model.init_stage(13, second.width, second.rank, depth=second.depth)
    # The independent flux diagnostic constructs its own held-out audit grid.
    # Pass that same quadrature here to compare the two numerical contractions.
    grid = jax_grid.build_grid(run, kind="audit")
    prev = [(a, first.scale)]
    candidate, report = jax_readout.refine(
        run, 1, b, prev, grid, steps=1, chunk_size=64
    )
    score = jax_fit.audit(run, [*prev, (candidate, second.scale)], grid)["loss"]
    assert report["accepted_steps"] == 1
    if weight:
        direct = jax_flux.measure(run, [a, candidate])["hamiltonian_source_minus_flux"]
        assert report["accepted_gauss_moment"] == pytest.approx(
            direct, rel=1e-8, abs=1e-11
        )
        score += weight * direct**2
    else:
        assert report["accepted_gauss_moment"] is None
    assert report["accepted_full_loss"] == pytest.approx(score, rel=1e-8, abs=1e-12)
