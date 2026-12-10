"""Independent radial sampling maps leave the field geometry and physical merit fixed."""

from dataclasses import asdict, replace
import math

import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d_multipatch import (
    coordinates,
    jax_checkpoint,
    jax_config,
    jax_flux,
    jax_grid,
    jax_moment,
    jax_train,
    multistage,
)


def _run():
    config = solver_config_dir("punctures_3d_multipatch") / "GWJ01.toml"
    return replace(
        jax_config.load(config), collocation=jax_config.GridSizes(9, 7, 25, 9, 8)
    )


@pytest.mark.parametrize("kind", ["train", "guard", "audit"])
def test_native_sampling_nodes_measure_and_original_physical_residual_density(kind):
    base = _run()
    widths = jax_config.SamplingWidths(sinhw_0=0.16, sinhw_1=0.18, sinhw_ext=0.095)
    sampled = replace(base, sampling_widths=widths)
    grid = jax_grid.build_grid(sampled, kind)
    geometry, physics = base.geometry, base.physics
    direct = multistage.get_grid_system(
        **asdict(base.collocation),
        geometry=geometry,
        physics=physics,
        loss_cfg=base.loss,
        kind=kind,
        **widths.to_dict(),
    )
    volume, solid_angle = jax_moment.physical_quadrature(sampled, grid)
    nphi = sampled.collocation.n_phi
    for i, (pg, rmax, h, center) in enumerate(
        zip(
            direct["patches"],
            (geometry.R2_0, geometry.R2_1, geometry.AMAX),
            asdict(widths).values(),
            (physics.zPunc, -physics.zPunc, 0.0),
            strict=True,
        )
    ):
        s, theta = pg["s"], pg["theta"]
        r = rmax * np.sinh(s / h) / np.sinh(1 / h)
        dr = rmax * np.cosh(s / h) / (h * np.sinh(1 / h))
        z, rho = center + r * np.cos(theta), r * np.sin(theta)
        jac = r**2 * dr * np.sin(theta)
        coverage = coordinates.partition_of_unity_meridian(
            rho, z, geometry, physics.zPunc
        )
        chi = coverage[("chi_0", "chi_1", "chi_ext")[i]]
        # Partition of unity, original MP01 physical q and integration measure.
        q = coordinates.physical_weight_q(np.hypot(z, rho), geometry, base.loss)
        dvol = chi * jac * pg["dxi"]
        select = grid[0]["patch_index"] == i
        points = grid[0]["xyz"][select][::nphi]
        np.testing.assert_allclose(points[:, 2], z, rtol=3e-14, atol=2e-14)
        np.testing.assert_allclose(
            np.hypot(points[:, 0], points[:, 1]), rho, rtol=3e-14
        )
        np.testing.assert_allclose(grid[0]["jacobian"][select][::nphi], jac, rtol=3e-14)
        np.testing.assert_allclose(
            volume[select][::nphi], dvol / (4 * math.pi), rtol=2e-10, atol=1e-25
        )
        np.testing.assert_allclose(
            grid[0]["weight_on_rh"][select][::nphi] ** 2,
            dvol * q,
            rtol=2e-10,
            atol=1e-24,
        )
    standard = jax_grid.build_grid(base, kind)
    for key in standard[1]:
        np.testing.assert_array_equal(standard[1][key], grid[1][key])
    np.testing.assert_array_equal(
        solid_angle, jax_moment.physical_quadrature(base, standard)[1]
    )
    assert not np.array_equal(standard[0]["xyz"], grid[0]["xyz"])
    explicit = replace(
        base,
        sampling_widths=jax_config.SamplingWidths(
            geometry.sinhw_0, geometry.sinhw_1, geometry.sinhw_ext
        ),
    )
    for old, same in zip(standard, jax_grid.build_grid(explicit, kind), strict=True):
        for key in old:
            np.testing.assert_array_equal(old[key], same[key])


def test_sampling_schema_checkpoint_metadata_and_scoring_independence(tmp_path):
    base = _run()
    path = base.source_path
    text = path.read_text().replace(
        base.science_config, str(path.parent / base.science_config)
    )
    text = text.replace(
        "[collocation]", "[collocation]\nsinhw_1 = 0.19\nsinhw_ext = 0.097"
    )
    path = tmp_path / "sampling.toml"
    path.write_text(text)
    changed = jax_config.with_overrides(jax_config.load(path), Nxx0=25)
    assert changed.sampling_widths == jax_config.SamplingWidths(None, 0.19, 0.097)
    assert changed.geometry == base.geometry and changed.stages == base.stages
    assert jax_checkpoint._contract(base, 1) == jax_checkpoint._contract(changed, 1)
    keys = changed.to_dict()["collocation"]
    assert (
        keys["sinhw_1"] == 0.19 and keys["sinhw_ext"] == 0.097 and "sinhw_0" not in keys
    )
    assert "sinhw_ext" not in base.to_dict()["collocation"]
    # Score the same learned leaves on the independent, fixed-geometry flux grid.
    changed = replace(changed, collocation=base.collocation)
    params = [jax_train._initial_stage(base, 0)]
    assert jax_flux.measure(base, params) == jax_flux.measure(changed, params)
    path.write_text(text.replace("sinhw_ext = 0.097", "sinhw_ext = -0.1"))
    with pytest.raises(ValueError, match="sampling widths must be positive"):
        jax_config.load(path)
