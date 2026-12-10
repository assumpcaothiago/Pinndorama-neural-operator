"""Physical probe normalization, actual retained rows and sample-only map sensitivity."""

from dataclasses import replace
import json
import shutil

import numpy as np
from numpy.polynomial.legendre import leggauss

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d_multipatch import (
    jax_config,
    jax_grid,
    jax_grid_coverage as coverage,
)


def test_compact_core_probe_and_roundoff_grouped_shells():
    a = 0.26
    x, w = leggauss(5)
    r, dr = a * (x + 1) / 2, a * w / 2
    # Split the physical volume among two overlapping charts.
    result = coverage._compact_probe(
        np.tile(r, 2), a, np.r_[0.4 * dr * r**2, 0.6 * dr * r**2]
    )
    assert result["relative_error"] < 2e-15
    shells = coverage._radial_shells(np.r_[r, np.nextafter(r, float("inf"))], 5.0)
    np.testing.assert_allclose(shells, r, rtol=2e-15)
    empty = coverage._spacing(shells, 2.0, 4.0)
    assert empty["shells"] == 0 and empty["max_gap_including_edges"] == 2.0


def test_primary_guard_audit_counts_and_sample_only_width(tmp_path):
    folder = solver_config_dir("punctures_3d_multipatch")
    cfg = folder / "GWJ13_c06_frozen.toml"
    run = replace(
        jax_config.load(cfg), collocation=jax_config.GridSizes(10, 9, 16, 12, 12)
    )
    for kind in ("train", "guard", "audit"):
        interior, _ = jax_grid.build_grid(run, kind)
        report = coverage.measure(run, kind)
        assert report["active_pde_rows"] == np.count_nonzero(
            interior["weight_on_rh"] > 0
        )
        assert (
            sum(c["active_rows"] for c in report["charts"].values())
            == report["active_pde_rows"]
        )
        for i in (0, 1):
            c = report["charts"][f"ball_{i}"]
            assert c["active_radial_shells"] == (9 if kind == "guard" else 10)
            assert (
                c["region_active_rows"][f"core_{i}"]
                + c["region_active_rows"][f"overlap_{i}"]
                == c["active_rows"]
            )
    output = tmp_path / "coverage.json"
    changed = tmp_path / "alternate_sampling.toml"
    shutil.copyfile(folder / run.science_config, tmp_path / run.science_config)
    changed.write_text(
        cfg.read_text().replace("[collocation]", "[collocation]\nsinhw_0 = 0.17")
    )
    assert (
        coverage.main(
            [
                "--config",
                str(cfg),
                "--config",
                str(changed),
                "--Nxx0",
                "24",
                "--Nxx1",
                "12",
                "--Nxx2",
                "12",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    old, new = json.loads(output.read_text())["configurations"]
    assert old["geometry"] == new["geometry"]
    assert (
        old["grids"]["train"]["charts"]["ball_0"]["spacing"]
        != new["grids"]["train"]["charts"]["ball_0"]["spacing"]
    )
    assert (
        old["grids"]["train"]["charts"]["exterior"]["spacing"]
        == new["grids"]["train"]["charts"]["exterior"]["spacing"]
    )
