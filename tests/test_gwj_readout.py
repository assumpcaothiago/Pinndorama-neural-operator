"""The active readout spans its original stage field on the singleton input."""

from dataclasses import replace

import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d_multipatch import (
    jax_config,
    jax_fit,
    jax_grid,
    jax_model,
    jax_readout,
)


def test_source_free_readout_and_frozen_layers():
    run = jax_config.load(solver_config_dir("punctures_3d_multipatch") / "GWJ01.toml")
    stage = replace(run.stages[0], width=3, rank=2, depth=1)
    zero = {
        f"{symbol}{bh}_{axis}": 0.0
        for symbol in ("P", "S")
        for bh in (0, 1)
        for axis in "xyz"
    }
    run = replace(
        run,
        stages=(stage,),
        physics=replace(run.physics, **zero),
        collocation=jax_config.GridSizes(4, 4, 5, 4, 5),
    )
    grid = jax_grid.build_grid(run)
    active = jax_model.init_stage(13, stage.width, stage.rank, depth=stage.depth)
    candidate, report = jax_readout.refine(
        run, 0, active, [], grid, steps=1, chunk_size=32
    )
    actual = jax_fit.audit(run, [(candidate, stage.scale)], grid, chunk_size=32)
    assert report["accepted_steps"] == 1
    assert actual["loss"] < 1e-14 * report["initial_full_loss"]
    assert actual["loss"] == pytest.approx(
        report["accepted_full_loss"], rel=1e-8, abs=1e-24
    )
    assert report["min_psi"] > 0
    for key, leaf in active.items():
        if key not in ("trunk_1_w", "trunk_1_b"):
            np.testing.assert_array_equal(candidate[key], leaf)
    zero_branch = jax_model.init_stage(
        13, stage.width, stage.rank, depth=stage.depth, zero_readout=True
    )
    with pytest.raises(ValueError, match="nonzero branch"):
        jax_readout.refine(run, 0, zero_branch, [], grid, steps=1)
