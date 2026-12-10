"""Independent checks of the finite-radius monopole identity and additive fit."""

from dataclasses import replace
import tomllib

import numpy as np
from numpy.polynomial.legendre import leggauss
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d_multipatch import (
    jax_checkpoint,
    jax_config,
    jax_model,
    jax_shell_moment,
    jax_train,
)


def test_shell_identity_regular_center_and_finite_robin_boundary():
    outer = 7.0
    shells = np.array([1.0, 2.5, 4.0, outer])
    nodes, weights = leggauss(5)
    radii, volume = [0.0], [0.0]
    for lo, hi in zip(np.r_[0, shells[:-1]], shells, strict=True):
        s = (hi + lo + (hi - lo) * nodes) / 2
        radii.extend(s)
        volume.extend((hi - lo) * weights * s**2 / 2)
    phi = (np.arange(6) + 1 / 3) * np.pi / 3
    # Two overlapping copies with partition weights summing to one.
    v = np.r_[0.65 * np.array(volume), 0.35 * np.array(volume)]
    dvolume = np.repeat(v[:, None], len(phi), axis=1) / len(phi)
    q = jax_shell_moment.ShellQuadrature.build(
        shells, outer, np.tile(radii, 2), dvolume
    )
    density = np.broadcast_to(1 + np.cos(phi), dvolume.shape)
    # Δ〈u〉=−1, with finite first-order Robin: u(L)=L²/3.
    exact = outer**2 / 2 - shells**2 / 6
    np.testing.assert_allclose(q.rows(exact, density), 0, atol=7e-14)
    assert np.isfinite(q.kernel).all()
    # This smooth regular perturbation leaves the outer field and its radial
    # derivative unchanged, while all interior shell rows detect the defect.
    wrong = q.rows(exact + (1 - (shells / outer) ** 2) ** 2, density)
    assert np.all(wrong[:-1] > 0.5) and abs(wrong[-1]) < 7e-14


def test_shell_jacobian_differentiates_live_azimuthally_varying_source():
    rng = np.random.default_rng(9)
    n, p, k = 21, 7, 3
    q = jax_shell_moment.ShellQuadrature.build(
        [2.0, 4.0], 9.0, rng.uniform(0, 9, n), rng.uniform(0, 1, (n, p))
    )
    base = rng.uniform(1.0, 2.0, (n, p))
    amp = rng.uniform(0.5, 1.0, (n, p))
    u_columns, shell_columns = rng.normal(size=(n, k)), rng.normal(size=(2, k))
    delta = rng.normal(size=k)
    derivative = q.jacobian(shell_columns, -7 * amp / base**8, u_columns) @ delta

    def rows(t):
        return q.rows(
            t * (shell_columns @ delta),
            amp / (base + t * (u_columns @ delta)[:, None]) ** 7,
        )

    eps = 1e-20
    np.testing.assert_allclose(derivative, rows(eps * 1j).imag / eps, rtol=3e-14)


def test_guarded_shell_readout_accepts_equation_only_update_and_preserves_hidden_layers(
    tmp_path,
):
    run = jax_config.load(
        solver_config_dir("punctures_3d_multipatch") / "GWJ13_c06_frozen.toml"
    )
    spec = replace(
        run.stages[0],
        width=4,
        rank=2,
        n_core=3,
        n_outer=2,
        k_full=0,
        k_max=0,
        m_max=0,
        c06_guard=True,
        readout_steps=1,
        shell_radii=(8.0, 11.0, 14.0),
        shell_moment_weight=100.0,
        shell_ntheta=6,
    )
    parent_spec = replace(
        spec,
        feature_map="two_center",
        scale=0.2,
        shell_radii=(),
        shell_moment_weight=0.0,
        shell_ntheta=0,
    )
    run = replace(
        run, stages=(parent_spec, spec), collocation=jax_config.GridSizes(6, 5, 8, 6, 6)
    )
    parent = jax_model.init_stage(
        7, spec.width, spec.rank, depth=spec.depth, feature_map="two_center"
    )
    frozen = {key: np.array(value) for key, value in parent.items()}
    initial = jax_train._initial_stage(run, 1)
    prefix = tmp_path / "prefix.npz"
    digest = jax_checkpoint.save(run, [parent], prefix, None, [])
    jax_train.train(run, tmp_path / "fit", resume_checkpoint=prefix)
    stored, meta, _ = jax_checkpoint.load(run, tmp_path / "fit/checkpoint_final.npz")
    assert meta["parent_checkpoint_sha256"] == digest
    result = stored[1]
    report = meta["history"][-1]["fit"]
    assert report["accepted_steps"] == 1 and report["min_psi"] > 0
    assert np.all(np.array(report["final_merits"]) < report["initial_merits"])
    assert np.linalg.norm(report["final_shell_rows"]) < np.linalg.norm(
        report["initial_shell_rows"]
    )
    for k in initial:
        if not k.startswith("c06_m"):
            np.testing.assert_array_equal(result[k], initial[k])
    for k in frozen:
        np.testing.assert_array_equal(stored[0][k], frozen[k])


def test_shell_toml_requires_supported_physics_and_budget():
    path = solver_config_dir("punctures_3d_multipatch") / "GWJ15_c06_radial_shell.toml"
    run = jax_config.load(path)
    assert (
        run.stages[1].shell_radii == (8.0, 11.0, 14.0)
        and run.stages[1].shell_moment_weight == 1.0
    )
    assert "shell_radii" not in run.stages[0].to_dict()
    table = tomllib.loads(path.read_text())["architecture"]["stages"][1]
    for invalid in (
        {"max_seconds": 1.0},
        {"m_max": 1},
        {"steps": 1},
        {"shell_radii": [0.0]},
        {"shell_radii": [2e6]},
        {"shell_radii": [float("nan")]},
        {"shell_ntheta": 1},
        {"shell_moment_weight": -1.0},
    ):
        with pytest.raises(ValueError):
            jax_config._stage({**table, **invalid}, 1, run.geometry.AMAX)
