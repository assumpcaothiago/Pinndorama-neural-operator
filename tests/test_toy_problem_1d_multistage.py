"""Tests for cancellation-free 1D residuals, analytic 2-jets, and multi-stage cascades."""

from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from pinndorama.solvers.toy_problem_1d import (
    checkpoint,
    config,
    coordinates,
    equation,
    loss,
    model,
    multistage,
    plot_pointwise_relative_error as pointwise,
    relative_l2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
T001_CONFIG = REPO_ROOT / "configs" / "toy_problem_1d" / "T001_w40d4.toml"
T008_CONFIG = REPO_ROOT / "configs" / "toy_problem_1d" / "T008_multistage_6stage.toml"
T009_CONFIG = (
    REPO_ROOT
    / "configs"
    / "toy_problem_1d"
    / "T009_multistage_first_order_endpoint.toml"
)


def test_cancellation_free_residual_and_robin_identities() -> None:
    ampl, sinhw, mass = 1.0e6, 0.07, 1.3
    rng = np.random.default_rng(11)
    r_mod = np.asarray([0.05, 0.5, 2.0, 15.0], dtype=np.float64)
    f_val = rng.normal(size=r_mod.shape)
    f_r = rng.normal(size=r_mod.shape)
    f_rr = rng.normal(size=r_mod.shape)

    s2 = 1.0 + r_mod * r_mod
    inv_s = 1.0 / np.sqrt(s2)
    inv_s3 = inv_s / s2
    inv_s5 = inv_s3 / s2
    u_val = f_val * inv_s
    u_r = f_r * inv_s - r_mod * f_val * inv_s3
    u_rr = (
        f_rr * inv_s
        - 2.0 * r_mod * f_r * inv_s3
        + (2.0 * r_mod * r_mod - 1.0) * f_val * inv_s5
    )

    naive_r2r = equation.regularized_residual_from_radial_derivatives(
        r_mod, u_val, u_r, u_rr, mass
    )
    cf_r2r = equation.regularized_residual_from_raw_radial_jets(
        r_mod, f_val, f_r, f_rr, mass
    )
    assert np.allclose(cf_r2r, naive_r2r, rtol=1.0e-14, atol=1.0e-14)

    for condition in ("first_order_robin", "second_order_robin"):
        naive_bc = loss.outer_boundary_residual_from_radial_values(
            r_mod, u_val, u_r, mass, condition=condition
        )
        cf_bc = loss.outer_boundary_residual_from_raw_radial_jets(
            r_mod, f_val, f_r, mass, condition=condition
        )
        assert np.allclose(cf_bc, naive_bc, rtol=1.0e-14, atol=1.0e-14)

    n_val, dn_du = equation.nonlinear_term_and_du(r_mod, u_val, mass)
    eps = 1.0e-7
    fd = (
        equation.nonlinear_term(r_mod, u_val + eps, mass)
        - equation.nonlinear_term(r_mod, u_val - eps, mass)
    ) / (2.0 * eps)
    assert np.allclose(n_val, equation.nonlinear_term(r_mod, u_val, mass))
    assert np.allclose(dn_du, fd, rtol=1.0e-8, atol=1.0e-10)

    # Machine-precision verification on exact_solution across r in (0, 1e6].
    xx0 = coordinates.cell_centered_xx0(Nxx0=1024, xp=np)
    r_full = coordinates.radius_from_xx0(xx0, ampl=ampl, sinhw=sinhw, xp=np)
    s2_f = 1.0 + r_full * r_full
    sqrt_s2 = np.sqrt(s2_f)
    u_ex = equation.exact_solution(r_full, mass)
    ur_ex = equation.exact_solution_dr(r_full, mass)
    urr_ex = equation.exact_solution_drr(r_full, mass)
    f_ex = sqrt_s2 * u_ex
    fr_ex = sqrt_s2 * ur_ex + (r_full / sqrt_s2) * u_ex
    frr_ex = (
        sqrt_s2 * urr_ex
        + (2.0 * r_full / sqrt_s2) * ur_ex
        + (1.0 / (s2_f * sqrt_s2)) * u_ex
    )
    cf_exact = equation.regularized_residual_from_raw_radial_jets(
        r_full, f_ex, fr_ex, frr_ex, mass
    )
    assert float(np.max(np.abs(sqrt_s2 * cf_exact))) < 1.0e-14


@pytest.mark.jax
def test_analytic_two_jets_match_jax_autodiff_for_mlp_and_multistage() -> None:
    import jax
    import jax.numpy as jnp

    config.enable_jax_x64()
    xx0 = jnp.asarray([0.0, 0.13, 0.47, 0.89, 1.0], dtype=jnp.float64)

    mlp_params = model.init_mlp_params(
        jax.random.PRNGKey(7), [1, 8, 8, 1], initialization="xavier"
    )
    ms_params = {
        "kind": "multistage",
        "stages": [
            {
                "arch": "rf_tanh",
                "width": 10,
                "omega": 2.3,
                "eps": 1.0,
                "W": jnp.asarray(
                    np.random.default_rng(1).normal(size=(11,)), dtype=jnp.float64
                ),
                "theta": jnp.asarray(
                    multistage.init_stage_trunk("rf_tanh", 10, 2.3, 101),
                    dtype=jnp.float64,
                ),
            },
            {
                "arch": "tanh",
                "width": 6,
                "omega": 4.1,
                "eps": 1.0e-3,
                "W": jnp.asarray(
                    np.random.default_rng(2).normal(size=(7,)), dtype=jnp.float64
                ),
                "theta": jnp.asarray(
                    multistage.init_stage_trunk("tanh", 6, 4.1, 202),
                    dtype=jnp.float64,
                ),
            },
        ],
    }

    for params in (mlp_params, ms_params):
        f_a, df_a, ddf_a = model.raw_and_xx0_jets(params, xx0, xp=jnp)

        def scalar_raw(x_scalar):
            return model.raw_forward(
                params, jnp.asarray([x_scalar], dtype=jnp.float64), xp=jnp
            )[0]

        df_ad = jax.vmap(jax.grad(scalar_raw))(xx0)
        ddf_ad = jax.vmap(jax.grad(jax.grad(scalar_raw)))(xx0)
        assert np.allclose(np.asarray(f_a), np.asarray(jax.vmap(scalar_raw)(xx0)), rtol=1.0e-14, atol=1.0e-14)
        assert np.allclose(np.asarray(df_a), np.asarray(df_ad), rtol=1.0e-13, atol=1.0e-13)
        assert np.allclose(np.asarray(ddf_a), np.asarray(ddf_ad), rtol=1.0e-12, atol=1.0e-12)


def test_multistage_schema_v5_validation_and_overrides(tmp_path: Path) -> None:
    cfg8 = config.load_config(T008_CONFIG)
    cfg9 = config.load_config(T009_CONFIG)
    assert cfg8.schema_version == 5
    assert cfg8.is_multistage is True
    assert len(cfg8.architecture["stages"]) == 6
    assert cfg8.loss["outer_boundary_condition"] == "second_order_robin"
    assert cfg8.loss["residual_weighting"] == "ansatz_balanced"
    assert cfg9.loss["outer_boundary_condition"] == "first_order_robin"

    scaled = cfg8.with_overrides(Nxx0=384, seed=77, adam_steps=0, ssbroyden_steps=5)
    assert scaled.collocation["Nxx0"] == 384
    assert scaled.training["seed"] == 77
    assert scaled.architecture["stages"][0]["steps"] == 5
    assert scaled.architecture["stages"][0]["Nxx0"] == 64
    assert scaled.architecture["stages"][-1]["Nxx0"] == 384

    bad_opt = tmp_path / "bad_opt.toml"
    bad_opt.write_text(
        T008_CONFIG.read_text(encoding="utf-8").replace(
            'optimizer = "varpro"\nsteps = 10\nfreeze_trunk = true',
            'optimizer = "varpro_lm"\nsteps = 10\nfreeze_trunk = true',
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(config.ConfigError, match="freeze_trunk=true"):
        config.load_config(bad_opt)

    bad_weight = tmp_path / "bad_weight.toml"
    bad_weight.write_text(
        T008_CONFIG.read_text(encoding="utf-8").replace(
            'residual_weighting = "ansatz_balanced"',
            'residual_weighting = "unknown"',
        ),
        encoding="utf-8",
    )
    with pytest.raises(config.ConfigError, match="residual_weighting"):
        config.load_config(bad_weight)


def test_multistage_checkpoint_round_trip_and_prefix_resume(tmp_path: Path) -> None:
    cfg = config.load_config(T008_CONFIG)
    stage0_spec = cfg.architecture["stages"][0]
    stage0 = {
        "arch": stage0_spec["arch"],
        "width": stage0_spec["width"],
        "omega": stage0_spec["omega"],
        "eps": 1.0,
        "Nxx0": stage0_spec["Nxx0"],
        "W": np.zeros((stage0_spec["width"] + 1,), dtype=np.float64),
        "theta": multistage.init_stage_trunk(
            stage0_spec["arch"], stage0_spec["width"], stage0_spec["omega"], 518
        ),
    }
    params = {"kind": "multistage", "stages": [stage0]}
    meta = checkpoint.build_metadata(
        cfg,
        stage="stage_00",
        step=1,
        parent_checkpoint_sha256=None,
        accepted_stages=[stage0],
    )
    path = checkpoint.save_checkpoint(tmp_path / "stage0.npz", params, meta)
    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == {"leaf_000", "leaf_001", "metadata_json"}
        assert archive["metadata_json"].dtype == np.uint8
        assert archive["leaf_000"].dtype == np.float64
        assert archive["leaf_001"].dtype == np.float64

    loaded_params, loaded_meta = checkpoint.load_checkpoint(path)
    assert loaded_meta["schema_version"] == checkpoint.MULTISTAGE_SCHEMA_VERSION
    assert model.is_multistage_params(loaded_params)
    checkpoint.validate_resume(loaded_meta, cfg)

    # Single-stage config must reject multistage checkpoint.
    t001 = config.load_config(T001_CONFIG)
    with pytest.raises(checkpoint.CheckpointError):
        checkpoint.validate_resume(loaded_meta, t001)

    # Mismatched physics or prefix stage must be rejected.
    bad_meta = deepcopy(loaded_meta)
    bad_meta["physics"]["m"] = 2.0
    with pytest.raises(checkpoint.CheckpointError):
        checkpoint.validate_resume(bad_meta, cfg)

    bad_prefix = deepcopy(loaded_meta)
    bad_prefix["architecture"]["accepted_stages"][0]["width"] = 99
    with pytest.raises(checkpoint.CheckpointError):
        checkpoint.validate_resume(bad_prefix, cfg)


@pytest.mark.jax
def test_multistage_cli_accuracy_evaluation_and_resume(tmp_path: Path) -> None:
    out_dir = tmp_path / "t008_run"
    env = os.environ.copy()
    env.update(
        {
            "JAX_ENABLE_X64": "1",
            "JAX_PLATFORM_NAME": "cpu",
            "PYTHONPYCACHEPREFIX": str(tmp_path / "pycache"),
            "PYTHONPATH": str(REPO_ROOT / "src"),
        }
    )

    train_cmd = [
        sys.executable,
        "-m",
        "pinndorama.solvers.toy_problem_1d.train",
        "--config",
        str(T008_CONFIG),
        "--output-dir",
        str(out_dir),
    ]
    completed = subprocess.run(
        train_cmd,
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr

    final_ckpt = out_dir / "checkpoint_final.npz"
    stage0_ckpt = out_dir / "checkpoint_stage_00.npz"
    stage2_ckpt = out_dir / "checkpoint_stage_02.npz"
    assert final_ckpt.is_file()
    assert stage0_ckpt.is_file()
    assert stage2_ckpt.is_file()

    # Evaluate via canonical reproducibility dispatcher.
    coords_path = tmp_path / "xx0.txt"
    coords_path.write_text("0.0\n0.1\n0.5\n1.0\n", encoding="utf-8")
    values_path = tmp_path / "values.txt"
    eval_cmd = [
        sys.executable,
        "-m",
        "pinndorama.reproducibility.evaluate",
        "toy-problem-1d",
        "--config",
        str(T008_CONFIG),
        "--checkpoint",
        str(final_ckpt),
        "--coords",
        str(coords_path),
        "--output",
        str(values_path),
    ]
    evaluated = subprocess.run(
        eval_cmd, cwd=REPO_ROOT, env=env, text=True, capture_output=True, check=False
    )
    assert evaluated.returncode == 0, evaluated.stderr
    table = np.loadtxt(values_path, comments="#", ndmin=2)
    assert table.shape == (4, 6)
    assert np.all(np.isfinite(table))

    # Relative-L2 comparison across stage checkpoints and accuracy verification.
    records = relative_l2.analyze_checkpoints(
        [stage0_ckpt, stage2_ckpt, final_ckpt], evaluation_Nxx0=4096
    )
    assert records[0]["architecture"] == "multistage:32"
    assert records[2]["architecture"] == "multistage:32+80+96+112+128+144"
    assert records[2]["relative_l2_w1"] < records[1]["relative_l2_w1"] < records[0]["relative_l2_w1"]
    assert records[2]["relative_l2_w1"] < 1.0e-11
    assert records[2]["max_pointwise_relative_error"] < 1.0e-8

    # Pointwise comparison plot with labeled curves works on multistage checkpoints.
    labels, selected = pointwise.load_labeled_checkpoints(
        [f"stage0={stage0_ckpt}", f"final={final_ckpt}"]
    )
    xx0_p, radius_p, exact_p, values_p, errors_p = pointwise.evaluate_selected(
        selected, evaluation_Nxx0=256, curve_keys=labels
    )
    png_p, pdf_p = pointwise.plot_errors(
        tmp_path / "ms_compare", radius=radius_p, errors_by_resolution=errors_p
    )
    assert png_p.is_file() and pdf_p.is_file()

    # Prefix resume from stage 2 completes remaining stages with parent SHA-256 recorded.
    resumed_dir = tmp_path / "t008_resumed"
    resumed_final = multistage.run_multistage_training(
        config.load_config(T008_CONFIG),
        resumed_dir,
        resume_checkpoint=stage2_ckpt,
    )
    _, resumed_meta = checkpoint.load_checkpoint(resumed_final)
    assert resumed_meta["parent_checkpoint_sha256"] == checkpoint.sha256_file(stage2_ckpt)
    resumed_rec = relative_l2.analyze_checkpoints([resumed_final], evaluation_Nxx0=4096)[0]
    assert resumed_rec["relative_l2_w1"] < 1.0e-11

    # Also verify vendored SSBroyden stage optimizer path works on a 1-stage smoke config.
    ssb_cfg_path = tmp_path / "ms_ssbroyden.toml"
    ssb_cfg_path.write_text(
        T008_CONFIG.read_text(encoding="utf-8")
        .replace('optimizer = "varpro_lm"\nsteps = 50', 'optimizer = "ssbroyden"\nsteps = 2', 1),
        encoding="utf-8",
    )
    ssb_cfg = config.load_config(ssb_cfg_path).with_overrides(Nxx0=16, ssbroyden_steps=2)
    ssb_ckpt = multistage.run_multistage_training(ssb_cfg, tmp_path / "ssb_run")
    _, ssb_meta = checkpoint.load_checkpoint(ssb_ckpt)
    assert json.loads(json.dumps(ssb_meta["diagnostics"]))["total_loss"] >= 0.0
