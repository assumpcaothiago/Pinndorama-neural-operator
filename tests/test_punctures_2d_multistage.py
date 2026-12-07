"""Tests for cancellation-free 2D SinhSymTP operators, analytic jets, and multi-stage cascades."""

from __future__ import annotations

from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from pinndorama.solvers.punctures_2d import (
    checkpoint,
    config,
    coordinates,
    generated_expressions,
    loss,
    model,
    multistage,
    operator,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
C004_CONFIG = REPO_ROOT / "configs" / "punctures_2d" / "C004_square_w40d4.toml"
C005_CONFIG = REPO_ROOT / "configs" / "punctures_2d" / "C005_multistage_5stage.toml"
C006_CONFIG = (
    REPO_ROOT / "configs" / "punctures_2d" / "C006_multistage_hybrid_4stage.toml"
)
C007_CONFIG = (
    REPO_ROOT / "configs" / "punctures_2d" / "C007_multistage_overlap_5stage.toml"
)


@pytest.mark.jax
def test_cancellation_free_2d_operator_matches_nrpy_and_autodiff() -> None:
    import jax
    import jax.numpy as jnp

    config.enable_jax_x64()
    cfg = config.load_config(C004_CONFIG)
    amax = cfg.geometry["AMAX"]
    bscale = cfg.geometry["bScale"]
    sinhwaa = cfg.geometry["SINHWAA"]

    xx0 = np.asarray(
        [1.0e-4, 0.02, 0.1, 0.35, 0.7, 0.99, 1.0], dtype=np.float64
    )
    xx1 = np.asarray(
        [1.0e-3, 0.15, 0.6, 1.4, 2.2, math.pi - 0.1, 0.8], dtype=np.float64
    )

    f = 1.1 + 0.6 * np.cos(xx1) + 0.35 * (xx0**2) * np.cos(2.0 * xx1)
    f0 = 0.7 * xx0 * np.cos(2.0 * xx1)
    f00 = 0.7 * np.cos(2.0 * xx1)
    f1 = -0.6 * np.sin(xx1) - 0.7 * (xx0**2) * np.sin(2.0 * xx1)
    f11 = -0.6 * np.cos(xx1) - 1.4 * (xx0**2) * np.cos(2.0 * xx1)

    ops = operator.precompute_pde_coefficients(
        xx0,
        xx1,
        AMAX=amax,
        bScale=bscale,
        SINHWAA=sinhwaa,
        physics=cfg.physics,
        xp=np,
    )
    jrh_clean = operator.regularized_residual_from_raw_jets(f, f0, f00, f1, f11, ops)

    def u_fn(x0, x1):
        f_v = 1.1 + 0.6 * jnp.cos(x1) + 0.35 * (x0**2) * jnp.cos(2.0 * x1)
        r_v = coordinates.spherical_radius_from_xx(
            x0, x1, amax=amax, bscale=bscale, sinhwaa=sinhwaa, xp=jnp
        )
        return f_v / jnp.sqrt(1.0 + r_v * r_v)

    jrh_ref = []
    rob_ref = []
    for x0_v, x1_v, psi_v, add_v in zip(
        xx0, xx1, ops["psi_background"], ops["add_times_auu"]
    ):
        u_v = u_fn(x0_v, x1_v)
        u0_v = jax.grad(u_fn, 0)(x0_v, x1_v)
        u1_v = jax.grad(u_fn, 1)(x0_v, x1_v)
        u00_v = jax.grad(jax.grad(u_fn, 0), 0)(x0_v, x1_v)
        u11_v = jax.grad(jax.grad(u_fn, 1), 1)(x0_v, x1_v)
        jrh_ref.append(
            float(
                generated_expressions.regularized_residual_h_jax(
                    x0_v,
                    x1_v,
                    u_v,
                    u0_v,
                    u1_v,
                    u00_v,
                    u11_v,
                    psi_v,
                    add_v,
                    AMAX=amax,
                    bScale=bscale,
                    SINHWAA=sinhwaa,
                )
            )
        )
        r_s = coordinates.spherical_radius_from_xx(
            x0_v, x1_v, amax=amax, bscale=bscale, sinhwaa=sinhwaa, xp=jnp
        )
        u_dr = coordinates.spherical_radial_derivative_from_xx_gradient(
            x0_v, x1_v, u0_v, u1_v, amax=amax, bscale=bscale, sinhwaa=sinhwaa, xp=jnp
        )
        rob_ref.append(float((1.0 + r_s) * (r_s * u_dr + u_v)))

    np.testing.assert_allclose(
        jrh_clean, np.asarray(jrh_ref), rtol=1.0e-13, atol=1.0e-13
    )

    rob_ops = operator.precompute_outer_robin_coefficients(
        xx0, xx1, AMAX=amax, bScale=bscale, SINHWAA=sinhwaa, xp=np
    )
    rob_clean = operator.outer_robin_from_raw_jets(f, f0, f1, rob_ops)
    np.testing.assert_allclose(
        rob_clean, np.asarray(rob_ref), rtol=1.0e-13, atol=1.0e-13
    )

    # Check exact analytical derivative of nonlinear source term.
    u_test = f * ops["inv_s"]
    val, dval = operator.nonlinear_source_and_du(
        u_test, ops["psi_background"], ops["src_coeff"]
    )
    eps = 1.0e-7
    fd = (
        operator.nonlinear_source(u_test + eps, ops["psi_background"], ops["src_coeff"])
        - operator.nonlinear_source(
            u_test - eps, ops["psi_background"], ops["src_coeff"]
        )
    ) / (2.0 * eps)
    np.testing.assert_allclose(
        val,
        operator.nonlinear_source(u_test, ops["psi_background"], ops["src_coeff"]),
        rtol=1.0e-15,
        atol=1.0e-15,
    )
    np.testing.assert_allclose(dval, fd, rtol=1.0e-7, atol=1.0e-10)


@pytest.mark.jax
def test_analytic_2d_jets_match_jax_autodiff_and_preserve_exact_parity() -> None:
    import jax
    import jax.numpy as jnp

    config.enable_jax_x64()
    xx0 = jnp.asarray([0.0, 0.05, 0.23, 0.71, 1.0], dtype=jnp.float64)
    xx1 = jnp.asarray([0.05, 0.6, 1.5, 2.4, 3.05], dtype=jnp.float64)

    mlp_params = model.init_mlp_params(
        jax.random.PRNGKey(13), [2, 8, 8, 1], initialization="xavier"
    )
    spec_tapered = {
        "arch": "tapered_cosine_rf_tanh",
        "n_core": 5,
        "n_outer": 4,
        "m_full": 3,
        "m_max": 6,
        "omega": 12.0,
        "core_max": 0.15,
        "Nxx0": 16,
        "Nxx1": 16,
    }
    spec_rf2d = {
        "arch": "rf_tanh_2d",
        "width": 12,
        "omega": 10.0,
        "omega_ang": 2.5,
        "core_max": 0.2,
        "Nxx0": 16,
        "Nxx1": 16,
    }
    rng = np.random.default_rng(29)
    ms_params = {
        "kind": "multistage",
        "stages": [
            {
                **spec_tapered,
                "eps": 1.0,
                "W": jnp.asarray(
                    rng.normal(size=(model.readout_param_size(spec_tapered),)),
                    dtype=jnp.float64,
                ),
                "theta": jnp.asarray(
                    multistage.init_stage_trunk(spec_tapered, 101), dtype=jnp.float64
                ),
            },
            {
                **spec_rf2d,
                "eps": 0.25,
                "W": jnp.asarray(
                    rng.normal(size=(model.readout_param_size(spec_rf2d),)),
                    dtype=jnp.float64,
                ),
                "theta": jnp.asarray(
                    multistage.init_stage_trunk(spec_rf2d, 202), dtype=jnp.float64
                ),
            },
        ],
    }

    for params in (mlp_params, ms_params):
        f_a, f0_a, f00_a, f1_a, f11_a = model.raw_and_xx_jets(
            params, xx0, xx1, xp=jnp
        )

        def scalar_raw(x0_s, x1_s):
            return model.raw_forward(
                params,
                jnp.asarray([x0_s], dtype=jnp.float64),
                jnp.asarray([x1_s], dtype=jnp.float64),
                xp=jnp,
            )[0]

        f_ad = jax.vmap(scalar_raw)(xx0, xx1)
        f0_ad = jax.vmap(jax.grad(scalar_raw, 0))(xx0, xx1)
        f1_ad = jax.vmap(jax.grad(scalar_raw, 1))(xx0, xx1)
        f00_ad = jax.vmap(jax.grad(jax.grad(scalar_raw, 0), 0))(xx0, xx1)
        f11_ad = jax.vmap(jax.grad(jax.grad(scalar_raw, 1), 1))(xx0, xx1)

        np.testing.assert_allclose(np.asarray(f_a), np.asarray(f_ad), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(np.asarray(f0_a), np.asarray(f0_ad), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(f1_a), np.asarray(f1_ad), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(f00_a), np.asarray(f00_ad), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(np.asarray(f11_a), np.asarray(f11_ad), rtol=1e-11, atol=1e-11)

    # Multi-stage bases must satisfy polar parity and xx0=0 evenness identically to machine zero.
    parity_xx0 = jnp.asarray([0.05, 0.25, 0.75], dtype=jnp.float64)
    parity_delta = jnp.asarray([0.01, 0.05, 0.09], dtype=jnp.float64)
    parity_val = float(loss.theta_inner_parity_loss(ms_params, parity_xx0, parity_delta))
    assert parity_val < 1.0e-28

    axis_x0 = jnp.zeros((5,), dtype=jnp.float64)
    _f_ax, f0_ax, _f00_ax, _f1_ax, _f11_ax = model.raw_and_xx_jets(
        ms_params, axis_x0, xx1, xp=jnp
    )
    assert float(np.max(np.abs(np.asarray(f0_ax)))) < 1.0e-28


def test_multistage_schema_v3_validation_and_overrides(tmp_path: Path) -> None:
    cfg5 = config.load_config(C005_CONFIG)
    cfg6 = config.load_config(C006_CONFIG)
    cfg7 = config.load_config(C007_CONFIG)
    assert cfg5.schema_version == 3
    assert cfg5.is_multistage is True
    assert len(cfg5.architecture["stages"]) == 5
    assert cfg5.loss["residual_weighting"] == "sqrt_axis_balanced"
    assert cfg5.architecture["stages"][0]["radial_basis"] == "legacy"
    assert len(cfg6.architecture["stages"]) == 4
    assert cfg7.loss["residual_weighting"] == "cylindrical_axis_balanced"
    assert all(
        stage["radial_basis"] == "overlap" for stage in cfg7.architecture["stages"]
    )

    scaled = cfg5.with_overrides(
        Nxx0=192, Nxx1=84, seed=707, adam_steps=0, ssbroyden_steps=5
    )
    assert scaled.collocation["Nxx0"] == 192
    assert scaled.collocation["Nxx1"] == 84
    assert scaled.training["seed"] == 707
    assert scaled.architecture["stages"][0]["Nxx0"] == 48
    assert scaled.architecture["stages"][0]["Nxx1"] == 24
    assert scaled.architecture["stages"][-1]["Nxx0"] == 192
    assert scaled.architecture["stages"][-1]["Nxx1"] == 84

    bad_opt = tmp_path / "bad_opt.toml"
    bad_opt.write_text(
        C006_CONFIG.read_text(encoding="utf-8").replace(
            'optimizer = "varpro"\nsteps = 6\nfreeze_trunk = true',
            'optimizer = "varpro_lm"\nsteps = 6\nfreeze_trunk = true',
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(config.ConfigError, match="freeze_trunk=true"):
        config.load_config(bad_opt)

    bad_weight = tmp_path / "bad_weight.toml"
    bad_weight.write_text(
        C006_CONFIG.read_text(encoding="utf-8").replace(
            'residual_weighting = "sqrt_axis_balanced"',
            'residual_weighting = "invalid_weight"',
        ),
        encoding="utf-8",
    )
    with pytest.raises(config.ConfigError, match="residual_weighting"):
        config.load_config(bad_weight)


def test_multistage_checkpoint_round_trip_and_prefix_resume(tmp_path: Path) -> None:
    cfg = config.load_config(C006_CONFIG)
    spec0 = cfg.architecture["stages"][0]
    stage0 = {
        "arch": spec0["arch"],
        "n_core": spec0["n_core"],
        "n_outer": spec0["n_outer"],
        "m_full": spec0["m_full"],
        "m_max": spec0["m_max"],
        "omega": spec0["omega"],
        "core_max": spec0["core_max"],
        "eps": 1.0,
        "Nxx0": spec0["Nxx0"],
        "Nxx1": spec0["Nxx1"],
        "W": np.zeros((model.readout_param_size(spec0),), dtype=np.float64),
        "theta": multistage.init_stage_trunk(spec0, 503),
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

    # Resolution-overridden config must still validate against base checkpoint.
    overridden_cfg = cfg.with_overrides(Nxx0=128, Nxx1=64)
    checkpoint.validate_resume(loaded_meta, overridden_cfg)

    # Single-stage config must reject multistage checkpoint.
    c004 = config.load_config(C004_CONFIG)
    with pytest.raises(checkpoint.CheckpointError):
        checkpoint.validate_resume(loaded_meta, c004)

    # Mismatched physics or prefix stage must be rejected.
    bad_meta = deepcopy(loaded_meta)
    bad_meta["physics"]["S0_z"] = 0.0
    with pytest.raises(checkpoint.CheckpointError):
        checkpoint.validate_resume(bad_meta, cfg)

    bad_prefix = deepcopy(loaded_meta)
    bad_prefix["architecture"]["accepted_stages"][0]["m_max"] = 99
    with pytest.raises(checkpoint.CheckpointError):
        checkpoint.validate_resume(bad_prefix, cfg)


@pytest.mark.jax
def test_multistage_cli_accuracy_evaluation_resume_and_nonlinear_optimizers(
    tmp_path: Path,
) -> None:
    compact_toml = tmp_path / "compact_2stage.toml"
    compact_toml.write_text(
        """schema_version = 3
name = "Compact 2D 2-stage smoke and accuracy test"
dtype = "float64"

[geometry]
coordinate_system = "SinhSymTP"
AMAX = 1.0e6
bScale = 2.5
SINHWAA = 0.07

[physics]
bare_mass_0 = 0.5
bare_mass_1 = 0.5
zPunc = 2.5
P0_x = 0.0
P0_y = 0.0
P0_z = 0.0
P1_x = 0.0
P1_y = 0.0
P1_z = 0.0
S0_x = 0.0
S0_y = 0.0
S0_z = 0.2
S1_x = 0.0
S1_y = 0.0
S1_z = -0.15

[architecture]
kind = "multistage"
activation = "tanh"

[[architecture.stages]]
arch = "tapered_cosine_rf_tanh"
n_core = 12
n_outer = 8
m_full = 10
m_max = 10
omega = 30.0
core_max = 0.14
Nxx0 = 72
Nxx1 = 40
optimizer = "varpro"
steps = 6
freeze_trunk = true
max_stage_amplitude = 300.0

[[architecture.stages]]
arch = "tapered_cosine_rf_tanh"
n_core = 16
n_outer = 10
m_full = 12
m_max = 20
omega = 56.0
core_max = 0.11
Nxx0 = 112
Nxx1 = 56
optimizer = "varpro"
steps = 3
freeze_trunk = true
max_stage_amplitude = 300.0

[ansatz]
output_transform = "smooth_inverse_radius"

[loss]
interior_residual = "divergence_form_J_R_H"
residual_weighting = "sqrt_axis_balanced"
interior_weight = 1.0
theta_parity_weight = 1.0
outer_robin_weight = 1.0
outer_robin_scale = "one_plus_r"

[collocation]
sampling = "cell_centered"
Nxx0 = 112
Nxx1 = 56
spectrum_Nxx0 = 96
spectrum_Nxx1 = 48
xx0_min = 0.0
xx0_max = 1.0
xx1_min = 0.0
xx1_max = 3.141592653589793
xx1_parity_delta_max = 0.1

[training]
seed = 503
anti_alias_guard = true
lm_init_damping = 1.0e-2
ssbroyden_rtol = 1.0e-12
ssbroyden_atol = 1.0e-12
log_every = 10
save_stage_checkpoints = true
""",
        encoding="utf-8",
    )

    out_dir = tmp_path / "run_compact"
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
        "pinndorama.solvers.punctures_2d.train",
        "--config",
        str(compact_toml),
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

    stage0_ckpt = out_dir / "checkpoint_stage_00.npz"
    final_ckpt = out_dir / "checkpoint_final.npz"
    assert stage0_ckpt.is_file()
    assert final_ckpt.is_file()

    _, meta0 = checkpoint.load_checkpoint(stage0_ckpt)
    _, meta_final = checkpoint.load_checkpoint(final_ckpt)
    rms0 = float(meta0["diagnostics"]["offgrid_audit"]["rms_JR_H"])
    rms_final = float(meta_final["diagnostics"]["offgrid_audit"]["rms_JR_H"])
    assert rms_final < rms0
    assert rms_final < 3.0e-2
    assert float(meta_final["diagnostics"]["offgrid_audit"]["theta_inner_parity_loss"]) < 1.0e-28
    assert "rms_operator_normalized_JR_H" in meta_final["diagnostics"]["offgrid_audit"]
    assert "mid_r_7p5_to_50_rms_JR_H" in meta_final["diagnostics"]["offgrid_audit"]
    assert (
        float(meta_final["diagnostics"]["blind_self_convergence"]["rel_l2_r_lt_7p5"])
        < 1.0
    )

    # Evaluate via canonical reproducibility dispatcher.
    coords_path = tmp_path / "native_2d.txt"
    coords_path.write_text("0.05 0.5\n0.2 1.5\n0.8 2.7\n", encoding="utf-8")
    values_path = tmp_path / "values_2d.txt"
    eval_cmd = [
        sys.executable,
        "-m",
        "pinndorama.reproducibility.evaluate",
        "punctures-2d",
        "--config",
        str(compact_toml),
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
    assert table.shape == (3, 5)
    assert np.all(np.isfinite(table))

    # Prefix resume from stage 0 completes stage 1 and records parent SHA-256.
    resumed_dir = tmp_path / "run_resumed"
    resumed_final = multistage.run_multistage_training(
        config.load_config(compact_toml),
        resumed_dir,
        resume_checkpoint=stage0_ckpt,
    )
    _, resumed_meta = checkpoint.load_checkpoint(resumed_final)
    assert resumed_meta["parent_checkpoint_sha256"] == checkpoint.sha256_file(
        stage0_ckpt
    )
    assert float(resumed_meta["diagnostics"]["offgrid_audit"]["rms_JR_H"]) < 3.0e-2

    # Exercise rf_tanh_2d with both varpro_lm and vendored ssbroyden nonlinear optimizers.
    for opt_name in ("varpro_lm", "ssbroyden"):
        opt_toml = tmp_path / f"rf2d_{opt_name}.toml"
        opt_toml.write_text(
            f"""schema_version = 3
name = "rf_tanh_2d {opt_name} smoke"
dtype = "float64"

[geometry]
coordinate_system = "SinhSymTP"
AMAX = 1.0e6
bScale = 2.5
SINHWAA = 0.07

[physics]
bare_mass_0 = 0.5
bare_mass_1 = 0.5
zPunc = 2.5
P0_x = 0.0
P0_y = 0.0
P0_z = 0.0
P1_x = 0.0
P1_y = 0.0
P1_z = 0.0
S0_x = 0.0
S0_y = 0.0
S0_z = 0.2
S1_x = 0.0
S1_y = 0.0
S1_z = -0.15

[architecture]
kind = "multistage"
activation = "tanh"

[[architecture.stages]]
arch = "rf_tanh_2d"
width = 8
omega = 10.0
omega_ang = 2.0
core_max = 0.2
Nxx0 = 16
Nxx1 = 16
optimizer = "{opt_name}"
steps = 2
freeze_trunk = false
max_stage_amplitude = 100.0

[ansatz]
output_transform = "smooth_inverse_radius"

[loss]
interior_residual = "divergence_form_J_R_H"
residual_weighting = "sqrt_axis_balanced"
interior_weight = 1.0
theta_parity_weight = 1.0
outer_robin_weight = 1.0
outer_robin_scale = "one_plus_r"

[collocation]
sampling = "cell_centered"
Nxx0 = 16
Nxx1 = 16
spectrum_Nxx0 = 16
spectrum_Nxx1 = 16
xx0_min = 0.0
xx0_max = 1.0
xx1_min = 0.0
xx1_max = 3.141592653589793
xx1_parity_delta_max = 0.1

[training]
seed = 503
anti_alias_guard = true
lm_init_damping = 1.0e-2
ssbroyden_rtol = 1.0e-12
ssbroyden_atol = 1.0e-12
log_every = 1
save_stage_checkpoints = false
""",
            encoding="utf-8",
        )
        opt_ckpt = multistage.run_multistage_training(
            config.load_config(opt_toml), tmp_path / f"out_{opt_name}"
        )
        _, opt_meta = checkpoint.load_checkpoint(opt_ckpt)
        assert json.loads(json.dumps(opt_meta["diagnostics"]))["total_loss"] >= 0.0


def test_2d_cylindrical_weighting_overlap_basis_and_blind_self_convergence(
    tmp_path: Path,
) -> None:
    cfg7 = config.load_config(C007_CONFIG)
    spec0 = cfg7.architecture["stages"][0]
    theta_overlap = multistage.init_stage_trunk(spec0, 503)
    spec_legacy = {**spec0, "radial_basis": "legacy"}
    theta_legacy = multistage.init_stage_trunk(spec_legacy, 503)
    assert theta_overlap.shape == theta_legacy.shape
    assert not np.allclose(theta_overlap, theta_legacy)

    # Overlap radial slopes must be strictly bounded by the partition-of-unity cap
    # on the far outer block (no sharp picket-fence gaps).
    n_rad = spec0["n_core"] + spec0["n_outer"]
    w_overlap = theta_overlap[:n_rad]
    assert float(np.max(w_overlap[-6:])) < 20.0

    # Cylindrical weighting handles small xx0 and small sin(xx1) cleanly.
    sin1 = np.asarray([1.0e-8, 0.5, 1.0], dtype=np.float64)
    tanh0 = np.asarray([1.0e-8, 0.2, 0.99], dtype=np.float64)
    weights = multistage._interior_weights(
        sin1,
        interior_weight=1.0,
        residual_weighting="cylindrical_axis_balanced",
        tanh0=tanh0,
    )
    assert np.all(np.isfinite(weights))
    assert weights[0] > weights[1] > weights[2] > 0.0

    # Compact cylindrical+overlap smoke checks blind self-convergence and checkpoint
    # preservation of radial_basis="overlap".
    compact_cfg = config.load_config(C007_CONFIG).with_overrides(Nxx0=64, Nxx1=32)
    raw = compact_cfg.as_dict()
    raw["architecture"]["stages"] = [
        {
            **raw["architecture"]["stages"][0],
            "n_core": 8,
            "n_outer": 6,
            "m_full": 6,
            "m_max": 6,
            "Nxx0": 48,
            "Nxx1": 24,
            "steps": 4,
        },
        {
            **raw["architecture"]["stages"][1],
            "n_core": 10,
            "n_outer": 6,
            "m_full": 8,
            "m_max": 12,
            "Nxx0": 64,
            "Nxx1": 32,
            "steps": 3,
        },
    ]
    raw["collocation"]["spectrum_Nxx0"] = 48
    raw["collocation"]["spectrum_Nxx1"] = 24
    raw["training"]["save_stage_checkpoints"] = False
    small_cfg = config._validate(raw, C007_CONFIG)
    final_path = multistage.run_multistage_training(small_cfg, tmp_path / "c007_small")
    loaded_params, loaded_meta = checkpoint.load_checkpoint(final_path)
    checkpoint.validate_resume(loaded_meta, small_cfg)
    assert loaded_params["stages"][0]["radial_basis"] == "overlap"
    self_conv = loaded_meta["diagnostics"]["blind_self_convergence"]
    assert 0.0 <= self_conv["rel_l2_r_lt_7p5"] < 0.25
    assert 0.0 <= self_conv["rel_l2_r_lt_50"] < 0.25
    assert loaded_meta["diagnostics"]["offgrid_audit"]["rms_operator_normalized_JR_H"] > 0.0
