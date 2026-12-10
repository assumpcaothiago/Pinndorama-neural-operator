"""Tests for 3D cancellation-free/axis-regularized operators, multi-stage cascades, and CLI tools."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys

import numpy as np
import pytest

from pinndorama.reproducibility.twopunctures import (
    TP_BINARY_HEADER,
    TP_BINARY_MAGIC,
    default_tp_reference_config,
    write_tp_reference_metadata,
)
from pinndorama.solvers.punctures_3d import (
    checkpoint,
    config,
    coordinates,
    generated_expressions,
    model,
    multistage,
    operator,
    relative_l2_twopunctures,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
C04_CONFIG = REPO_ROOT / "configs" / "punctures_3d" / "C04.toml"
C06_CONFIG = REPO_ROOT / "configs" / "punctures_3d" / "C06_multistage_3d.toml"


def test_fourier_sweep_checkpoints_preserve_fit_and_expose_evaluation_only_prefix(tmp_path):
    source = tmp_path / "sweeps.toml"
    source.write_text(C06_CONFIG.read_text() + "\nsave_sweep_checkpoints = true\n")
    run = config.load(source)
    spec = dict(run.architecture.stages[0], Nxx0=14, Nxx1=12, Nxx2=8, steps=3,
                n_core=3, n_outer=2, m_phi_max=2, k_full=3, k_max=5)
    run = replace(run, architecture=replace(run.architecture, stages=(spec,)))
    assert run.training.save_sweep_checkpoints
    plain = replace(run, training=replace(run.training, save_sweep_checkpoints=False))
    plain_final = multistage.run_multistage_training(plain, output_dir=tmp_path / "plain")
    assert not (tmp_path / "plain/sweeps").exists()
    final = multistage.run_multistage_training(run, output_dir=tmp_path / "observed")

    params, meta, _ = checkpoint.load_for_run(run, final)
    expected, _, _ = checkpoint.load_for_run(plain, plain_final)
    for key in ("theta", "W"):
        np.testing.assert_array_equal(params["stages"][0][key], expected["stages"][0][key])
    history = meta["diagnostics"]["stages"][0]
    snapshots = sorted((final.parent / "sweeps").glob("*.npz"))
    assert len(snapshots) == history["accepted_steps"] > 0
    previous_norm = history["norm_start"]
    for number, path in enumerate(snapshots, 1):
        partial, info, _ = checkpoint.load_for_run(run, path)
        assert info["stage"] == "diagnostic_sweep"
        assert info["step"] == 1 and info["diagnostics"]["sweep"] == number
        assert info["diagnostics"]["norm"] < previous_norm
        previous_norm = info["diagnostics"]["norm"]
        np.testing.assert_array_equal(partial["stages"][0]["theta"], params["stages"][0]["theta"])
    np.testing.assert_array_equal(partial["stages"][0]["W"], params["stages"][0]["W"])
    with pytest.raises(ValueError, match="diagnostic sweep"):
        multistage.run_multistage_training(run, output_dir=tmp_path / "bad_resume", resume_checkpoint=snapshots[0])


@pytest.mark.jax
def test_3d_axis_regularized_operator_matches_nrpy_ad_and_singular_locus() -> None:
    import jax
    import jax.numpy as jnp

    config.enable_jax_x64()
    run = config.load(C04_CONFIG)
    geom = run.geometry
    phys = run.physics

    rng = np.random.default_rng(42)
    pts0 = rng.uniform(0.01, 0.45, 20)
    pts1 = rng.uniform(0.05, math.pi - 0.05, 20)
    pts2 = rng.uniform(-math.pi + 0.05, math.pi - 0.05, 20)

    ops = operator.precompute_2d_meridian_coefficients(
        pts0, pts1, geom, phys, compute_source=True, xp=np
    )
    rob_ops = operator.precompute_outer_robin_2d_coefficients(pts0, pts1, geom, xp=np)
    src_coeff = operator.evaluate_source_coeff_pointwise(ops["src_modes"], pts2, xp=np)
    psi_bg = ops["psi_background"]

    # Check exact 5-point azimuthal Fourier source decomposition for arbitrary non-symmetric 3D P, S.
    phys_gen = replace(
        phys,
        P0_x=0.11,
        P0_y=-0.07,
        P0_z=0.03,
        P1_x=-0.09,
        P1_y=0.05,
        P1_z=-0.02,
        S0_x=0.13,
        S0_y=-0.08,
        S0_z=0.17,
        S1_x=-0.06,
        S1_y=0.12,
        S1_z=-0.11,
    )
    ops_gen = operator.precompute_2d_meridian_coefficients(
        pts0, pts1, geom, phys_gen, compute_source=True, xp=np
    )
    src_rec = operator.evaluate_source_coeff_pointwise(
        ops_gen["src_modes"], pts2, xp=np
    )
    pbg_ref, auu_ref = generated_expressions.source_terms_jax(
        jnp.asarray(pts0), jnp.asarray(pts1), jnp.asarray(pts2), geom, phys_gen
    )
    np.testing.assert_allclose(
        ops_gen["psi_background"], np.asarray(pbg_ref), rtol=1.0e-15, atol=1.0e-15
    )
    np.testing.assert_allclose(
        src_rec,
        0.125 * ops_gen["J"] * np.asarray(auu_ref),
        rtol=1.0e-14,
        atol=1.0e-14,
    )

    # Check division-free PDE and outer Robin operators against NRPy regularized_residual_h_jax + JAX AD.
    hp = np.tanh(8.0 * pts0 - 1.0)
    hm = np.tanh(-8.0 * pts0 - 1.0)
    sp0 = 1.0 - hp * hp
    sm0 = 1.0 - hm * hm
    rv = 0.5 * (hp + hm)
    rv0 = 4.0 * (sp0 - sm0)
    rv00 = -64.0 * (hp * sp0 + hm * sm0)
    c2 = np.cos(2.0 * pts1)
    c2_1 = -2.0 * np.sin(2.0 * pts1)
    c2_11 = -4.0 * c2
    f_rad = c2 * rv
    f_rad_0 = c2 * rv0
    f_rad_00 = c2 * rv00
    f_rad_1 = c2_1 * rv
    f_rad_11 = c2_11 * rv

    for m in (0, 1, 2, 3, 4, 5, 8):
        p = operator.parity_power(m)

        def u_jax(x0, x1, x2):
            aa = coordinates.aa_from_xx0(x0, geom, xp=jnp)
            ra = jnp.sqrt(aa * aa + geom.bScale**2)
            gamma = ((aa / ra) * jnp.sin(x1)) ** p
            r_even = 0.5 * (jnp.tanh(8.0 * x0 - 1.0) + jnp.tanh(-8.0 * x0 - 1.0))
            ang = 1.0 if m == 0 else (jnp.cos(m * x2) + 0.7 * jnp.sin(m * x2))
            raw = gamma * jnp.cos(2.0 * x1) * r_even * ang
            r_sph = coordinates.spherical_radius_from_xx(x0, x1, geom, xp=jnp)
            return raw / jnp.sqrt(1.0 + r_sph * r_sph)

        def nrpy_pt(x0, x1, x2, pbg, aau):
            uu = u_jax(x0, x1, x2)
            u0 = jax.grad(u_jax, 0)(x0, x1, x2)
            u1 = jax.grad(u_jax, 1)(x0, x1, x2)
            u2 = jax.grad(u_jax, 2)(x0, x1, x2)
            u00 = jax.grad(jax.grad(u_jax, 0), 0)(x0, x1, x2)
            u11 = jax.grad(jax.grad(u_jax, 1), 1)(x0, x1, x2)
            u22 = jax.grad(jax.grad(u_jax, 2), 2)(x0, x1, x2)
            res_h = generated_expressions.regularized_residual_h_jax(
                x0, x1, x2, uu, u0, u1, u2, u00, u11, u22, pbg, aau, geom
            )
            r_s = coordinates.spherical_radius_from_xx(x0, x1, geom, xp=jnp)
            u_dr = coordinates.spherical_radial_derivative_from_xx_gradient(
                x0, x1, u0, u1, geom, xp=jnp
            )
            rob_v = (1.0 + r_s) * (r_s * u_dr + uu)
            return res_h, rob_v

        pbg_c, auu_c = generated_expressions.source_terms_jax(
            jnp.asarray(pts0), jnp.asarray(pts1), jnp.asarray(pts2), geom, phys
        )
        ref_jrh, ref_rob = jax.vmap(nrpy_pt)(
            jnp.asarray(pts0),
            jnp.asarray(pts1),
            jnp.asarray(pts2),
            pbg_c,
            auu_c,
        )

        ang_np = (
            np.ones_like(pts2)
            if m == 0
            else (np.cos(m * pts2) + 0.7 * np.sin(m * pts2))
        )
        f_m, lin_m = operator.apply_azimuthal_mode_operator(
            m, f_rad, f_rad_0, f_rad_00, f_rad_1, f_rad_11, ops, xp=np
        )
        u_m = (f_m * ang_np) * ops["inv_s"]
        ana_jrh = lin_m * ang_np + operator.nonlinear_source(u_m, psi_bg, src_coeff)
        ana_rob = (
            operator.apply_azimuthal_mode_outer_robin(
                m, f_rad, f_rad_0, f_rad_1, rob_ops, xp=np
            )
            * ang_np
        )

        np.testing.assert_allclose(ana_jrh, np.asarray(ref_jrh), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(ana_rob, np.asarray(ref_rob), rtol=1e-12, atol=1e-12)

    # Confirm complete finiteness right on the singular locus xx0=0 and xx1 in {0, pi}.
    ops_sing = operator.precompute_2d_meridian_coefficients(
        np.asarray([0.0, 0.0, 0.1, 0.1]),
        np.asarray([0.5, 0.0, 0.0, math.pi]),
        geom,
        compute_source=False,
        xp=np,
    )
    ones = np.ones(4, dtype=np.float64)
    zeros = np.zeros(4, dtype=np.float64)
    for m in (0, 1, 2, 5):
        fv, lv = operator.apply_azimuthal_mode_operator(
            m, ones, zeros, zeros, zeros, zeros, ops_sing, xp=np
        )
        assert np.all(np.isfinite(fv))
        assert np.all(np.isfinite(lv))


@pytest.mark.jax
def test_3d_multistage_models_match_jax_numpy_tensor_and_all_five_coordinate_ids() -> (
    None
):
    import jax.numpy as jnp

    config.enable_jax_x64()
    run = config.load(C06_CONFIG)
    geom = run.geometry

    spec_af = {
        "arch": "azimuthal_fourier_rf_tanh",
        "radial_basis": "overlap",
        "n_core": 6,
        "n_outer": 4,
        "m_phi_max": 3,
        "k_full": 4,
        "k_max": 6,
        "omega": 18.0,
        "core_max": 0.14,
        "Nxx0": 16,
        "Nxx1": 16,
        "Nxx2": 12,
    }
    spec_rf3 = {
        "arch": "rf_tanh_3d",
        "width": 10,
        "omega": 12.0,
        "omega_ang": 2.5,
        "m_phi_max": 2,
        "core_max": 0.2,
        "Nxx0": 16,
        "Nxx1": 16,
        "Nxx2": 12,
    }
    rng = np.random.default_rng(77)
    params = {
        "kind": "multistage",
        "stages": [
            {
                **spec_af,
                "eps": 1.0,
                "W": rng.normal(size=(model.readout_param_size(spec_af),)).astype(
                    np.float64
                ),
                "theta": multistage.init_stage_trunk(spec_af, 101),
            },
            {
                **spec_rf3,
                "eps": 0.25,
                "W": rng.normal(size=(model.readout_param_size(spec_rf3),)).astype(
                    np.float64
                ),
                "theta": multistage.init_stage_trunk(spec_rf3, 202),
            },
        ],
    }

    x0_1d = np.asarray([0.02, 0.15, 0.6], dtype=np.float64)
    x1_1d = np.asarray([0.2, 1.3, 2.7], dtype=np.float64)
    x2_1d = np.asarray([-2.4, -0.3, 1.1, 2.9], dtype=np.float64)
    g0, g1, g2 = np.meshgrid(x0_1d, x1_1d, x2_1d, indexing="ij")
    pts = np.column_stack((g0.reshape(-1), g1.reshape(-1), g2.reshape(-1)))

    u_jax = np.asarray(model.forward(params, jnp.asarray(pts), geom)[:, 0])
    u_np = model.forward_numpy(params, pts, geom)[:, 0]
    u_tensor = model.forward_tensor_grid_numpy(
        params, x0_1d, x1_1d, x2_1d, geom
    ).reshape(-1)
    g0_2, g1_2 = np.meshgrid(x0_1d, x1_1d, indexing="ij")
    u_merid = model.forward_meridian_phi_numpy(
        params, g0_2.reshape(-1), g1_2.reshape(-1), x2_1d, geom
    ).reshape(-1)

    np.testing.assert_allclose(u_np, u_jax, rtol=1.0e-13, atol=1.0e-13)
    np.testing.assert_allclose(u_tensor, u_np, rtol=1.0e-13, atol=1.0e-13)
    np.testing.assert_allclose(u_merid, u_np, rtol=1.0e-13, atol=1.0e-13)

    # All 5 SinhSymTP coordinate identifications (Eqs. 28a-28e) must vanish to machine zero!
    audit = multistage.audit_physics_3d(params, run, count0=9, count1=9, count2=7)
    assert audit["focal_xx0_regularity_loss"] < 1.0e-27
    assert audit["theta_axis_regularity_loss"] < 1.0e-27
    assert audit["phi_periodicity_value_loss"] < 1.0e-27
    assert audit["phi_periodicity_d1_loss"] < 1.0e-27


def test_3d_multistage_schema_v3_validation_overrides_and_checkpoint_roundtrip(
    tmp_path: Path,
) -> None:
    run = config.load(C06_CONFIG)
    assert run.schema_version == 3
    assert run.is_multistage is True
    assert isinstance(run.architecture, config.MultistageArchitecture)
    assert len(run.architecture.stages) == 5
    assert run.loss is not None
    assert run.loss.residual_weighting == "cylindrical_axis_balanced"

    scaled = config.with_overrides(
        run, Nxx0=132, Nxx1=124, Nxx2=24, seed=707, adam_steps=0, ssbroyden_steps=5
    )
    assert scaled.collocation.Nxx0 == 132
    assert scaled.collocation.Nxx1 == 124
    assert scaled.collocation.Nxx2 == 24
    assert scaled.training.seed == 707
    assert isinstance(scaled.architecture, config.MultistageArchitecture)
    assert scaled.architecture.stages[-1]["Nxx0"] == 132
    assert scaled.architecture.stages[-1]["Nxx1"] == 124
    assert scaled.architecture.stages[-1]["Nxx2"] == 24

    bad_opt = tmp_path / "bad_opt.toml"
    bad_opt.write_text(
        C06_CONFIG.read_text(encoding="utf-8").replace(
            'optimizer = "varpro"\nsteps = 4\nfreeze_trunk = true',
            'optimizer = "varpro_lm"\nsteps = 4\nfreeze_trunk = true',
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="freeze_trunk=true"):
        config.load(bad_opt)

    spec0 = run.architecture.stages[0]
    stage0 = {
        **spec0,
        "eps": 1.0,
        "W": np.zeros((model.readout_param_size(spec0),), dtype=np.float64),
        "theta": multistage.init_stage_trunk(spec0, 503),
    }
    params = {"kind": "multistage", "stages": [stage0]}
    meta = checkpoint.build_multistage_metadata(
        run, stage="stage_00", step=1, parent_sha256=None, accepted_stages=[stage0]
    )
    ckpt_path = tmp_path / "stage0_3d.npz"
    saved_hash = checkpoint.save_multistage(ckpt_path, params, meta)
    with np.load(ckpt_path, allow_pickle=False) as archive:
        assert set(archive.files) == {"leaf_000", "leaf_001", "metadata_json"}
        assert archive["metadata_json"].dtype == np.uint8
        assert archive["leaf_000"].dtype == np.float64
        assert archive["leaf_001"].dtype == np.float64

    loaded_params, loaded_meta, loaded_hash = checkpoint.load_for_run(run, ckpt_path)
    assert loaded_hash == saved_hash
    assert loaded_meta["schema_version"] == checkpoint.MULTISTAGE_CHECKPOINT_SCHEMA_VERSION
    assert model.is_multistage_params(loaded_params)

    # Resolution-overridden config validates cleanly against base stage checkpoint.
    checkpoint.validate_resume(scaled, loaded_meta)

    # Single-stage C04 must reject schema v2 multistage checkpoint.
    c04 = config.load(C04_CONFIG)
    with pytest.raises(ValueError):
        checkpoint.validate_resume(c04, loaded_meta)

    # Physics or stage mismatch must be rejected.
    bad_phys = deepcopy(loaded_meta)
    bad_phys["physics"]["P0_x"] = 0.0
    with pytest.raises(ValueError):
        checkpoint.validate_resume(run, bad_phys)

    bad_stage = deepcopy(loaded_meta)
    bad_stage["architecture"]["accepted_stages"][0]["k_max"] = 99
    with pytest.raises(ValueError):
        checkpoint.validate_resume(run, bad_stage)


@pytest.mark.jax
def test_3d_multistage_cli_train_resume_evaluate_and_nonlinear_optimizers(
    tmp_path: Path,
) -> None:
    compact_toml = tmp_path / "compact_3d_2stage.toml"
    compact_toml.write_text(
        """schema_version = 3
name = "Compact 3D 2-stage smoke and convergence test"
dtype = "float64"

[geometry]
coordinate_system = "SinhSymTP"
AMAX = 1.0e6
bScale = 5.0
SINHWAA = 0.07

[physics]
model = "bowen_york_two_punctures_z_axis"
residual = "divergence_form_regularized_j_times_r_h"
bare_mass_0 = 0.5184199353358704
bare_mass_1 = 0.39193567996522616
zPunc = 5.0
P0_x = 0.09530152296974252
P0_y = 0.0
P0_z = -0.00084541526517121
P1_x = -0.09530152296974252
P1_y = 0.0
P1_z = 0.00084541526517121
S0_x = 0.0
S0_y = 0.09509112426035504
S0_z = 0.0
S1_x = 0.0
S1_y = -0.09156449704142013
S1_z = 0.0

[architecture]
kind = "multistage"
activation = "tanh"

[[architecture.stages]]
arch = "azimuthal_fourier_rf_tanh"
radial_basis = "overlap"
n_core = 8
n_outer = 6
m_phi_max = 2
k_full = 6
k_max = 10
omega = 30.0
core_max = 0.14
Nxx0 = 36
Nxx1 = 28
Nxx2 = 12
optimizer = "varpro"
steps = 4
freeze_trunk = true
max_stage_amplitude = 300.0

[[architecture.stages]]
arch = "azimuthal_fourier_rf_tanh"
radial_basis = "overlap"
n_core = 10
n_outer = 6
m_phi_max = 3
k_full = 8
k_max = 16
omega = 56.0
core_max = 0.10
Nxx0 = 48
Nxx1 = 40
Nxx2 = 16
optimizer = "varpro"
steps = 3
freeze_trunk = true
max_stage_amplitude = 300.0

[ansatz]
output_transform = "smooth_inverse_radius"

[loss]
interior_residual = "divergence_form_regularized_j_times_r_h"
residual_weighting = "cylindrical_axis_balanced"
interior_weight = 1.0
theta_axis_regularity_weight = 1.0
phi_periodicity_weight = 1.0
outer_robin_weight = 1.0
outer_robin_scale = "one_plus_r"

[collocation]
sampling = "cell_centered"
Nxx0 = 48
Nxx1 = 40
Nxx2 = 16
spectrum_Nxx0 = 32
spectrum_Nxx1 = 24
spectrum_Nxx2 = 12
xx0_min = 0.0
xx0_max = 1.0
xx1_min = 0.0
xx1_max = 3.141592653589793
xx2_min = -3.141592653589793
xx2_max = 3.141592653589793
boundary_xx0_min = 9.0e-4
boundary_xx1_epsilon = 1.0e-5
xx1_axis_delta_min = 1.0e-5
xx1_axis_delta_max = 0.1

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

    out_dir = tmp_path / "run_3d_compact"
    env = os.environ.copy()
    env.update(
        {
            "JAX_ENABLE_X64": "1",
            "JAX_PLATFORM_NAME": "cpu",
            "PYTHONPYCACHEPREFIX": str(tmp_path / "pycache"),
            "PYTHONPATH": str(REPO_ROOT / "src"),
        }
    )

    train_res = subprocess.run(
        [
            sys.executable,
            "-m",
            "pinndorama.solvers.punctures_3d.train",
            "--config",
            str(compact_toml),
            "--output-dir",
            str(out_dir),
        ],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert train_res.returncode == 0, train_res.stderr

    stage0_ckpt = out_dir / "checkpoint_stage_00.npz"
    final_ckpt = out_dir / "checkpoint_final.npz"
    assert stage0_ckpt.is_file()
    assert final_ckpt.is_file()

    run_cfg = config.load(compact_toml)
    _, meta0, _ = checkpoint.load_for_run(run_cfg, stage0_ckpt)
    _, meta_fin, _ = checkpoint.load_for_run(run_cfg, final_ckpt)
    rms0 = float(meta0["diagnostics"]["offgrid_audit"]["rms_JR_H"])
    rms_fin = float(meta_fin["diagnostics"]["offgrid_audit"]["rms_JR_H"])
    assert rms_fin < rms0
    assert meta_fin["diagnostics"]["offgrid_audit"]["focal_xx0_regularity_loss"] < 1e-27
    assert meta_fin["diagnostics"]["offgrid_audit"]["theta_axis_regularity_loss"] < 1e-27
    assert meta_fin["diagnostics"]["offgrid_audit"]["phi_periodicity_value_loss"] < 1e-27
    assert meta_fin["diagnostics"]["offgrid_audit"]["phi_periodicity_d1_loss"] < 1e-27
    assert 0.0 < meta_fin["diagnostics"]["blind_self_convergence"]["rel_l2_r_lt_15"] < 0.25

    # Evaluate through canonical reproducibility dispatcher.
    coords_path = tmp_path / "native_3d.txt"
    coords_path.write_text("0.05 0.5 -1.2\n0.2 1.5 0.4\n0.8 2.7 2.1\n", encoding="utf-8")
    values_path = tmp_path / "values_3d.txt"
    eval_res = subprocess.run(
        [
            sys.executable,
            "-m",
            "pinndorama.reproducibility.evaluate",
            "punctures-3d",
            "--config",
            str(compact_toml),
            "--checkpoint",
            str(final_ckpt),
            "--coords",
            str(coords_path),
            "--output",
            str(values_path),
        ],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert eval_res.returncode == 0, eval_res.stderr
    table = np.loadtxt(values_path, comments="#", ndmin=2)
    assert table.shape == (3, 7)
    assert np.all(np.isfinite(table))

    # Prefix resume from stage 0 completes stage 1 and records parent SHA-256.
    resumed_dir = tmp_path / "run_3d_resumed"
    resumed_final = multistage.run_multistage_training(
        run_cfg, output_dir=resumed_dir, resume_checkpoint=stage0_ckpt
    )
    _, resumed_meta, _ = checkpoint.load_for_run(run_cfg, resumed_final)
    assert resumed_meta["parent_checkpoint_sha256"] == checkpoint.sha256(stage0_ckpt)
    assert float(resumed_meta["diagnostics"]["offgrid_audit"]["rms_JR_H"]) < rms0

    # Exercise rf_tanh_3d with both varpro_lm and vendored ssbroyden nonlinear optimizers.
    for opt_name in ("varpro_lm", "ssbroyden"):
        opt_toml = tmp_path / f"rf3d_{opt_name}.toml"
        opt_toml.write_text(
            f"""schema_version = 3
name = "rf_tanh_3d {opt_name} smoke"
dtype = "float64"

[geometry]
coordinate_system = "SinhSymTP"
AMAX = 1.0e6
bScale = 5.0
SINHWAA = 0.07

[physics]
model = "bowen_york_two_punctures_z_axis"
residual = "divergence_form_regularized_j_times_r_h"
bare_mass_0 = 0.5184199353358704
bare_mass_1 = 0.39193567996522616
zPunc = 5.0
P0_x = 0.09530152296974252
P0_y = 0.0
P0_z = -0.00084541526517121
P1_x = -0.09530152296974252
P1_y = 0.0
P1_z = 0.00084541526517121
S0_x = 0.0
S0_y = 0.09509112426035504
S0_z = 0.0
S1_x = 0.0
S1_y = -0.09156449704142013
S1_z = 0.0

[architecture]
kind = "multistage"
activation = "tanh"

[[architecture.stages]]
arch = "rf_tanh_3d"
width = 6
omega = 10.0
omega_ang = 2.0
m_phi_max = 1
core_max = 0.2
Nxx0 = 6
Nxx1 = 6
Nxx2 = 4
optimizer = "{opt_name}"
steps = 2
freeze_trunk = false
max_stage_amplitude = 100.0

[ansatz]
output_transform = "smooth_inverse_radius"

[loss]
interior_residual = "divergence_form_regularized_j_times_r_h"
residual_weighting = "cylindrical_axis_balanced"
interior_weight = 1.0
theta_axis_regularity_weight = 1.0
phi_periodicity_weight = 1.0
outer_robin_weight = 1.0
outer_robin_scale = "one_plus_r"

[collocation]
sampling = "cell_centered"
Nxx0 = 6
Nxx1 = 6
Nxx2 = 4
spectrum_Nxx0 = 6
spectrum_Nxx1 = 6
spectrum_Nxx2 = 4
xx0_min = 0.0
xx0_max = 1.0
xx1_min = 0.0
xx1_max = 3.141592653589793
xx2_min = -3.141592653589793
xx2_max = 3.141592653589793
boundary_xx0_min = 9.0e-4
boundary_xx1_epsilon = 1.0e-5
xx1_axis_delta_min = 1.0e-5
xx1_axis_delta_max = 0.1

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
        opt_run = config.load(opt_toml)
        opt_ckpt = multistage.run_multistage_training(
            opt_run, output_dir=tmp_path / f"out_3d_{opt_name}"
        )
        _, opt_meta, _ = checkpoint.load_for_run(opt_run, opt_ckpt)
        assert json.loads(json.dumps(opt_meta["diagnostics"]))["total_loss"] >= 0.0


def test_3d_relative_l2_twopunctures_cli_with_authenticated_fixture(
    tmp_path: Path,
) -> None:
    run = config.load(C06_CONFIG)
    phys_dict = config.source_parameter_dict(run.physics)

    # Create a tiny valid TPSPEC01 binary and authenticated .tp_reference.toml.
    tp_bin = tmp_path / "tp_fixture.bin"
    nA, nB, nphi = 4, 4, 4
    header = TP_BINARY_HEADER.pack(
        TP_BINARY_MAGIC,
        1,
        nA,
        nB,
        nphi,
        nA * nB * nphi,
        phys_dict["bare_mass_0"],
        phys_dict["bare_mass_1"],
        phys_dict["zPunc"],
        phys_dict["P0_x"],
        phys_dict["P0_y"],
        phys_dict["P0_z"],
        phys_dict["P1_x"],
        phys_dict["P1_y"],
        phys_dict["P1_z"],
        phys_dict["S0_x"],
        phys_dict["S0_y"],
        phys_dict["S0_z"],
        phys_dict["S1_x"],
        phys_dict["S1_y"],
        phys_dict["S1_z"],
        1.0e-12,
        1.0e-13,
        1.0e-13,
        0.5,
        0.5,
        1.0,
    )
    tp_bin.write_bytes(header + np.zeros((nA * nB * nphi,), dtype=np.float64).tobytes())
    write_tp_reference_metadata(tp_bin, default_tp_reference_config(tp_bin))

    # Create a tiny mock tp_reader returning a smooth nonzero constant u_ref = 0.1.
    mock_reader = tmp_path / "mock_tp_reader.py"
    mock_reader.write_text(
        f"""#!{sys.executable}
import argparse, numpy as np
p = argparse.ArgumentParser()
p.add_argument("--binary", required=True)
p.add_argument("--coords", required=True)
p.add_argument("--output", required=True)
a = p.parse_args()
pts = np.loadtxt(a.coords, dtype=np.float64, ndmin=2)
out = np.column_stack((pts, np.full((pts.shape[0], 1), 0.1, dtype=np.float64)))
np.savetxt(a.output, out, fmt="%.17e")
""",
        encoding="utf-8",
    )
    mock_reader.chmod(mock_reader.stat().st_mode | stat.S_IXUSR)

    # Save a zero-weight multistage checkpoint (so relative_l2 vs u_ref=0.1 equals 1.0 exactly!).
    spec0 = run.architecture.stages[0]
    stage0 = {
        **spec0,
        "eps": 1.0,
        "W": np.zeros((model.readout_param_size(spec0),), dtype=np.float64),
        "theta": multistage.init_stage_trunk(spec0, 503),
    }
    ckpt = tmp_path / "checkpoint_final.npz"
    checkpoint.save_multistage(
        ckpt,
        {"kind": "multistage", "stages": [stage0]},
        checkpoint.build_multistage_metadata(
            run, stage="complete", step=1, parent_sha256=None, accepted_stages=[stage0]
        ),
    )

    out_tsv = tmp_path / "rel_l2_3d.tsv"
    rc = relative_l2_twopunctures.main(
        [
            "--config",
            str(C06_CONFIG),
            "--tp-binary",
            str(tp_bin),
            "--tp-reader",
            str(mock_reader),
            "--Nxx0",
            "16",
            "--Nxx1",
            "12",
            "--Nxx2",
            "8",
            "--radius",
            "15.0",
            "--output",
            str(out_tsv),
            str(ckpt),
        ]
    )
    assert rc == 0
    assert out_tsv.is_file()
    lines = out_tsv.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    headers = lines[0].split("\t")
    row = dict(zip(headers, lines[1].split("\t")))
    assert float(row["relative_l2"]) == pytest.approx(1.0, rel=1.0e-12)
    assert float(row["max_abs_error"]) == pytest.approx(0.1, rel=1.0e-12)
