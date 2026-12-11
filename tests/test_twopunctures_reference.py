from __future__ import annotations

import csv
import json
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from pinndorama._paths import TWOPUNCTURES_ROOT
from pinndorama.reproducibility.generate_twopunctures import (
    generate_twopunctures_sources,
    verify_twopunctures_sources,
)
from pinndorama.reproducibility.sampling import (
    cell_centers,
    sinhsymtp_to_cartesian,
    sinhsymtp_volume_element,
)
from pinndorama.reproducibility.twopunctures import (
    TP_BINARY_HEADER,
    TP_BINARY_MAGIC,
    assert_same_tp_physics,
    default_tp_reference_config,
    interpolate_twopunctures,
    load_tp_binary_header,
    load_tp_reference_metadata,
    write_tp_reference_metadata,
)
from pinndorama.solvers.punctures_3d import (
    config as p3d_config,
    generated_expressions as p3d_expr,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _gsl_and_cc_available() -> bool:
    if shutil.which("make") is None:
        return False
    if shutil.which("gcc") is None and shutil.which("cc") is None:
        return False
    if shutil.which("gsl-config") is not None:
        return (
            subprocess.run(
                ["gsl-config", "--libs"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            ).returncode
            == 0
        )
    if shutil.which("pkg-config") is not None:
        return (
            subprocess.run(
                ["pkg-config", "--exists", "gsl"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            ).returncode
            == 0
        )
    return False


def _write_synthetic_tp_binary(
    path: Path,
    *,
    nA: int = 4,
    nB: int = 4,
    nphi: int = 4,
    physics: dict[str, float] | None = None,
) -> Path:
    phys = {
        "bare_mass_0": 0.5,
        "bare_mass_1": 0.5,
        "zPunc": 2.5,
        "P0_x": 0.0,
        "P0_y": 0.0,
        "P0_z": 0.0,
        "P1_x": 0.0,
        "P1_y": 0.0,
        "P1_z": 0.0,
        "S0_x": 0.0,
        "S0_y": 0.0,
        "S0_z": 0.2,
        "S1_x": 0.0,
        "S1_y": 0.0,
        "S1_z": -0.15,
    }
    if physics is not None:
        phys.update(physics)
    total = nA * nB * nphi
    header_bytes = TP_BINARY_HEADER.pack(
        TP_BINARY_MAGIC,
        1,
        nA,
        nB,
        nphi,
        total,
        phys["bare_mass_0"],
        phys["bare_mass_1"],
        phys["zPunc"],
        phys["P0_x"],
        phys["P0_y"],
        phys["P0_z"],
        phys["P1_x"],
        phys["P1_y"],
        phys["P1_z"],
        phys["S0_x"],
        phys["S0_y"],
        phys["S0_z"],
        phys["S1_x"],
        phys["S1_y"],
        phys["S1_z"],
        1.0e-14,
        1.0e-15,
        2.0e-16,
        0.525,
        0.525,
        1.0,
    )
    coeffs = np.zeros(total, dtype=np.float64)
    path.write_bytes(header_bytes + coeffs.tobytes())
    return path


def test_checked_in_twopunctures_sources_match_vendored_nrpy(tmp_path: Path) -> None:
    assert verify_twopunctures_sources(TWOPUNCTURES_ROOT) == []
    generated = generate_twopunctures_sources(tmp_path)
    assert len(generated) == 10
    for path in generated:
        rel = path.relative_to(tmp_path)
        checked_in = TWOPUNCTURES_ROOT / rel
        assert checked_in.is_file(), f"missing checked-in file {rel}"
        assert checked_in.read_bytes() == path.read_bytes()


def test_tp_binary_and_reference_metadata_authentication(tmp_path: Path) -> None:
    binary = _write_synthetic_tp_binary(tmp_path / "tp_sol.bin")
    header = load_tp_binary_header(binary)
    assert (header.npoints_A, header.npoints_B, header.npoints_phi) == (4, 4, 4)
    assert header.physics["zPunc"] == 2.5
    assert header.physics["S0_z"] == 0.2
    assert header.physics["S1_z"] == -0.15

    ref_path = default_tp_reference_config(binary)
    written = write_tp_reference_metadata(binary, ref_path)
    loaded = load_tp_reference_metadata(ref_path, binary)
    assert loaded == written
    assert_same_tp_physics(loaded, header.physics)

    # Reject physics mismatch
    wrong_physics = dict(header.physics)
    wrong_physics["S0_z"] = 0.25
    with pytest.raises(ValueError, match="physics.S0_z"):
        assert_same_tp_physics(loaded, wrong_physics)

    # Reject non-adjacent reference TOML
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    moved_ref = other_dir / ref_path.name
    moved_ref.write_text(ref_path.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError, match="beside"):
        load_tp_reference_metadata(moved_ref, binary)

    # Reject binary SHA-256 tamper
    raw = bytearray(binary.read_bytes())
    raw[-1] ^= 0xFF
    binary.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_tp_reference_metadata(ref_path, binary)


@pytest.mark.slow
def test_target_adm_mass_mode_and_pn_provenance(tmp_path, monkeypatch):
    from pinndorama._paths import solver_config_dir
    from pinndorama.reproducibility import pn_reference
    from pinndorama.solvers.punctures_3d import pn_inputs, pn_model

    if not _gsl_and_cc_available():
        pytest.skip("C compiler, make, or GSL headers are unavailable")
    build = tmp_path / "tp"
    shutil.copytree(TWOPUNCTURES_ROOT, build, ignore=shutil.ignore_patterns("*.o", "tp_reader", "tp_solver"))
    subprocess.run(["make", "-j4", "tp_solver"], cwd=build, check=True)
    binary = tmp_path / "zero.bin"
    cmd = [str(build / "tp_solver"), "--output", str(binary), "--target-adm-0", ".55",
           "--target-adm-1", ".45", "--zPunc", "5", "--npoints-A", "8", "--npoints-B", "8",
           "--npoints-phi", "6", "--adm-tol", "1e-13", "--quiet"]
    try:
        subprocess.run(cmd, check=True)
        header = load_tp_binary_header(binary)
        m0, m1 = (header.physics[k] for k in ("bare_mass_0", "bare_mass_1"))
        assert header.residual_inf == 0.
        np.testing.assert_allclose([m0 + m0*m1/20, m1 + m0*m1/20], [.55, .45], atol=2e-15, rtol=0)
        assert subprocess.run([*cmd, "--bare-mass-0", ".5"]).returncode != 0
        assert subprocess.run([*cmd, "--P0-x", ".08", "--adm-maxit", "1"]).returncode != 0
        assert load_tp_binary_header(binary).residual_inf == 0.  # no overwrite after failure

        cfg = pn_model.load_config(solver_config_dir("punctures_3d") / "G13_pn_target.toml")
        case = pn_inputs.PNCase(cfg.center, .0953259307527857, .0009939366792188174)
        sources = {"runner.py": "f" * 64}
        meta = dict(nrpypn_revision=cfg.nrpypn_revision, nrpypn_sources=sources,
                    nrpypn_source_sha256=pn_inputs._digest(sources))
        monkeypatch.setattr(pn_inputs, "_evaluator", lambda *a: (lambda _v: case, meta))
        table = tmp_path / "pn.json"
        pn_inputs.prepare_table([case.inputs], tmp_path, table)
        spectral = tmp_path / "orbit.bin"
        sidecar = tmp_path / "orbit.tp_reference.toml"
        tp, record = pn_reference.generate(cfg, pn_table=table, case_index=0, tp_solver=build/"tp_solver",
                                          output=spectral, reference_output=sidecar, npoints=(8, 8, 6),
                                          newton_tol=2e-10, adm_tol=2e-10, quiet=True)
        report = spectral.with_suffix(".pn_target.json")
        loaded = load_tp_reference_metadata(sidecar, spectral)
        assert loaded.binary_sha256 == tp.binary_sha256
        assert pn_reference.authenticate_target(loaded, case, pn_table=table, report=report,
                                               expected_revision=cfg.nrpypn_revision) == record
        # Resolve the identical binary from scratch through the original fixed-bare path.
        fixed = tmp_path / "fixed.bin"
        fixed_cmd = [str(build / "tp_solver"), "--output", str(fixed), "--bare-mass-0", repr(record["bare_masses"][0]),
                     "--bare-mass-1", repr(record["bare_masses"][1]), "--zPunc", repr(case.inputs[1]/2),
                     "--npoints-A", "8", "--npoints-B", "8", "--npoints-phi", "6", "--newton-tol", "2e-10", "--quiet"]
        params = case.source_parameters(record["bare_masses"])
        for vector in ("P0", "P1", "S0", "S1"):
            for axis in "xyz":
                fixed_cmd += [f"--{vector}-{axis}", repr(params[f"{vector}_{axis}"])]
        subprocess.run(fixed_cmd, check=True)
        from pinndorama.solvers.punctures_3d_multipatch.relative_l2_twopunctures import evaluate_tpspec01_cancellation_free
        points = np.array([[0., 0., 5.], [0., 0., -5.], [.2, .4, 3.9], [1.7, -.1, -.3], [-4., 8., 13.]])
        u_fixed = evaluate_tpspec01_cancellation_free(fixed, points)
        u_target = evaluate_tpspec01_cancellation_free(spectral, points)
        np.testing.assert_allclose(u_fixed, u_target, rtol=5e-9, atol=2e-10)
        assert subprocess.run([*cmd, "--adm-anderson", "--adm-secant"]).returncode != 0
        for flag in ("adm_anderson", "adm_secant"):
            accelerated = tmp_path / f"{flag}.bin"
            _, fast = pn_reference.generate(cfg, pn_table=table, case_index=0, tp_solver=build/"tp_solver",
                                            output=accelerated, reference_output=accelerated.with_suffix(".toml"),
                                            npoints=(8, 8, 6), newton_tol=2e-10, adm_tol=2e-10,
                                            quiet=True, **{flag: True})
            assert "--" + flag.replace("_", "-") in fast["command"]
            np.testing.assert_allclose(fast["bare_masses"], record["bare_masses"], atol=5e-10, rtol=0.)
            np.testing.assert_allclose(evaluate_tpspec01_cancellation_free(accelerated, points), u_target,
                                       rtol=5e-9, atol=3e-10)
        transfer_check = tmp_path / "check_transfer"
        subprocess.run([shutil.which("cc") or "gcc", "-I", str(build), str(Path(__file__).with_name("twopunctures_refinement_check.c")),
                        str(build/"TP_refine.o"), str(build/"TwoPunctures/TP_utilities.o"), "-lm",
                        "-o", str(transfer_check)], check=True)
        subprocess.run([str(transfer_check)], check=True)
        init = dict(initial_tp_binary=spectral, initial_tp_reference=sidecar)
        fields, masses = [], []
        for mode in ("cold", "continued"):
            path = tmp_path / f"fine_{mode}.bin"
            _, info = pn_reference.generate(cfg, pn_table=table, case_index=0, tp_solver=build/"tp_solver",
                                            output=path, reference_output=path.with_suffix(".toml"),
                                            npoints=(10, 12, 8), newton_tol=2e-10, adm_tol=2e-10, quiet=True,
                                            **(init if mode == "continued" else {}))
            masses.append(info["bare_masses"])
            fields.append(evaluate_tpspec01_cancellation_free(path, points))
        assert info["tp_continuation"]["tp_binary_sha256"] == tp.binary_sha256
        np.testing.assert_allclose(fields[0], fields[1], atol=4e-10, rtol=5e-9)
        np.testing.assert_allclose(masses[0], masses[1], atol=5e-10, rtol=0.)
        assert subprocess.run([*cmd, "--initial-tp-binary", str(spectral)]).returncode != 0
        hdr = load_tp_binary_header(fixed)
        np.testing.assert_allclose((hdr.mp_adm, hdr.mm_adm), case.targets, rtol=0., atol=1e-9)
        record["target_adm_masses"][0] += 1e-4
        report.write_text(json.dumps(record))
        with pytest.raises(ValueError, match="inconsistent"):
            pn_reference.authenticate_target(loaded, case, pn_table=table, report=report,
                                             expected_revision=cfg.nrpypn_revision)
    finally:
        subprocess.run(["make", "clean"], cwd=build, check=True)


@pytest.mark.slow
def test_twopunctures_build_brill_lindquist_3d_pde_and_cli(tmp_path: Path) -> None:
    if not _gsl_and_cc_available():
        pytest.skip("C compiler, make, or GSL headers are unavailable")

    solver_bin = TWOPUNCTURES_ROOT / "tp_solver"
    reader_bin = TWOPUNCTURES_ROOT / "tp_reader"
    try:
        subprocess.run(["make", "-j4"], cwd=TWOPUNCTURES_ROOT, check=True)

        # 1. --help and CLI input validation
        solver_help = subprocess.run(
            [str(solver_bin), "--help"],
            text=True,
            capture_output=True,
            check=True,
        )
        assert "--bare-mass-0" in solver_help.stdout
        assert "--zPunc" in solver_help.stdout

        reader_help = subprocess.run(
            [str(reader_bin), "--help"],
            text=True,
            capture_output=True,
            check=True,
        )
        assert "--binary FILE --coords FILE --output FILE" in reader_help.stdout

        bad_phi = subprocess.run(
            [
                str(solver_bin),
                "--output",
                str(tmp_path / "bad.bin"),
                "--bare-mass-0",
                "0.5",
                "--bare-mass-1",
                "0.5",
                "--zPunc",
                "2.5",
                "--npoints-phi",
                "5",
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        assert bad_phi.returncode != 0

        # 2. Exact Brill-Lindquist test (P = S = 0, unequal bare masses)
        bl_bin = tmp_path / "brill_lindquist.bin"
        m0, m1, b = 0.6, 0.4, 2.0
        subprocess.run(
            [
                str(solver_bin),
                "--output",
                str(bl_bin),
                "--bare-mass-0",
                str(m0),
                "--bare-mass-1",
                str(m1),
                "--zPunc",
                str(b),
                "--npoints-A",
                "16",
                "--npoints-B",
                "16",
                "--npoints-phi",
                "4",
                "--newton-tol",
                "1e-14",
                "--quiet",
            ],
            check=True,
        )
        bl_header = load_tp_binary_header(bl_bin)
        assert bl_header.residual_inf == 0.0
        assert bl_header.mp_adm == pytest.approx(m0 + m0 * m1 / (4.0 * b), rel=1.0e-14)
        assert bl_header.mm_adm == pytest.approx(m1 + m0 * m1 / (4.0 * b), rel=1.0e-14)
        assert bl_header.adm_mass == pytest.approx(m0 + m1, rel=1.0e-14)
        bl_coords = np.array(
            [[0.3, -0.5, 1.1], [0.0, 0.0, 0.0], [2.4, 1.7, -3.2]], dtype=np.float64
        )
        bl_u = interpolate_twopunctures(
            reader_bin, bl_bin, bl_coords, temporary_parent=tmp_path
        )
        assert np.max(np.abs(bl_u)) < 1.0e-15

        # 3. Full 3D SO(3) non-axisymmetric unequal-mass boosted tilted-spin
        #    Hamiltonian constraint equivalence test against Pinndorama's NRPy source
        phys_3d = {
            "bare_mass_0": 0.55,
            "bare_mass_1": 0.42,
            "zPunc": 2.2,
            "P0_x": 0.05,
            "P0_y": -0.08,
            "P0_z": 0.03,
            "P1_x": -0.04,
            "P1_y": 0.07,
            "P1_z": -0.02,
            "S0_x": 0.11,
            "S0_y": -0.09,
            "S0_z": 0.14,
            "S1_x": -0.07,
            "S1_y": 0.12,
            "S1_z": -0.10,
        }
        tp3d_bin = tmp_path / "tp_3d_skew.bin"
        subprocess.run(
            [
                str(solver_bin),
                "--output",
                str(tp3d_bin),
                "--bare-mass-0",
                str(phys_3d["bare_mass_0"]),
                "--bare-mass-1",
                str(phys_3d["bare_mass_1"]),
                "--zPunc",
                str(phys_3d["zPunc"]),
                "--P0-x",
                str(phys_3d["P0_x"]),
                "--P0-y",
                str(phys_3d["P0_y"]),
                "--P0-z",
                str(phys_3d["P0_z"]),
                "--P1-x",
                str(phys_3d["P1_x"]),
                "--P1-y",
                str(phys_3d["P1_y"]),
                "--P1-z",
                str(phys_3d["P1_z"]),
                "--S0-x",
                str(phys_3d["S0_x"]),
                "--S0-y",
                str(phys_3d["S0_y"]),
                "--S0-z",
                str(phys_3d["S0_z"]),
                "--S1-x",
                str(phys_3d["S1_x"]),
                "--S1-y",
                str(phys_3d["S1_y"]),
                "--S1-z",
                str(phys_3d["S1_z"]),
                "--npoints-A",
                "28",
                "--npoints-B",
                "28",
                "--npoints-phi",
                "16",
                "--newton-tol",
                "1e-12",
                "--newton-maxit",
                "15",
                "--quiet",
            ],
            check=True,
        )
        tp3d_header = load_tp_binary_header(tp3d_bin)
        assert tp3d_header.residual_inf <= 1.0e-12

        # Choose off-axis 3D SinhSymTP points in both hemispheres & quadrants
        amax, bscale, sinhwaa = 1.0e6, phys_3d["zPunc"], 0.07
        native_pts = np.array(
            [
                [0.14, 0.72, 0.45],
                [0.15, 2.25, -1.30],
                [0.17, 1.35, 2.35],
                [0.16, 0.95, -2.10],
            ],
            dtype=np.float64,
        )
        cx, cy, cz = sinhsymtp_to_cartesian(
            native_pts[:, 0],
            native_pts[:, 1],
            native_pts[:, 2],
            amax=amax,
            bscale=bscale,
            sinhwaa=sinhwaa,
        )
        centers = np.column_stack((cx, cy, cz))
        h = 2.0e-3
        offsets = np.array(
            [
                [0.0, 0.0, 0.0],
                [+h, 0.0, 0.0],
                [-h, 0.0, 0.0],
                [+2 * h, 0.0, 0.0],
                [-2 * h, 0.0, 0.0],
                [0.0, +h, 0.0],
                [0.0, -h, 0.0],
                [0.0, +2 * h, 0.0],
                [0.0, -2 * h, 0.0],
                [0.0, 0.0, +h],
                [0.0, 0.0, -h],
                [0.0, 0.0, +2 * h],
                [0.0, 0.0, -2 * h],
            ],
            dtype=np.float64,
        )
        stencil_coords = (centers[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
        u_vals = interpolate_twopunctures(
            reader_bin, tp3d_bin, stencil_coords, temporary_parent=tmp_path
        ).reshape(centers.shape[0], offsets.shape[0])

        u0 = u_vals[:, 0]
        lap_x = (
            -u_vals[:, 3]
            + 16.0 * u_vals[:, 1]
            - 30.0 * u0
            + 16.0 * u_vals[:, 2]
            - u_vals[:, 4]
        ) / (12.0 * h * h)
        lap_y = (
            -u_vals[:, 7]
            + 16.0 * u_vals[:, 5]
            - 30.0 * u0
            + 16.0 * u_vals[:, 6]
            - u_vals[:, 8]
        ) / (12.0 * h * h)
        lap_z = (
            -u_vals[:, 11]
            + 16.0 * u_vals[:, 9]
            - 30.0 * u0
            + 16.0 * u_vals[:, 10]
            - u_vals[:, 12]
        ) / (12.0 * h * h)
        laplacian_u = lap_x + lap_y + lap_z

        import jax
        import jax.numpy as jnp

        jax.config.update("jax_enable_x64", True)
        p3d_geom = p3d_config.Geometry(AMAX=amax, bScale=bscale, SINHWAA=sinhwaa)
        p3d_phys = p3d_config.Physics(
            model=p3d_config.PHYSICS_MODEL,
            residual=p3d_config.RESIDUAL_FORM,
            theta_axis_regularity_weight=1.0,
            phi_periodicity_weight=1.0,
            outer_robin_weight=1.0,
            outer_robin_scale="one_plus_r",
            **phys_3d,
        )
        psi_bg, add_auu = p3d_expr.source_terms_jax(
            jnp.asarray(native_pts[:, 0], dtype=jnp.float64),
            jnp.asarray(native_pts[:, 1], dtype=jnp.float64),
            jnp.asarray(native_pts[:, 2], dtype=jnp.float64),
            p3d_geom,
            p3d_phys,
        )
        source_term = 0.125 * np.asarray(add_auu) * np.power(
            np.asarray(psi_bg) + u0, -7
        )
        pde_residual = laplacian_u + source_term
        assert np.min(np.abs(source_term)) > 1.0e-6
        assert np.max(np.abs(pde_residual)) < 5.0e-9
        assert np.max(np.abs(pde_residual / source_term)) < 5.0e-4

        # Negative control: flipping a spin sign and swapping bare masses must
        # break PDE agreement by orders of magnitude (> 1e-5 vs < 1e-9).
        wrong_phys = dict(phys_3d)
        wrong_phys["S0_x"] = -phys_3d["S0_x"]
        wrong_phys["bare_mass_0"] = phys_3d["bare_mass_1"]
        wrong_phys["bare_mass_1"] = phys_3d["bare_mass_0"]
        wrong_p3d_phys = p3d_config.Physics(
            model=p3d_config.PHYSICS_MODEL,
            residual=p3d_config.RESIDUAL_FORM,
            theta_axis_regularity_weight=1.0,
            phi_periodicity_weight=1.0,
            outer_robin_weight=1.0,
            outer_robin_scale="one_plus_r",
            **wrong_phys,
        )
        wrong_psi_bg, wrong_add_auu = p3d_expr.source_terms_jax(
            jnp.asarray(native_pts[:, 0], dtype=jnp.float64),
            jnp.asarray(native_pts[:, 1], dtype=jnp.float64),
            jnp.asarray(native_pts[:, 2], dtype=jnp.float64),
            p3d_geom,
            wrong_p3d_phys,
        )
        wrong_source_term = 0.125 * np.asarray(wrong_add_auu) * np.power(
            np.asarray(wrong_psi_bg) + u0, -7
        )
        assert np.max(np.abs(laplacian_u + wrong_source_term)) > 1.0e-5

        # 4. End-to-end Python CLI workflow: twopunctures, evaluate,
        #    compare_twopunctures, and relative_l2_twopunctures
        tiny_config = tmp_path / "tiny_2d.toml"
        tiny_config.write_text(
            """
schema_version = 3
name = "Tiny 2D TwoPunctures integration smoke"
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
n_core = 8
n_outer = 6
m_full = 6
m_max = 6
omega = 16.0
core_max = 0.16
Nxx0 = 40
Nxx1 = 24
optimizer = "varpro"
steps = 6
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
Nxx0 = 40
Nxx1 = 24
spectrum_Nxx0 = 40
spectrum_Nxx1 = 24
xx0_min = 0.0
xx0_max = 1.0
xx1_min = 0.0
xx1_max = 3.141592653589793
xx1_parity_delta_max = 0.1

[training]
seed = 503
anti_alias_guard = false
lm_init_damping = 1.0e-2
ssbroyden_rtol = 1.0e-12
ssbroyden_atol = 1.0e-12
log_every = 10
save_stage_checkpoints = false
""".strip()
            + "\n",
            encoding="utf-8",
        )
        run_dir = tmp_path / "pinn_run"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pinndorama.solvers.punctures_2d.train",
                "--config",
                str(tiny_config),
                "--output-dir",
                str(run_dir),
            ],
            cwd=REPO_ROOT,
            check=True,
        )

        tp_coarse = tmp_path / "tp_24x24x4.bin"
        tp_fine = tmp_path / "tp_32x32x4.bin"
        for out_bin, npts in ((tp_coarse, 24), (tp_fine, 32)):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pinndorama.reproducibility.twopunctures",
                    "--solver-config",
                    str(tiny_config),
                    "--output",
                    str(out_bin),
                    "--npoints-A",
                    str(npts),
                    "--npoints-B",
                    str(npts),
                    "--npoints-phi",
                    "4",
                    "--newton-tol",
                    "1e-13",
                    "--tp-solver",
                    str(solver_bin),
                    "--quiet",
                ],
                cwd=REPO_ROOT,
                check=True,
            )

        # Evaluate checkpoint + compare_twopunctures
        xx0_line = cell_centers(0.0, 1.0, 12)
        xx1_line = cell_centers(0.0, np.pi, 10)
        xx0_g, xx1_g = np.meshgrid(xx0_line, xx1_line, indexing="ij")
        xx0_flat = xx0_g.reshape(-1)
        xx1_flat = xx1_g.reshape(-1)
        native_file = tmp_path / "native.txt"
        cart_file = tmp_path / "cart.txt"
        weights_file = tmp_path / "weights.txt"
        nn_vals_file = tmp_path / "nn_vals.txt"
        cmp_json = tmp_path / "cmp.json"
        np.savetxt(native_file, np.column_stack((xx0_flat, xx1_flat)), fmt="%.17e")
        gx, gy, gz = sinhsymtp_to_cartesian(
            xx0_flat,
            xx1_flat,
            np.zeros_like(xx0_flat),
            amax=1.0e6,
            bscale=2.5,
            sinhwaa=0.07,
        )
        np.savetxt(cart_file, np.column_stack((gx, gy, gz)), fmt="%.17e")
        w = sinhsymtp_volume_element(
            xx0_flat, xx1_flat, amax=1.0e6, bscale=2.5, sinhwaa=0.07
        ) * (1.0 / 12.0) * (np.pi / 10.0)
        np.savetxt(weights_file, w, fmt="%.17e")

        subprocess.run(
            [
                sys.executable,
                "-m",
                "pinndorama.reproducibility.evaluate",
                "punctures-2d",
                "--config",
                str(tiny_config),
                "--checkpoint",
                str(run_dir / "checkpoint_final.npz"),
                "--coords",
                str(native_file),
                "--output",
                str(nn_vals_file),
            ],
            cwd=REPO_ROOT,
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pinndorama.reproducibility.compare_twopunctures",
                "--tp-binary",
                str(tp_fine),
                "--solver-config",
                str(tiny_config),
                "--coords",
                str(cart_file),
                "--nn-values",
                str(nn_vals_file),
                "--volume-weights",
                str(weights_file),
                "--reader",
                str(reader_bin),
                "--output",
                str(cmp_json),
            ],
            cwd=REPO_ROOT,
            check=True,
        )
        report = json.loads(cmp_json.read_text(encoding="utf-8"))
        assert report["reference_type"] == "twopunctures"
        assert report["metric"] == "volume_weighted_relative_l2"
        assert report["sample_count"] == xx0_flat.size
        assert np.isfinite(report["value"]) and 0.0 < report["value"] < 0.5

        # Batched relative_l2_twopunctures comparing both TP binary and PINN checkpoint
        out_tsv = tmp_path / "batched.tsv"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pinndorama.solvers.punctures_2d.relative_l2_twopunctures",
                "--config",
                str(tiny_config),
                "--tp-binary",
                str(tp_fine),
                "--tp-reader",
                str(reader_bin),
                "--other-tp-binary",
                str(tp_coarse),
                "--Nxx0",
                "40",
                "--Nxx1",
                "40",
                "--radius",
                "7.5",
                "--output",
                str(out_tsv),
                str(run_dir / "checkpoint_final.npz"),
            ],
            cwd=REPO_ROOT,
            check=True,
        )
        with out_tsv.open("r", encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        assert len(rows) == 2
        assert rows[0]["source_kind"] == "twopunctures_binary"
        assert float(rows[0]["relative_l2"]) < 1.0e-4
        assert rows[1]["source_kind"] == "pinn_checkpoint"
        assert 0.0 < float(rows[1]["relative_l2"]) < 0.5
    finally:
        subprocess.run(["make", "clean"], cwd=TWOPUNCTURES_ROOT, check=False)
