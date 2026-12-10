"""Check C06 regional Fourier energies and the authenticated angular-audit CLI."""

import json

import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.reproducibility.twopunctures import (
    TP_BINARY_HEADER, TP_BINARY_MAGIC, write_tp_reference_metadata,
)
from pinndorama.solvers.punctures_3d_multipatch import (
    config, jax_angular_audit, jax_checkpoint, jax_config, jax_model,
    relative_l2_twopunctures as comparison,
)


PILOT = solver_config_dir("punctures_3d_multipatch") / "GWJ01.toml"


@pytest.mark.parametrize("n_phi", [8, 9])
def test_regional_energy_and_nyquist_normalization(n_phi):
    run = jax_config.load(PILOT)
    b = run.physics.zPunc
    grid = comparison.build_c06_evaluation_grid_3d(24, 30, n_phi, z_punc=b, radius_limit=15)
    phi = grid.phi_1d
    modes = (1 + 2 * np.cos(phi) + np.sqrt(2) * np.sin(2 * phi) + 0.5 * np.cos(3 * phi)
             + 0.75 * np.cos(4 * (phi - phi[0])))
    amplitude = 1 + 0.03 * grid.z_2d
    ref = np.ones(len(grid.cartesian))
    prediction = ref + (amplitude[:, None] * modes).ravel()
    result = jax_angular_audit.azimuthal_error_metrics(prediction, ref, grid, run.geometry, b)
    direct = comparison.regional_error_metrics(prediction, ref, grid, run.geometry, b)
    ring_weights = grid.weights.reshape(-1, n_phi).sum(axis=1)
    expected_powers = [1, 2, 1, 0.125 + 0.75**2 * (1 if n_phi == 8 else 0.5)]
    for region, mask in comparison.regional_meridian_masks(grid, run.geometry, b).items():
        metrics = result[region]
        assert metrics["sample_count"] == direct[region]["count"] > 0
        np.testing.assert_allclose(metrics["relative_l2"], direct[region]["rel_l2"])
        scaled = np.average(amplitude[mask] ** 2, weights=ring_weights[mask])
        powers = list(metrics["relative_l2_squared_by_mode"].values())
        np.testing.assert_allclose(powers, np.array(expected_powers) * scaled, rtol=1e-13)
        np.testing.assert_allclose(sum(powers), direct[region]["rel_l2"] ** 2, rtol=1e-13)


def test_cli_authenticates_reference_and_records_relative_error(tmp_path, capsys):
    run = jax_config.load(PILOT)
    spec = run.stages[0]
    stage = jax_model.init_stage(1, spec.width, spec.rank, depth=spec.depth, zero_readout=True)
    ckpt_path = tmp_path / "zero.npz"
    digest = jax_checkpoint.save(run, [stage], ckpt_path, None, [])
    binary = tmp_path / "fixture.bin"
    sidecar = tmp_path / "fixture.tp_reference.toml"
    output = tmp_path / "audit.json"
    physics = config.source_parameter_dict(run.physics)
    def write_reference():
        header = TP_BINARY_HEADER.pack(
            TP_BINARY_MAGIC, 1, 4, 4, 4, 64, *physics.values(), 1e-12, 1e-13, 1e-14, 0.5, 0.5, 1.0
        )
        coeff = np.zeros(64, dtype=np.float64)
        coeff[0] = 1.0
        binary.write_bytes(header + coeff.tobytes())
        return write_tp_reference_metadata(binary, sidecar)

    tp = write_reference()
    args = ["--config", str(PILOT), "--checkpoint", str(ckpt_path), "--tp-binary", str(binary),
            "--tp-reference-config", str(sidecar), "--output", str(output),
            "--Nxx0", "16", "--Nxx1", "16", "--Nxx2", "8"]
    assert jax_angular_audit.main(args) == 0
    report = json.loads(output.read_text())
    assert report["checkpoint_sha256"] == digest and report["tp_binary_sha256"] == tp.binary_sha256
    assert report["regions"]["all"]["relative_l2"] == 1
    np.testing.assert_allclose(report["regions"]["all"]["relative_l2_squared_by_mode"]["m0"], 1)

    binary.write_bytes(binary.read_bytes() + b"x")
    with pytest.raises(SystemExit):
        jax_angular_audit.main(args)
    assert "SHA-256 mismatch" in capsys.readouterr().err

    physics["zPunc"] += 1
    write_reference()
    with pytest.raises(SystemExit):
        jax_angular_audit.main(args)
    assert "physics.zPunc differs" in capsys.readouterr().err
