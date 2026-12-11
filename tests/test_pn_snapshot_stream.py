"""Pin compact target ordering, source identity and restart behavior without running a binary solve."""

from types import SimpleNamespace

import numpy as np
import pytest

from pinndorama.solvers.punctures_3d import checkpoint, pn_snapshot_stream as stream


def write_row(path, inputs, i, common):
    arrays = {name: np.zeros(shape) for name, shape in stream.SHAPES.items()}
    arrays.update(inputs=inputs, energy=np.array(1.0))
    arrays["amplitudes"][:, 0] = 0.1 * i
    info = dict(
        common,
        format=stream.ROW,
        index=i,
        raw_modes_sha256="a1" * 32,
        source_verification=1e-14,
        payload_sha256=stream.payload_sha256(arrays),
    )
    checkpoint._atomic_write_npz(path, dict(arrays, metadata_json=stream.metadata(info)))


def test_saved_rows_resume_without_solves_and_collect_in_physical_order(tmp_path):
    common = dict(templates_sha256="template", extra_table_sha256="table")
    rows = [SimpleNamespace(inputs=np.arange(8, dtype=float) + i) for i in range(3)]
    for i in (1, 2, 0):
        write_row(tmp_path / f"node_{i:05d}.npz", rows[i].inputs, i, common)
    args = SimpleNamespace(start=0, stop=None, output_dir=tmp_path)
    stream.generation(args, None, None, rows, None, None, None, common)
    stream.collect(args, rows, common)
    with np.load(tmp_path / "collected.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["indices"], [0, 1, 2])
        np.testing.assert_array_equal(f["inputs"], [r.inputs for r in rows])
        np.testing.assert_array_equal(f["amplitudes"][:, 4, 0], [0.0, 0.1, 0.2])
        assert np.all(f["raw_sha256"] == 0xA1)
        assert len(stream.read_metadata(f)["row_sha256"]) == 3
    with pytest.raises(ValueError, match="incompatible compact"):
        stream.check_row(tmp_path / "node_00000.npz", dict(common, templates_sha256="different"), 0, rows[0])
    with pytest.raises(ValueError, match="projection or binary ordering"):
        stream.check_row(tmp_path / "node_00000.npz", common, 0, rows[2])
    path = tmp_path / "node_00000.npz"
    with np.load(path, allow_pickle=False) as f:
        altered = {k: f[k] for k in f.files}
    altered["sensors"][1] += 1.0
    checkpoint._atomic_write_npz(path, altered)
    with pytest.raises(ValueError, match="projection or binary ordering"):
        stream.generation(args, None, None, rows, None, None, None, common)
