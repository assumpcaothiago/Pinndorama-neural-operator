"""Resume the mass-scaled operator from nodal physics fits and protect weak-field anchors."""
import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import config, pn_core_train, pn_wide_fit


def test_shared_core_guard_rejects_one_bad_anchor():
    values = np.ones((28, 2, len(pn_wide_fit.FRACTIONS), 2))
    values[:, :, 1, 0] = .25
    values[4, 1, 1, 0] = 1.1
    values[:, :, 2, 0] = .6
    packed = {"head": np.zeros((1, 2)), "eps": np.array(1.)}
    for protect, expected in ((False, 1.), (True, .5)):
        result, meta = pn_wide_fit.select_fraction(packed, values, protect_anchors=protect)
        assert result["eps"] == meta["fraction"] == expected
        assert meta["case_count"] == len(values)


def test_raw_core_checkpoint_authenticates_cases_and_preserves_proposals(tmp_path):
    cfg = config.load(solver_config_dir("punctures_3d") / "G16_wide_core.toml")
    weights = np.arange(2 * cfg.core.size, dtype=np.float64).reshape(2, -1)
    path = tmp_path / "partial.npz"
    identity = pn_wide_fit.identity(cfg, "1" * 64)
    nodes = [{"norm_final": .1}, {"norm_final": .2}]
    pn_core_train._save(path, weights, nodes, identity, 3.1)
    recovered, diagnostics, seconds = pn_core_train.read_partial(cfg, path, identity)
    np.testing.assert_array_equal(recovered, weights)
    assert diagnostics == nodes and seconds == 3.1
    with pytest.raises(ValueError, match="incompatible"):
        pn_core_train.read_partial(cfg, path, {**identity, "pn_table": "2" * 64})
