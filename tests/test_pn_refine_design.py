from dataclasses import replace

import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import checkpoint, pn_core_train, pn_inputs, pn_model, pn_refine_design, pn_wide_fit


def test_appended_strata_preserve_the_original_sequence():
    root = solver_config_dir("punctures_3d")
    old = pn_model.load_config(root/"G20_wide_core_relative_fourier.toml")
    cfg = pn_model.load_config(root/"G21_wide_core_parameter_refinement.toml")
    original, rows = pn_model.training_inputs(old), pn_model.training_inputs(cfg)
    np.testing.assert_array_equal(rows[:283], original)
    assert len(set(map(tuple, rows))) == len(rows) == cfg.wide.training_count == 411
    extra = rows[283:, [0, 4, 7]]
    for axis in range(3):
        free = [i for i in range(3) if i != axis]
        for side in range(2):
            start = 16*(2*axis + side)
            group = extra[start:start+16]
            np.testing.assert_array_equal(group[:,axis], cfg.wide.bounds[axis,side])
            for col in free:
                values = group[:,col]
                lo, hi = cfg.wide.bounds[col]
                if col == 0:
                    values, lo, hi = np.log(values), np.log(lo), np.log(hi)
                bins = np.floor(16*(values-lo)/(hi-lo)).astype(int)
                np.testing.assert_array_equal(np.sort(bins), np.arange(16))
    assert np.max(np.abs(extra[-32:,1:])) < .3


def test_import_only_unchanged_independent_core_rows(tmp_path, monkeypatch):
    root = solver_config_dir("punctures_3d")
    source = pn_model.load_config(root/"G20_wide_core_relative_fourier.toml")
    dest = pn_model.load_config(root/"G21_wide_core_parameter_refinement.toml")
    source = replace(source, wide=replace(source.wide, degree=2, design_count=3), table_path=tmp_path/"old.json")
    dest = replace(dest, wide=replace(dest.wide, degree=2, design_count=3), table_path=tmp_path/"new.json")
    provenance = dict(nrpypn_revision=source.nrpypn_revision, nrpypn_sources={}, nrpypn_source_sha256=pn_inputs._digest({}))
    monkeypatch.setattr(pn_inputs, "_evaluator", lambda *args: (lambda x: pn_inputs.PNCase(x,.04,.001),provenance))
    for cfg in (source, dest):
        pn_inputs.prepare_table(pn_model.training_inputs(cfg), tmp_path, cfg.table_path)
    def identity(cfg):
        return pn_wide_fit.identity(cfg, checkpoint.sha256(cfg.table_path))
    weights = np.arange(source.wide.training_count*source.core.size, dtype=np.float64).reshape(-1, source.core.size)
    old, new = tmp_path/"old.npz", tmp_path/"new.npz"
    old_sha = pn_core_train._save(old, weights, [{"row":i} for i in range(len(weights))], identity(source), 17.)
    pn_refine_design.import_core_prefix(source, dest, old, new)
    recovered, nodes, elapsed = pn_core_train.read_partial(dest, new, identity(dest))
    np.testing.assert_array_equal(recovered, weights)
    assert elapsed == 17. and nodes[-1]["inherited_cold_fit"]["proposal_sha256"] == old_sha
    with pytest.raises(ValueError, match="exact prefix"):
        pn_refine_design.import_core_prefix(source, source, old, new)
    with pytest.raises(ValueError, match="core configuration"):
        pn_refine_design.import_core_prefix(source, replace(dest, core_path=root/"GWJ044_horizon_core.toml"), old, new)
