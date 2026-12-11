import numpy as np
import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import pn_model, pn_validation_panel as panel


def test_unseen_interior_and_face_stratification():
    cfg = pn_model.load_config(solver_config_dir("punctures_3d") / "G15_wide_aligned.toml")
    rows = panel.panel_inputs(cfg)
    assert rows.shape == (96, 8) and len(np.unique(rows, axis=0)) == 96
    panel._require_disjoint(rows, pn_model.training_inputs(cfg))
    with pytest.raises(ValueError, match="overlaps"):
        panel._require_disjoint(rows, rows[10:11])
    interior, lower, upper = np.split(rows, 3)
    np.testing.assert_equal(lower[:,0], 1.)
    np.testing.assert_equal(upper[:,0], 10.)
    ranks = lambda unit: np.sort(np.floor(32*unit).astype(int))
    np.testing.assert_array_equal(ranks(np.log10(interior[:,0])), np.arange(32))
    for group in (interior, lower, upper):
        for col in (4,7):
            np.testing.assert_array_equal(ranks((group[:,col]+.9)/1.8), np.arange(32))
    # Allow tiny cross-platform log-exp rounding only at the interior q values.
    rows[:32,0] = np.nextafter(rows[:32,0],np.inf)
    panel._verify_design(cfg, rows)
    rows[40,4] = np.nextafter(rows[40,4],np.inf)
    with pytest.raises(ValueError,match="prescribed"):
        panel._verify_design(cfg,rows)


def test_panel_summary_distinguishes_regular_and_conformal_positivity():
    cases = [dict(combined_over_zero=x, bare=[.8,.17], min_psi=1.01, min_u=u, max_u=.12)
             for x,u in ((.5,.02), (1.25,-2e-8))]
    stats = panel._summarize(cases)
    assert stats["residual_ratio_rms"] == pytest.approx(np.sqrt((.5**2+1.25**2)/2))
    assert stats["worse_than_zero"] == stats["cases_with_negative_regular_field"] == 1
    assert stats["all_conformal_factors_and_masses_positive"] and stats["all_mass_and_field_values_finite"]
