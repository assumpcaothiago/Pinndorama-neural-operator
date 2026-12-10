import numpy as np
import pytest

from pinndorama.solvers.punctures_3d.defect_pilot_audit import localization_metrics


def test_pilot_ranking_signed_cosine_and_volume_only_control():
    volumes = np.arange(1, 21, dtype=float)
    truth = np.zeros(20)
    truth[:3] = [2, 1, 1]  # descending true energies are 4, 3, 2
    result = localization_metrics(-2 * truth, truth, volumes)
    assert result["weighted_cosine"] == pytest.approx(-1)
    assert result["weighted_l2_estimate_over_truth"] == pytest.approx(2)
    assert result["weighted_l2_mismatch_over_truth"] == pytest.approx(3)
    assert result["top_decile_true_energy_share"] == pytest.approx(7 / 9)
    assert result["top_decile_enrichment_over_random"] == pytest.approx(70 / 9)
    assert result["oracle_top_decile_true_energy_share"] == pytest.approx(7 / 9)
    assert result["volume_only_top_decile_true_energy_share"] == 0
