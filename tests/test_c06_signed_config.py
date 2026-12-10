"""Signed-pilot settings are stage-specific and travel with their accepted readout."""

import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import checkpoint, config


def _configs():
    directory = solver_config_dir("punctures_3d")
    control = config.load(directory / "C06_stage6_defect_fine.toml")
    signed = config.load(directory / "C06_stage6_signed_pilot.toml")
    return control, signed


def test_only_readout_policy_changes_and_frozen_parent_can_resume():
    control, signed = _configs()
    control_stages = control.architecture.stages
    signed_stages = signed.architecture.stages
    assert control_stages[:-1] == signed_stages[:-1]
    assert signed_stages[-1] == {**control_stages[-1], "signed_pilot_weight": 1.0}
    for run in (control, signed):
        specs = [dict(spec, eps=1.0) for spec in run.architecture.stages]
        meta = checkpoint.build_multistage_metadata(
            run, stage="stage_04", step=5, parent_sha256=None, accepted_stages=specs[:5],
        )
        checkpoint.validate_resume(control, meta)
        checkpoint.validate_resume(signed, meta)
        meta = checkpoint.build_multistage_metadata(
            run, stage="stage_05", step=6, parent_sha256=None, accepted_stages=specs,
        )
        checkpoint.validate_resume(run, meta)
        with pytest.raises(ValueError, match="stage 5 does not match"):
            checkpoint.validate_resume(signed if run is control else control, meta)


@pytest.mark.parametrize("change", [
    {"signed_pilot_weight": 0}, {"signed_pilot_weight": True},
    {"signed_pilot_weight": float("nan")}, {"steps": 2}, {"feature_placement": "uniform"},
])
def test_signed_readout_requires_valid_weight_and_supported_stage(change):
    _, signed = _configs()
    spec = dict(signed.architecture.stages[-1], **change)
    # Uniform placement separately disallows the refined defect grid.
    spec.pop("placement_pilot_refinement")
    with pytest.raises(ValueError, match="signed_pilot_weight"):
        config._validate_multistage_stage(spec, 5)
