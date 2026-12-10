"""Check that TP field scoring and the independent flux audit use the same bare masses."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from pinndorama._paths import solver_config_dir
from pinndorama.solvers.punctures_3d import config, mass_ratio_model, mass_ratio_score
from pinndorama.solvers.punctures_3d_multipatch import jax_config


def test_flux_and_reference_use_the_requested_bare_masses():
    cfg = mass_ratio_model.load_config(solver_config_dir("punctures_3d") / "G10_mass_ratio.toml")
    region = jax_config.load(solver_config_dir("punctures_3d_multipatch") / "GWJ14_c06_profile.toml")
    original = cfg.run.physics
    q = 1.37
    m1 = (original.bare_mass_0 + original.bare_mass_1) / (1.0 + q)
    params = dict(config.source_parameter_dict(original), bare_mass_0=q * m1, bare_mass_1=m1)
    reference = SimpleNamespace(physics=params)
    case = mass_ratio_score._case_region(cfg, q, region, reference)
    assert config.source_parameter_dict(case.physics) == params
    assert case.physics.bare_mass_0 != original.bare_mass_0
    with pytest.raises(ValueError, match="bare_mass"):
        mass_ratio_score._case_region(cfg, 1.03, region, reference)
    bad = replace(region, physics=replace(region.physics, S1_y=0.0))
    with pytest.raises(ValueError, match="S1_y"):
        mass_ratio_score._case_region(cfg, q, bad, reference)
