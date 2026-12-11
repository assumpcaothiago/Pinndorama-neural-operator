import copy
from types import SimpleNamespace

import numpy as np

from pinndorama.solvers.punctures_3d import config, pn_first_band_resolution as audit


def test_shifted_equation_gate_counts_both_improvement_and_cross_case_regressions():
    settings = dict(
        inner_limit=1.0e-5,
        required_fractional_drop=0.3,
        maximum_fractional_increase=0.1,
        absolute_nonregression_allowance=2.0e-7,
    )
    ref = {"r_lt_15": 1.4e-5, "annulus_1": 3.6e-5, "core_1": 2.3e-6}
    scores = {
        k: {v: {a: ref.copy() for a in ("fit", "forward")} for v in ("control", "refined")}
        for k in ("weak77_60", "middle60", "openface8_72")
    }
    assert not audit.equation_gate(scores, settings)["passed"]
    scores["weak77_60"]["refined"]["fit"].update(r_lt_15=9.0e-6, annulus_1=2.0e-5)
    assert audit.equation_gate(scores, settings)["passed"]
    bad = copy.deepcopy(scores)
    bad["middle60"]["refined"]["forward"]["core_1"] = 3.0e-6
    assert not audit.equation_gate(bad, settings)["passed"]


def test_shifted_metric_obeys_parseval_and_normalizes_by_total_field():
    config.enable_jax_x64()
    cfg = config.Geometry(50.0, 5.0, 0.4)
    # Pick positions in both cores, both overlaps, the near exterior and the far exterior.
    x = np.array([0.0001, 0.0001, 0.0001, 0.0001, 0.4, 0.9])
    t = np.array([0.001, 3.1405, 0.8, np.pi - 0.8, 1.57, 1.57])
    from pinndorama.solvers.punctures_3d import pn_patch_student as patch

    xyz = patch._xyz(x, t, cfg)
    radius = np.linalg.norm(xyz, axis=1)
    assert max(abs(xyz[:4, 0])) < 0.01
    sample = dict(n=len(x), x=x, t=t, radius=radius, volume=np.arange(1.0, len(x) + 1))
    source = SimpleNamespace(
        m_max=1, modes=lambda x, t: np.column_stack((np.hypot(1.0, radius), np.zeros((len(x), 2))))
    )
    prior = SimpleNamespace(geometry=cfg, rings=lambda x, t, phi: np.ones((len(x), len(phi))))
    columns = np.zeros((len(x), 3, 1))
    columns[:, 0, 0] = 1.0
    columns[:, 1, 0] = 1.0
    result = audit.compare_shifted(
        sample,
        SimpleNamespace(inputs=(2.0, 10.0)),
        SimpleNamespace(R1_0=0.5, R2_0=2.0, R1_1=0.5, R2_1=2.0),
        prior,
        source,
        columns,
        {"fit": np.ones(1)},
    )
    np.testing.assert_allclose(list(result["fit"].values()), np.sqrt(0.5) / 2, rtol=1.0e-14)
