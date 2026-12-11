from types import SimpleNamespace

import numpy as np
import pytest

from pinndorama.solvers.punctures_3d import pn_snapshot_device as device


def test_mode_comparison_uses_checkpoint_features(monkeypatch):
    sample = dict(x=np.arange(4.), t=np.ones(4), geometry=None, n=2, weight=np.ones(2))
    monkeypatch.setattr(device.branch, "corner", lambda *_: None)
    monkeypatch.setattr(device.student, "_samples", lambda *_: sample)
    monkeypatch.setattr(device.patch, "_xyz", lambda x, *_: x)
    monkeypatch.setattr(device.patch, "chart_scales", lambda *_: None)
    monkeypatch.setattr(device.patch, "_column_kernel", lambda *_: None)

    def columns(fn, parameters, scales, points):
        return (points * parameters["c06_w"][0] + parameters["c06_b"][0])[:, None]

    monkeypatch.setattr(device.patch, "_batched_columns", columns)
    common = dict(spec=None, slopes=np.array([2.]), offsets=np.array([3.]))
    w = np.ones((1, 1, device.branch.RANK))
    control = SimpleNamespace(**common, modes=(w,))
    candidate = SimpleNamespace(**common, modes=(1.5*w,))
    checks = device.verify_modes(None, [], control, candidate)
    np.testing.assert_allclose(checks["shifted_mode_relative"], .5, atol=1.e-15)
    assert checks["focal_max_absolute"] == 4.5
    candidate.offsets = np.nextafter(candidate.offsets, np.inf)
    with pytest.raises(ValueError, match="same GWJ-065 tanh features"):
        device.verify_modes(None, [], control, candidate)
