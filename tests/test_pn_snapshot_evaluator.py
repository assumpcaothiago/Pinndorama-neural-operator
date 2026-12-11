from pathlib import Path

from pinndorama.reproducibility import evaluate


def test_canonical_pod_evaluator_forwards_each_explicit_checkpoint(monkeypatch, tmp_path):
    args = ["punctures-3d", "--config", "physics.toml", "--checkpoint", "decoder.npz",
            "--coords", "points.txt", "--output", "field.txt", "--pn-inputs", "10", ".9", "-.9"]
    names = ("parent-checkpoint", "sensor-head", "chart-stage")
    result = []
    monkeypatch.setattr(evaluate.subprocess, "run", lambda command, **kwargs: result.extend(command))
    for name in names:
        args.extend(("--"+name, str(tmp_path / (name+" weights.npz"))))
    assert evaluate.main(args) == 0
    for name in names:
        assert Path(result[result.index("--"+name)+1]) == tmp_path / (name+" weights.npz")
    assert result[result.index("--pn-inputs")+1:result.index("--pn-inputs")+4] == ["10.0", "0.9", "-0.9"]
