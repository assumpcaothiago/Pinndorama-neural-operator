from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import pytest

from pinndorama._paths import NRPYELLIPTIC_ROOT

SOLVER_DIRS = (
    NRPYELLIPTIC_ROOT / "nrpyelliptic_conformally_flat_symmetricID",
    NRPYELLIPTIC_ROOT / "nrpyelliptic_conformally_flat_3D",
)


@pytest.mark.slow
@pytest.mark.parametrize("solver_dir", SOLVER_DIRS, ids=("2d", "3d"))
def test_standard_nrpy_solver_builds(solver_dir: Path, tmp_path: Path) -> None:
    if shutil.which("make") is None or shutil.which("cc") is None:
        pytest.skip("C build tools are unavailable")
    build = shutil.copytree(solver_dir, tmp_path / "build",
                            ignore=shutil.ignore_patterns("*.o", "nrpyelliptic_conformally_flat"))
    subprocess.run(["make", "-j2"], cwd=build, check=True)
    result = subprocess.run(
        [str(build / "nrpyelliptic_conformally_flat"), "--help"],
        cwd=build,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0
    assert "Usage option" in result.stderr
