import shutil
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    """Isolated copy of configs so tests never touch real data/results."""
    shutil.copytree(REPO / "tests" / "fixtures" / "configs", tmp_path / "configs")
    (tmp_path / "pyproject.toml").write_text("[project]\nname='t'\n")
    return tmp_path
