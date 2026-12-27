"""Box 2, hourly ML: worked examples by hand, the rest on synthetic data. Spec: ML R1-R7."""

import re
import shutil
import subprocess

import pytest

from waste_heat_model.config import REPO_ROOT

# R5: no fitted state in the repo

def test_no_code_saves_a_model():
    saving = re.compile(r"pickle\.dump|joblib\.dump|skops\.io\.dump|\.save_model\(")
    offenders = [str(p.relative_to(REPO_ROOT))
                 for folder in ("src", "scripts") for p in (REPO_ROOT / folder).rglob("*.py")
                 if saving.search(p.read_text(encoding="utf-8"))]
    assert offenders == []


def test_gitignore_covers_model_files():
    ignored = (REPO_ROOT / ".gitignore").read_text().splitlines()
    assert {"*.pkl", "*.pickle", "*.joblib", "*.skops", "*.onnx", "models/"} <= set(ignored)


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_pre_commit_hook_blocks_model_files(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "fit.joblib").write_bytes(b"x")
    (tmp_path / "notes.md").write_text("ok")
    subprocess.run(["git", "add", "notes.md"], cwd=tmp_path, check=True)
    hook = ["sh", str(REPO_ROOT / ".githooks" / "pre-commit")]
    assert subprocess.run(hook, cwd=tmp_path).returncode == 0
    subprocess.run(["git", "add", "fit.joblib"], cwd=tmp_path, check=True)
    assert subprocess.run(hook, cwd=tmp_path, capture_output=True).returncode == 1
