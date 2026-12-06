"""Shared helpers for the app tests (imported by name, unlike conftest)."""

import hashlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
HAVE_OUTPUTS = (REPORTS / "explainability" / "comparison" / "comparison_summary.json").exists()
needs_outputs = pytest.mark.skipif(not HAVE_OUTPUTS, reason="needs the saved Phase 1-4 outputs")

# Folders the app must never change.
PROTECTED = ("reports", "models", "data")


def fingerprint(root: Path = ROOT) -> dict[str, str]:
    """MD5 of every file under reports/, models/ and data/."""
    out = {}
    for folder in PROTECTED:
        base = root / folder
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                out[p.relative_to(root).as_posix()] = hashlib.md5(p.read_bytes()).hexdigest()
    return out


def copy_into(tmp: Path, *relpaths: str) -> Path:
    """Copy some project files into a temporary root (for CIP_ROOT) and return the root.

    Only the copies are ever changed by a test; the real files are only read.
    """
    import shutil
    for rel in relpaths:
        src, dst = ROOT / rel, tmp / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)
    return tmp


def internal_cases_file(exp: str) -> str:
    d = {"a": "experiment_a", "b": "experiment_b"}[exp]
    return f"reports/explainability/{d}/tables/local_cases.csv"


# Everything models.verify(exp) reads, for a temporary root. The internal cases file is
# kept out of the public repository, so it is included only where it exists (where it
# doesn't, the optional internal-case check reports "not run").
def verify_files(exp: str, internal: bool = True) -> tuple[str, ...]:
    d = {"a": "experiment_a", "b": "experiment_b"}[exp]
    f = {"a": "train", "b": "test"}[exp]
    files = (f"models/{d}/random_forest_tuned.joblib",
             f"reports/models/{d}/metrics.json",
             "reports/models/comparison/comparison_summary.json",
             f"reports/audit/{f}_numeric_summary.csv",
             f"reports/audit/{f}_categorical_values.csv")
    if internal and (ROOT / internal_cases_file(exp)).is_file():
        files += (internal_cases_file(exp),)
    return files
