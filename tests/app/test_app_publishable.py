"""Option E (decision D3): what a fresh clone gets, and that it is enough.

"Publishable" means the files Git would include: tracked files plus untracked files that
`.gitignore` doesn't exclude. The two final models must be among them; the internal
cases, row-level samples, waterfalls, raw data and the baseline models must not.
The last test copies exactly the publishable files to a temporary folder (no private
file, no raw data) and checks that both models pass checks 1 to 10 there and give the
same outputs as here.
"""

import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from app.core import inputs, models
from app_helpers import ROOT, needs_outputs
from churn.model_training import churn_proba

pytestmark = needs_outputs

MODELS = ["models/experiment_a/random_forest_tuned.joblib",
          "models/experiment_b/random_forest_tuned.joblib"]
# Paths that must never be published (examples of each excluded kind).
PRIVATE = [
    "reports/explainability/experiment_a/tables/local_cases.csv",
    "reports/explainability/experiment_b/tables/local_contributions.csv",
    "reports/explainability/experiment_a/tables/threshold_crossing_cases.csv",
    "reports/explainability/experiment_b/figures/threshold_crossing_cases.png",
    "reports/explainability/experiment_a/figures/threshold_crossing_error_cases.png",
    "reports/explainability/experiment_a/figures/waterfall_FN-1.png",
    "reports/explainability/experiment_b/tables/shap_values_sample.csv",
    "models/experiment_a/dummy_majority.joblib",
    "models/experiment_b/logistic_regression.joblib",
    "data/raw/customer_churn_dataset-training-master.csv",
]
PRIVATE_MARKS = ("local_cases", "local_contributions", "threshold_crossing_cases",
                 "threshold_crossing_error_cases", "waterfall_", "_sample.csv")


def _git(*args: str, ok=(0,)) -> str:
    """Run git in the project. `git check-ignore` exits 1 when nothing is ignored."""
    done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    if done.returncode not in ok:
        raise subprocess.CalledProcessError(done.returncode, done.args, done.stdout,
                                            done.stderr)
    return done.stdout


def _has_git() -> bool:
    try:
        return _git("rev-parse", "--is-inside-work-tree").strip() == "true"
    except (OSError, subprocess.CalledProcessError):
        return False


needs_git = pytest.mark.skipif(not _has_git(), reason="needs a Git checkout of the project")


@pytest.fixture(scope="module")
def publishable() -> list[str]:
    out = _git("ls-files", "--cached", "--others", "--exclude-standard", "-z")
    return sorted(p for p in out.split("\0") if p and (ROOT / p).is_file())


@needs_git
def test_both_models_are_published_and_nothing_private_is(publishable):
    assert set(MODELS) <= set(publishable)
    assert [p for p in publishable if p.endswith((".joblib", ".pkl"))] == MODELS
    for p in publishable:
        assert not any(m in p for m in PRIVATE_MARKS), p
        assert not p.startswith("data/raw/") or p.endswith((".gitkeep", "README.md")), p


@needs_git
def test_private_paths_stay_ignored():
    found = _git("check-ignore", "--no-index", *PRIVATE).split()
    assert sorted(found) == sorted(PRIVATE)
    assert not _git("check-ignore", "--no-index", *MODELS, ok=(1,)).strip()
    local = [p.relative_to(ROOT).as_posix()
             for p in (ROOT / "reports/explainability").rglob("*")
             if p.is_file() and any(m in p.name for m in PRIVATE_MARKS)]
    if local:                                     # only on the machine that has them
        assert sorted(_git("check-ignore", "--no-index", *local).split()) == sorted(local)


@needs_git
def test_models_are_stored_as_binary():
    """No line-ending conversion: the fingerprint is checked on the exact bytes."""
    for m in MODELS:
        attrs = _git("check-attr", "text", "diff", "--", m)
        assert f"{m}: text: unset" in attrs and f"{m}: diff: unset" in attrs


@needs_git
def test_a_copy_of_the_publishable_files_runs_both_models(tmp_path, monkeypatch,
                                                         publishable):
    root = tmp_path / "clone"
    for rel in publishable:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, root / rel)
    assert not (root / "data/raw/customer_churn_dataset-training-master.csv").exists()
    assert not list(root.rglob("local_cases.csv"))
    here = {exp: models.load_verified(exp) for exp in "ab"}
    monkeypatch.setenv("CIP_ROOT", str(root))
    for exp in "ab":
        s = models.verify(exp, root / "app/model_manifest.json")
        assert s.ok, s.failure
        assert all(c.ok is True for c in s.checks[:10])
        assert (s.checks[10].ok, s.checks[10].optional) == (None, True)
        assert s.model.sha256 == here[exp].sha256
        # Same outputs as the original environment, on made-up inputs only.
        rows = models.read_manifest(root / "app/model_manifest.json")[
            "models"][exp]["reference_inputs"]["rows"]
        frame = pd.concat([inputs.validate(r["values"], exp) for r in rows],
                          ignore_index=True)
        assert np.array_equal(churn_proba(s.model.pipeline, frame),
                              churn_proba(here[exp].pipeline, frame))
