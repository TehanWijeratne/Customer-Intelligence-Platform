"""Step 6.2: model fingerprints, versions, loading and the saved-case check.

Every failure test works on copies in a temporary folder (CIP_ROOT) and a temporary
manifest. The real model files, reports and `app/model_manifest.json` are only read.
"""

import copy
import csv
import hashlib
import json

import pytest
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from app.core import models
from app.tools import write_model_manifest as writer
from app_helpers import REPORTS, ROOT, copy_into, fingerprint, needs_outputs, verify_files
from churn.preprocessing import FEATURES, SpendPrecision

pytestmark = needs_outputs

DIR = {"a": "experiment_a", "b": "experiment_b"}
MANIFEST = json.loads(models.MANIFEST_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def statuses():
    return {exp: models.verify(exp) for exp in "ab"}


# --------------------------------------------------------------------------- manifest

@pytest.mark.parametrize("exp", ["a", "b"])
def test_manifest_matches_the_files_independently(exp):
    e = MANIFEST["models"][exp]
    data = (ROOT / e["file"]).read_bytes()
    assert e["file"] == f"models/{DIR[exp]}/random_forest_tuned.joblib"
    assert e["size_bytes"] == len(data)
    assert e["sha256"] == hashlib.sha256(data).hexdigest()
    metrics = json.loads((REPORTS / f"models/{DIR[exp]}/metrics.json").read_text())
    assert e["threshold"] == metrics["threshold"]
    selection = json.loads((REPORTS / f"models/{DIR[exp]}/selection.json").read_text())
    assert e["tuned_params"] == selection["tuned_params"]
    cases_path = REPORTS / f"explainability/{DIR[exp]}/tables/local_cases.csv"
    with open(cases_path, encoding="utf-8") as fh:
        ids = [r["case"] for r in csv.DictReader(fh)]
    assert e["reference_cases"]["case_ids"] == ids
    assert e["reference_cases"]["sha256"] == hashlib.sha256(cases_path.read_bytes()).hexdigest()
    assert e["pipeline"]["feature_names_in"] == FEATURES


def test_manifest_versions_and_tolerance():
    assert MANIFEST["environment"]["scikit-learn"] == sklearn.__version__ == "1.9.1"
    for exp in "ab":
        cfg = json.loads((REPORTS / f"models/{DIR[exp]}/config.json").read_text())
        assert MANIFEST["saved_with"][exp]["scikit-learn"] == cfg["versions"]["scikit-learn"]
    assert MANIFEST["tolerance"]["probability"] == 1e-6
    assert sum(MANIFEST["models"][e]["reference_cases"]["count"] for e in "ab") == 25
    assert MANIFEST["history"] == []


# --------------------------------------------------------------------------- real models

@pytest.mark.parametrize("exp", ["a", "b"])
def test_each_model_passes_every_check(statuses, exp):
    s = statuses[exp]
    assert s.ok, s.failure
    assert [c.name for c in s.checks] == list(models.CHECK_NAMES)
    assert all(c.ok is True and not c.warnings for c in s.checks)
    assert s.model.exp == exp and s.model.threshold == MANIFEST["models"][exp]["threshold"]


@pytest.mark.parametrize("exp", ["a", "b"])
def test_loaded_model_is_the_research_pipeline(statuses, exp):
    pipe = statuses[exp].model.pipeline
    assert isinstance(pipe, Pipeline) and [n for n, _ in pipe.steps] == ["preprocess", "model"]
    spend = pipe.named_steps["preprocess"].named_steps["spend_precision"]
    assert type(spend) is SpendPrecision and spend.mode == "original"
    rf = pipe.named_steps["model"]
    assert isinstance(rf, RandomForestClassifier) and len(rf.estimators_) == 200
    assert list(pipe.feature_names_in_) == FEATURES and "CustomerID" not in FEATURES


def test_models_are_separate(statuses):
    a, b = statuses["a"].model, statuses["b"].model
    assert a.pipeline is not b.pipeline and a.sha256 != b.sha256
    assert (a.threshold, b.threshold) == (0.18, 0.47)


def test_checks_never_refit(monkeypatch):
    def no_fit(*_a, **_k):
        raise AssertionError("a model was refitted")
    monkeypatch.setattr(Pipeline, "fit", no_fit)
    monkeypatch.setattr(RandomForestClassifier, "fit", no_fit)
    assert models.verify("b").ok


def test_check_details_never_show_case_values(statuses):
    text = " ".join(c.detail + " ".join(c.warnings)
                    for s in statuses.values() for c in s.checks)
    for exp in "ab":
        with open(REPORTS / f"explainability/{DIR[exp]}/tables/local_cases.csv",
                  encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                assert row["case"] not in text
                p = row["predicted_probability"]
                if p not in ("0.000000", "1.000000"):
                    assert p not in text
                assert row["Total Spend"] not in text


# --------------------------------------------------------------------------- failures

def _root(tmp_path, monkeypatch, exp="b"):
    root = copy_into(tmp_path / "root", *verify_files(exp))
    monkeypatch.setenv("CIP_ROOT", str(root))
    return root


def _manifest(tmp_path, change=None):
    m = copy.deepcopy(MANIFEST)
    if change:
        change(m)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(m), encoding="utf-8")
    return path


def _failed(status, check):
    assert not status.ok and status.model is None
    assert status.failure.name == check, status.failure
    i = list(models.CHECK_NAMES).index(check)
    assert [c.name for c in status.checks] == list(models.CHECK_NAMES)
    assert all(c.ok is True for c in status.checks[:i])        # earlier checks passed
    assert all(c.ok is None for c in status.checks[i + 1:])    # later checks not run
    return status.failure.detail


def test_copy_of_good_files_passes(tmp_path, monkeypatch):
    _root(tmp_path, monkeypatch)
    assert models.verify("b", _manifest(tmp_path)).ok


def test_missing_manifest(tmp_path):
    assert "not found" in _failed(models.verify("b", tmp_path / "none.json"), "manifest")


def test_wrong_manifest_version(tmp_path):
    path = _manifest(tmp_path, lambda m: m.update(manifest_version=0))
    _failed(models.verify("b", path), "manifest")


def test_different_scikit_learn_version_turns_prediction_off(tmp_path, monkeypatch):
    monkeypatch.setattr(models.sklearn, "__version__", "1.8.0")
    detail = _failed(models.verify("b"), "versions")
    assert "1.8.0" in detail and "1.9.1" in detail


def test_other_library_differences_are_reported_not_fatal(tmp_path):
    path = _manifest(tmp_path, lambda m: m["environment"].update(numpy="0.0.1"))
    s = models.verify("b", path)
    assert s.ok
    assert any("numpy" in w for w in s.checks[1].warnings)


def test_missing_model_file(tmp_path, monkeypatch):
    root = _root(tmp_path, monkeypatch)
    (root / MANIFEST["models"]["b"]["file"]).unlink()
    assert "run_experiment_b.py" in _failed(models.verify("b", _manifest(tmp_path)), "file")


def test_changed_size(tmp_path, monkeypatch):
    root = _root(tmp_path, monkeypatch)
    with open(root / MANIFEST["models"]["b"]["file"], "ab") as fh:
        fh.write(b"\0")
    _failed(models.verify("b", _manifest(tmp_path)), "file")


def test_changed_bytes_are_never_unpickled(tmp_path, monkeypatch):
    root = _root(tmp_path, monkeypatch)
    path = root / MANIFEST["models"]["b"]["file"]
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0xFF
    path.write_bytes(bytes(data))

    def no_load(*_a, **_k):
        raise AssertionError("a file with a wrong fingerprint was unpickled")
    monkeypatch.setattr(models.joblib, "load", no_load)
    detail = _failed(models.verify("b", _manifest(tmp_path)), "fingerprint")
    assert "never updated automatically" in detail


def test_manifest_pointing_elsewhere(tmp_path, monkeypatch):
    _root(tmp_path, monkeypatch)
    path = _manifest(tmp_path, lambda m: m["models"]["b"].update(
        file="models/experiment_a/random_forest_tuned.joblib"))
    _failed(models.verify("b", path), "file")


def test_missing_custom_transformer(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "CUSTOM_TRANSFORMERS", ("churn.preprocessing.NotThere",))
    _failed(models.verify("b"), "transformer")


def test_file_that_is_not_a_model(tmp_path, monkeypatch):
    root = _root(tmp_path, monkeypatch)
    junk = b"not a pickle"
    (root / MANIFEST["models"]["b"]["file"]).write_bytes(junk)
    path = _manifest(tmp_path, lambda m: m["models"]["b"].update(
        size_bytes=len(junk), sha256=hashlib.sha256(junk).hexdigest()))
    _failed(models.verify("b", path), "load")


def test_pipeline_settings_differ(tmp_path):
    path = _manifest(tmp_path, lambda m: m["models"]["b"]["pipeline"]["model_params"].update(
        max_depth=5))
    assert "max_depth" in _failed(models.verify("b", path), "pipeline")


def test_pipeline_features_differ(tmp_path):
    path = _manifest(tmp_path, lambda m: m["models"]["b"]["pipeline"].update(
        feature_names_in=["CustomerID"] + FEATURES))
    _failed(models.verify("b", path), "pipeline")


def test_threshold_differs_from_metrics(tmp_path):
    path = _manifest(tmp_path, lambda m: m["models"]["b"].update(threshold=0.5))
    _failed(models.verify("b", path), "threshold")


def test_changed_reference_file(tmp_path, monkeypatch):
    root = _root(tmp_path, monkeypatch)
    p = root / MANIFEST["models"]["b"]["reference_cases"]["file"]
    p.write_text(p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    _failed(models.verify("b", _manifest(tmp_path)), "reference")


def test_probability_outside_tolerance_fails(tmp_path, monkeypatch):
    """A saved probability moved by 2e-6 (with a manifest that accepts the new file)."""
    root = _root(tmp_path, monkeypatch)
    p = root / MANIFEST["models"]["b"]["reference_cases"]["file"]
    with open(p, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    rows[0]["predicted_probability"] = f"{float(rows[0]['predicted_probability']) + 2e-6:.6f}"
    with open(p, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    path = _manifest(tmp_path, lambda m: m["models"]["b"]["reference_cases"].update(sha256=sha))
    detail = _failed(models.verify("b", path), "saved cases")
    assert "10 of 11 probabilities" in detail


def test_tolerance_comes_from_the_manifest(tmp_path):
    path = _manifest(tmp_path, lambda m: m["tolerance"].update(probability=1e-9))
    _failed(models.verify("b", path), "saved cases")    # saved values have 6 decimals


def test_load_verified_raises_with_the_failed_check(tmp_path):
    with pytest.raises(models.ModelUnavailable) as info:
        models.load_verified("b", tmp_path / "none.json")
    assert info.value.check == "manifest" and info.value.exp == "b"
    assert models.load_verified("b").exp == "b"


def test_unknown_experiment():
    with pytest.raises(ValueError):
        models.verify("c")


# --------------------------------------------------------------------------- writer

def test_writer_does_nothing_when_the_manifest_matches(tmp_path):
    out = tmp_path / "m.json"
    out.write_bytes(models.MANIFEST_PATH.read_bytes())
    assert writer.main([], out=out) == 0
    assert out.read_bytes() == models.MANIFEST_PATH.read_bytes()


def test_writer_refuses_to_overwrite_a_different_manifest(tmp_path):
    out = _manifest(tmp_path, lambda m: m["models"]["a"].update(sha256="0" * 64))
    before = out.read_bytes()
    assert writer.main([], out=out) == 2
    assert writer.main(["--replace"], out=out) == 2           # a reason is required
    assert out.read_bytes() == before


def test_writer_replaces_only_with_a_recorded_reason(tmp_path):
    out = _manifest(tmp_path, lambda m: m["models"]["a"].update(sha256="0" * 64))
    assert writer.main(["--replace", "--reason", "test of the approval path"], out=out) == 0
    new = json.loads(out.read_text(encoding="utf-8"))
    assert new["models"]["a"]["sha256"] == MANIFEST["models"]["a"]["sha256"]
    (h,) = new["history"]
    assert h["reason"] == "test of the approval path" and h["previous_sha256"]["a"] == "0" * 64


def test_writer_reproduces_the_committed_manifest(tmp_path):
    out = tmp_path / "fresh.json"
    assert writer.main([], out=out) == 0
    new = json.loads(out.read_text(encoding="utf-8"))
    for key in ("models", "environment", "saved_with", "tolerance"):
        assert new[key] == MANIFEST[key], key


def test_writer_refuses_a_different_scikit_learn(tmp_path, monkeypatch):
    monkeypatch.setattr(writer.sklearn, "__version__", "1.8.0")
    out = tmp_path / "m.json"
    assert writer.main([], out=out) == 1 and not out.exists()


# --------------------------------------------------------------------------- read-only

def test_checks_change_no_protected_file():
    before = fingerprint()
    manifest_before = models.MANIFEST_PATH.read_bytes()
    for exp in "ab":
        assert models.verify(exp).ok
    assert fingerprint() == before
    assert models.MANIFEST_PATH.read_bytes() == manifest_before
