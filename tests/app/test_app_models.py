"""Step 6.2: model fingerprints, versions, loading, the hypothetical reference inputs
and the optional internal-case check.

Every failure test works on copies in a temporary folder (CIP_ROOT) and a temporary
manifest. The real model files, reports and `app/model_manifest.json` are only read.
"""

import copy
import csv
import hashlib
import json

import pandas as pd
import pytest
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from app.core import models
from app.tools import write_model_manifest as writer
from app_helpers import (REPORTS, ROOT, copy_into, fingerprint, internal_cases_file,
                         needs_outputs, verify_files)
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
    assert e["pipeline"]["feature_names_in"] == FEATURES
    assert "reference_cases" not in e and "case_ids" not in json.dumps(e)


ORIGINAL_SHA256 = {"a": "3fa4e324cb8e5d04bf06b4e65e0ed21c069c330e1a56c33825c66e78a9d077f5",
                   "b": "c71b34e10509803cc28be04782ceb00ee63abc4d7351cd316019d096e3cd2833"}


@pytest.mark.parametrize("exp", ["a", "b"])
def test_the_original_model_files_are_unchanged(exp):
    """The fingerprints recorded before Option E (manifest version 1) still hold."""
    data = (ROOT / MANIFEST["models"][exp]["file"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == ORIGINAL_SHA256[exp]
    assert MANIFEST["models"][exp]["sha256"] == ORIGINAL_SHA256[exp]
    (h,) = MANIFEST["history"]
    assert h["previous_sha256"][exp] == ORIGINAL_SHA256[exp] and h["sha256_unchanged"]


@pytest.mark.needs_internal_cases
@pytest.mark.parametrize("exp", ["a", "b"])
def test_manifest_records_the_internal_cases_by_fingerprint_only(exp):
    e = MANIFEST["models"][exp]["internal_cases"]
    path = ROOT / internal_cases_file(exp)
    assert e["file"] == internal_cases_file(exp)
    assert e["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert e["count"] == len(rows)
    text = json.dumps(MANIFEST)
    for row in rows:                       # no case label or value in the public manifest
        assert f'"{row["case"]}"' not in text


def test_manifest_versions_and_tolerance():
    assert MANIFEST["environment"]["scikit-learn"] == sklearn.__version__ == "1.9.1"
    for exp in "ab":
        cfg = json.loads((REPORTS / f"models/{DIR[exp]}/config.json").read_text())
        assert MANIFEST["saved_with"][exp]["scikit-learn"] == cfg["versions"]["scikit-learn"]
    assert MANIFEST["tolerance"]["probability"] == 1e-6
    assert MANIFEST["manifest_version"] == models.MANIFEST_VERSION == 2
    assert sum(MANIFEST["models"][e]["internal_cases"]["count"] for e in "ab") == 25
    (h,) = MANIFEST["history"]
    assert h["previous_manifest_version"] == 1 and h["sha256_unchanged"] is True
    assert "hypothetical reference inputs" in h["reason"]


# --------------------------------------------------------------------------- reference inputs

REF = {exp: MANIFEST["models"][exp]["reference_inputs"] for exp in "ab"}
THR = {exp: MANIFEST["models"][exp]["threshold"] for exp in "ab"}


@pytest.mark.parametrize("exp", ["a", "b"])
def test_reference_inputs_are_labelled_hypothetical(exp):
    r = REF[exp]
    assert r["hypothetical"] is True
    assert "not customer records" in r["description"]
    assert "not a test of accuracy" in r["purpose"]
    assert r["count"] == len(r["rows"]) == 32
    assert sum(r["count_by_band"].values()) == r["count"]
    assert sum(r["count_by_selection"].values()) == r["count"]
    ids = [row["id"] for row in r["rows"]]
    assert ids == [f"H-{exp.upper()}-{n:02d}" for n in range(1, r["count"] + 1)]


@pytest.mark.parametrize("exp", ["a", "b"])
def test_reference_inputs_pass_the_app_rules_and_are_distinct(exp):
    from app.core import inputs
    seen = set()
    for row in REF[exp]["rows"]:
        assert list(row["values"]) == FEATURES
        inputs.validate(row["values"], exp)                    # raises if not allowed
        key = tuple(row["values"].values())
        assert key not in seen
        seen.add(key)


@pytest.mark.parametrize("exp", ["a", "b"])
def test_reference_bands_are_exclusive_and_cover_both_cut_offs(exp):
    from app.tools import reference_inputs as gen
    t, rows = THR[exp], REF[exp]["rows"]
    labels = [lab for lab, _ in gen.bands(t)]
    assert REF[exp]["method"]["bands"] == labels
    for row in rows:
        p = round(row["probability"], gen.CHOICE_DECIMALS)
        hits = [lab for lab, test in gen.bands(t) if bool(test(p))]
        assert hits == [row["band"]]                             # exactly one band
        assert row["class_at_threshold"] == int(row["probability"] >= t)
        assert row["class_at_0.5"] == int(row["probability"] >= 0.5)
        assert abs(row["probability"] - t) > 1e-6 and abs(row["probability"] - 0.5) > 1e-6
    below = [r["probability"] for r in rows if r["selected_as"] == "near threshold, below"]
    above = [r["probability"] for r in rows
             if r["selected_as"] == "near threshold, at or above"]
    assert len(below) == len(above) == 2
    assert all(p < t for p in below) and all(p >= t for p in above)
    # both classes at the threshold, and inputs where 0.5 and the threshold disagree
    assert {r["class_at_threshold"] for r in rows} == {0, 1}
    assert any(r["class_at_0.5"] != r["class_at_threshold"] for r in rows)


@pytest.mark.parametrize("exp", ["a", "b"])
def test_reference_inputs_include_the_fixed_rows(exp):
    rows = {r["selected_as"]: r for r in REF[exp]["rows"]}
    lo, hi = (rows["fixed: Total Spend pair, 500.00"], rows["fixed: Total Spend pair, 500.01"])
    assert lo["values"]["Total Spend"] == 500.0 and hi["values"]["Total Spend"] == 500.01
    assert {k: v for k, v in lo["values"].items() if k != "Total Spend"} == \
        {k: v for k, v in hi["values"].items() if k != "Total Spend"}
    assert abs(lo["probability"] - hi["probability"]) > 1e-3
    assert "fixed: every input at its minimum" in rows
    assert "fixed: every input at its maximum" in rows


@pytest.mark.needs_raw_data
def test_no_reference_input_equals_a_real_row():
    """Independent of the generator: read both raw files and compare all ten features."""
    real = set()
    for name in ("training", "testing"):
        path = ROOT / f"data/raw/customer_churn_dataset-{name}-master.csv"
        with open(path, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if not row["Age"]:
                    continue                                   # the one empty row
                real.add(tuple(row[f] if f in ("Gender", "Subscription Type",
                                               "Contract Length") else float(row[f])
                               for f in FEATURES))
    assert len(real) > 400_000
    for exp in "ab":
        for row in REF[exp]["rows"]:
            v = row["values"]
            key = tuple(v[f] if isinstance(v[f], str) else float(v[f]) for f in FEATURES)
            assert key not in real, row["id"]


@pytest.mark.parametrize("exp", ["a", "b"])
def test_reference_scores_match_at_full_precision(statuses, exp):
    from app.core import inputs
    from churn.model_training import churn_proba
    rows = REF[exp]["rows"]
    frame = pd.concat([inputs.validate(r["values"], exp) for r in rows], ignore_index=True)
    p = churn_proba(statuses[exp].model.pipeline, frame)
    assert max(abs(a - r["probability"]) for a, r in zip(p, rows)) <= 1e-12


# --------------------------------------------------------------------------- real models

@pytest.mark.parametrize("exp", ["a", "b"])
def test_each_model_passes_every_check(statuses, exp):
    s = statuses[exp]
    assert s.ok, s.failure
    assert [c.name for c in s.checks] == list(models.CHECK_NAMES)
    assert all(c.ok is True and not c.warnings for c in s.checks[:10])     # required
    internal = s.checks[10]
    if (ROOT / internal_cases_file(exp)).is_file():
        assert internal.ok is True and not internal.optional
    else:                                       # a public copy: said, never "passed"
        assert internal.ok is None and internal.optional
        assert internal.detail == models.INTERNAL_NOT_RUN
    assert s.model.exp == exp and s.model.threshold == MANIFEST["models"][exp]["threshold"]


@pytest.mark.needs_internal_cases
@pytest.mark.parametrize("exp", ["a", "b"])
def test_internal_cases_pass_where_the_file_exists(statuses, exp):
    c = statuses[exp].checks[10]
    assert c.name == "internal cases" and c.ok is True
    n = MANIFEST["models"][exp]["internal_cases"]["count"]
    assert f"{n} of {n} internal-case probabilities" in c.detail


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


@pytest.mark.needs_internal_cases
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

def _root(tmp_path, monkeypatch, exp="b", internal=True):
    root = copy_into(tmp_path / "root", *verify_files(exp, internal=internal))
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
    assert not any(c.optional for c in status.checks)          # none counted as optional
    return status.failure.detail


def test_copy_of_good_files_passes(tmp_path, monkeypatch):
    _root(tmp_path, monkeypatch)
    assert models.verify("b", _manifest(tmp_path)).ok


def test_missing_manifest(tmp_path):
    assert "not found" in _failed(models.verify("b", tmp_path / "none.json"), "manifest")


def test_unreadable_manifest_does_not_show_its_full_path(tmp_path, monkeypatch):
    """Step 6.9: the system's message for an unreadable file names its full path."""
    path = _manifest(tmp_path)

    def denied(p):
        raise PermissionError(13, "Permission denied", str(p))
    monkeypatch.setattr(models, "_read_bytes", denied)
    detail = _failed(models.verify("b", path), "manifest")
    assert detail == f"The model manifest `{path.name}` can't be read (PermissionError)."
    assert str(tmp_path) not in detail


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
    detail = _failed(models.verify("b", _manifest(tmp_path)), "file")
    assert "part of the repository" in detail and "would not be accepted" in detail
    assert "run_experiment_b.py" not in detail          # retraining is not the fix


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


def _set_ref(exp, change):
    def apply(m):
        change(m["models"][exp]["reference_inputs"])
    return apply


def test_missing_reference_inputs(tmp_path):
    path = _manifest(tmp_path, lambda m: m["models"]["b"].pop("reference_inputs"))
    _failed(models.verify("b", path), "reference inputs")


def test_reference_inputs_must_be_marked_hypothetical(tmp_path):
    path = _manifest(tmp_path, _set_ref("b", lambda r: r.update(hypothetical=False)))
    assert "hypothetical" in _failed(models.verify("b", path), "reference inputs")


def test_reference_count_must_match(tmp_path):
    path = _manifest(tmp_path, _set_ref("b", lambda r: r["rows"].pop()))
    _failed(models.verify("b", path), "reference inputs")


def test_reference_input_outside_the_rules(tmp_path):
    path = _manifest(tmp_path, _set_ref("b", lambda r: r["rows"][0]["values"].update(Age=200)))
    assert "H-B-01" in _failed(models.verify("b", path), "reference inputs")


def test_reference_input_with_an_identifier(tmp_path):
    path = _manifest(tmp_path, _set_ref(
        "b", lambda r: r["rows"][0]["values"].update(CustomerID=1)))
    _failed(models.verify("b", path), "reference inputs")


def test_reference_probability_outside_tolerance_fails(tmp_path):
    path = _manifest(tmp_path, _set_ref(
        "b", lambda r: r["rows"][0].update(probability=r["rows"][0]["probability"] + 2e-6)))
    detail = _failed(models.verify("b", path), "reference scores")
    assert "31 of 32 reference probabilities" in detail


def test_reference_probability_inside_tolerance_passes(tmp_path):
    def shift(r):
        for row in r["rows"]:
            if 0.01 < row["probability"] < 0.99:
                row["probability"] += 5e-7
    assert models.verify("b", _manifest(tmp_path, _set_ref("b", shift))).ok


@pytest.mark.parametrize("field", ["class_at_0.5", "class_at_threshold"])
def test_reference_class_must_match(tmp_path, field):
    path = _manifest(tmp_path, _set_ref(
        "b", lambda r: r["rows"][2].update({field: 1 - r["rows"][2][field]})))
    detail = _failed(models.verify("b", path), "reference scores")
    assert "31 of 32" in detail


def test_tolerance_comes_from_the_manifest(tmp_path):
    def shift(m):
        m["tolerance"]["probability"] = 1e-7
        for row in m["models"]["b"]["reference_inputs"]["rows"]:
            row["probability"] += 5e-7          # inside 1e-6, outside 1e-7
    _failed(models.verify("b", _manifest(tmp_path, shift)), "reference scores")


def test_internal_cases_absent_is_not_run_and_not_fatal(tmp_path, monkeypatch):
    _root(tmp_path, monkeypatch, internal=False)
    s = models.verify("b", _manifest(tmp_path))
    assert s.ok and s.model is not None
    c = s.checks[-1]
    assert (c.name, c.ok, c.optional, c.detail) == ("internal cases", None, True,
                                                    models.INTERNAL_NOT_RUN)
    assert all(x.ok is True for x in s.checks[:-1])


def test_internal_cases_record_is_required(tmp_path, monkeypatch):
    _root(tmp_path, monkeypatch, internal=False)
    path = _manifest(tmp_path, lambda m: m["models"]["b"].pop("internal_cases"))
    _failed(models.verify("b", path), "internal cases")


def test_an_optional_not_run_check_is_only_allowed_for_internal_cases():
    s = models.ModelStatus("b", [models.Check("reference scores", None, "x", optional=True)],
                           model=object())
    assert not s.ok


@pytest.mark.needs_internal_cases
def test_changed_internal_cases_file_turns_the_model_off(tmp_path, monkeypatch):
    root = _root(tmp_path, monkeypatch)
    p = root / MANIFEST["models"]["b"]["internal_cases"]["file"]
    p.write_text(p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    _failed(models.verify("b", _manifest(tmp_path)), "internal cases")


@pytest.mark.needs_internal_cases
def test_internal_probability_outside_tolerance_fails(tmp_path, monkeypatch):
    """A saved probability moved by 2e-6 (with a manifest that accepts the new file)."""
    root = _root(tmp_path, monkeypatch)
    p = root / MANIFEST["models"]["b"]["internal_cases"]["file"]
    with open(p, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    rows[0]["predicted_probability"] = f"{float(rows[0]['predicted_probability']) + 2e-6:.6f}"
    with open(p, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    path = _manifest(tmp_path, lambda m: m["models"]["b"]["internal_cases"].update(sha256=sha))
    detail = _failed(models.verify("b", path), "internal cases")
    assert "10 of 11 internal-case probabilities" in detail


@pytest.mark.needs_internal_cases
def test_internal_tolerance_comes_from_the_manifest(tmp_path):
    path = _manifest(tmp_path, lambda m: m["tolerance"].update(probability=1e-9))
    # The reference inputs are recorded at full precision and still match within 1e-9;
    # the internal cases were saved with 6 decimals, so they don't.
    _failed(models.verify("b", path), "internal cases")


def test_load_verified_raises_with_the_failed_check(tmp_path):
    with pytest.raises(models.ModelUnavailable) as info:
        models.load_verified("b", tmp_path / "none.json")
    assert info.value.check == "manifest" and info.value.exp == "b"
    assert models.load_verified("b").exp == "b"


def test_unknown_experiment():
    with pytest.raises(ValueError):
        models.verify("c")


# --------------------------------------------------------------------------- writer

@pytest.mark.needs_raw_data
@pytest.mark.needs_internal_cases
def test_writer_does_nothing_when_the_manifest_matches(tmp_path):
    out = tmp_path / "m.json"
    out.write_bytes(models.MANIFEST_PATH.read_bytes())
    assert writer.main([], out=out) == 0
    assert out.read_bytes() == models.MANIFEST_PATH.read_bytes()


@pytest.mark.needs_raw_data
@pytest.mark.needs_internal_cases
def test_writer_refuses_to_overwrite_a_different_manifest(tmp_path):
    out = _manifest(tmp_path, lambda m: m["models"]["a"].update(sha256="0" * 64))
    before = out.read_bytes()
    assert writer.main([], out=out) == 2
    assert writer.main(["--replace"], out=out) == 2           # a reason is required
    assert out.read_bytes() == before


@pytest.mark.needs_raw_data
@pytest.mark.needs_internal_cases
def test_writer_replaces_only_with_a_recorded_reason(tmp_path):
    out = _manifest(tmp_path, lambda m: m["models"]["a"].update(sha256="0" * 64))
    assert writer.main(["--replace", "--reason", "test of the approval path"], out=out) == 0
    new = json.loads(out.read_text(encoding="utf-8"))
    assert new["models"]["a"]["sha256"] == MANIFEST["models"]["a"]["sha256"]
    h = new["history"][-1]
    assert len(new["history"]) == len(MANIFEST["history"]) + 1
    assert h["reason"] == "test of the approval path" and h["previous_sha256"]["a"] == "0" * 64
    assert h["sha256_unchanged"] is False


@pytest.mark.needs_raw_data
@pytest.mark.needs_internal_cases
def test_writer_reproduces_the_committed_manifest(tmp_path):
    """Same seed and same models give the same reference inputs (probabilities may differ
    only in the last bits, because the forest adds its trees in parallel)."""
    out = tmp_path / "fresh.json"
    assert writer.main([], out=out) == 0
    new = json.loads(out.read_text(encoding="utf-8"))
    for key in ("models", "environment", "saved_with", "tolerance"):
        assert writer._same(new[key], MANIFEST[key]), key


@pytest.mark.needs_raw_data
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
