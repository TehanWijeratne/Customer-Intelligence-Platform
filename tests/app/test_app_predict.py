"""Step 6.2: predictions use one verified model, its own rules and its own threshold."""

import numpy as np
import pytest

from app.core import artefacts, facts, inputs, models, predict
from app_helpers import fingerprint, needs_outputs
from churn.preprocessing import FEATURES

pytestmark = needs_outputs

VALID = {"Age": 40, "Tenure": 30, "Usage Frequency": 15, "Support Calls": 3,
         "Payment Delay": 12, "Total Spend": 650.5, "Last Interaction": 14,
         "Gender": "Female", "Subscription Type": "Basic", "Contract Length": "Annual"}


@pytest.fixture(scope="module")
def model():
    return {exp: models.load_verified(exp) for exp in "ab"}


def _plain(v):
    return v.item() if hasattr(v, "item") else v


@pytest.mark.needs_internal_cases
@pytest.mark.parametrize("exp", ["a", "b"])
def test_saved_cases_reproduce_through_the_prediction_path(model, exp):
    """Internal check: validate -> predict gives the saved probability and classes."""
    cases = artefacts.load_table("explain.local_cases", exp).data
    tol = models.read_manifest()["tolerance"]["probability"]
    for _, row in cases.iterrows():
        p = predict.predict(model[exp], {f: _plain(row[f]) for f in FEATURES}, exp)
        assert abs(p.probability - row["predicted_probability"]) <= tol
        assert p.predicted_class == row["predicted_at_threshold"]
        assert p.class_at_0_5 == row["predicted_at_0.5"]


@pytest.mark.parametrize("exp", ["a", "b"])
def test_prediction_is_repeatable(model, exp):
    out = {predict.predict(model[exp], VALID, exp).probability for _ in range(3)}
    assert len(out) == 1


@pytest.mark.parametrize("exp", ["a", "b"])
def test_prediction_fields(model, exp):
    p = predict.predict(model[exp], VALID, exp)
    assert p.exp == exp and 0.0 <= p.probability <= 1.0
    assert p.threshold == facts.threshold(exp).value
    assert p.predicted_class == int(p.probability >= p.threshold)
    assert p.class_at_0_5 == int(p.probability >= 0.5)
    assert p.label in ("churn", "no churn")
    assert p.model_sha256 == models.read_manifest()["models"][exp]["sha256"]


def test_threshold_rule_matches_phase3():
    for thr in (0.18, 0.47):
        assert predict.apply_threshold(thr, thr) == 1               # at the threshold: churn
        assert predict.apply_threshold(np.nextafter(thr, 0), thr) == 0
        assert predict.apply_threshold(1.0, thr) == 1
        assert predict.apply_threshold(0.0, thr) == 0


def test_each_model_uses_its_own_threshold(model, monkeypatch):
    """The same probability can be 'churn' for A and 'no churn' for B."""
    monkeypatch.setattr(predict, "churn_proba", lambda pipe, X: np.array([0.3]))
    a = predict.predict(model["a"], VALID, "a")
    b = predict.predict(model["b"], VALID, "b")
    assert (a.predicted_class, b.predicted_class) == (1, 0)
    assert a.class_at_0_5 == b.class_at_0_5 == 0


def test_a_model_never_scores_the_other_experiment(model):
    with pytest.raises(ValueError, match="kept separate"):
        predict.predict(model["a"], VALID, "b")
    with pytest.raises(ValueError, match="kept separate"):
        predict.predict(model["b"], VALID, "a")
    with pytest.raises(ValueError):
        predict.predict(model["b"], VALID, "b", inputs.schema("a"))


def test_only_verified_models_are_accepted(model):
    with pytest.raises(TypeError):
        predict.predict(model["a"].pipeline, VALID, "a")


def test_invalid_input_never_reaches_the_model(model, monkeypatch):
    def boom(*_a, **_k):
        raise AssertionError("the model was called with invalid input")
    monkeypatch.setattr(predict, "churn_proba", boom)
    with pytest.raises(inputs.InputError):
        predict.predict(model["a"], {**VALID, "Age": 99}, "a")
    with pytest.raises(inputs.InputError):
        predict.predict(model["a"], {**VALID, "CustomerID": 1}, "a")


@pytest.mark.parametrize("bad", [1.5, -0.1, float("nan")])
def test_impossible_model_output_is_not_shown(model, monkeypatch, bad):
    monkeypatch.setattr(predict, "churn_proba", lambda pipe, X: np.array([bad]))
    with pytest.raises(predict.PredictionError):
        predict.predict(model["a"], VALID, "a")


def test_notes_state_what_a_prediction_is_not(model):
    notes = " ".join(predict.predict(model["b"], VALID, "b").notes())
    assert "Experimental demonstration." in notes
    assert "must not be used for decisions about real customers" in notes
    assert "not a calibrated, real-world churn risk" in notes
    assert "not set from the costs of real retention decisions" in notes
    assert "0.47" in notes and "reports/models/experiment_b/metrics.json" in notes
    assert "neither is treated as more reliable" in notes


def test_no_function_takes_both_models():
    """Nothing in the prediction code combines, averages or ranks A and B."""
    import inspect
    for name, fn in inspect.getmembers(predict, inspect.isfunction):
        params = inspect.signature(fn).parameters
        assert sum("model" in p for p in params) <= 1, name
    for word in ("compare", "ensemble", "average", "best_model", "more_accurate"):
        assert not hasattr(predict, word)


def test_predicting_changes_no_protected_file(model):
    before = fingerprint()
    manifest = models.MANIFEST_PATH.read_bytes()
    for exp in "ab":
        predict.predict(model[exp], VALID, exp)
    assert fingerprint() == before and models.MANIFEST_PATH.read_bytes() == manifest
