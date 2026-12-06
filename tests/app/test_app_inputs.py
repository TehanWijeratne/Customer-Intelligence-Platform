"""Step 6.2: input rules come from each file's own summaries, and bad inputs fail clearly."""

import csv
import math

import numpy as np
import pandas as pd
import pytest

from app.core import artefacts, inputs
from app_helpers import REPORTS, needs_outputs
from churn.preprocessing import FEATURES

pytestmark = needs_outputs

FILE = {"a": "train", "b": "test"}
INTS = ["Age", "Tenure", "Usage Frequency", "Support Calls", "Payment Delay",
        "Last Interaction"]
CATS = ["Gender", "Subscription Type", "Contract Length"]

VALID = {"Age": 40, "Tenure": 30, "Usage Frequency": 15, "Support Calls": 3,
         "Payment Delay": 12, "Total Spend": 650.5, "Last Interaction": 14,
         "Gender": "Female", "Subscription Type": "Basic", "Contract Length": "Annual"}


def _with(**changes):
    v = dict(VALID)
    for k, val in changes.items():
        v[k.replace("_", " ")] = val
    return v


def _problems(values, exp="a"):
    with pytest.raises(inputs.InputError) as info:
        inputs.validate(values, exp)
    return info.value.problems


@pytest.mark.parametrize("exp", ["a", "b"])
def test_schema_equals_the_file_summaries(exp):
    with open(REPORTS / f"audit/{FILE[exp]}_numeric_summary.csv", encoding="utf-8") as fh:
        num = {r["column"]: r for r in csv.DictReader(fh)}
    with open(REPORTS / f"audit/{FILE[exp]}_categorical_values.csv", encoding="utf-8") as fh:
        cat = list(csv.DictReader(fh))
    s = inputs.schema(exp)
    assert list(s.features) == FEATURES
    for f in INTS + ["Total Spend"]:
        assert (s[f].minimum, s[f].maximum) == (float(num[f]["min"]), float(num[f]["max"]))
    assert all(s[f].kind == "int" for f in INTS)
    assert s["Total Spend"].kind == "float" and s["Total Spend"].decimals == 2
    for f in CATS:
        levels = {r["value"] for r in cat if r["column"] == f and r["value"].strip()}
        assert set(s[f].levels) == levels
    assert s["Contract Length"].levels == ("Monthly", "Quarterly", "Annual")


def test_valid_input_gives_one_typed_row_in_feature_order():
    X = inputs.validate(VALID, "a")
    assert list(X.columns) == FEATURES and len(X) == 1
    assert all(X[f].dtype == np.int64 for f in INTS)
    assert X["Total Spend"].dtype == np.float64
    assert X.iloc[0].to_dict() == VALID


def test_numpy_numbers_and_whole_floats_are_accepted():
    X = inputs.validate(_with(Age=np.int64(40), Tenure=30.0, Total_Spend=np.float64(100)), "b")
    assert X.loc[0, "Tenure"] == 30 and X.loc[0, "Age"] == 40


@pytest.mark.needs_internal_cases
@pytest.mark.parametrize("exp", ["a", "b"])
def test_every_saved_reference_case_is_a_valid_input(exp):
    cases = artefacts.load_table("explain.local_cases", exp).data
    for _, row in cases.iterrows():
        inputs.validate({f: (row[f].item() if hasattr(row[f], "item") else row[f])
                         for f in FEATURES}, exp)


@pytest.mark.parametrize("exp", ["a", "b"])
@pytest.mark.parametrize("feature", INTS + ["Total Spend"])
def test_range_edges(exp, feature):
    spec = inputs.schema(exp)[feature]
    for ok in (spec.minimum, spec.maximum):
        inputs.validate(_with(**{feature.replace(" ", "_"): ok}), exp)
    for bad in (spec.minimum - 1, spec.maximum + 1):
        (p,) = _problems(_with(**{feature.replace(" ", "_"): bad}), exp)
        assert p.layer == inputs.MODEL_RANGE and p.feature == feature
        assert "outside" in p.message and "not a rule about real customers" in p.message


@pytest.mark.parametrize("feature", INTS + ["Total Spend"])
@pytest.mark.parametrize("bad", ["40", True, [40], None, float("nan"), float("inf"), ""])
def test_numeric_format_errors(feature, bad):
    (p,) = _problems(_with(**{feature.replace(" ", "_"): bad}))
    assert p.layer == inputs.FORMAT and p.feature == feature


@pytest.mark.parametrize("feature", INTS)
def test_integer_features_reject_decimals(feature):
    (p,) = _problems(_with(**{feature.replace(" ", "_"): 10.5}))
    assert "whole number" in p.message


def test_total_spend_allows_two_decimals_only():
    inputs.validate(_with(Total_Spend=709.69), "a")
    (p,) = _problems(_with(Total_Spend=709.691))
    assert "2 decimal places" in p.message


@pytest.mark.parametrize("feature", CATS)
@pytest.mark.parametrize("bad", ["female", " Female", "Other", "", None, 1, np.nan])
def test_category_errors(feature, bad):
    (p,) = _problems(_with(**{feature.replace(" ", "_"): bad}))
    assert p.feature == feature
    assert p.layer in (inputs.FORMAT, inputs.MODEL_RANGE)


def test_missing_features_are_listed():
    v = dict(VALID)
    del v["Age"], v["Gender"]
    probs = _problems(v)
    assert {(p.feature, p.layer) for p in probs} == {("Age", inputs.STRUCTURE),
                                                      ("Gender", inputs.STRUCTURE)}


@pytest.mark.parametrize("key", ["CustomerID", "customer_id", "Unnamed: 0"])
def test_identifiers_are_rejected(key):
    (p,) = _problems({**VALID, key: 1})
    assert p.layer == inputs.STRUCTURE and "identifier" in p.message


def test_unexpected_features_are_rejected():
    (p,) = _problems({**VALID, "Churn": 1})
    assert "not one of the ten model inputs" in p.message


@pytest.mark.parametrize("bad", [None, [1, 2], "Age=40", pd.DataFrame([VALID])])
def test_input_must_be_a_mapping(bad):
    (p,) = _problems(bad)
    assert p.layer == inputs.STRUCTURE


def test_every_problem_is_reported_at_once():
    probs = _problems({**_with(Age=200, Gender="x", Tenure="3"), "CustomerID": 5})
    assert len(probs) == 4
    assert {p.layer for p in probs} == {inputs.STRUCTURE, inputs.FORMAT, inputs.MODEL_RANGE}


def test_no_business_rules_are_invented():
    assert inputs.BUSINESS_RULES == ()
    # Odd but in-range combinations are not refused: only the data limits apply.
    inputs.validate(_with(Age=18, Tenure=60, Support_Calls=10, Payment_Delay=0), "a")


def test_schema_for_one_experiment_cannot_validate_the_other():
    with pytest.raises(ValueError, match="experiment"):
        inputs.validate(VALID, "b", inputs.schema("a"))


def test_missing_summary_gives_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setenv("CIP_ROOT", str(tmp_path))
    with pytest.raises(inputs.SchemaUnavailable, match="run_audit.py"):
        inputs.schema("a")


def test_values_are_not_rounded_or_changed():
    X = inputs.validate(_with(Total_Spend=500.01), "a")
    assert X.loc[0, "Total Spend"] == 500.01 and not math.isnan(X.loc[0, "Total Spend"])
