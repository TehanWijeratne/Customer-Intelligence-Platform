"""Step 6.2: every headline number equals an independent read of its saved source."""

import csv
import json

import pytest

from app.core import artefacts, evidence, facts, paths
from app_helpers import REPORTS, copy_into, needs_outputs

pytestmark = needs_outputs

FILE = {"a": "train", "b": "test"}
KEY = {"a": "A", "b": "B"}
DIR = {"a": "experiment_a", "b": "experiment_b"}


def _json(rel):
    return json.loads((REPORTS / rel).read_text(encoding="utf-8"))


def _csv(rel):
    with open(REPORTS / rel, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@pytest.mark.parametrize("exp", ["a", "b"])
def test_dataset_facts_equal_their_sources(exp):
    s = _json("statistical_analysis/summary.json")
    assert facts.rows(exp).value == s["rows_after_cleaning"][FILE[exp]]
    cr = facts.churn_rate(exp).value
    src = s["churn_prevalence"][FILE[exp]]
    assert cr == {k: src[k] for k in ("rate", "ci_low", "ci_high")}
    cfg = _json(f"models/{DIR[exp]}/config.json")
    f = facts.features(exp).value
    assert f["features"] == cfg["features"] and len(f["features"]) == 10
    assert f["excluded"] == ["CustomerID"]


@pytest.mark.parametrize("exp", ["a", "b"])
def test_model_facts_equal_their_sources(exp):
    m = _json(f"models/{DIR[exp]}/metrics.json")
    assert facts.threshold(exp).value == m["threshold"]
    assert facts.final_model(exp).value == m["final_model"]
    rows = {r["model"]: r for r in _csv("models/comparison/tables/headline_cv_and_holdout.csv")
            if r["experiment"] == KEY[exp]}
    final = rows[f"final: {m['final_model']}"]
    at_thr = rows[f"final @ {m['threshold']:g}"]
    assert facts.holdout_rows(exp).value == int(final["holdout_rows"]) == m["holdout_at_0.5"]["n"]
    e05 = facts.holdout_errors(exp, "0.5").value
    assert e05["errors"] == int(final["holdout_fp"]) + int(final["holdout_fn"])
    assert e05["errors"] == m["holdout_at_0.5"]["fp"] + m["holdout_at_0.5"]["fn"]
    ethr = facts.holdout_errors(exp, "threshold").value
    assert ethr["errors"] == int(at_thr["holdout_fp"]) + int(at_thr["holdout_fn"])
    assert facts.holdout_pr_auc(exp).value == float(final["holdout_average_precision"])


def test_known_headline_values():
    """The numbers quoted in the README and the Stage 5 report."""
    assert facts.holdout_errors("a").value["errors"] == 8
    assert facts.holdout_errors("b").value["errors"] == 4
    assert facts.holdout_rows("a").value == 88167 and facts.holdout_rows("b").value == 12875
    assert (facts.threshold("a").value, facts.threshold("b").value) == (0.18, 0.47)
    assert round(facts.rules_label_agreement("a").value["agreement"], 5) == 0.99997
    assert round(facts.rules_label_agreement("b").value["agreement"], 3) == 0.503
    assert round(facts.rank_rho_across("phase4_shap").value["rho"], 3) == 0.188


def test_finding_facts_equal_their_sources():
    s = _json("statistical_analysis/summary.json")["rules"]["all_nine_rules"]
    for exp in "ab":
        v = facts.rules_label_agreement(exp).value
        assert v["agreement"] == s[FILE[exp]]["label_agreement"]
    rows = {r["comparison"]: r for r in _csv("explainability/comparison/tables/rank_agreement.csv")}
    for measure, label in facts.RANK_COMPARISONS.items():
        v = facts.rank_rho_across(measure).value
        assert v == {"rho": float(rows[label]["rho"]), "features": int(rows[label]["features"])}
    c = _json("explainability/comparison/comparison_summary.json")
    assert facts.top3_shap("a").value == c["top3_shap"]["A"]


def test_evidence_labels_follow_the_stage5_register():
    expected = {"rows": "O", "churn_rate": "S", "features": "O", "final_model": "O",
                "threshold": "O", "holdout_rows": "O", "holdout_pr_auc": "O",
                "holdout_errors": "O", "rules_label_agreement": "O", "rank_rho_across": "M",
                "top3_shap": "M"}
    ok, failed = facts.overview()
    assert not failed
    for f in ok:
        prefix = next(k for k in expected if f.id.startswith(k))
        assert f.evidence == expected[prefix], f.id
        assert f.evidence in evidence.LABELS


def test_every_fact_names_a_registered_existing_source():
    registered = {a.display_path(e) for a in paths.REGISTRY.values() for e in a.experiments()}
    ok, _ = facts.overview()
    assert len(ok) == 25
    for f in ok:
        assert f.source in registered, f.source
        assert (REPORTS.parent / f.source).is_file()
        assert f.locator


def test_sources_that_disagree_show_nothing(tmp_path, monkeypatch):
    root = copy_into(tmp_path, "reports")
    p = root / "reports/models/comparison/comparison_summary.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    data["thresholds"]["B"] = 0.5
    p.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setenv("CIP_ROOT", str(root))
    with pytest.raises(facts.FactError, match="disagree on the threshold"):
        facts.threshold("b")
    assert facts.threshold("a").value == 0.18


def test_missing_source_fails_one_fact_not_the_page(tmp_path, monkeypatch):
    root = copy_into(tmp_path, "reports")
    (root / "reports/statistical_analysis/summary.json").unlink()
    monkeypatch.setenv("CIP_ROOT", str(root))
    with pytest.raises(facts.FactError, match="run_statistical_analysis.py"):
        facts.rows("a")
    ok, failed = facts.overview()
    assert failed and ok
    assert all(isinstance(e, artefacts.ArtefactError) for e in failed)
    assert {f.id for f in ok} >= {"threshold_a", "threshold_b", "holdout_errors_a_at_0.5"}


def test_bad_values_are_refused(tmp_path, monkeypatch):
    root = copy_into(tmp_path, "reports")
    p = root / "reports/models/experiment_a/metrics.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    data["threshold"] = "0.18"
    p.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setenv("CIP_ROOT", str(root))
    with pytest.raises(facts.FactError, match="finite number"):
        facts.threshold("a")


def test_unknown_experiment_is_an_error():
    with pytest.raises(ValueError):
        facts.rows("c")
    with pytest.raises(ValueError):
        facts.rank_rho_across("phase9")


# ---------------------------------------------------------------- step 6.3 facts

@pytest.mark.parametrize("exp", ["a", "b"])
def test_methodology_facts_equal_their_sources(exp):
    audit = _json("audit/audit_summary.json")[FILE[exp]]
    raw = facts.raw_rows(exp).value
    assert raw == {"rows": audit["rows"], "empty_rows": audit["fully_empty_rows"],
                   "duplicate_rows": audit["exact_duplicate_rows"]}
    assert raw["rows"] - raw["empty_rows"] == facts.rows(exp).value

    s = _json("statistical_analysis/summary.json")[f"{FILE[exp]}_id"]["id_vs_churn"]
    assert facts.id_order(exp).value == {k: s[k] for k in ("effect_size", "ci_low", "ci_high")}

    cfg = _json(f"models/{DIR[exp]}/config.json")
    setup = facts.experiment_setup(exp).value
    assert setup["seed"] == cfg["settings"]["seed"]
    assert setup["holdout_share"] == cfg["settings"]["holdout_size"]
    assert setup["folds"] == cfg["settings"]["n_splits"]
    assert setup["models"] == cfg["settings"]["models"]
    assert (setup["training_portion"], setup["holdout"]) == (
        cfg["rows"]["training_portion"], cfg["rows"]["holdout"])

    sel = _json(f"models/{DIR[exp]}/selection.json")
    v = facts.selection(exp).value
    assert v["chosen"] == sel["chosen_model"] and v["tuned_params"] == sel["tuned_params"]
    assert v["within_1se"] == sel["candidates_within_1se"]

    lc = _json(f"models/{DIR[exp]}/leakage_checks.json")
    assert facts.label_permutation(exp).value["val_roc_auc_mean"] == \
        lc["label_permutation"]["val_roc_auc_mean"]
    assert facts.leakage(exp).value == {
        "id_not_in_features": lc["customer_id_not_in_features"],
        "ids_disjoint": lc["train_holdout_ids_disjoint"],
        "identical_feature_rows":
            lc["holdout_rows_with_identical_feature_row_in_training_portion"]}

    sh = _json(f"explainability/{DIR[exp]}/shap_summary.json")
    v = facts.shap_settings(exp).value
    assert (v["rows_explained"], v["background_rows"], v["bootstrap"]) == (
        sh["settings"]["n_explain"], sh["settings"]["n_background"],
        sh["settings"]["n_bootstrap"])
    assert v["additivity_error"] == sh["max_additivity_error"]["path_dependent_onehot"]


@pytest.mark.parametrize("exp", ["a", "b"])
def test_comparison_facts_equal_their_sources(exp):
    rank = [r for r in _csv("explainability/comparison/tables/rank_agreement.csv")
            if r["comparison"].startswith(f"within {KEY[exp]}:")]
    v = facts.rank_rho_within(exp).value
    assert v["low"] == min(float(r["rho"]) for r in rank)
    assert v["high"] == max(float(r["rho"]) for r in rank)
    cs = _json("explainability/comparison/comparison_summary.json")
    assert facts.steps_matching(exp).value == cs["steps_matching_phase2"][KEY[exp]]
    assert facts.shap_method_disagreement(exp).value == \
        cs["method_agreement"][KEY[exp]]["features_with_substantial_disagreement"]
    perf = {r["model"]: r for r in
            _csv("explainability/comparison/tables/performance_a_vs_b.csv")
            if r["experiment"] == KEY[exp]}
    for short, label in (("majority", "dummy_majority"), ("linear", "logistic_regression"),
                         ("final", "final: random_forest_tuned")):
        v = facts.holdout_error_rate(exp, short).value
        assert v["errors"] == int(perf[label]["holdout_errors"])
        assert v["rows"] == int(perf[label]["holdout_rows"])
        assert v["rate"] == pytest.approx(float(perf[label]["holdout_error_rate"]), abs=5e-7)


def test_relationship_fact_equals_its_source():
    row = next(r for r in
               _csv("statistical_analysis/relationship_comparison_train_vs_test.csv")
               if r["feature"] == "Tenure")
    v = facts.relationship("Tenure").value
    assert v["effect_size_a"] == float(row["effect_size_a"])
    assert v["effect_size_b"] == float(row["effect_size_b"])
    assert v["reversed"] is True and facts.relationship("Tenure").evidence == "S"
    with pytest.raises(facts.FactError, match="exactly one row"):
        facts.relationship("Shoe Size")


def test_model_check_settings_equal_the_manifest():
    from app_helpers import ROOT
    man = json.loads((ROOT / "app/model_manifest.json").read_text(encoding="utf-8"))
    v = facts.model_check_settings().value
    assert v["scikit_learn"] == man["environment"]["scikit-learn"]
    assert v["tolerance"] == man["tolerance"]["probability"]
    assert v["reference_inputs"] == {e: man["models"][e]["reference_inputs"]["count"]
                                     for e in "ab"}
    assert v["internal_cases"] == {e: man["models"][e]["internal_cases"]["count"]
                                   for e in "ab"}
    assert sum(v["internal_cases"].values()) == 25
    assert v["checks"] == 11 and v["required_checks"] == 10
    assert "case_ids" not in json.dumps(v) and "case_ids" not in json.dumps(man)


def test_new_facts_carry_the_register_labels():
    assert facts.raw_rows("a").evidence == "O"
    assert facts.id_order("a").evidence == "S"
    assert facts.rank_rho_within("a").evidence == "M"
    assert facts.steps_matching("b").evidence == "M"
    assert facts.shap_method_disagreement("a").evidence == "S"
    assert facts.holdout_error_rate("b", "linear").evidence == "O"


def test_error_counts_that_disagree_are_not_shown(tmp_path, monkeypatch):
    root = copy_into(tmp_path, "reports/models", "reports/explainability/comparison")
    p = root / "reports/explainability/comparison/tables/performance_a_vs_b.csv"
    text = p.read_text(encoding="utf-8").replace(
        "B,logistic_regression,12875,0.473709,0.895289,0.893217,0.903000,0.818515,0.826849,"
        "0.124701,1150,1077,2227", "B,logistic_regression,12875,0.473709,0.895289,0.893217,"
        "0.903000,0.818515,0.826849,0.124701,1150,1077,2226")
    p.write_text(text, encoding="utf-8")
    monkeypatch.setenv("CIP_ROOT", str(root))
    with pytest.raises(facts.FactError, match="disagree on the holdout errors"):
        facts.holdout_error_rate("b", "linear")
    assert facts.holdout_error_rate("a", "linear").value["errors"] == 9401


def test_bad_model_name_is_an_error():
    with pytest.raises(ValueError):
        facts.holdout_error_rate("a", "xgboost")
