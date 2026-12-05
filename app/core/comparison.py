"""Tables for the Experiment A vs B page, read from the saved Phase 1-4 outputs.

No Streamlit import here. Most numbers on this page already appear on the Data
Intelligence, Model Performance and Model Explainability pages, one experiment at a time.
This module brings them together and checks that the comparison tables saved in Phase 4
Stage 5 (`reports/explainability/comparison/`) agree with each experiment's own files:

- the dataset table agrees with the Phase 2 shift and relationship tables, and each
  churn-rate step agrees with the saved churn rate at every value;
- the performance table agrees with the Phase 3 headline table, and each error rate
  with its error counts;
- the importance ranks agree with each experiment's SHAP table, and every rank
  correlation is recomputed from the saved ranks;
- the method-agreement, interaction, PDP/ICE and threshold-crossing tables agree with
  each experiment's own Phase 4 files (through `explain.py`).

A disagreement raises `facts.FactError`, so the page shows "not available" for that
block. Nothing is pooled: every value keeps its experiment, and no number is computed
from the two experiments together except a difference or a rank correlation that was
already saved in Phase 2 or Stage 5.

Privacy: no CustomerID value or ID range is returned (ID results are effect sizes and
counts only), no row is returned, and threshold-crossing groups of fewer than
`explain.MIN_GROUP_ROWS` rows are left out.
"""

from __future__ import annotations

import pandas as pd

from app.core import artefacts, explain, facts, paths
from app.core import data_intel as di
from app.core import performance as perf
from app.core.explain import Table

EXPS = tuple(paths.EXPERIMENTS)            # ("a", "b")
NUMERIC = tuple(f for f in paths.FEATURES if f not in explain.CATEGORICAL)
# Rows of the Stage 5 performance table, by the names used on the page.
MODELS = {"dummy_majority": "Majority-class baseline",
          "logistic_regression": "Logistic regression",
          "final: random_forest_tuned": "Tuned random forest at 0.5"}
ACROSS = {"phase2": "across files: Phase 2 |effect|, A vs B",
          "phase3": "across files: Phase 3 permutation, A vs B",
          "phase4": "across files: Phase 4 mean |SHAP|, A vs B"}


def _load(artefact_id: str, exp: str | None = None) -> artefacts.Loaded:
    try:
        return artefacts.load(artefact_id, exp)
    except artefacts.ArtefactError as err:
        raise facts.FactError(str(err), err.artefact, err.exp) from err


def _key(exp: str) -> str:
    return paths.EXPERIMENTS[exp]["key"]


def _of(df: pd.DataFrame, exp: str) -> pd.DataFrame:
    return df[df["experiment"].astype(str) == _key(exp)]


def _spearman(x, y) -> float:
    """Spearman correlation of two sequences (average ranks for ties)."""
    return float(pd.Series(list(x), dtype=float).corr(pd.Series(list(y), dtype=float),
                                                      method="spearman"))


# --------------------------------------------------------------------------- A. summary

def performance() -> Table:
    """Baseline, linear model and final model of each experiment, on its own holdout.

    Every value is checked against the Phase 3 headline table; error counts against the
    saved error rate."""
    c = _load("compare.performance")
    h = perf.headline()
    hd = h.data
    rows = []
    for exp in EXPS:
        part = _of(c.data, exp)
        for model in list(MODELS) + [m for m in part["model"] if str(m).startswith("final @")]:
            r = facts._row(c, experiment=_key(exp), model=model)
            hr = hd[(hd["experiment"] == _key(exp)) & (hd["model"] == model)]
            if hr.empty:
                raise facts.FactError(f"`{h.sources[0]}` has no row for {model} in "
                                      f"{_key(exp)}.")
            hr = hr.iloc[0]
            for col in ("holdout_rows", "holdout_fp", "holdout_fn"):
                facts._agree(int(r[col]), int(hr[col]), f"{col} of {model}", c.source,
                             h.sources[0])
            for col in ("holdout_average_precision", "cv_average_precision", "holdout_f1",
                        "churn_rate"):
                if pd.notna(r[col]) or pd.notna(hr[col]):
                    facts._agree(round(float(r[col]), 6), round(float(hr[col]), 6),
                                 f"{col} of {model}", c.source, h.sources[0], tol=1e-6)
            errors = int(r["holdout_fp"]) + int(r["holdout_fn"])
            facts._agree(int(r["holdout_errors"]), errors, f"the errors of {model}",
                         c.source, c.source)
            facts._agree(round(float(r["holdout_error_rate"]), 6),
                         round(errors / int(r["holdout_rows"]), 6),
                         f"the error rate of {model}", c.source, c.source, tol=1e-6)
            rows.append({"exp": exp, "model": str(model), "rows": int(r["holdout_rows"]),
                         "churn_rate": float(r["churn_rate"]),
                         "cv_pr_auc": (float(r["cv_average_precision"])
                                       if pd.notna(r["cv_average_precision"]) else None),
                         "pr_auc": float(r["holdout_average_precision"]),
                         "f1": float(r["holdout_f1"]),
                         "fp": int(r["holdout_fp"]), "fn": int(r["holdout_fn"]),
                         "errors": errors, "error_rate": float(r["holdout_error_rate"])})
    return Table(pd.DataFrame(rows), (c.source, h.sources[0]))


def summary() -> dict:
    """The headline facts of each experiment, each from (and checked against) its own
    files, plus the saved difference in churn rates and the saved cross-file rank
    correlation."""
    p = performance().data
    out, settings_sources = {}, []
    for exp in EXPS:
        rate = facts.churn_rate(exp)
        final = p[(p["exp"] == exp) & (p["model"] == "final: random_forest_tuned")].iloc[0]
        linear = p[(p["exp"] == exp) & (p["model"] == "logistic_regression")].iloc[0]
        h = perf.holdout(exp).data.set_index("model").loc["random_forest_tuned"]
        facts._agree(int(h["fp"]) + int(h["fn"]), int(final["errors"]),
                     "the final model's holdout errors", perf.holdout(exp).sources[0],
                     "performance_a_vs_b.csv")
        thr = facts.threshold(exp)
        top3 = facts.top3_shap(exp)
        imp, _ = explain.importance(exp)
        facts._agree(list(imp.data["feature"].head(3)), list(top3.value), "the top three",
                     imp.sources[0], top3.source)
        out[exp] = {"rows": facts.rows(exp).value, "churn_rate": rate.value,
                    "holdout_rows": int(final["rows"]), "errors": int(final["errors"]),
                    "pr_auc": float(final["pr_auc"]), "linear_error_rate":
                        float(linear["error_rate"]), "threshold": thr.value,
                    "top3": list(top3.value),
                    "rules": facts.rules_label_agreement(exp).value,
                    "settings": perf.setup(exp)["tuned_params"]}
        settings_sources += [x for x in perf.setup(exp)["sources"]
                             if x.endswith("selection.json")]
    rho = rank_agreement()["rho"]
    return {"exp": out, "difference": di.churn_difference(),
            "rho_shap_across": rho[ACROSS["phase4"]],
            "same_settings": out["a"]["settings"] == out["b"]["settings"],
            "settings_sources": tuple(settings_sources),
            "sources": ("reports/statistical_analysis/summary.json",
                        *performance().sources,
                        *(facts.threshold(e).source for e in EXPS),
                        "reports/explainability/comparison/comparison_summary.json",
                        "reports/explainability/comparison/tables/rank_agreement.csv")}


# --------------------------------------------------------------------------- B. data

def dataset() -> Table:
    """Per feature: how far the two distributions differ, each file's relationship with
    churn (effect size and CI) and each file's largest churn-rate step. Checked against
    the Phase 2 shift and relationship tables."""
    c = _load("compare.dataset")
    sh = di.shift()
    rel = di.relationships()
    df = c.data.set_index("feature")
    if sorted(df.index) != sorted(paths.FEATURES):
        raise facts.FactError(f"`{c.source}` should list the ten model features.")
    s = sh.data.set_index("feature")
    r = rel.data.set_index("feature")
    for f in paths.FEATURES:
        facts._agree(round(float(df.loc[f, "shift_size"]), 6),
                     round(float(s.loc[f, "effect_size"]), 6), f"the shift of {f}", c.source,
                     sh.sources[0], tol=1e-6)
        for col in ("effect_size", "ci_low", "ci_high"):
            for exp in EXPS:
                facts._agree(round(float(df.loc[f, f"{col}_{exp}"]), 6),
                             round(float(r.loc[f, f"{col}_{exp}"]), 6),
                             f"{col} of {f} in {_key(exp)}", c.source, rel.sources[0],
                             tol=1e-6)
        facts._agree(str(df.loc[f, "direction_reversed"]).lower() == "true",
                     bool(r.loc[f, "direction_reversed"]), f"whether {f} reverses",
                     c.source, rel.sources[0])
    out = df.reindex(list(paths.FEATURES)).reset_index()
    return Table(out, (c.source, sh.sources[0], rel.sources[0]))


def rates_by_value(feature: str) -> Table:
    """Churn rate at every value of one feature, in each file (Phase 2). For a numeric
    feature, the rate change at each file's saved largest step is checked."""
    t = _load("stats.churn_rate_by_value_both")
    df = t.data[t.data["feature"] == feature].copy()
    if df.empty:
        raise facts.FactError(f"`{t.source}` has no rows for {feature}.")
    if feature in NUMERIC:
        df["value"] = df["value"].astype(float)
        df = df.sort_values("value")
        d = dataset().data.set_index("feature")
        rates = {exp: dict(zip(df["value"], df[f"rate_{exp}"])) for exp in EXPS}
        for exp in EXPS:
            step = d.loc[feature, f"churn_rate_step_{exp}"]
            if pd.isna(step):
                continue
            lo, hi = (float(x) for x in str(step).split("->"))
            facts._agree(round(rates[exp][hi] - rates[exp][lo], 5),
                         round(float(d.loc[feature, f"churn_rate_jump_{exp}"]), 5),
                         f"the churn-rate step of {feature} in {_key(exp)}", t.source,
                         "dataset_a_vs_b.csv", tol=2e-5)
    return Table(df.reset_index(drop=True), (t.source,))


def correlations() -> dict:
    """The strongest feature-to-feature Spearman correlations in each file (Phase 1;
    Churn left out)."""
    out, sources = {}, []
    for exp in EXPS:
        t = di.spearman(exp)
        m = t.data
        feats = [f for f in paths.FEATURES if f in m.index]
        if len(feats) != 10:
            raise facts.FactError(f"`{t.sources[0]}` should cover the ten features.")
        pairs = []
        for i, f1 in enumerate(feats):
            for f2 in feats[i + 1:]:
                v1, v2 = float(m.loc[f1, f2]), float(m.loc[f2, f1])
                facts._agree(round(v1, 9), round(v2, 9), f"the correlation of {f1} and {f2}",
                             t.sources[0], t.sources[0], tol=1e-9)
                pairs.append((f"{f1} × {f2}", v1))
        pairs.sort(key=lambda p: abs(p[1]), reverse=True)
        out[exp] = {"pairs": pairs[:3], "max_abs": abs(pairs[0][1])}
        sources.append(t.sources[0])
    out["sources"] = tuple(sources)
    return out


def rank_agreement() -> dict:
    """Rank correlations within and across the files (Stage 5), each recomputed here from
    the saved ranks in `importance_a_vs_b.csv`."""
    ra = _load("compare.rank_agreement")
    imp = _load("compare.importance")
    rho = {str(r["comparison"]): float(r["rho"]) for _, r in ra.data.iterrows()}
    d = {exp: _of(imp.data, exp).set_index("feature").reindex(list(paths.FEATURES))
         for exp in EXPS}
    cols = {"phase2": "phase2_rank", "phase3": "phase3_rf_permutation_rank",
            "phase4": "phase4_shap_rank"}
    for k, label in ACROSS.items():
        facts._agree(round(_spearman(d["a"][cols[k]], d["b"][cols[k]]), 4),
                     round(rho[label], 4), f"'{label}'", imp.source, ra.source, tol=1e-4)
    for exp in EXPS:
        X = _key(exp)
        for a_, b_, label in (("phase2", "phase4", f"within {X}: Phase 2 |effect| vs Phase 4 "
                                                   "mean |SHAP|"),
                              ("phase3", "phase4", f"within {X}: Phase 3 permutation vs "
                                                   "Phase 4 mean |SHAP|"),
                              ("phase2", "phase3", f"within {X}: Phase 2 |effect| vs Phase 3 "
                                                   "permutation")):
            facts._agree(round(_spearman(d[exp][cols[a_]], d[exp][cols[b_]]), 4),
                         round(rho[label], 4), f"'{label}'", imp.source, ra.source, tol=1e-4)
    return {"rho": rho, "features": int(ra.data["features"].iloc[0]),
            "sources": (ra.source, imp.source)}


def ranks() -> Table:
    """Each feature's rank in each experiment by Phase 2 |effect|, Phase 3 permutation
    and Phase 4 mean |SHAP|. The SHAP ranks are checked against each experiment's own
    SHAP table."""
    imp = _load("compare.importance")
    rows = []
    for exp in EXPS:
        own, _ = explain.importance(exp)          # checks the Stage 5 ranks too
        part = _of(imp.data, exp).set_index("feature")
        o = own.data.set_index("feature")
        for f in paths.FEATURES:
            facts._agree(int(part.loc[f, "phase4_shap_rank"]), int(o.loc[f, "rank"]),
                         f"the SHAP rank of {f}", imp.source, own.sources[0])
            rows.append({"exp": exp, "feature": f,
                         "phase2_measure": str(part.loc[f, "phase2_effect_measure"]),
                         "phase2_effect": float(part.loc[f, "phase2_abs_effect"]),
                         "phase2_rank": int(part.loc[f, "phase2_rank"]),
                         "perm_rank": int(part.loc[f, "phase3_rf_permutation_rank"]),
                         "shap": float(part.loc[f, "phase4_mean_abs_shap"]),
                         "shap_rank": int(part.loc[f, "phase4_shap_rank"])})
    return Table(pd.DataFrame(rows), (imp.source,))


# --------------------------------------------------------------------------- C/D. models

def methods() -> dict:
    """Path-dependent vs interventional SHAP in each experiment (Stage 2), checked
    against each experiment's own table."""
    c = _load("compare.method_agreement")
    out = {}
    for exp in EXPS:
        m = explain.method(exp)
        part = _of(c.data, exp).set_index("feature")
        own = m["data"].set_index("feature")
        for f in paths.FEATURES:
            facts._agree(str(part.loc[f, "substantial_disagreement"]).lower() == "true",
                         bool(own.loc[f, "substantial_disagreement"]),
                         f"whether the methods disagree on {f}", c.source, m["sources"][1])
            facts._agree(int(part.loc[f, "rank_interventional"]),
                         int(own.loc[f, "rank_interventional"]),
                         f"the interventional rank of {f}", c.source, m["sources"][1])
        out[exp] = {"rho": float(m["agreement"]["spearman_rank_correlation"]),
                    "flagged": sorted(m["agreement"]["features_with_substantial_disagreement"]),
                    "same_top3": bool(m["agreement"]["same_top3"]),
                    "rows": int(m["agreement"]["rows"])}
    out["sources"] = (c.source, *(f"reports/explainability/{paths.EXPERIMENTS[e]['dir']}/"
                                  "shap_summary.json" for e in EXPS))
    return out


def steps() -> Table:
    """Where each file's largest churn-rate step, SHAP step and PDP step fall (Stage 5),
    checked against each experiment's own step table."""
    c = _load("compare.steps")
    for exp in EXPS:
        explain.steps(exp)                        # cross-checks this table
    return Table(c.data.copy(), (c.source,))


def interactions() -> dict:
    """Interaction counts, the strongest pairs and the range of interaction shares in each
    experiment, checked against each experiment's own files."""
    c = _load("compare.interactions")
    ib = _load("compare.interaction_by_feature")
    out = {}
    for exp in EXPS:
        own = explain.interactions(exp)
        row = facts._row(c, experiment=_key(exp))
        top5 = [p.strip() for p in str(row["top5_pairs"]).split(";")]
        facts._agree(top5, list(own["data"]["pair"].head(5)), "the five strongest pairs",
                     c.source, own["sources"][0])
        shares = _of(ib.data, exp).set_index("feature")["interaction_share"].astype(float)
        mine = explain.interaction_by_feature(exp).data.set_index("feature")
        for f in paths.FEATURES:
            facts._agree(round(float(shares[f]), 6),
                         round(float(mine.loc[f, "interaction_share"]), 6),
                         f"the interaction share of {f}", ib.source,
                         "interaction_by_feature.csv", tol=1e-6)
        out[exp] = {"counts": own["counts"], "top5": top5,
                    "top_value": float(row["top_pair_mean_abs"]),
                    "with_support_calls": int(row["top5_pairs_with_support_calls"]),
                    "share_min": float(shares.min()), "share_max": float(shares.max()),
                    "shares": {f: float(shares[f]) for f in paths.FEATURES}}
    out["sources"] = (c.source, ib.source)
    return out


def pdp() -> Table:
    """The largest PDP step per feature and how the rows respond there (Stage 4), checked
    against each experiment's own summary."""
    c = _load("compare.pdp_ice")
    for exp in EXPS:
        explain.pdp_summary(exp)                  # cross-checks this table
    return Table(c.data.copy(), (c.source,))


def crossing() -> dict:
    """Threshold crossing in each experiment at its own threshold: the share of each
    correctly predicted group that one feature alone can move across, and how many rows
    no single feature can move. Groups under `explain.MIN_GROUP_ROWS` rows are left
    out."""
    c = _load("compare.crossing_by_feature")
    ov = _load("compare.threshold_overview")
    out = {}
    for exp in EXPS:
        own = explain.crossing(exp)               # also checks the overview table
        facts._agree(float(facts._row(ov, experiment=_key(exp))["threshold"]),
                     own["threshold"], "the threshold", ov.source, "metrics.json")
        part = _of(c.data, exp)
        part = part[part["outcome_at_threshold"].isin(own["groups"])]
        mine = own["data"].set_index(["feature", "outcome_at_threshold"])
        for _, r in part.iterrows():
            facts._agree(round(float(r["share_can_cross"]), 6),
                         round(float(mine.loc[(r["feature"], r["outcome_at_threshold"]),
                                              "share_can_cross"]), 6),
                         f"the crossing share of {r['feature']}", c.source, own["sources"][0],
                         tol=1e-6)
        out[exp] = {"data": part.reset_index(drop=True), "groups": own["groups"],
                    "no_single": own["no_single"], "hidden": own["hidden"],
                    "threshold": own["threshold"]}
    out["sources"] = (c.source, ov.source)
    return out


# --------------------------------------------------------------------------- E. integrity

def id_order() -> dict:
    """How strongly CustomerID order relates to churn in each file (effect sizes, runs
    and the within-class check only; no ID value)."""
    out = {}
    for exp in EXPS:
        f = facts.id_order(exp)
        t = di.id_order_tests(exp)
        out[exp] = {**f.value, "runs": t["runs"], "expected_runs": t["expected_runs"],
                    "max_within_class": t["max_within_class"]}
    out["sources"] = ("reports/statistical_analysis/summary.json",)
    return out


def spend_decimals() -> dict:
    """Total Spend decimals: in A they track churn and sit in one block of rows; B has no
    decimals at all. Only effect sizes, shares and counts are returned."""
    s = _load("stats.summary")
    a = facts._dig(s, "train_spend_precision", "decimals_vs_churn")
    b = facts._dig(s, "test_spend_precision")
    rounding = facts._dig(s, "train_total_spend_rounding_check")
    by_class = di.spend_decimals()
    block = di.spend_within_block()
    rel = dataset().data.set_index("feature").loc["Total Spend"]
    facts._agree(round(float(rounding["rank_biserial_before"]), 6),
                 round(float(rel["effect_size_a"]), 6), "Total Spend's effect size in A",
                 s.source, "dataset_a_vs_b.csv", tol=1e-6)
    return {"v": float(a["effect_size"]), "v_ci": (float(a["ci_low"]), float(a["ci_high"])),
            "b_note": str(b.get("note", "")),
            "rounding": {k: float(rounding[k]) for k in ("rank_biserial_before",
                                                         "rank_biserial_after",
                                                         "max_absolute_change")},
            "by_class": by_class.data, "block": block.data,
            "sources": (s.source, *by_class.sources, *block.sources)}


def rules() -> dict:
    """The nine exploratory training-file rules, described in both files (Phase 2).
    The two tables must list the same rules in the same order."""
    ra, rb = di.rules("a"), di.rules("b")
    if list(ra.data["rule"]) != list(rb.data["rule"]):
        raise facts.FactError("The two rule tables list different rules.")
    return {"a": ra.data, "b": rb.data,
            "agreement": {exp: facts.rules_label_agreement(exp).value for exp in EXPS},
            "sources": (*ra.sources, *rb.sources)}
