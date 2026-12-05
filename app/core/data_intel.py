"""Tables for the Data Intelligence page, read from the saved Phase 1-2 outputs.

No Streamlit import here. Each function reads registered outputs through `artefacts.py`,
reshapes them for display (renaming, ordering, dropping what must not be shown) and
returns a `Table`: the data plus the files it came from. Nothing is recomputed: the only
arithmetic is turning shares into percentages on the page and the cross-checks below.

Cross-checks: where two saved files describe the same thing (for example the rows in
the audit and in the statistics summary), both are read and must agree; otherwise a
`facts.FactError` is raised and the page shows "not available" for that block.

What is never returned:
- CustomerID values, including the edges of the CustomerID bands and the ID at which
  the Total Spend decimals start (bands are numbered 1-10 instead);
- any row-level record.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from app.core import artefacts, facts, paths

NUMERIC = ("Age", "Tenure", "Usage Frequency", "Support Calls", "Payment Delay",
           "Total Spend", "Last Interaction")
CATEGORICAL = ("Gender", "Subscription Type", "Contract Length")
FEATURES = NUMERIC + CATEGORICAL

# What the columns probably mean. The download has no documentation, so these are my
# reading of the column names (Phase 1 report, section 2), shown as assumptions.
MEANINGS = {
    "Age": "Customer age, probably in years",
    "Tenure": "Time as a customer, probably months",
    "Usage Frequency": "How often the service is used, probably per month",
    "Support Calls": "Number of support calls in some period",
    "Payment Delay": "Days the payment was late",
    "Total Spend": "Total amount spent; the currency is unknown",
    "Last Interaction": "Days since the last interaction",
    "Gender": "Customer gender",
    "Subscription Type": "Plan level",
    "Contract Length": "Billing or contract period",
}

CATEGORY_TABLES = {"Gender": "eda.churn_rate_gender",
                   "Subscription Type": "eda.churn_rate_subscription_type",
                   "Contract Length": "eda.churn_rate_contract_length"}


@dataclass(frozen=True)
class Table:
    data: pd.DataFrame
    sources: tuple[str, ...]


def _load(artefact_id: str, exp: str | None = None) -> artefacts.Loaded:
    try:
        return artefacts.load(artefact_id, exp)
    except facts.FactError:
        raise
    except artefacts.ArtefactError as err:
        raise facts.FactError(str(err), err.artefact, err.exp) from err


def _check_features(df: pd.DataFrame, col: str, source: str, expected=FEATURES) -> None:
    found = set(df[col].astype(str))
    if found != set(expected):
        raise facts.FactError(f"`{source}` should describe exactly the features "
                              f"{', '.join(expected)}; found {', '.join(sorted(found))}.")


def _order(df: pd.DataFrame, col: str = "feature", order=FEATURES) -> pd.DataFrame:
    rank = {f: i for i, f in enumerate(order)}
    return df.sort_values(col, key=lambda s: s.map(rank)).reset_index(drop=True)


# --------------------------------------------------------------------------- overview

def target_counts(exp: str) -> Table:
    """Stayed and churned counts (the one empty row is left out), checked against Phase 2."""
    t = _load("audit.target_distribution", exp)
    df = t.data.dropna(subset=["Churn"]).copy()
    df["Churn"] = df["Churn"].astype(int)
    df = df.sort_values("Churn").reset_index(drop=True)
    if list(df["Churn"]) != [0, 1]:
        raise facts.FactError(f"`{t.source}` should have one row for each class.")
    s = _load("stats.summary")
    node = s.data["churn_prevalence"][paths.EXPERIMENTS[exp]["file"]]
    facts._agree(int(df.loc[1, "count"]), int(node["churners"]), "the number of churners",
                 t.source, s.source)
    facts._agree(int(df["count"].sum()), int(node["n"]), "the number of rows",
                 t.source, s.source)
    out = pd.DataFrame({"class": ["Stayed", "Churned"], "count": df["count"].astype(int)})
    return Table(out, (t.source, s.source))


def dictionary(exp: str) -> Table:
    """Type, range or levels, and likely meaning of each feature in this file."""
    num = _load("audit.numeric_summary", exp)
    cat = _load("audit.categorical_values", exp)
    _check_features(num.data, "column", num.source, NUMERIC)
    rows = []
    for f in NUMERIC:
        r = num.data[num.data["column"] == f].iloc[0]
        whole = int(r["non_integer_values"]) == 0
        rows.append({"feature": f, "type": "whole number" if whole else "number",
                     "values": f"{r['min']:g} to {r['max']:g}", "meaning": MEANINGS[f]})
    levels = cat.data.dropna(subset=["value"])
    for f in CATEGORICAL:
        vals = levels[levels["column"] == f]["value"].astype(str).tolist()
        if not vals:
            raise facts.FactError(f"`{cat.source}` has no values for {f}.")
        rows.append({"feature": f, "type": "category", "values": ", ".join(sorted(vals)),
                     "meaning": MEANINGS[f]})
    return Table(pd.DataFrame(rows), (num.source, cat.source))


def audit_overview(exp: str) -> dict:
    """Counts from the Phase 1 audit summary: size, missing values and duplicates.

    Only counts are returned. The audit also stores the CustomerID range, which is a
    CustomerID value and is left out.
    """
    a = _load("audit.summary")
    node = a.data.get(paths.EXPERIMENTS[exp]["file"])
    if not isinstance(node, dict):
        raise facts.FactError(f"`{a.source}` has no section for this file.")
    keys = ("rows", "columns", "fully_empty_rows", "rows_with_any_missing",
            "exact_duplicate_rows", "duplicate_rows_ignoring_id", "repeated_ids", "missing_ids")
    try:
        out = {k: int(node[k]) for k in keys}
    except (KeyError, TypeError, ValueError) as err:
        raise facts.FactError(f"`{a.source}` is missing an audit count ({err}).") from err
    facts._agree(out["rows"] - out["fully_empty_rows"], facts.rows(exp).value,
                 "the rows left after cleaning", a.source,
                 "reports/statistical_analysis/summary.json")
    out["source"] = a.source
    return out


# --------------------------------------------------------------------------- data quality

def column_profile(exp: str) -> Table:
    """Type as read, missing values and distinct values for each feature."""
    p = _load("audit.column_profile", exp)
    df = p.data[p.data["column"].isin(FEATURES)].copy()
    _check_features(df, "column", p.source)
    df = _order(df, "column")
    return Table(df[["column", "dtype", "missing", "n_unique"]], (p.source,))


def numeric_quality(exp: str) -> Table:
    """Range, quartiles, negative and non-whole values, and the 1.5 x IQR check."""
    n = _load("audit.numeric_summary", exp)
    q = _load("eda.iqr_outliers", exp)
    _check_features(n.data, "column", n.source, NUMERIC)
    _check_features(q.data, "feature", q.source, NUMERIC)
    df = n.data.merge(q.data[["feature", "lower_fence", "upper_fence", "outliers"]],
                      left_on="column", right_on="feature")
    for _, r in df.iterrows():
        facts._agree(int(r["iqr_outliers"]), int(r["outliers"]),
                     f"the outliers in {r['column']}", n.source, q.source)
    rows = facts.rows(exp).value
    if set(df["count"].astype(int)) != {rows}:
        raise facts.FactError(f"`{n.source}` counts don't match the {rows:,} rows after "
                              "cleaning.")
    df = _order(df.drop(columns="feature"), "column", NUMERIC)
    cols = ["column", "min", "q1", "median", "q3", "max", "negative_values",
            "non_integer_values", "lower_fence", "upper_fence", "outliers"]
    return Table(df[cols], (n.source, q.source))


def categorical_quality(exp: str) -> Table:
    """Each category's count, and whether a case or spacing variant was found."""
    c = _load("audit.categorical_values", exp)
    df = c.data.dropna(subset=["value"]).copy()
    _check_features(df, "column", c.source, CATEGORICAL)
    df = _order(df, "column", CATEGORICAL)
    return Table(df[["column", "value", "count", "case_or_space_variant"]], (c.source,))


# --------------------------------------------------------------------------- features

def band_label(interval: str, feature: str) -> str:
    """'(17.953, 22.7]' -> '18–22' for whole-number features (the band holds 18 to 22).

    Total Spend has decimals in the training file, so its bands are shown as
    '190–280', meaning above 190 up to and including 280 (the first starts at 100,
    the smallest value).
    """
    import math
    try:
        lo, hi = (float(x) for x in interval.strip("(]").split(","))
    except ValueError as err:
        raise facts.FactError(f"Unexpected band label {interval!r} for {feature}.") from err
    if feature == "Total Spend":
        return f"{math.ceil(lo):g}–{hi:g}"
    return f"{math.floor(lo) + 1:g}–{math.floor(hi):g}"


def binned_distribution(exp: str, feature: str) -> Table:
    """Rows and churn rate per value (or per band of values, for wide numeric features)."""
    t = _load("audit.churn_rate_by_value", exp)
    df = t.data[t.data["feature"] == feature][["value", "n", "target_rate"]].copy()
    if df.empty:
        raise facts.FactError(f"`{t.source}` has no rows for {feature}.")
    facts._agree(int(df["n"].sum()), facts.rows(exp).value, f"the rows counted for {feature}",
                 t.source, "reports/statistical_analysis/summary.json")
    if feature in NUMERIC:
        if str(df["value"].iloc[0]).startswith("("):
            # Bands such as "(17.953, 22.7]": keep the file's order (it is sorted).
            df["label"] = [band_label(v, feature) for v in df["value"].astype(str)]
        else:
            df["value"] = pd.to_numeric(df["value"])
            df = df.sort_values("value")
            df["label"] = df["value"].map(lambda v: f"{v:g}")
    else:
        df["label"] = df["value"].astype(str)
    return Table(df.reset_index(drop=True), (t.source,))


def rate_by_value(exp: str, feature: str) -> Table:
    """Churn rate at every single value of a whole-number feature, for this file only.

    The saved table holds both files side by side; only this experiment's column is
    returned, so the files are never mixed.
    """
    if feature not in NUMERIC or feature == "Total Spend":
        raise ValueError("Only whole-number features have one row per value.")
    t = _load("stats.churn_rate_by_value_both")
    col = f"rate_{exp}"
    df = t.data[t.data["feature"] == feature][["value", col]].copy()
    if df.empty:
        raise facts.FactError(f"`{t.source}` has no rows for {feature}.")
    df["value"] = pd.to_numeric(df["value"])
    df = df.sort_values("value").reset_index(drop=True)
    out = pd.DataFrame({"value": df["value"], "rate": df[col]})
    return Table(out, (t.source + f" (column {col} only)",))


def largest_step(exp: str, feature: str) -> tuple[pd.Series | None, str]:
    """The largest churn-rate step between neighbouring values (with its 95% CI), and
    the file it came from. None when the file lists no step for this feature."""
    t = _load("stats.largest_steps", exp)
    df = t.data[t.data["feature"] == feature]
    if df.empty:
        return None, t.source
    return df.loc[df["jump"].abs().idxmax()], t.source


def category_rates(exp: str, feature: str) -> Table:
    t = _load(CATEGORY_TABLES[feature], exp)
    df = t.data[["value", "n", "rate", "ci_low", "ci_high"]].copy()
    facts._agree(int(df["n"].sum()), facts.rows(exp).value, f"the rows counted for {feature}",
                 t.source, "reports/statistical_analysis/summary.json")
    return Table(df.reset_index(drop=True), (t.source,))


def churned_vs_stayed(exp: str) -> Table:
    """Median and range of each numeric feature, separately for stayed and churned."""
    t = _load("eda.summary_by_churn", exp)
    _check_features(t.data, "feature", t.source, NUMERIC)
    df = _order(t.data, order=NUMERIC)
    return Table(df[["feature", "median_churn_0", "median_churn_1", "min_churn_0",
                     "max_churn_0", "min_churn_1", "max_churn_1"]], (t.source,))


# --------------------------------------------------------------------------- statistics

def feature_tests(exp: str) -> Table:
    t = _load("stats.feature_tests", exp)
    _check_features(t.data, "feature", t.source)
    cols = ["feature", "test", "effect_size_name", "effect_size", "ci_low", "ci_high",
            "magnitude", "p_value"]
    if "p_holm" in t.data.columns:
        cols.append("p_holm")
    df = _order(t.data)[cols]
    bad = df[(df["ci_low"] > df["effect_size"]) | (df["effect_size"] > df["ci_high"])]
    if not bad.empty:
        raise facts.FactError(f"`{t.source}`: an effect size lies outside its own interval "
                              f"({', '.join(bad['feature'])}).")
    return Table(df, (t.source,))


def spearman(exp: str) -> Table:
    t = _load("eda.spearman", exp)
    df = t.data.set_index("feature")
    names = list(FEATURES) + ["Churn"]
    if set(df.index) != set(names) or not set(names) <= set(df.columns):
        raise facts.FactError(f"`{t.source}` should be a square table of the 10 features "
                              "and Churn.")
    df = df.loc[names, names].astype(float)
    if not (df.values == df.values.T).all():
        raise facts.FactError(f"`{t.source}` is not symmetric.")
    return Table(df, (t.source,))


def vif(exp: str) -> Table:
    t = _load("eda.vif", exp)
    _check_features(t.data, "feature", t.source)
    return Table(_order(t.data)[["feature", "vif"]], (t.source,))


# --------------------------------------------------------------------------- integrity

def id_bands(exp: str) -> Table:
    """Churn rate in ten equal bands of CustomerID order, numbered 1-10.

    The band edges are CustomerID values, so they are dropped.
    """
    t = _load("stats.id_band_rates", exp)
    df = t.data.reset_index(drop=True)
    if len(df) != 10:
        raise facts.FactError(f"`{t.source}` should have 10 bands; found {len(df)}.")
    facts._agree(int(df["n"].sum()), facts.rows(exp).value, "the rows in the ID bands",
                 t.source, "reports/statistical_analysis/summary.json")
    out = pd.DataFrame({"band": range(1, 11), "n": df["n"].astype(int), "rate": df["rate"],
                        "ci_low": df["ci_low"], "ci_high": df["ci_high"]})
    return Table(out, (t.source + " (band edges not shown)",))


def id_order_tests(exp: str) -> dict:
    """Runs test and within-class check from the Phase 2 summary."""
    s = _load("stats.summary")
    node = s.data.get(f"{paths.EXPERIMENTS[exp]['file']}_id")
    if not isinstance(node, dict):
        raise facts.FactError(f"`{s.source}` has no CustomerID section for this file.")
    rt = node.get("runs_test", {})
    return {"runs": int(rt["runs"]), "expected_runs": float(rt["expected_runs"]),
            "max_within_class": float(node["max_abs_within_class_spearman"]),
            "source": s.source}


def spend_decimals() -> Table:
    """Training file only: share of Total Spend values with decimals, by class."""
    t = _load("stats.spend_decimals_by_churn")
    df = t.data.sort_values("Churn").reset_index(drop=True)
    out = pd.DataFrame({"class": ["Stayed", "Churned"], "n": df["n"].astype(int),
                        "share": df["rate"], "ci_low": df["ci_low"], "ci_high": df["ci_high"]})
    facts._agree(int(out["n"].sum()), facts.rows("a").value, "the rows in the decimals table",
                 t.source, "reports/statistical_analysis/summary.json")
    return Table(out, (t.source,))


def spend_within_block() -> Table:
    """Decimals vs churn inside each block of rows (before / from the batch boundary).

    The ID at the boundary is a CustomerID value, so the blocks are named, not numbered.
    """
    t = _load("stats.spend_decimals_within_block")
    if len(t.data) != 2:
        raise facts.FactError(f"`{t.source}` should have two blocks.")
    df = t.data.reset_index(drop=True)
    out = pd.DataFrame({
        "block": ["Before the batch boundary", "From the batch boundary on"],
        "n": df["n"].astype(int), "churn_rate": df["churn_rate"],
        "decimals_stayed": df["decimal_share_churn_0"],
        "decimals_churned": df["decimal_share_churn_1"],
        "cramers_v": df["cramers_v"], "ci_low": df["ci_low"], "ci_high": df["ci_high"],
        "p_value": df["p_value"]})
    return Table(out, (t.source + " (block boundary not shown)",))


def rules(exp: str) -> Table:
    """The nine exploratory training-file rules, described in this file, plus their union."""
    t = _load("stats.rules_described", exp)
    df = t.data.reset_index(drop=True)
    union = df[df["rule"].astype(str).str.startswith("ANY rule")]
    single = df.drop(union.index)
    if len(single) != 9 or len(union) != 1:
        raise facts.FactError(f"`{t.source}` should list nine rules and their union.")
    agreement = facts.rules_label_agreement(exp).value
    facts._agree(float(union["label_agreement"].iloc[0]), agreement["agreement"],
                 "how often the nine rules match the labels", t.source,
                 "reports/statistical_analysis/summary.json", tol=1e-5)
    single = single.assign(kind=["single feature" if " and " not in r else "two features"
                                 for r in single["rule"]])
    cols = ["rule", "kind", "rows_flagged", "coverage", "churn_rate_flagged", "ci_low",
            "ci_high", "churn_rate_not_flagged"]
    return Table(pd.concat([single[cols], union.assign(kind="any of the nine")[cols]],
                           ignore_index=True), (t.source,))


# --------------------------------------------------------------------------- A vs B

def churn_difference() -> dict:
    """B's churn rate minus A's, with its 95% CI (Phase 2), checked against each rate."""
    s = _load("stats.summary")
    node = s.data.get("churn_prevalence", {}).get("difference_test_minus_train")
    if not isinstance(node, dict):
        raise facts.FactError(f"`{s.source}` has no churn-rate difference.")
    out = {k: float(node[k]) for k in ("difference", "ci_low", "ci_high")}
    facts._agree(float(node["p1"]), facts.churn_rate("b").value["rate"],
                 "Experiment B's churn rate", s.source, s.source)
    facts._agree(float(node["p2"]), facts.churn_rate("a").value["rate"],
                 "Experiment A's churn rate", s.source, s.source)
    facts._agree(out["difference"], float(node["p1"]) - float(node["p2"]),
                 "the difference in churn rates", s.source, s.source, tol=1e-9)
    out["source"] = s.source
    return out


SHARED_ID_FIELDS = ("Age", "Gender", "Churn")


def shared_ids() -> dict:
    """How many CustomerID numbers occur in both files, and how often those rows agree.

    Counts and shares only; no CustomerID value is returned.
    """
    a = _load("audit.summary")
    node = a.data.get("train_vs_test")
    if not isinstance(node, dict):
        raise facts.FactError(f"`{a.source}` has no comparison of the two files.")
    try:
        out = {"shared": int(node["shared_ids"]),
               "matching_rows": int(node["test_rows_matching_a_train_row_ignoring_id"]),
               "agreement": {f: float(node["shared_id_agreement"][f])
                             for f in SHARED_ID_FIELDS}}
    except (KeyError, TypeError, ValueError) as err:
        raise facts.FactError(f"`{a.source}` is missing a shared-ID count ({err}).") from err
    out["source"] = a.source
    return out


def shift() -> Table:
    t = _load("stats.distribution_shift")
    _check_features(t.data, "feature", t.source)
    cols = ["feature", "test", "effect_size_name", "effect_size", "magnitude", "median_a",
            "median_b", "ci_low", "ci_high", "p_holm"]
    return Table(_order(t.data)[[c for c in cols if c in t.data.columns]], (t.source,))


def relationships() -> Table:
    t = _load("stats.relationship_comparison")
    _check_features(t.data, "feature", t.source)
    df = _order(t.data)
    df["direction_reversed"] = df["direction_reversed"].astype(str).str.lower() == "true"
    return Table(df[["feature", "effect_size_name", "effect_size_a", "ci_low_a", "ci_high_a",
                     "effect_size_b", "ci_low_b", "ci_high_b", "direction_reversed"]],
                 (t.source,))
