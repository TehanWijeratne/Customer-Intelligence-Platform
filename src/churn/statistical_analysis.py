"""Statistical tests, effect sizes and the Phase 2 investigations.

Design notes:
- Every test returns an effect size next to its p-value. With 64k-440k rows
  almost any difference is "significant", so the effect size is what tells
  me whether a difference matters.
- Confidence intervals: Wilson for proportions, Newcombe for differences in
  proportions, Hanley-McNeil for rank-biserial correlation, and a seeded
  percentile bootstrap for Cramer's V.
- No function changes its input DataFrame.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import confint_proportions_2indep, proportion_confint

SEED = 42
ALPHA = 0.05


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

def wilson_ci(successes: int, n: int, alpha: float = ALPHA) -> tuple[float, float]:
    """Wilson score interval for a proportion. Works well near 0 and 1."""
    if n == 0:
        return (np.nan, np.nan)
    low, high = proportion_confint(successes, n, alpha=alpha, method="wilson")
    return float(low), float(high)


def rate_table(df: pd.DataFrame, group: str | pd.Series, target: str) -> pd.DataFrame:
    """Target rate with a Wilson CI for each group."""
    g = df.groupby(group, observed=True)[target].agg(["size", "sum"])
    g.columns = ["n", "positives"]
    g["rate"] = g["positives"] / g["n"]
    cis = [wilson_ci(int(p), int(n)) for p, n in zip(g["positives"], g["n"])]
    g["ci_low"] = [c[0] for c in cis]
    g["ci_high"] = [c[1] for c in cis]
    return g.reset_index()


def proportion_difference(x1: int, n1: int, x2: int, n2: int,
                          alpha: float = ALPHA) -> dict:
    """Difference p1 - p2 with a Newcombe (hybrid score) CI."""
    low, high = confint_proportions_2indep(x1, n1, x2, n2, method="newcomb",
                                           compare="diff", alpha=alpha)
    return {"p1": x1 / n1, "p2": x2 / n2, "difference": x1 / n1 - x2 / n2,
            "ci_low": float(low), "ci_high": float(high)}


def _cramers_v_from_table(table: np.ndarray) -> float:
    """Cramer's V from a contingency table (no bias correction; with these
    sample sizes the correction changes V by less than 0.001)."""
    n = table.sum()
    if n == 0 or min(table.shape) < 2:
        return np.nan
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    return float(np.sqrt(chi2 / (n * (min(table.shape) - 1))))


def cramers_v_bootstrap_ci(a: pd.Series, b: pd.Series, n_boot: int = 200,
                           seed: int = SEED, alpha: float = ALPHA) -> tuple[float, float]:
    """Percentile bootstrap CI for Cramer's V. Uses integer codes and
    bincount so each resample is fast even with 440k rows."""
    a_codes, a_levels = pd.factorize(a, sort=True)
    b_codes, b_levels = pd.factorize(b, sort=True)
    k_a, k_b = len(a_levels), len(b_levels)
    flat = a_codes * k_b + b_codes
    rng = np.random.default_rng(seed)
    vs = []
    for _ in range(n_boot):
        sample = flat[rng.integers(0, flat.size, flat.size)]
        table = np.bincount(sample, minlength=k_a * k_b).reshape(k_a, k_b)
        table = table[table.sum(axis=1) > 0][:, table.sum(axis=0) > 0]
        vs.append(_cramers_v_from_table(table))
    return (float(np.nanquantile(vs, alpha / 2)), float(np.nanquantile(vs, 1 - alpha / 2)))


def chi_square_test(a: pd.Series, b: pd.Series, n_boot: int = 200,
                    seed: int = SEED) -> dict:
    """Chi-square test of independence plus Cramer's V with a bootstrap CI.

    Also reports the smallest expected cell count, because the chi-square
    approximation needs expected counts of roughly 5 or more.
    """
    table = pd.crosstab(a, b).to_numpy()
    chi2, p, dof, expected = stats.chi2_contingency(table, correction=False)
    low, high = cramers_v_bootstrap_ci(a, b, n_boot=n_boot, seed=seed)
    return {"test": "chi-square", "statistic": float(chi2), "dof": int(dof),
            "p_value": float(p), "effect_size_name": "Cramer's V",
            "effect_size": _cramers_v_from_table(table), "ci_low": low, "ci_high": high,
            "min_expected_count": float(expected.min()), "n": int(table.sum())}


def rank_biserial_test(x_pos: pd.Series, x_neg: pd.Series, alpha: float = ALPHA) -> dict:
    """Mann-Whitney U test with rank-biserial correlation r = 2*AUC - 1.

    AUC here is P(random positive > random negative) + 0.5 * P(tie).
    r > 0 means the positive group (e.g. churners) tends to have higher values.
    The CI uses the Hanley-McNeil standard error for AUC, which assumes
    continuous data, so with heavy ties it is an approximation.
    """
    x_pos, x_neg = np.asarray(x_pos, float), np.asarray(x_neg, float)
    n1, n2 = x_pos.size, x_neg.size
    res = stats.mannwhitneyu(x_pos, x_neg, alternative="two-sided", method="asymptotic")
    auc = res.statistic / (n1 * n2)
    q1, q2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc)
    se = np.sqrt((auc * (1 - auc) + (n1 - 1) * (q1 - auc ** 2)
                  + (n2 - 1) * (q2 - auc ** 2)) / (n1 * n2))
    z = stats.norm.ppf(1 - alpha / 2)
    auc_low, auc_high = max(auc - z * se, 0.0), min(auc + z * se, 1.0)
    return {"test": "Mann-Whitney U", "statistic": float(res.statistic), "dof": np.nan,
            "p_value": float(res.pvalue), "effect_size_name": "rank-biserial r",
            "effect_size": float(2 * auc - 1), "ci_low": float(2 * auc_low - 1),
            "ci_high": float(2 * auc_high - 1), "median_pos": float(np.median(x_pos)),
            "median_neg": float(np.median(x_neg)), "n": int(n1 + n2)}


def rank_biserial_bootstrap_ci(x: pd.Series, y: pd.Series, n_boot: int = 200,
                               seed: int = SEED, alpha: float = ALPHA) -> tuple[float, float]:
    """Percentile bootstrap CI for rank-biserial r (feature x, binary label y).

    Used only to check the Hanley-McNeil interval, which assumes continuous
    data, against an interval that makes no such assumption. Rows are
    resampled with the label attached, so class sizes vary as they would in a
    new sample.
    """
    x, y = np.asarray(x, float), np.asarray(y).astype(int)
    rng = np.random.default_rng(seed)
    rs = []
    for _ in range(n_boot):
        i = rng.integers(0, x.size, x.size)
        xs, ys = x[i], y[i]
        n1, n0 = int(ys.sum()), int((1 - ys).sum())
        u = stats.mannwhitneyu(xs[ys == 1], xs[ys == 0], method="asymptotic").statistic
        rs.append(2 * u / (n1 * n0) - 1)
    return (float(np.quantile(rs, alpha / 2)), float(np.quantile(rs, 1 - alpha / 2)))


def ci_method_checks(df: pd.DataFrame, numeric: list[str], categorical: list[str],
                     target: str, seeds: tuple[int, ...] = (1, 2, 3, 4, 5),
                     n_boot: int = 200) -> dict[str, pd.DataFrame]:
    """Two checks on the CI methods used in this phase.

    1. Hanley-McNeil vs bootstrap CI for rank-biserial r (how much do ties matter?).
    2. Cramer's V bootstrap CI recomputed with several seeds (how much do the
       bounds move because only `n_boot` resamples are used?).
    """
    rows = []
    pos, neg = df[df[target] == 1], df[df[target] == 0]
    for f in numeric:
        hm = rank_biserial_test(pos[f], neg[f])
        lo, hi = rank_biserial_bootstrap_ci(df[f], df[target], n_boot=n_boot)
        rows.append({"feature": f, "r": hm["effect_size"], "hm_low": hm["ci_low"],
                     "hm_high": hm["ci_high"], "boot_low": lo, "boot_high": hi,
                     "width_ratio_hm_to_boot": (hm["ci_high"] - hm["ci_low"]) / (hi - lo),
                     "max_bound_difference": max(abs(hm["ci_low"] - lo),
                                                 abs(hm["ci_high"] - hi))})
    seed_rows = []
    for f in categorical:
        cis = np.array([cramers_v_bootstrap_ci(df[f], df[target], n_boot=n_boot, seed=s)
                        for s in seeds])
        seed_rows.append({"feature": f, "seeds": len(seeds),
                          "low_min": cis[:, 0].min(), "low_max": cis[:, 0].max(),
                          "high_min": cis[:, 1].min(), "high_max": cis[:, 1].max(),
                          "max_bound_spread": max(np.ptp(cis[:, 0]), np.ptp(cis[:, 1]))})
    return {"rank_biserial": pd.DataFrame(rows), "cramers_v_seeds": pd.DataFrame(seed_rows)}


def runs_test(sequence: pd.Series | np.ndarray) -> dict:
    """Wald-Wolfowitz runs test for a 0/1 sequence.

    A 'run' is a block of identical values. If the order is random, the number
    of runs is close to its expected value. Far fewer runs than expected means
    the labels are clumped together, e.g. because the file was sorted.
    """
    s = np.asarray(sequence).astype(int)
    n1, n0 = int(s.sum()), int((1 - s).sum())
    n = n1 + n0
    if n1 == 0 or n0 == 0:
        raise ValueError("Runs test needs both values in the sequence.")
    runs = int((np.diff(s) != 0).sum() + 1)
    expected = 2 * n1 * n0 / n + 1
    var = 2 * n1 * n0 * (2 * n1 * n0 - n) / (n ** 2 * (n - 1))
    z = (runs - expected) / np.sqrt(var)
    return {"runs": runs, "expected_runs": float(expected), "z": float(z),
            "p_value": float(2 * stats.norm.sf(abs(z))),
            "runs_ratio": float(runs / expected)}


def longest_runs(df: pd.DataFrame, id_col: str, target: str) -> pd.DataFrame:
    """Longest unbroken block of each label when rows are sorted by ID.

    In a randomly ordered file of this size the longest block of one label is
    a few dozen rows at most; a block of thousands means rows were grouped.
    """
    ordered = df.sort_values(id_col)
    labels = ordered[target].to_numpy()
    ids = ordered[id_col].to_numpy()
    run_id = np.concatenate([[0], np.cumsum(np.diff(labels) != 0)])
    runs = pd.DataFrame({"run": run_id, "label": labels, "id": ids})
    summary = runs.groupby("run").agg(label=("label", "first"), length=("id", "size"),
                                      start_id=("id", "min"), end_id=("id", "max"))
    best = summary.loc[summary.groupby("label")["length"].idxmax()]
    return best.reset_index(drop=True)


def run_vs_rest(df: pd.DataFrame, id_col: str, target: str,
                features: list[str]) -> pd.DataFrame:
    """For the longest block of each label, compare the rows inside the block
    with rows of the same label outside it (KS D per numeric feature).

    Small D means the block holds the same kind of customers as the rest of
    that label, i.e. the block is only about row order. Large D would mean
    the block was generated or selected differently.
    """
    runs = longest_runs(df, id_col, target)
    rows = []
    for r in runs.itertuples():
        same = df[df[target] == r.label]
        inside = same[same[id_col].between(r.start_id, r.end_id)]
        outside = same[~same[id_col].between(r.start_id, r.end_id)]
        if len(outside) == 0:
            continue
        for f in features:
            rows.append({"label": r.label, "feature": f, "n_inside": len(inside),
                         "n_outside": len(outside),
                         "ks_d": ks_test(inside[f], outside[f])["effect_size"],
                         "median_inside": float(inside[f].median()),
                         "median_outside": float(outside[f].median())})
    return pd.DataFrame(rows)


def ks_test(a: pd.Series, b: pd.Series) -> dict:
    """Two-sample Kolmogorov-Smirnov test. D is the largest gap between the
    two cumulative distributions (0 = same, 1 = no overlap)."""
    res = stats.ks_2samp(a, b, method="asymp")
    return {"test": "Kolmogorov-Smirnov", "statistic": float(res.statistic),
            "p_value": float(res.pvalue), "effect_size_name": "KS D",
            "effect_size": float(res.statistic)}


def holm_adjust(p_values: pd.Series) -> pd.Series:
    """Holm-adjusted p-values (controls the chance of any false positive)."""
    p = pd.Series(p_values, dtype=float)
    adjusted = multipletests(p.to_numpy(), alpha=ALPHA, method="holm")[1]
    return pd.Series(adjusted, index=p.index)


def magnitude_label(effect: float, kind: str) -> str:
    """Rough verbal label for an effect size (Cohen-style rules of thumb).

    These cut-offs are conventions, not laws; I use them only to make tables
    easier to scan.
    """
    e = abs(effect)
    cuts = {"cramers_v": (0.1, 0.3, 0.5), "rank_biserial": (0.1, 0.3, 0.5),
            "ks": (0.1, 0.2, 0.3)}[kind]
    if e < cuts[0]:
        return "negligible"
    if e < cuts[1]:
        return "small"
    if e < cuts[2]:
        return "medium"
    return "large"


# ---------------------------------------------------------------------------
# Feature vs churn (one dataset at a time)
# ---------------------------------------------------------------------------

def feature_target_tests(df: pd.DataFrame, numeric: list[str], categorical: list[str],
                         target: str) -> pd.DataFrame:
    """Test every feature against the target and Holm-adjust the p-values."""
    rows = []
    pos, neg = df[df[target] == 1], df[df[target] == 0]
    for f in numeric:
        r = rank_biserial_test(pos[f], neg[f])
        rows.append({"feature": f, **r,
                     "magnitude": magnitude_label(r["effect_size"], "rank_biserial")})
    for f in categorical:
        r = chi_square_test(df[f], df[target])
        rows.append({"feature": f, **r,
                     "magnitude": magnitude_label(r["effect_size"], "cramers_v")})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm_adjust(out["p_value"])
    return out


# ---------------------------------------------------------------------------
# Investigation A: CustomerID
# ---------------------------------------------------------------------------

def id_investigation(df: pd.DataFrame, id_col: str, target: str,
                     features: list[str], n_bands: int = 10) -> dict:
    """Is the ID linked to churn, and is that link an ordering artefact?

    Checks: (1) rank-biserial of ID between churners and stayers, (2) churn
    rate by ID band, (3) runs test on labels in ID order, (4) whether the ID is
    linked to any feature *within* each churn class. If (1)-(3) show a strong
    link but (4) shows none, the ID only tracks the label through the order of
    the rows, not through customer characteristics.
    """
    ordered = df.sort_values(id_col)
    pos, neg = df[df[target] == 1], df[df[target] == 0]
    bands = rate_table(ordered, pd.qcut(ordered[id_col], n_bands).rename("id_band"), target)
    bands["id_band"] = bands["id_band"].astype(str)
    within = []
    for cls, part in ((1, pos), (0, neg)):
        for f in features:
            if pd.api.types.is_numeric_dtype(part[f]):
                rho = stats.spearmanr(part[id_col], part[f]).statistic
            else:
                rho = np.nan
            within.append({"churn_class": cls, "feature": f, "spearman_with_id": float(rho)})
    return {"id_vs_target": rank_biserial_test(pos[id_col], neg[id_col]),
            "runs": runs_test(ordered[target]),
            "longest_runs": longest_runs(ordered, id_col, target),
            "run_vs_rest": run_vs_rest(df, id_col, target,
                                       [f for f in features
                                        if pd.api.types.is_numeric_dtype(df[f])]),
            "bands": bands,
            "within_class_id_feature_correlation": pd.DataFrame(within)}


# ---------------------------------------------------------------------------
# Investigation B: Total Spend decimal precision
# ---------------------------------------------------------------------------

def decimal_places(values: pd.Series, max_places: int = 6) -> pd.Series:
    """Number of decimal places actually used (e.g. 602.5 -> 1, 602.55 -> 2).

    Works on the rounded value to avoid float noise such as 602.5500000001.
    """
    v = values.astype(float).round(max_places)
    places = pd.Series(0, index=values.index, dtype="int64")
    for k in range(max_places, 0, -1):
        has_k = (v * 10 ** (k - 1)).round(max_places) % 1 != 0
        places[has_k & (places == 0)] = k
    return places


def precision_investigation(df: pd.DataFrame, col: str, id_col: str, target: str,
                            n_bands: int = 20) -> dict:
    """Is decimal precision linked to churn, or to something else?

    The key comparison is precision vs churn *within* each block of IDs. The
    blocks are split at the first ID that has a non-integer value. If the
    decimals depend on the block and not on churn within a block, the overall
    churn link is a side effect of how the file was built (a confounder).
    """
    d = df[[id_col, col, target]].copy()
    d["has_decimals"] = (d[col] % 1 != 0).astype(int)
    d["decimal_places"] = decimal_places(d[col])
    d["id_band"] = pd.qcut(d[id_col], n_bands)
    band_table = rate_table(d, ["id_band", target], "has_decimals")
    band_table["id_band"] = band_table["id_band"].astype(str)
    out = {
        "overall_by_target": rate_table(d, target, "has_decimals"),
        "places_by_target": pd.crosstab(d["decimal_places"], d[target]),
        "by_id_band_and_target": band_table,
    }
    if d["has_decimals"].nunique() > 1:
        out["decimals_vs_target"] = chi_square_test(d["has_decimals"], d[target])
        boundary = int(d.loc[d["has_decimals"] == 1, id_col].min())
        out["first_id_with_decimals"] = boundary
        d["id_block"] = np.where(d[id_col] < boundary, f"ID < {boundary}", f"ID >= {boundary}")
        rows = []
        for block, part in d.groupby("id_block"):
            row = {"id_block": block, "n": len(part), "churn_rate": part[target].mean()}
            for cls in (0, 1):
                sub = part.loc[part[target] == cls, "has_decimals"]
                row[f"decimal_share_churn_{cls}"] = sub.mean() if len(sub) else np.nan
                row[f"n_churn_{cls}"] = len(sub)
            if part[target].nunique() == 2 and part["has_decimals"].nunique() == 2:
                r = chi_square_test(part["has_decimals"], part[target])
                row.update({"cramers_v": r["effect_size"], "ci_low": r["ci_low"],
                            "ci_high": r["ci_high"], "p_value": r["p_value"]})
            else:
                row["note"] = "no test: decimals or churn constant in this block"
            rows.append(row)
        out["within_block_tests"] = pd.DataFrame(rows)
    return out


def rounding_check(df: pd.DataFrame, col: str, target: str,
                   threshold: float | None = None) -> dict:
    """What would rounding to whole numbers change?

    Tested on a copy only. Reports how far values move, whether the
    rank-biserial link with churn changes, and how many rows would cross a
    given threshold (e.g. the 500 cut-off found in the training file).
    NumPy rounds halves to the nearest even number (500.5 -> 500).
    """
    original = df[col].astype(float)
    rounded = np.round(original)
    pos, neg = df[target] == 1, df[target] == 0
    before = rank_biserial_test(original[pos], original[neg])
    after = rank_biserial_test(rounded[pos], rounded[neg])
    out = {"rows_changed": int((rounded != original).sum()),
           "max_absolute_change": float((rounded - original).abs().max()),
           "rank_biserial_before": before["effect_size"],
           "rank_biserial_after": after["effect_size"]}
    if threshold is not None:
        out["rows_crossing_threshold"] = int(((original < threshold) != (rounded < threshold)).sum())
    return out


# ---------------------------------------------------------------------------
# Investigation C: deterministic cut-off rules
# ---------------------------------------------------------------------------

def find_pure_cutoffs(df: pd.DataFrame, numeric: list[str], categorical: list[str],
                      target: str) -> pd.DataFrame:
    """Find segments where *every* row is a churner.

    For a numeric feature the cut-off is data-driven: 'above the largest value
    seen among non-churners' and 'below the smallest value seen among
    non-churners'. For a categorical feature it is any level with no
    non-churners. Because the cut-offs are chosen from the same data they are
    then described on, their purity is 1 by construction; the real test is
    how they behave in a different file.
    """
    neg = df[df[target] == 0]
    rules = []
    for f in numeric:
        hi, lo = neg[f].max(), neg[f].min()
        if (df[f] > hi).any():
            rules.append({"feature": f, "operator": ">", "value": hi})
        if (df[f] < lo).any():
            rules.append({"feature": f, "operator": "<", "value": lo})
    for f in categorical:
        for level in sorted(set(df[f]) - set(neg[f])):
            rules.append({"feature": f, "operator": "==", "value": level})
    return pd.DataFrame(rules, columns=["feature", "operator", "value"])


def rule_mask(df: pd.DataFrame, feature: str, operator: str, value) -> pd.Series:
    """Boolean mask for one rule."""
    if operator == ">":
        return df[feature] > value
    if operator == "<":
        return df[feature] < value
    if operator == "==":
        return df[feature] == value
    raise ValueError(f"Unsupported operator {operator!r}")


def evaluate_rules(df: pd.DataFrame, rules: pd.DataFrame, target: str) -> pd.DataFrame:
    """Describe each rule and the union of all rules in one dataset.

    coverage: share of all rows the rule flags.
    churn_rate_flagged: share of flagged rows that churned (Wilson CI).
    unique_coverage: rows flagged by this rule and no other rule.
    phi: Cramer's V between 'flagged' and churn (2x2, so equal to |phi|).
    """
    masks = {f"{r.feature} {r.operator} {r.value}":
             rule_mask(df, r.feature, r.operator, r.value) for r in rules.itertuples()}
    return describe_segments(df, masks, target)


def describe_segments(df: pd.DataFrame, masks: dict[str, pd.Series], target: str) -> pd.DataFrame:
    """Describe a set of boolean segments (rules) and their union.

    Also reports `label_agreement` for the union: the share of rows where
    'flagged' equals the label. This is a description of how closely the
    segments reproduce the labels, compared with `majority_share` (what
    labelling every row with the most common class would give). It is not a
    model score.
    """
    all_flags = pd.DataFrame(masks)
    flag_count = all_flags.sum(axis=1)
    masks = {**masks, "ANY rule (union)": flag_count > 0}
    rows = []
    n = len(df)
    y = df[target]
    for name, m in masks.items():
        k, pos = int(m.sum()), int(y[m].sum())
        low, high = wilson_ci(pos, k)
        rest = ~m
        phi = (_cramers_v_from_table(pd.crosstab(m, y).to_numpy())
               if m.nunique() == 2 and y.nunique() == 2 else np.nan)
        is_union = name == "ANY rule (union)"
        rows.append({
            "rule": name, "rows_flagged": k, "coverage": k / n,
            "unique_rows": np.nan if is_union else int((m & (flag_count == 1)).sum()),
            "churn_rate_flagged": pos / k if k else np.nan, "ci_low": low, "ci_high": high,
            "churn_rate_not_flagged": y[rest].mean() if rest.any() else np.nan, "phi": phi,
            "label_agreement": float((m.astype(int) == y).mean()) if is_union else np.nan,
            "majority_share": float(max(y.mean(), 1 - y.mean())) if is_union else np.nan})
    return pd.DataFrame(rows)


def training_rule_masks(df: pd.DataFrame, single_rules: pd.DataFrame) -> dict[str, pd.Series]:
    """The full rule set that reproduces the training-file labels.

    `single_rules` comes from `find_pure_cutoffs` (data-driven). The four
    combination rules are my written description of the pure cells that
    `pairwise_pure_cells` found in the training file after the single rules
    were removed (see docs/02_exploratory_data_analysis.md, section 4C).

    These are exploratory, training-file-specific patterns. They were found
    and described on the same data (so their purity is 1 by construction),
    they do not hold in the testing file, and they are NOT validated business
    rules. They are not meant to be used as model features or for decisions.
    """
    masks = {f"{r.feature} {r.operator} {r.value}":
             rule_mask(df, r.feature, r.operator, r.value) for r in single_rules.itertuples()}
    masks["Female and Last Interaction > 15"] = (
        (df["Gender"] == "Female") & (df["Last Interaction"] > 15))
    masks["Support Calls >= 2 and Age < 10 x Support Calls"] = (
        (df["Support Calls"] >= 2) & (df["Age"] < 10 * df["Support Calls"]))
    masks["Usage Frequency < 10 and Tenure 12-24"] = (
        (df["Usage Frequency"] < 10) & df["Tenure"].between(12, 24))
    masks["Basic plan and Tenure <= 5"] = (
        (df["Subscription Type"] == "Basic") & (df["Tenure"] <= 5))
    return masks


def pairwise_pure_cells(df: pd.DataFrame, features: list[str], target: str,
                        min_cell: int = 20, bin_widths: dict[str, float] | None = None
                        ) -> pd.DataFrame:
    """For every pair of features, find value combinations (cells) where every
    row is a churner, and count how many churners those cells hold.

    Continuous features are binned first (bin_widths, e.g. {"Total Spend": 50}).
    Cells smaller than `min_cell` are ignored so that tiny cells that are pure
    by chance are not counted. Pairs whose pure cells hold many churners point
    to a rule that needs both features together.
    """
    bin_widths = bin_widths or {}
    d = df[features + [target]].copy()
    for f, w in bin_widths.items():
        d[f] = (d[f] // w) * w
    total_pos = int(d[target].sum())
    rows = []
    for i, a in enumerate(features):
        for b in features[i + 1:]:
            g = d.groupby([a, b], observed=True)[target].agg(["size", "mean"])
            pure = g[(g["mean"] == 1) & (g["size"] >= min_cell)]
            covered = int(pure["size"].sum())
            rows.append({"feature_a": a, "feature_b": b, "pure_cells": len(pure),
                         "churners_in_pure_cells": covered,
                         "share_of_churners": covered / total_pos if total_pos else np.nan})
    out = pd.DataFrame(rows)
    return out.sort_values("churners_in_pure_cells", ascending=False).reset_index(drop=True)


def largest_steps(df: pd.DataFrame, feature: str, target: str, top: int = 2) -> pd.DataFrame:
    """Biggest jumps in churn rate between neighbouring values of an integer
    feature, with a Newcombe CI on each jump.

    Smooth real-world relationships change gradually. A single large jump
    between two neighbouring values, with flat rates either side, looks like a
    hard-coded cut-off in how the data was generated.
    """
    t = rate_table(df, feature, target).sort_values(feature).reset_index(drop=True)
    rows = []
    for i in range(1, len(t)):
        prev, cur = t.iloc[i - 1], t.iloc[i]
        d = proportion_difference(int(cur["positives"]), int(cur["n"]),
                                  int(prev["positives"]), int(prev["n"]))
        rows.append({"feature": feature, "from_value": prev[feature], "to_value": cur[feature],
                     "rate_before": prev["rate"], "rate_after": cur["rate"],
                     "jump": d["difference"], "ci_low": d["ci_low"], "ci_high": d["ci_high"]})
    out = pd.DataFrame(rows)
    return out.reindex(out["jump"].abs().sort_values(ascending=False).index).head(top)


def union_mask(df: pd.DataFrame, rules: pd.DataFrame) -> pd.Series:
    """Rows flagged by at least one rule."""
    m = pd.Series(False, index=df.index)
    for r in rules.itertuples():
        m |= rule_mask(df, r.feature, r.operator, r.value)
    return m


# ---------------------------------------------------------------------------
# Investigation D: distribution shift between the two files
# ---------------------------------------------------------------------------

def shift_tests(a: pd.DataFrame, b: pd.DataFrame, numeric: list[str],
                categorical: list[str]) -> pd.DataFrame:
    """Compare each feature's distribution between two datasets.

    Numeric: KS test (D as effect size) plus rank-biserial (direction of the
    shift: r > 0 means values tend to be higher in `a`). Categorical: chi-square
    on dataset x category with Cramer's V.
    """
    rows = []
    for f in numeric:
        ks = ks_test(a[f], b[f])
        rb = rank_biserial_test(a[f], b[f])
        rows.append({"feature": f, "test": ks["test"], "p_value": ks["p_value"],
                     "effect_size_name": "KS D", "effect_size": ks["effect_size"],
                     "rank_biserial_a_vs_b": rb["effect_size"],
                     "median_a": float(a[f].median()), "median_b": float(b[f].median()),
                     "magnitude": magnitude_label(ks["effect_size"], "ks")})
    for f in categorical:
        source = pd.Series(["a"] * len(a) + ["b"] * len(b))
        values = pd.concat([a[f], b[f]], ignore_index=True)
        r = chi_square_test(values, source)
        rows.append({"feature": f, "test": r["test"], "p_value": r["p_value"],
                     "effect_size_name": "Cramer's V", "effect_size": r["effect_size"],
                     "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                     "magnitude": magnitude_label(r["effect_size"], "cramers_v")})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm_adjust(out["p_value"])
    return out


def relationship_comparison(tests_a: pd.DataFrame, tests_b: pd.DataFrame) -> pd.DataFrame:
    """Put each feature's churn effect size from two datasets side by side and
    flag direction reversals (numeric features only, where r has a sign).
    A reversal only counts if both CIs exclude zero."""
    cols = ["feature", "effect_size_name", "effect_size", "ci_low", "ci_high"]
    m = tests_a[cols].merge(tests_b[cols], on=["feature", "effect_size_name"],
                            suffixes=("_a", "_b"))
    signed = m["effect_size_name"] == "rank-biserial r"
    clear_a = (m["ci_low_a"] > 0) | (m["ci_high_a"] < 0)
    clear_b = (m["ci_low_b"] > 0) | (m["ci_high_b"] < 0)
    m["direction_reversed"] = (signed & clear_a & clear_b
                               & (np.sign(m["effect_size_a"]) != np.sign(m["effect_size_b"])))
    m["change_in_effect"] = m["effect_size_b"] - m["effect_size_a"]
    return m


def level_rate_comparison(a: pd.DataFrame, b: pd.DataFrame, feature: str,
                          target: str) -> pd.DataFrame:
    """Churn rate per level (or value) in each dataset, with the difference
    and a Newcombe CI."""
    ra = rate_table(a, feature, target).set_index(feature)
    rb = rate_table(b, feature, target).set_index(feature)
    rows = []
    for level in ra.index.intersection(rb.index):
        d = proportion_difference(int(rb.loc[level, "positives"]), int(rb.loc[level, "n"]),
                                  int(ra.loc[level, "positives"]), int(ra.loc[level, "n"]))
        rows.append({"feature": feature, "value": level,
                     "rate_a": ra.loc[level, "rate"], "rate_b": rb.loc[level, "rate"],
                     "difference_b_minus_a": d["difference"],
                     "ci_low": d["ci_low"], "ci_high": d["ci_high"]})
    return pd.DataFrame(rows)
