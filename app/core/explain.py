"""Tables for the Model Explainability page, read from the saved Phase 4 outputs.

No Streamlit import here. Each function reads registered outputs through `artefacts.py`
and returns a `Table` (data plus the files it came from) or a dict with a "sources"
entry. Nothing is recomputed for display; SHAP is not rerun and no model is loaded. The
arithmetic below only cross-checks saved values against each other, for example:

- the importance ranking agrees across `shap_global_importance.csv`,
  `shap_vs_permutation.csv`, `shap_summary.json` and the Stage 5 comparison table;
- the per-level SHAP means of each category add back to the feature's global mean SHAP;
- each saved SHAP step equals the mean SHAP on its two sides in `shap_by_value.csv`;
- every interaction pair's "clear / weak / negligible" label follows from its saved CI and
  the criteria in `interaction_summary.json`, and the counts agree everywhere;
- each PDP jump equals the difference of the saved PDP values, and the "hides
  variation" flag follows from the saved spread of the rows' own changes;
- the threshold-crossing group sizes agree across the three files that hold them.

A disagreement raises `facts.FactError`, so the page shows "not available" for that
block instead of a number that might be wrong.

Privacy: the 25 Stage 3 cases (`local_cases.csv`, `local_contributions.csv`) and the
row-level samples are never read here. Groups with fewer than `MIN_GROUP_ROWS` rows are
left out of anything returned for display, so no small group stands for one customer.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from app.core import artefacts, facts, paths

# Saved values have six decimals; sums of several of them are compared with this.
TOL = 2e-5
# Groups smaller than this are not shown (B has a single false negative in its sample).
MIN_GROUP_ROWS = 20
# Pre-set interaction criteria (Stage 4): lower 95% CI bound of mean |pair total|.
CLEAR, WEAK = 0.01, 0.002
CATEGORICAL = ("Gender", "Subscription Type", "Contract Length")


@dataclass(frozen=True)
class Table:
    data: pd.DataFrame
    sources: tuple[str, ...]


def _load(artefact_id: str, exp: str | None = None) -> artefacts.Loaded:
    try:
        return artefacts.load(artefact_id, exp)
    except artefacts.ArtefactError as err:
        raise facts.FactError(str(err), err.artefact, err.exp) from err


def _key(exp: str) -> str:
    if exp not in paths.EXPERIMENTS:
        raise ValueError(f"Unknown experiment {exp!r}; use 'a' or 'b'.")
    return paths.EXPERIMENTS[exp]["key"]


def _require_a(what: str, exp: str) -> None:
    if exp != "a":
        raise ValueError(f"{what} exists for Experiment A only: the Phase 2 pair rules were "
                         "found in the training file and are never applied to B (Option C).")


def sample_rows(exp: str) -> int:
    """Rows explained per experiment (2,000), checked across the Stage 2-4 summaries."""
    s = _load("explain.shap_summary", exp)
    n = int(facts._dig(s, "settings", "n_explain"))
    for art in ("explain.interaction_summary", "explain.pdp_summary"):
        other = _load(art, exp)
        facts._agree(int(facts._dig(other, "rows")), n, "the rows explained", other.source,
                     s.source)
    for art in ("explain.local_summary", "explain.crossing_checks"):
        other = _load(art, exp)
        facts._agree(int(facts._dig(other, "sample_rows")), n, "the rows explained",
                     other.source, s.source)
    return n


# --------------------------------------------------------------------------- global

def importance(exp: str) -> tuple[Table, float]:
    """Mean |SHAP| per feature with bootstrap CI and rank range, signed mean SHAP, and the
    Phase 3 permutation importance of the same model."""
    g = _load("explain.global_importance", exp)
    p = _load("explain.shap_vs_permutation", exp)
    s = _load("explain.shap_summary", exp)
    c = _load("compare.importance")
    df = g.data.sort_values("rank").reset_index(drop=True)
    if sorted(df["feature"]) != sorted(paths.FEATURES):
        raise facts.FactError(f"`{g.source}` should list the ten model features.")
    if list(df["rank"]) != list(range(1, 11)):
        raise facts.FactError(f"`{g.source}`: the ranks should run from 1 to 10.")
    if list(df["mean_abs_shap"]) != sorted(df["mean_abs_shap"], reverse=True):
        raise facts.FactError(f"`{g.source}`: the ranks don't follow mean |SHAP|.")
    facts._agree(list(df["feature"]), list(facts._dig(s, "ranking")), "the SHAP ranking",
                 g.source, s.source)
    if ((df["ci_low"] > df["mean_abs_shap"]) | (df["mean_abs_shap"] > df["ci_high"])).any():
        raise facts.FactError(f"`{g.source}`: a mean |SHAP| lies outside its own CI.")
    share = df["mean_abs_shap"] / df["mean_abs_shap"].sum()
    if (share - df["share_of_total"]).abs().max() > TOL:
        raise facts.FactError(f"`{g.source}`: share_of_total doesn't match mean |SHAP|.")
    perm = p.data.set_index("feature")
    cmp_ = c.data[c.data["experiment"].astype(str) == _key(exp)].set_index("feature")
    for _, r in df.iterrows():
        f = r["feature"]
        facts._agree(float(perm.loc[f, "mean_abs_shap"]), float(r["mean_abs_shap"]),
                     f"mean |SHAP| of {f}", p.source, g.source, tol=1e-9)
        facts._agree(int(perm.loc[f, "shap_rank"]), int(r["rank"]), f"the rank of {f}",
                     p.source, g.source)
        facts._agree(float(cmp_.loc[f, "phase4_mean_abs_shap"]), float(r["mean_abs_shap"]),
                     f"mean |SHAP| of {f}", c.source, g.source, tol=1e-9)
        facts._agree(int(cmp_.loc[f, "phase4_shap_rank"]), int(r["rank"]),
                     f"the rank of {f}", c.source, g.source)
    out = df[["feature", "mean_abs_shap", "ci_low", "ci_high", "rank", "rank_ci_low",
              "rank_ci_high", "share_resamples_same_rank", "mean_shap", "share_of_total"]].copy()
    out["permutation_pr_auc_drop"] = [float(perm.loc[f, "permutation_pr_auc_drop"])
                                      for f in out["feature"]]
    out["permutation_rank"] = [int(perm.loc[f, "permutation_rank"]) for f in out["feature"]]
    rho = float(facts._dig(s, "shap_vs_permutation", "spearman_rank_correlation"))
    return Table(out, (g.source, p.source, s.source)), rho


def category_levels(exp: str) -> Table:
    """Mean SHAP per category level (the one-hot columns of each category added up)."""
    t = _load("explain.category_levels", exp)
    imp, _ = importance(exp)
    n = sample_rows(exp)
    df = t.data.copy()
    signed = imp.data.set_index("feature")["mean_shap"]
    for f in CATEGORICAL:
        part = df[df["feature"] == f]
        if part.empty:
            raise facts.FactError(f"`{t.source}` has no levels for {f}.")
        facts._agree(int(part["rows"].sum()), n, f"the rows across the levels of {f}",
                     t.source, "shap_summary.json")
        weighted = float((part["rows"] * part["mean_shap"]).sum() / n)
        facts._agree(round(weighted, 4), round(float(signed[f]), 4),
                     f"the mean SHAP of {f}", t.source, imp.sources[0], tol=2e-4)
    return Table(df.reset_index(drop=True), (t.source,))


# --------------------------------------------------------------------------- dependence

def by_value(exp: str, feature: str) -> Table:
    """Mean SHAP of one feature at each of its values (Total Spend: 40 bins)."""
    t = _load("explain.shap_by_value", exp)
    df = t.data[t.data["feature"] == feature].copy()
    if df.empty:
        raise facts.FactError(f"`{t.source}` has no rows for {feature}.")
    facts._agree(int(df["rows"].sum()), sample_rows(exp), f"the rows for {feature}",
                 t.source, "shap_summary.json")
    return Table(df.reset_index(drop=True), (t.source,))


def steps(exp: str) -> Table:
    """The largest SHAP step of each numeric feature, next to Phase 2's largest churn-rate
    step and the Stage 4 PDP step (Stage 5 comparison table)."""
    t = _load("explain.shap_steps", exp)
    c = _load("compare.steps")
    bv = _load("explain.shap_by_value", exp).data
    df = t.data.dropna(subset=["shap_step"]).copy()
    cmp_ = c.data[c.data["experiment"].astype(str) == _key(exp)].set_index("feature")
    rows = []
    for _, r in df.iterrows():
        f = r["feature"]
        if f != "Total Spend":
            vals = bv[bv["feature"] == f].set_index("value")["mean_shap"]
            vals.index = vals.index.astype(float)
            for side, col in ((r["step_from"], "mean_shap_before"),
                              (r["step_to"], "mean_shap_after")):
                facts._agree(round(float(vals.loc[float(side)]), 6), round(float(r[col]), 6),
                             f"the mean SHAP of {f} at {side:g}", t.source,
                             "shap_by_value.csv", tol=1e-6)
        row = {"feature": f, "shap_from": r["step_from"], "shap_to": r["step_to"],
               "shap_step": float(r["shap_step"]), "shap_range": float(r["shap_range"])}
        if f in cmp_.index:
            cr = cmp_.loc[f]
            facts._agree(round(float(cr["stage3_shap_step_size"]), 6),
                         round(float(r["shap_step"]), 6), f"the SHAP step of {f}",
                         c.source, t.source, tol=1e-6)
            row.update(phase2_step=str(cr["phase2_churn_rate_step"]),
                       phase2_jump=float(cr["phase2_churn_rate_jump"]),
                       phase2_ci_low=float(cr["phase2_jump_ci_low"]),
                       phase2_ci_high=float(cr["phase2_jump_ci_high"]),
                       pdp_step=str(cr["stage4_pdp_step"]),
                       shap_matches=bool(cr["shap_step_matches_phase2"]),
                       pdp_matches=bool(cr["pdp_step_matches_phase2"]))
        rows.append(row)
    return Table(pd.DataFrame(rows), (t.source, c.source))


def colour_feature(exp: str, feature: str) -> dict:
    """The colour feature of a saved dependence plot, and how it was chosen (heuristic)."""
    t = _load("explain.colour_choice", exp)
    loc = _load("explain.local_summary", exp)
    part = t.data[t.data["feature"] == feature].sort_values("choice")
    if part.empty:
        raise facts.FactError(f"`{t.source}` has no colour choice for {feature}.")
    first = part.iloc[0]
    if list(part["within_value_spread_explained"]) != sorted(
            part["within_value_spread_explained"], reverse=True):
        raise facts.FactError(f"`{t.source}`: the choices for {feature} aren't in order.")
    return {"colour": str(first["colour_feature"]),
            "explained": float(first["within_value_spread_explained"]),
            "rule": str(facts._dig(loc, "dependence_colour_rule")),
            "sources": (t.source, loc.source)}


# --------------------------------------------------------------------------- interactions

def _strength(ci_low: float) -> str:
    return "clear" if ci_low >= CLEAR else "weak" if ci_low >= WEAK else "negligible"


def interactions(exp: str) -> dict:
    """The 45 feature pairs with their strength label, checked against the criteria and
    the counts saved in three places."""
    t = _load("explain.interaction_pairs", exp)
    s = _load("explain.interaction_summary", exp)
    c = _load("compare.interactions")
    df = t.data.sort_values("rank").reset_index(drop=True)
    if len(df) != 45:
        raise facts.FactError(f"`{t.source}` should have 45 pairs; found {len(df)}.")
    crit = facts._dig(s, "criteria")
    if "0.01" not in str(crit.get("clear")) or "0.002" not in str(crit.get("weak")):
        raise facts.FactError(f"`{s.source}`: the saved criteria are not the Stage 4 ones.")
    recomputed = [_strength(float(x)) for x in df["ci_low"]]
    if recomputed != list(df["strength"]):
        raise facts.FactError(f"`{t.source}`: a strength label doesn't follow from its CI.")
    counts = df["strength"].value_counts().reindex(["clear", "weak", "negligible"],
                                                   fill_value=0).to_dict()
    facts._agree({k: int(v) for k, v in counts.items()},
                 {k: int(v) for k, v in facts._dig(s, "strength_counts").items()},
                 "the interaction counts", t.source, s.source)
    row = facts._row(c, experiment=_key(exp))
    facts._agree([int(row["pairs_clear"]), int(row["pairs_weak"]), int(row["pairs_negligible"])],
                 [counts["clear"], counts["weak"], counts["negligible"]],
                 "the interaction counts", c.source, t.source)
    facts._agree(str(row["top_pair"]), str(df.iloc[0]["pair"]), "the strongest pair",
                 c.source, t.source)
    for tp in facts._dig(s, "top_pairs"):
        r = df[df["pair"] == tp["pair"]]
        if r.empty or abs(float(r.iloc[0]["mean_abs_interaction"])
                          - float(tp["mean_abs_interaction"])) > 1e-9:
            raise facts.FactError(f"`{s.source}`: top pair {tp['pair']} doesn't match "
                                  f"`{t.source}`.")
    checks = facts._dig(s, "checks")
    return {"data": df, "counts": counts, "criteria": crit, "checks": checks,
            "method": str(facts._dig(s, "method")), "rows": int(facts._dig(s, "rows")),
            "sources": (t.source, s.source)}


def interaction_by_feature(exp: str) -> Table:
    t = _load("explain.interaction_by_feature", exp)
    imp, _ = importance(exp)
    df = t.data.copy()
    mean_abs = imp.data.set_index("feature")["mean_abs_shap"]
    for _, r in df.iterrows():
        facts._agree(float(r["mean_abs_shap"]), float(mean_abs[r["feature"]]),
                     f"mean |SHAP| of {r['feature']}", t.source, imp.sources[0], tol=1e-9)
    return Table(df.sort_values("interaction_share", ascending=False).reset_index(drop=True),
                 (t.source,))


def sign_pattern(exp: str) -> Table:
    t = _load("explain.sign_pattern", exp)
    n = sample_rows(exp)
    for _, r in t.data.iterrows():
        total = int(r["both_push_up_rows"] + r["both_push_down_rows"]
                    + r["push_opposite_ways_rows"])
        facts._agree(total, n, f"the rows of {r['pair']}", t.source, "shap_summary.json")
    return Table(t.data.copy(), (t.source,))


def suspected_pairs(exp: str = "a") -> Table:
    """Experiment A: the four Phase 2 pair rules against the model's interactions."""
    _require_a("The Phase 2 pair rules", exp)
    t = _load("explain.suspected_pairs")
    pairs = interactions("a")["data"].set_index("pair")
    for _, r in t.data.iterrows():
        p = pairs.loc[r["pair"]]
        facts._agree(int(r["rank_of_45"]), int(p["rank"]), f"the rank of {r['pair']}",
                     t.source, "interaction_pairs.csv")
        facts._agree(str(r["strength"]), str(p["strength"]), f"the strength of {r['pair']}",
                     t.source, "interaction_pairs.csv")
    return Table(t.data.copy(), (t.source,))


def posthoc_age_support_calls(exp: str = "a") -> Table:
    """Experiment A: the post-hoc split of the Age x Support Calls rule cell."""
    _require_a("The Age x Support Calls breakdown", exp)
    t = _load("explain.posthoc_age_support_calls")
    sp = suspected_pairs("a").data.set_index("pair")
    df = t.data.copy()
    if not df["post_hoc"].astype(bool).all():
        raise facts.FactError(f"`{t.source}` should mark every row as post hoc.")
    in_cell = df[df["age_below_10x_support_calls"].astype(bool)
                 & (df["support_calls_band"] != "SC 0-1")]
    facts._agree(int(in_cell["rows"].sum()), int(sp.loc["Age x Support Calls", "rule_cell_rows"]),
                 "the rows in the rule cell", t.source, "interaction_suspected_pairs.csv")
    facts._agree(int(df["rows"].sum()), sample_rows("a"), "the rows across the bands",
                 t.source, "shap_summary.json")
    return Table(df[df["rows"] > 0].reset_index(drop=True), (t.source,))


# --------------------------------------------------------------------------- PDP / ICE

def pdp_summary(exp: str) -> Table:
    """The PDP's largest step per feature and how the rows' own changes spread around it."""
    t = _load("explain.pdp_ice_summary", exp)
    s = _load("explain.pdp_summary", exp)
    f = _load("explain.pdp_features", exp)
    v = _load("explain.pdp_values", exp).data
    c = _load("compare.pdp_ice")
    df = t.data.copy()
    included = list(f.data.loc[f.data["included"].astype(bool), "feature"])
    facts._agree(sorted(df["feature"]), sorted(included), "the PDP features", t.source,
                 f.source)
    facts._agree(sorted(df["feature"]), sorted(facts._dig(s, "features")),
                 "the PDP features", t.source, s.source)
    shares = df["share_rows_unaffected"] + df["share_rows_same_direction"] \
        + df["share_rows_opposite_direction"]
    if (shares - 1).abs().max() > 1e-5:
        raise facts.FactError(f"`{t.source}`: the row shares don't add up to 1.")
    flagged = df["row_change_sd"] > df["pdp_jump"].abs()
    if list(flagged) != list(df["pdp_conceals_variation"].astype(bool)):
        raise facts.FactError(f"`{t.source}`: the 'hides variation' flag doesn't follow "
                              "from the saved spread.")
    facts._agree(sorted(df.loc[flagged, "feature"]),
                 sorted(facts._dig(s, "pdp_conceals_variation")),
                 "the features where the PDP hides variation", t.source, s.source)
    cmp_ = c.data[c.data["experiment"].astype(str) == _key(exp)].set_index("feature")
    for _, r in df.iterrows():
        allrows = v[(v["feature"] == r["feature"]) & (v["group"] == "all rows")]
        curve = dict(zip(allrows["value"].astype(str), allrows["mean_predicted_probability"]))
        lo, hi = _grid_key(r["jump_from"], curve), _grid_key(r["jump_to"], curve)
        facts._agree(round(float(curve[hi]) - float(curve[lo]), 5),
                     round(float(r["pdp_jump"]), 5), f"the PDP jump of {r['feature']}",
                     "pdp_values.csv", t.source, tol=TOL)
        facts._agree(round(float(cmp_.loc[r["feature"], "pdp_jump"]), 6),
                     round(float(r["pdp_jump"]), 6), f"the PDP jump of {r['feature']}",
                     c.source, t.source, tol=1e-6)
    return Table(df.reset_index(drop=True), (t.source, s.source))


def _grid_key(value, curve: dict) -> str:
    """Find a grid value in the saved PDP whether it was written as 50, 50.0 or 'Male'."""
    for cand in (str(value), f"{float(value):g}" if _is_number(value) else None,
                 f"{float(value):.1f}" if _is_number(value) else None):
        if cand is not None and cand in curve:
            return cand
    if _is_number(value):
        for k in curve:
            if _is_number(k) and float(k) == float(value):
                return k
    raise facts.FactError(f"The PDP has no value {value!r}.")


def _is_number(x) -> bool:
    try:
        float(x)
        return True
    except (TypeError, ValueError):
        return False


def pdp_curves(exp: str, feature: str) -> tuple[Table, list[str]]:
    """The PDP of one feature (all rows) and within the groups of its partner feature."""
    t = _load("explain.pdp_values", exp)
    df = t.data[t.data["feature"] == feature].copy()
    if df.empty:
        raise facts.FactError(f"`{t.source}` has no PDP for {feature}.")
    n = sample_rows(exp)
    allrows = df[df["group"] == "all rows"]
    if allrows.empty or set(allrows["rows"].astype(int)) != {n}:
        raise facts.FactError(f"`{t.source}`: the {feature} PDP should average all {n} rows.")
    groups = df[df["group"] != "all rows"].groupby("group")["rows"].first()
    facts._agree(int(groups.sum()), n, f"the rows across the {feature} groups", t.source,
                 "shap_summary.json")
    small = sorted(g for g, r in groups.items() if int(r) < MIN_GROUP_ROWS)
    df = df[~df["group"].isin(small)]
    return Table(df.reset_index(drop=True), (t.source,)), small


# --------------------------------------------------------------------------- individual

def crossing(exp: str) -> dict:
    """Share of sample rows that one feature alone can move across the threshold, by
    outcome group. Groups under `MIN_GROUP_ROWS` rows are left out and named."""
    t = _load("explain.crossing_summary", exp)
    ns = _load("explain.crossing_no_single", exp)
    j = _load("explain.crossing_checks", exp)
    c = _load("compare.threshold_overview")
    thr = facts.threshold(exp).value
    facts._agree(float(facts._dig(j, "threshold")), thr, "the threshold", j.source,
                 "metrics.json")
    sizes = t.data.groupby("outcome_at_threshold")["rows"].agg(["min", "max"])
    if (sizes["min"] != sizes["max"]).any():
        raise facts.FactError(f"`{t.source}`: a group has different sizes for different "
                              "features.")
    groups = sizes["min"].astype(int).to_dict()
    facts._agree(sum(groups.values()), sample_rows(exp), "the rows across the groups",
                 t.source, "shap_summary.json")
    saved = {r["outcome_at_threshold"]: (int(r["rows"]), int(r["rows_no_single_feature_crosses"]))
             for r in facts._dig(j, "sample_no_single_feature_crosses")}
    table = {r["outcome_at_threshold"]: (int(r["rows"]), int(r["rows_no_single_feature_crosses"]))
             for _, r in ns.data.iterrows()}
    facts._agree(table, saved, "the rows no single feature can cross", ns.source, j.source)
    facts._agree({k: v[0] for k, v in table.items()}, groups, "the group sizes", ns.source,
                 t.source)
    row = facts._row(c, experiment=_key(exp))
    for outcome, (rows_, none_) in table.items():
        col = f"no single feature crosses: {outcome}"
        if col in row.index and pd.notna(row[col]):
            facts._agree(int(row[col]), none_, f"the rows no single feature crosses "
                         f"({outcome})", c.source, ns.source)
    shown = [g for g, r in groups.items() if r >= MIN_GROUP_ROWS]
    hidden = {g: r for g, r in groups.items() if r < MIN_GROUP_ROWS}
    data = t.data[t.data["outcome_at_threshold"].isin(shown)].reset_index(drop=True)
    return {"data": data, "groups": {g: groups[g] for g in shown}, "hidden": hidden,
            "no_single": {g: table[g] for g in shown}, "threshold": thr,
            "sources": (t.source, ns.source, j.source)}


def cases_overview(exp: str) -> dict:
    """Aggregate facts about the Stage 3 cases: how many of each kind, and the additivity
    check. No case, value or probability is returned."""
    s = _load("explain.local_summary", exp)
    counts = {str(k): int(v) for k, v in facts._dig(s, "case_counts").items()}
    facts._agree(float(facts._dig(s, "threshold")), facts.threshold(exp).value,
                 "the threshold", s.source, "metrics.json")
    return {"counts": counts, "total": sum(counts.values()),
            "additivity": str(facts._dig(s, "max_additivity_error_cases")),
            "sources": (s.source,)}


def spend_near_500(exp: str = "a") -> dict:
    """Experiment A: how the forest splits Total Spend near 500, and the churn rates on
    each side in the holdout (counts of rows, no row is shown)."""
    _require_a("The Total Spend split at 500", exp)
    s = _load("explain.local_summary", "a")
    node = facts._dig(s, "total_spend_near_500")
    top = node["most_common_split_thresholds"][0]
    hold = node["holdout"]
    for part in hold.values():
        if part["rows"] and abs(part["churners"] / part["rows"] - part["churn_rate"]) > 1e-4:
            raise facts.FactError(f"`{s.source}`: a churn rate near 500 doesn't match its "
                                  "counts.")
    return {"trees": int(node["trees"]), "split": float(top["threshold"]),
            "splits": int(top["splits"]), "holdout": hold, "sources": (s.source,)}


# --------------------------------------------------------------------------- method

def method(exp: str) -> dict:
    """SHAP settings, base values, additivity errors and the agreement between
    path-dependent and interventional SHAP."""
    s = _load("explain.shap_summary", exp)
    m = _load("explain.method_agreement", exp)
    df = m.data.sort_values("rank_path_dependent").reset_index(drop=True)
    agreement = facts._dig(s, "method_agreement")
    flagged = sorted(df.loc[df["substantial_disagreement"].astype(bool), "feature"])
    facts._agree(flagged, sorted(agreement["features_with_substantial_disagreement"]),
                 "the features where the methods disagree", m.source, s.source)
    d = (df["rank_path_dependent"] - df["rank_interventional"]).astype(float)
    n = len(df)
    rho = 1 - 6 * float((d ** 2).sum()) / (n * (n ** 2 - 1))
    facts._agree(round(rho, 4), round(float(agreement["spearman_rank_correlation"]), 4),
                 "the rank correlation between the methods", m.source, s.source, tol=1e-4)
    err = facts._dig(s, "max_additivity_error")
    tol = float(err["tolerance"])
    for k in ("path_dependent_onehot", "path_dependent_grouped", "interventional_onehot"):
        if float(err[k]) > tol:
            raise facts.FactError(f"`{s.source}`: the {k} additivity error is above its "
                                  "tolerance.")
    ic = _load("explain.interaction_summary", exp)
    pdp = _load("explain.pdp_summary", exp)
    cr = _load("explain.crossing_checks", exp)
    return {"data": df, "agreement": agreement, "additivity": err,
            "settings": facts._dig(s, "settings"),
            "base_path": float(facts._dig(s, "base_value_path_dependent")),
            "base_interventional": float(facts._dig(s, "base_value_interventional")),
            "sample_churn_rate": float(facts._dig(s, "sample_churn_rate")),
            "scale": str(facts._dig(s, "output_scale")),
            "repeat_identical": facts._dig(s, "repeat_identical") is True,
            "interaction_checks": facts._dig(ic, "checks"),
            "ice_gap": str(facts._dig(pdp, "ice_at_own_value_max_gap")),
            "crossing_gap": str(facts._dig(cr, "own_prediction_reproduced_max_gap")),
            "sources": (s.source, m.source, ic.source, pdp.source, cr.source)}


# --------------------------------------------------------------------------- A and B

def compare_importance() -> Table:
    """Mean |SHAP| per feature in each experiment, checked against each experiment's own
    importance table. One column per experiment; never added together."""
    c = _load("compare.importance")
    rows = []
    for exp in paths.EXPERIMENTS:
        imp, _ = importance(exp)
        for _, r in imp.data.iterrows():
            rows.append({"experiment": _key(exp), "feature": r["feature"],
                         "mean_abs_shap": float(r["mean_abs_shap"]),
                         "ci_low": float(r["ci_low"]), "ci_high": float(r["ci_high"]),
                         "rank": int(r["rank"])})
    return Table(pd.DataFrame(rows), (c.source,))


def compare_overview() -> dict:
    """Rank agreement within and across the experiments, step matches, interaction counts."""
    ra = _load("compare.rank_agreement")
    cs = _load("compare.summary")
    rho = {str(r["comparison"]): float(r["rho"]) for _, r in ra.data.iterrows()}
    saved = {k: float(v) for k, v in facts._dig(cs, "rank_agreement").items()}
    for k, v in saved.items():
        facts._agree(round(rho[k], 6), round(v, 6), f"rank agreement '{k}'", ra.source,
                     cs.source, tol=1e-6)
    inter = {exp: interactions(exp)["counts"] for exp in paths.EXPERIMENTS}
    return {"rho": rho, "features": int(ra.data["features"].iloc[0]),
            "top3": {exp: facts.top3_shap(exp).value for exp in paths.EXPERIMENTS},
            "steps": {exp: facts.steps_matching(exp).value for exp in paths.EXPERIMENTS},
            "interactions": inter,
            "top_pair": {exp: interactions(exp)["data"].iloc[0] for exp in paths.EXPERIMENTS},
            "sources": (ra.source, cs.source)}
