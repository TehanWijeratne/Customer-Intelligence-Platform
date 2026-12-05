"""Phase 4, Stage 5: Experiment A against Experiment B, from saved outputs only.

Nothing here loads a model, reads the raw data or recomputes a Phase 1-4 result.
Every table is built by reading files already written by Phases 2-4 and putting
the two experiments side by side. The only new numbers are rank correlations
between those saved results (10 features each, so they are descriptive).

The experiments stay separate: no row of one file is scored by the other's
model, and nothing is pooled.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from churn.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES  # noqa: E402
from churn.preprocessing import FEATURES  # noqa: E402

EXP = {"a": "Experiment A (training file)", "b": "Experiment B (testing file)"}
EXP_COLORS = {"a": "#2A9D8F", "b": "#8E5EA2"}   # same as Phases 2-4
NUMERIC = list(NUMERIC_FEATURES)


# ------------------------------------------------------------------ loading ---

class Sources:
    """Paths of the saved outputs this stage reads (all under reports/)."""

    def __init__(self, reports: Path):
        self.reports = Path(reports)
        self.stats = self.reports / "statistical_analysis"
        self.eda = self.reports / "eda" / "tables"
        self.models = self.reports / "models"
        self.expl = self.reports / "explainability"

    def exp(self, key: str) -> Path:
        return self.expl / f"experiment_{key}"

    def tab(self, key: str, name: str) -> pd.DataFrame:
        return pd.read_csv(self.exp(key) / "tables" / f"{name}.csv")

    def js(self, key: str, name: str) -> dict:
        return json.loads((self.exp(key) / f"{name}.json").read_text(encoding="utf-8"))

    def all_inputs(self) -> list[Path]:
        files = [self.stats / "summary.json",
                 self.stats / "distribution_shift_train_vs_test.csv",
                 self.stats / "relationship_comparison_train_vs_test.csv",
                 self.stats / "train_largest_churn_rate_steps.csv",
                 self.stats / "test_largest_churn_rate_steps.csv",
                 self.eda / "train_spearman_correlation.csv",
                 self.eda / "test_spearman_correlation.csv",
                 self.models / "comparison" / "comparison_summary.json",
                 self.models / "comparison" / "tables" / "headline_cv_and_holdout.csv",
                 self.models / "comparison" / "tables" / "permutation_importance_final_models.csv"]
        for k in "ab":
            files += [self.exp(k) / f"{n}.json" for n in
                      ("shap_summary", "local_summary", "interaction_summary", "pdp_summary",
                       "crossing_summary")]
            files += [self.exp(k) / "tables" / f"{n}.csv" for n in
                      ("shap_global_importance", "shap_method_agreement", "shap_vs_permutation",
                       "shap_steps", "local_cases", "pdp_ice_summary", "interaction_pairs",
                       "interaction_by_feature", "interaction_sign_pattern",
                       "threshold_crossing_summary", "threshold_crossing_no_single_feature")]
        return files


def _rho(x, y) -> float:
    return float(spearmanr(x, y).statistic)


# ------------------------------------------------------------------- tables ---

def dataset_table(src: Sources) -> pd.DataFrame:
    """Per feature: shift between files, effect on churn in each file, largest churn-rate step."""
    shift = pd.read_csv(src.stats / "distribution_shift_train_vs_test.csv")
    rel = pd.read_csv(src.stats / "relationship_comparison_train_vs_test.csv")
    out = shift[["feature", "effect_size_name", "effect_size", "magnitude", "median_a",
                 "median_b"]].rename(columns={"effect_size_name": "shift_measure",
                                             "effect_size": "shift_size",
                                             "magnitude": "shift_magnitude"})
    out = out.merge(rel[["feature", "effect_size_name", "effect_size_a", "ci_low_a", "ci_high_a",
                         "effect_size_b", "ci_low_b", "ci_high_b", "direction_reversed"]]
                    .rename(columns={"effect_size_name": "churn_effect_measure"}), on="feature")
    for key, f in (("a", "train"), ("b", "test")):
        st = pd.read_csv(src.stats / f"{f}_largest_churn_rate_steps.csv")
        st = st.loc[st.groupby("feature")["jump"].apply(lambda s: s.abs().idxmax())]
        st = st.assign(**{f"churn_rate_step_{key}": st["from_value"].astype(str) + " -> "
                          + st["to_value"].astype(str),
                          f"churn_rate_jump_{key}": st["jump"]})
        out = out.merge(st[["feature", f"churn_rate_step_{key}", f"churn_rate_jump_{key}"]],
                        on="feature", how="left")
    return out


def feature_correlation(src: Sources) -> dict:
    """Largest |Spearman rho| between two features (Churn excluded) in each file."""
    res = {}
    for key, f in (("a", "train"), ("b", "test")):
        c = pd.read_csv(src.eda / f"{f}_spearman_correlation.csv", index_col=0)
        c = c.drop(index="Churn", columns="Churn", errors="ignore")
        m = c.where(~np.eye(len(c), dtype=bool)).abs().stack()
        pair = m.idxmax()
        res[key] = {"max_abs_rho": float(m.max()), "pair": f"{pair[0]} x {pair[1]}"}
    return res


def performance_table(src: Sources) -> pd.DataFrame:
    h = pd.read_csv(src.models / "comparison" / "tables" / "headline_cv_and_holdout.csv")
    keep = ["experiment", "model", "holdout_rows", "churn_rate", "cv_average_precision",
            "holdout_average_precision", "holdout_roc_auc", "holdout_f1",
            "holdout_balanced_accuracy", "holdout_brier", "holdout_fp", "holdout_fn"]
    h = h[keep].copy()
    h["holdout_errors"] = h["holdout_fp"] + h["holdout_fn"]
    h["holdout_error_rate"] = h["holdout_errors"] / h["holdout_rows"]
    return h


def importance_table(src: Sources) -> pd.DataFrame:
    """Per feature and experiment: Phase 2 effect size, Phase 3 permutation, Phase 4 SHAP."""
    rel = pd.read_csv(src.stats / "relationship_comparison_train_vs_test.csv")
    perm = pd.read_csv(src.models / "comparison" / "tables" /
                       "permutation_importance_final_models.csv")
    rows = []
    for key in "ab":
        g = src.tab(key, "shap_global_importance").set_index("feature")
        p = perm.set_index("feature")
        r = rel.set_index("feature")
        eff = r[f"effect_size_{key}"].abs()
        for f in FEATURES:
            rows.append({"experiment": key.upper(), "feature": f,
                         "phase2_effect_measure": r.loc[f, "effect_size_name"],
                         "phase2_abs_effect": eff[f],
                         "phase2_rank": int(eff.rank(ascending=False, method="min")[f]),
                         "phase3_rf_permutation_share": p.loc[f, f"share_{key}"],
                         "phase3_rf_permutation_rank": int(p.loc[f, f"rank_{key}"]),
                         "phase4_mean_abs_shap": g.loc[f, "mean_abs_shap"],
                         "phase4_shap_ci_low": g.loc[f, "ci_low"],
                         "phase4_shap_ci_high": g.loc[f, "ci_high"],
                         "phase4_shap_share": g.loc[f, "share_of_total"],
                         "phase4_shap_rank": int(g.loc[f, "rank"]),
                         "phase4_shap_rank_ci": f"{int(g.loc[f, 'rank_ci_low'])}-"
                                                f"{int(g.loc[f, 'rank_ci_high'])}"})
    return pd.DataFrame(rows)


def rank_agreement(imp: pd.DataFrame) -> pd.DataFrame:
    """Spearman rho between importance measures, within each file and across files."""
    a = imp[imp["experiment"] == "A"].set_index("feature").loc[FEATURES]
    b = imp[imp["experiment"] == "B"].set_index("feature").loc[FEATURES]
    rows = []
    for name, t in (("A", a), ("B", b)):
        rows += [
            {"comparison": f"within {name}: Phase 2 |effect| vs Phase 4 mean |SHAP|",
             "rho": _rho(t["phase2_abs_effect"], t["phase4_mean_abs_shap"])},
            {"comparison": f"within {name}: Phase 3 permutation vs Phase 4 mean |SHAP|",
             "rho": _rho(t["phase3_rf_permutation_share"], t["phase4_mean_abs_shap"])},
            {"comparison": f"within {name}: Phase 2 |effect| vs Phase 3 permutation",
             "rho": _rho(t["phase2_abs_effect"], t["phase3_rf_permutation_share"])}]
    rows += [
        {"comparison": "across files: Phase 2 |effect|, A vs B",
         "rho": _rho(a["phase2_abs_effect"], b["phase2_abs_effect"])},
        {"comparison": "across files: Phase 3 permutation, A vs B",
         "rho": _rho(a["phase3_rf_permutation_share"], b["phase3_rf_permutation_share"])},
        {"comparison": "across files: Phase 4 mean |SHAP|, A vs B",
         "rho": _rho(a["phase4_mean_abs_shap"], b["phase4_mean_abs_shap"])}]
    out = pd.DataFrame(rows)
    out["features"] = len(FEATURES)
    return out


def method_agreement_table(src: Sources) -> pd.DataFrame:
    rows = []
    for key in "ab":
        m = src.tab(key, "shap_method_agreement")
        m = m[["feature", "rank_path_dependent", "rank_interventional", "relative_difference",
               "row_correlation", "substantial_disagreement"]].copy()
        m.insert(0, "experiment", key.upper())
        by = src.tab(key, "interaction_by_feature")[["feature", "interaction_share"]]
        rows.append(m.merge(by, on="feature"))
    return pd.concat(rows, ignore_index=True)


def method_agreement_overview(src: Sources) -> dict:
    out = {}
    for key in "ab":
        ma = src.js(key, "shap_summary")["method_agreement"]
        out[key.upper()] = {k: ma[k] for k in ("rows", "spearman_rank_correlation",
                                                "kendall_tau", "same_top3",
                                                "share_rows_same_top_feature",
                                                "features_with_substantial_disagreement")}
    return out


def _step_text(frm, to) -> str:
    def fmt(v):
        try:
            v = float(v)
            return f"{v:g}"
        except (TypeError, ValueError):
            return str(v)
    return f"{fmt(frm)} -> {fmt(to)}"


def steps_table(src: Sources) -> pd.DataFrame:
    """Where each method puts the largest change: churn rate (Phase 2), mean SHAP (Stage 3),
    PDP (Stage 4). Numeric features with an integer grid only."""
    rows = []
    for key, f in (("a", "train"), ("b", "test")):
        st = pd.read_csv(src.stats / f"{f}_largest_churn_rate_steps.csv")
        st = st.loc[st.groupby("feature")["jump"].apply(lambda s: s.abs().idxmax())] \
            .set_index("feature")
        sh = src.tab(key, "shap_steps").set_index("feature")
        pdp = src.tab(key, "pdp_ice_summary").set_index("feature")
        for feat in NUMERIC:
            if feat == "Total Spend":
                continue        # binned in Stage 3, no Phase 2 step; see the report
            r = {"experiment": key.upper(), "feature": feat}
            if feat in st.index:
                r["phase2_churn_rate_step"] = _step_text(st.loc[feat, "from_value"],
                                                         st.loc[feat, "to_value"])
                r["phase2_churn_rate_jump"] = st.loc[feat, "jump"]
                r["phase2_jump_ci_low"] = st.loc[feat, "ci_low"]
                r["phase2_jump_ci_high"] = st.loc[feat, "ci_high"]
            r["stage3_shap_step"] = _step_text(sh.loc[feat, "step_from"], sh.loc[feat, "step_to"])
            r["stage3_shap_step_size"] = sh.loc[feat, "shap_step"]
            if feat in pdp.index:
                r["stage4_pdp_step"] = _step_text(pdp.loc[feat, "jump_from"],
                                                  pdp.loc[feat, "jump_to"])
                r["stage4_pdp_jump"] = pdp.loc[feat, "pdp_jump"]
            else:
                r["stage4_pdp_step"] = "not included"
            rows.append(r)
    t = pd.DataFrame(rows)
    t["shap_step_matches_phase2"] = t["stage3_shap_step"] == t["phase2_churn_rate_step"]
    t["pdp_step_matches_phase2"] = t["stage4_pdp_step"] == t["phase2_churn_rate_step"]
    return t


def pdp_table(src: Sources) -> pd.DataFrame:
    rows = []
    for key in "ab":
        p = src.tab(key, "pdp_ice_summary")
        p = p[["feature", "jump_from", "jump_to", "pdp_jump", "pdp_range", "row_change_sd",
               "share_rows_unaffected", "share_rows_same_direction",
               "share_rows_opposite_direction", "pdp_conceals_variation"]].copy()
        p.insert(0, "experiment", key.upper())
        rows.append(p)
    return pd.concat(rows, ignore_index=True)


def threshold_overview(src: Sources) -> pd.DataFrame:
    rows = []
    for key in "ab":
        loc = src.js(key, "local_summary")
        cr = src.js(key, "crossing_summary")
        sh = src.js(key, "shap_summary")
        r = {"experiment": key.upper(), "threshold": cr["threshold"],
             "holdout_rows": sh["model_checks"]["holdout_rows"],
             "holdout_fp_at_0.5": sh["model_checks"]["holdout_fp_fn_at_0.5"][0],
             "holdout_fn_at_0.5": sh["model_checks"]["holdout_fp_fn_at_0.5"][1],
             "holdout_errors_at_threshold": loc["phase3_checks"]["errors_at_threshold"],
             "stage3_cases": cr["cases"],
             "cases_no_single_feature_crosses": len(cr["cases_no_single_feature_crosses"]),
             "sample_rows": cr["sample_rows"]}
        for g in cr["sample_no_single_feature_crosses"]:
            name = g["outcome_at_threshold"]
            r[f"rows: {name}"] = g["rows"]
            r[f"no single feature crosses: {name}"] = g["rows_no_single_feature_crosses"]
            r[f"share no single feature crosses: {name}"] = \
                g["rows_no_single_feature_crosses"] / g["rows"]
        rows.append(r)
    return pd.DataFrame(rows)


def crossing_by_feature(src: Sources) -> pd.DataFrame:
    rows = []
    for key in "ab":
        s = src.tab(key, "threshold_crossing_summary")
        s = s[s["outcome_at_threshold"].isin(["churner, predicted churn",
                                               "non-churner, predicted stay"])]
        s = s[["feature", "outcome_at_threshold", "rows", "share_can_cross",
               "median_abs_change_when_crossing"]].copy()
        s.insert(0, "experiment", key.upper())
        rows.append(s)
    return pd.concat(rows, ignore_index=True)


def interaction_overview(src: Sources) -> pd.DataFrame:
    rows = []
    for key in "ab":
        js = src.js(key, "interaction_summary")
        pairs = src.tab(key, "interaction_pairs")
        sign = src.tab(key, "interaction_sign_pattern")
        top = sign.head(6)
        r = {"experiment": key.upper(), "base_value": js["base_value"]}
        for k in ("clear", "weak", "negligible"):
            r[f"pairs_{k}"] = js["strength_counts"].get(k, 0)
        r["top_pair"] = pairs.iloc[0]["pair"]
        r["top_pair_mean_abs"] = pairs.iloc[0]["mean_abs_interaction"]
        r["top5_pairs"] = "; ".join(pairs.head(5)["pair"])
        r["top5_pairs_with_support_calls"] = int(pairs.head(5)["pair"]
                                                 .str.contains("Support Calls").sum())
        r["top6_sign_mixed"] = int((top["pattern"] == "mixed").sum())
        r["top6_sign_opposes"] = int(top["pattern"].str.startswith("opposes").sum())
        rows.append(r)
    return pd.DataFrame(rows)


def interaction_by_feature_table(src: Sources) -> pd.DataFrame:
    rows = []
    for key in "ab":
        b = src.tab(key, "interaction_by_feature")
        b = b[["feature", "mean_abs_shap", "mean_abs_main_effect", "interaction_share",
               "strongest_partner", "strongest_partner_mean_abs",
               "mean_abs_within_feature_onehot_terms"]].copy()
        b.insert(0, "experiment", key.upper())
        rows.append(b)
    return pd.concat(rows, ignore_index=True)


# ------------------------------------------------------------------- charts ---

def _bar_pair(ax, labels, va, vb, err_a=None, err_b=None):
    y = np.arange(len(labels))
    h = 0.38
    ax.barh(y - h / 2, va, height=h, color=EXP_COLORS["a"], label=EXP["a"], xerr=err_a,
            error_kw={"lw": 0.8, "capsize": 2})
    ax.barh(y + h / 2, vb, height=h, color=EXP_COLORS["b"], label=EXP["b"], xerr=err_b,
            error_kw={"lw": 0.8, "capsize": 2})
    ax.set_yticks(y, labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)     # first label at the top, A above B


def plot_importance(imp: pd.DataFrame) -> plt.Figure:
    a = imp[imp["experiment"] == "A"].set_index("feature")
    b = imp[imp["experiment"] == "B"].set_index("feature")
    order = (a["phase4_shap_share"] + b["phase4_shap_share"]).sort_values(ascending=False).index
    a, b = a.loc[order], b.loc[order]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.8), sharey=True)
    labels = [f"{f}\n(SHAP rank A #{a.loc[f, 'phase4_shap_rank']}, "
              f"B #{b.loc[f, 'phase4_shap_rank']})" for f in order]
    _bar_pair(ax1, labels, a["phase4_mean_abs_shap"], b["phase4_mean_abs_shap"],
              err_a=[a["phase4_mean_abs_shap"] - a["phase4_shap_ci_low"],
                     a["phase4_shap_ci_high"] - a["phase4_mean_abs_shap"]],
              err_b=[b["phase4_mean_abs_shap"] - b["phase4_shap_ci_low"],
                     b["phase4_shap_ci_high"] - b["phase4_mean_abs_shap"]])
    ax1.set_xlabel("mean |SHAP| (probability scale), 95% bootstrap CI\n(Stage 2, 2,000 holdout rows)")
    ax1.set_title("Phase 4: mean |SHAP| of the final random forest", fontsize=10)
    _bar_pair(ax2, labels, a["phase3_rf_permutation_share"],
              b["phase3_rf_permutation_share"])
    ax2.set_xlabel("share of the total drop in holdout PR-AUC\n(Phase 3 permutation importance)")
    ax2.set_title("Phase 3: permutation importance of the same model", fontsize=10)
    for ax in (ax1, ax2):
        ax.set_xlim(0, None)
        ax.grid(axis="y", visible=False)
    for i, f in enumerate(order):
        for k, t in enumerate((a, b)):
            v = t.loc[f, "phase3_rf_permutation_share"]
            ax2.text(v + 0.004, i + (k - 0.5) * 0.38,
                     f"#{t.loc[f, 'phase3_rf_permutation_rank']}", va="center", fontsize=6.5,
                     color="#444444")
    ax1.legend(fontsize=8, loc="upper center", bbox_to_anchor=(1.0, -0.17), ncol=2,
               frameon=False)
    fig.suptitle("Feature importance in each experiment, separately (#1 = most important; "
                 "permutation ranks next to the bars)\nthe experiments are separate studies; bars sit side by "
                 "side for comparison only", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_rank_consistency(imp: pd.DataFrame) -> plt.Figure:
    """Within each file: ranks from Phase 2 effect size, Phase 3 permutation, Phase 4 SHAP."""
    cols = [("phase2_rank", "Phase 2\n|effect size|\n(no model)"),
            ("phase3_rf_permutation_rank", "Phase 3\npermutation\nimportance"),
            ("phase4_shap_rank", "Phase 4\nmean |SHAP|")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
    cmap = plt.get_cmap("tab10")
    for ax, key in zip(axes, "ab"):
        t = imp[imp["experiment"] == key.upper()].set_index("feature")
        for i, f in enumerate(FEATURES):
            ys = [t.loc[f, c] for c, _ in cols]
            ax.plot(range(3), ys, marker="o", color=cmap(i), lw=1.6, ms=5)
            ax.text(2.08, ys[-1], f, va="center", fontsize=8, color=cmap(i))
            ax.text(-0.08, ys[0], f, va="center", ha="right", fontsize=8, color=cmap(i))
        ax.set_xticks(range(3), [c[1] for c in cols], fontsize=8.5)
        ax.set_xlim(-0.9, 2.9)
        ax.set_ylim(10.6, 0.4)
        ax.set_yticks(range(1, 11))
        ax.set_title(EXP[key], fontsize=10, color=EXP_COLORS[key], fontweight="bold")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("rank within the experiment (1 = strongest)")
    fig.suptitle("Do the three methods agree on feature order within one experiment?\n"
                 "Phase 2 mixes rank-biserial |r| (numeric) and Cramér's V (categorical); "
                 "ties share the lower rank", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_method_agreement(ma: pd.DataFrame, rel_cut: float = 0.25) -> plt.Figure:
    a = ma[ma["experiment"] == "A"].set_index("feature").loc[FEATURES]
    b = ma[ma["experiment"] == "B"].set_index("feature").loc[FEATURES]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
    _bar_pair(ax1, FEATURES, a["relative_difference"], b["relative_difference"])
    ax1.axvline(rel_cut, color="black", ls="--", lw=1)
    ax1.text(rel_cut, 0.01, f" Stage 2 cut-off {rel_cut}", fontsize=7.5, va="bottom",
             transform=ax1.get_xaxis_transform())
    ax1.set_xlabel("relative difference in mean |SHAP|, interventional vs path-dependent")
    ax1.set_title("Size difference between the two SHAP methods (Stage 2)", fontsize=10)
    _bar_pair(ax2, FEATURES, a["interaction_share"], b["interaction_share"])
    ax2.set_xlabel("interaction share of the feature's SHAP value (Stage 4)")
    ax2.set_title("How much of each feature's SHAP value comes from interactions", fontsize=10)
    ax2.set_xlim(0, 1)
    for ax in (ax1, ax2):
        ax.grid(axis="y", visible=False)
    for i, f in enumerate(FEATURES):
        if a.loc[f, "substantial_disagreement"]:
            ax1.text(a.loc[f, "relative_difference"] + 0.01, i - 0.19, "flagged in A",
                     fontsize=7, va="center")
    ax1.legend(fontsize=8, loc="upper center", bbox_to_anchor=(1.0, -0.14), ncol=2,
               frameon=False)
    fig.suptitle("Path-dependent vs interventional SHAP, next to the interaction share",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_pdp_heterogeneity(pdp: pd.DataFrame) -> plt.Figure:
    feats = [f for f in FEATURES if f in set(pdp["feature"])]
    parts = [("share_rows_unaffected", "move < 0.01", "#BBBBBB"),
             ("share_rows_same_direction", "move with the PDP", "#4C72B0"),
             ("share_rows_opposite_direction", "move against the PDP", "#DD8452")]
    fig, ax = plt.subplots(figsize=(11, 0.62 * len(feats) + 2))
    h = 0.38
    for k, key in enumerate("ab"):
        t = pdp[pdp["experiment"] == key.upper()].set_index("feature")
        for i, f in enumerate(feats):
            y = i + (k - 0.5) * h
            if f not in t.index:
                ax.text(0.01, y, f"{key.upper()}: not included (Stage 2 mean |SHAP| < 0.01)",
                        va="center", fontsize=7, color="#666666")
                continue
            left = 0.0
            for col, lab, colr in parts:
                v = t.loc[f, col]
                ax.barh(y, v, left=left, height=h * 0.92, color=colr,
                        edgecolor=EXP_COLORS[key], linewidth=1.2,
                        label=lab if (i == 0 and k == 0) else None)
                left += v
            frm, to = t.loc[f, "jump_from"], t.loc[f, "jump_to"]
            ax.text(1.01, y, f"{key.upper()}: {_step_text(frm, to)}, PDP "
                    f"{t.loc[f, 'pdp_jump']:+.3f}", va="center", fontsize=7)
    ax.set_yticks(range(len(feats)), feats)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of the 2,000 rows, at the PDP's largest one-step change "
                  "(upper bar A, lower bar B)")
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3,
              frameon=False)
    ax.set_title("How individual rows respond where the PDP changes most (Stage 4)\n"
                 "bar outline: teal = Experiment A, purple = Experiment B; text: the step and "
                 "the PDP change", fontsize=10)
    return fig


def plot_crossing(cross: pd.DataFrame, over: pd.DataFrame) -> plt.Figure:
    groups = [("non-churner, predicted stay", "rows predicted stay (non-churners):\n"
               "can one feature alone push the row up to the threshold?"),
              ("churner, predicted churn", "rows predicted churn (churners):\n"
               "can one feature alone pull the row below the threshold?")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True)
    for ax, (g, title) in zip(axes, groups):
        vals = {}
        for key in "ab":
            t = cross[(cross["experiment"] == key.upper()) & (cross["outcome_at_threshold"] == g)]
            vals[key] = t.set_index("feature").loc[FEATURES, "share_can_cross"]
        _bar_pair(ax, FEATURES, vals["a"], vals["b"])
        for i, f in enumerate(FEATURES):
            for k, key in enumerate("ab"):
                v = vals[key][f]
                ax.text(min(v, 0.9) + 0.01, i + (k - 0.5) * 0.38, f"{v:.0%}", va="center",
                        fontsize=6.5, color="white" if v > 0.9 else "black")
        ax.set_xlim(0, 1)
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("share of rows (Stage 4, one feature changed at a time)")
        ax.grid(axis="y", visible=False)
    notes = []
    for key in "ab":
        r = over[over["experiment"] == key.upper()].iloc[0]
        notes.append(f"{key.upper()} (threshold {r['threshold']:.2f}): no single feature "
                     f"crosses for {r['no single feature crosses: non-churner, predicted stay']:,}"
                     f" of {r['rows: non-churner, predicted stay']:,} predicted-stay rows and "
                     f"{r['no single feature crosses: churner, predicted churn']:,} of "
                     f"{r['rows: churner, predicted churn']:,} predicted-churn rows")
    axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(1.0, -0.13), ncol=2,
                   frameon=False)
    fig.suptitle("Threshold sensitivity in each experiment, at its own Phase 3 threshold "
                 "(model sensitivity, not customer scenarios)\n" + "\n".join(notes),
                 fontsize=9.5, fontweight="bold")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------- runner ---

def run_comparison(reports: Path) -> dict:
    """Write reports/explainability/comparison/ from saved Phase 2-4 outputs."""
    from churn.eda import save_figure
    from churn.experiment import _write_csv, _write_json

    src = Sources(reports)
    missing = [str(p) for p in src.all_inputs() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Stage 5 needs these saved outputs: {missing}")
    out = src.expl / "comparison"
    tabs, figs = out / "tables", out / "figures"

    data = dataset_table(src)
    perf = performance_table(src)
    imp = importance_table(src)
    ranks = rank_agreement(imp)
    ma = method_agreement_table(src)
    steps = steps_table(src)
    pdp = pdp_table(src)
    over = threshold_overview(src)
    cross = crossing_by_feature(src)
    inter = interaction_overview(src)
    inter_f = interaction_by_feature_table(src)
    for name, t in (("dataset_a_vs_b", data), ("performance_a_vs_b", perf),
                    ("importance_a_vs_b", imp), ("rank_agreement", ranks),
                    ("shap_method_agreement_a_vs_b", ma), ("steps_a_vs_b", steps),
                    ("pdp_ice_a_vs_b", pdp), ("threshold_overview_a_vs_b", over),
                    ("threshold_crossing_by_feature_a_vs_b", cross),
                    ("interactions_a_vs_b", inter),
                    ("interaction_by_feature_a_vs_b", inter_f)):
        _write_csv(t, tabs / f"{name}.csv")

    save_figure(plot_importance(imp), figs / "importance_a_vs_b.png")
    save_figure(plot_rank_consistency(imp), figs / "rank_consistency_within_each_experiment.png")
    save_figure(plot_method_agreement(ma), figs / "shap_method_agreement_a_vs_b.png")
    save_figure(plot_pdp_heterogeneity(pdp), figs / "pdp_ice_heterogeneity_a_vs_b.png")
    save_figure(plot_crossing(cross, over), figs / "threshold_crossing_a_vs_b.png")

    stats = json.loads((src.stats / "summary.json").read_text(encoding="utf-8"))
    rho = dict(zip(ranks["comparison"], ranks["rho"]))
    summary = {
        "inputs": "saved Phase 2-4 outputs only; no model loaded, no data re-read, "
                  "nothing retrained or pooled",
        "rows": stats["rows_after_cleaning"],
        "churn_rate": {"A": stats["churn_prevalence"]["train"]["rate"],
                       "B": stats["churn_prevalence"]["test"]["rate"]},
        "max_feature_feature_spearman": feature_correlation(src),
        "rank_agreement": rho,
        "top3_shap": {k.upper(): imp[imp["experiment"] == k.upper()]
                      .sort_values("phase4_shap_rank")["feature"].head(3).tolist()
                      for k in "ab"},
        "method_agreement": method_agreement_overview(src),
        "steps_matching_phase2": {
            k: {"shap": int(steps[steps["experiment"] == k]["shap_step_matches_phase2"].sum()),
                "pdp": int(steps[steps["experiment"] == k]["pdp_step_matches_phase2"].sum()),
                "features": int((steps["experiment"] == k).sum())} for k in "AB"},
        "pdp_features_flagged": {k: f"{int(pdp[pdp['experiment'] == k]['pdp_conceals_variation'].sum())}"
                                    f" of {int((pdp['experiment'] == k).sum())}" for k in "AB"},
        "files": sorted(p.name for p in tabs.glob("*.csv")) +
                 sorted(p.name for p in figs.glob("*.png")),
    }
    _write_json(summary, out / "comparison_summary.json")
    return summary
