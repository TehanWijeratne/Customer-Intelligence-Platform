"""Experiment A vs B (step 6.7).

The synthesis page: what the two separate experiments found, side by side. It brings
together Phase 1-2 (the files), Phase 3 (the models) and Phase 4 with its Stage 5
comparison (the explanations), without repeating the Data Intelligence, Model Performance
and Model Explainability pages in full.

Six tabs follow the step 6.7 brief: an executive comparison, data and statistical
differences, model behaviour, explainability differences, dataset integrity, and an
overall interpretation.

Option C applies throughout: Experiment A (training file) and Experiment B (testing file)
were split, tuned, scored and explained separately. Nothing is pooled, no model is scored
on the other file, and B is never a validation of A. Every chart draws A and B in their own
colours and names each one.

Every number comes from `core/comparison.py`, which reads the saved outputs and checks the
values that appear in more than one of them. Each block reads its numbers first, so a
missing or contradicted file replaces only that block with a "not available" panel.

Privacy: no CustomerID value or ID range, no rows, no holdout examples, no waterfall plots
and none of the Stage 3 cases. Groups of fewer than `explain.MIN_GROUP_ROWS` rows are left
out.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.core import comparison as cmp
from app.core import paths
from app.ui import charts, fmt, nav
from app.ui import components as ui

TITLE = "Experiment A vs B"

PURPOSE = ("The two experiments side by side: how the two files differ, how the two models "
           "learned different patterns from them, and what that means for the results on "
           "the other pages.")

TABS = ("Executive comparison", "Data and statistics", "Model behaviour",
        "Explainability", "Dataset integrity", "Overall interpretation")

NOT_VALIDATION = ("Experiment B is not a validation of Experiment A. Each file was split, "
                  "tuned, scored and explained on its own, and nothing is pooled. A pattern "
                  "found in one experiment is never confirmed or rejected by the other.")
NOT_CAUSAL = ("Nothing on this page shows that changing a feature would change whether a "
              "customer churns. The statistics describe each file and the model results "
              "describe each model.")
RHO_CAVEAT = ("These rank correlations cover only 10 features, so they are descriptive, "
              "not formal statistical evidence.")
CROSSING_CAVEAT = ("Each experiment is measured at its own threshold, on its own holdout "
                   "sample and with its own class mix, so the counts are not comparable "
                   "measures of how sensitive one model is against the other. Only the "
                   "direction of the pattern is compared.")
ASSOCIATED = ("The differences between the two models are strongly associated with each "
              "file's own feature–churn relationships. This doesn't prove that the files' "
              "characteristics are the only explanation.")

FOCUS = ("Tenure", "Payment Delay", "Contract Length")
CATEGORICAL = ("Gender", "Subscription Type", "Contract Length")
FINAL = "final: random_forest_tuned"
MODEL_NAMES = {"dummy_majority": "Majority-class baseline",
               "logistic_regression": "Logistic regression",
               FINAL: "Tuned random forest"}


def _exp_name(exp: str) -> str:
    e = paths.EXPERIMENTS[exp]
    return f"{e['label']} ({e['source']})"


def _short(exp: str) -> str:
    return paths.EXPERIMENTS[exp]["label"]


def _reading(shows: str, not_shows: str) -> None:
    """The two-line note under every major chart."""
    st.markdown(f"**What this shows:** {shows}  \n**What it doesn't establish:** {not_shows}")


def _chart(fig, key: str | None = None) -> None:
    st.plotly_chart(fig, config=charts.CONFIG, width="stretch", key=key)


def _room(fig):
    """The Data Intelligence charts reused here leave 125 px above the plot; on a phone the
    two long legend entries wrap and need 165 (the rule used since step 6.5)."""
    fig.update_layout(margin=dict(t=165), height=fig.layout.height + 40)
    return fig


def _picker(label: str, options: list[str], key: str, default: str) -> str:
    choice = st.segmented_control(label, options, default=default, key=key,
                                  selection_mode="single")
    return choice or default


def _rate(r: dict) -> str:
    return (f"{fmt.pct(r['rate'], 2)} (95% CI {fmt.pct(r['ci_low'], 2)} – "
            f"{fmt.pct(r['ci_high'], 2)})")


def _score(x: float) -> str:
    """The Model Performance rule: a score that is not 1 never shows as 1.0000."""
    x = float(x)
    if 0.99995 <= x < 1:
        return f"{x:.6f}"
    return f"{x:.4f}" if x >= 0.99 else f"{x:.3f}"


def _value(v) -> str:
    """A saved feature value: whole numbers without '.0'."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return str(int(f)) if f.is_integer() else fmt.num(f, 2)


def _err(errors: int, rows: int) -> str:
    return f"{fmt.count(errors)} of {fmt.count(rows)} ({fmt.pct(errors / rows, 3)})"


# =========================================================================== A. executive

def _glance_cards() -> None:
    s = cmp.summary()
    st.subheader("The two experiments at a glance")
    cols = st.columns(2)
    for col, exp in zip(cols, cmp.EXPS):
        x = s["exp"][exp]
        with col, st.container(border=True):
            ui.experiment_heading(exp)
            ui.stat("Rows after cleaning", fmt.count(x["rows"]))
            ui.stat("Churn rate", fmt.pct(x["churn_rate"]["rate"], 2),
                    f"95% CI {fmt.pct(x['churn_rate']['ci_low'], 2)} – "
                    f"{fmt.pct(x['churn_rate']['ci_high'], 2)}")
            ui.stat("Final model's holdout errors at 0.5", fmt.count(x["errors"]),
                    f"of {fmt.count(x['holdout_rows'])} holdout rows "
                    f"({fmt.pct(x['errors'] / x['holdout_rows'], 3)})")
            ui.stat("Logistic regression's holdout error rate",
                    fmt.pct(x["linear_error_rate"], 1))
            ui.stat("Top three features by mean |SHAP|", ", ".join(x["top3"]))
            ui.stat("Nine training-file rules agree with the labels",
                    fmt.pct(x["rules"]["agreement"], 3 if exp == "a" else 1),
                    "Rules found in the training file, described in this file")
    d = s["difference"]
    ui.labelled("S", "Experiment B's churn rate is lower",
                f"The difference (B minus A) is {fmt.signed(d['difference'] * 100, 2)} "
                f"percentage points (95% CI {fmt.signed(d['ci_low'] * 100, 2)} to "
                f"{fmt.signed(d['ci_high'] * 100, 2)}). It describes the two files; it "
                "doesn't say which file is closer to real customers.")
    ui.source_line(*s["sources"])


def _glance_table() -> None:
    s = cmp.summary()
    d = cmp.dataset().data.set_index("feature")
    c = cmp.correlations()
    m = cmp.methods()
    ra = cmp.rank_agreement()

    def eff(f: str, exp: str) -> str:
        return fmt.num(d.loc[f, f"effect_size_{exp}"], 3)

    a, b = s["exp"]["a"], s["exp"]["b"]
    rows = [
        ("Rows after cleaning", fmt.count(a["rows"]), fmt.count(b["rows"]), "O"),
        ("Churn rate", fmt.pct(a["churn_rate"]["rate"], 2),
         fmt.pct(b["churn_rate"]["rate"], 2), "S"),
        ("Tenure vs churn (rank-biserial r)", eff("Tenure", "a"), eff("Tenure", "b"), "S"),
        ("Payment Delay vs churn (rank-biserial r)", eff("Payment Delay", "a"),
         eff("Payment Delay", "b"), "S"),
        ("Contract Length vs churn (Cramér's V)", eff("Contract Length", "a"),
         eff("Contract Length", "b"), "S"),
        ("Largest feature–feature |ρ|", fmt.num(c["a"]["max_abs"], 3),
         fmt.num(c["b"]["max_abs"], 3), "O"),
        ("Nine training-file rules agree with labels", fmt.pct(a["rules"]["agreement"], 3),
         fmt.pct(b["rules"]["agreement"], 1), "O"),
        ("Final model's holdout errors at 0.5", _err(a["errors"], a["holdout_rows"]),
         _err(b["errors"], b["holdout_rows"]), "O"),
        ("Logistic regression's holdout error rate", fmt.pct(a["linear_error_rate"], 1),
         fmt.pct(b["linear_error_rate"], 1), "O"),
        ("Decision threshold", fmt.num(a["threshold"], 2), fmt.num(b["threshold"], 2), "O"),
        ("Top three features by mean |SHAP|", ", ".join(a["top3"]), ", ".join(b["top3"]),
         "M"),
        ("Features where the two SHAP methods disagree", str(len(m["a"]["flagged"])),
         str(len(m["b"]["flagged"])), "S"),
    ]
    st.subheader("Main differences")
    st.dataframe(pd.DataFrame({
        "What": [r[0] for r in rows],
        _exp_name("a"): [r[1] for r in rows],
        _exp_name("b"): [r[2] for r in rows],
        "Evidence": [r[3] for r in rows],
    }), hide_index=True, width="stretch")
    st.caption("Evidence: O observed, S statistical, M model-derived. Tenure reverses its "
               "direction between the files; Payment Delay is much stronger in B and "
               "Contract Length much weaker.")
    ui.labelled("O", "Same method in both experiments",
                "Both final models are tuned random forests with the same settings "
                + ("(identical in both saved configs)" if s["same_settings"] else
                   "(the saved settings differ; see Model behaviour)")
                + ", the same 10 features, the same preprocessing and the same SHAP "
                  "settings.")
    ui.labelled("M", "Different patterns learned",
                "Across the two experiments the mean |SHAP| rankings correlate at only "
                f"ρ = {fmt.num(s['rho_shap_across'], 2)}. Within each experiment, the "
                "Phase 2, Phase 3 and Phase 4 rankings agree closely (ρ "
                f"{fmt.num(min(ra['rho'][k] for k in ra['rho'] if k.startswith('within')), 2)}"
                f"–{fmt.num(max(ra['rho'][k] for k in ra['rho'] if k.startswith('within')), 2)}"
                f"). {RHO_CAVEAT}")
    ui.labelled("H", "Why they differ", ASSOCIATED + " My working explanation is that the two "
                "files were labelled by different processes; I haven't tested that.")
    ui.source_line(*s["sources"], *cmp.dataset().sources, *c["sources"], m["sources"][0])


def _executive() -> None:
    st.markdown("A short summary of the differences. The other tabs give the detail and "
                "the sources for each line.")
    ui.guarded(_glance_cards)
    ui.guarded(_glance_table)
    ui.guarded(_performance_chart, "summary")


# =========================================================================== B. data

def _distributions() -> None:
    d = cmp.dataset()
    t = d.data
    st.subheader("How far each feature's distribution differs")
    _chart(charts.shift_sizes(list(t["feature"]), list(t["shift_size"]),
                              list(t["shift_measure"])))
    _reading("How far apart the two files' distributions of each feature are: the KS D "
             "statistic for numeric features (the largest gap between the two cumulative "
             "distributions) and Cramér's V for categorical ones. 0 means identical. The "
             "axis runs to at least 0.5 so small differences aren't stretched.",
             "Whether either distribution is realistic, or how the difference affects churn.")
    with st.expander("Medians and size labels"):
        st.dataframe(pd.DataFrame({
            "Feature": t["feature"],
            "Measure": t["shift_measure"],
            "Size": [fmt.num(v, 3) for v in t["shift_size"]],
            "Size label": t["shift_magnitude"],
            f"Median in {_short('a')}": [fmt.num(v, 0) if pd.notna(v) else "–"
                                        for v in t["median_a"]],
            f"Median in {_short('b')}": [fmt.num(v, 0) if pd.notna(v) else "–"
                                        for v in t["median_b"]],
        }), hide_index=True, width="stretch")
    top = t.sort_values("shift_size", ascending=False).head(3)
    ui.labelled("S", f"Largest shifts: {fmt.listing(top['feature'])}",
                "Support Calls, Payment Delay and Total Spend have the largest differences; "
                "most other features are close to identical in the two files."
                if list(top["feature"]) == ["Support Calls", "Payment Delay", "Total Spend"]
                else "These three features differ most between the files.")
    ui.source_line(*d.sources)


def _effects() -> None:
    d = cmp.dataset()
    t = d.data
    st.subheader("Feature–churn relationships in each file")
    for measure, part in t.groupby("churn_effect_measure", sort=False):
        label = ("Rank-biserial r (numeric features)" if "rank" in measure
                 else "Cramér's V (categorical features)")
        _chart(_room(charts.effects_a_vs_b(
            label, list(part["feature"]), list(part["effect_size_a"]),
            list(zip(part["ci_low_a"], part["ci_high_a"])), list(part["effect_size_b"]),
            list(zip(part["ci_low_b"], part["ci_high_b"])))))
    _reading("Each feature's relationship with churn, measured separately in each file, with "
             "its 95% interval. Rank-biserial r runs from −1 to 1 (above 0: churners have "
             "higher values); Cramér's V runs from 0 to 1. The axes always show the full "
             "range, so differences are drawn at their true size.",
             "That a feature has any effect on churn, or which file is right. These are "
             "associations within each file.")
    rel = t.set_index("feature")
    rev = list(t.loc[t["direction_reversed"].astype(bool), "feature"])
    ui.labelled("S", "Tenure reverses",
                f"Rank-biserial r is {fmt.num(rel.loc['Tenure', 'effect_size_a'], 3)} in A and "
                f"{fmt.num(rel.loc['Tenure', 'effect_size_b'], 3)} in B: in the training "
                "file churners have slightly shorter tenure, in the testing file longer. "
                + ("It is the only feature the saved comparison marks as reversed."
                   if rev == ["Tenure"] else ""))
    ui.labelled("S", "Payment Delay and Contract Length move in opposite directions",
                "Payment Delay's r rises from "
                f"{fmt.num(rel.loc['Payment Delay', 'effect_size_a'], 3)} (A) to "
                f"{fmt.num(rel.loc['Payment Delay', 'effect_size_b'], 3)} (B). "
                f"Contract Length's V falls from "
                f"{fmt.num(rel.loc['Contract Length', 'effect_size_a'], 3)} to "
                f"{fmt.num(rel.loc['Contract Length', 'effect_size_b'], 3)}. Last "
                f"Interaction goes from {fmt.num(rel.loc['Last Interaction', 'effect_size_a'], 3)}"
                f" to {fmt.num(rel.loc['Last Interaction', 'effect_size_b'], 3)}.")
    ui.source_line(*d.sources)


def _rates() -> None:
    options = [f for f in paths.FEATURES if f != "Total Spend"]
    feature = _picker("Feature", options, "ab_rate_feature", FOCUS[0])
    r = cmp.rates_by_value(feature)
    d = cmp.dataset().data.set_index("feature")
    t = r.data
    categorical = feature in CATEGORICAL
    st.subheader(f"Churn rate at each value of {feature}")
    _chart(charts.rate_by_value_a_vs_b(feature, list(t["value"]), list(t["rate_a"]),
                                       list(t["rate_b"]), categorical))
    _reading("The share of rows that churned at each saved value of the feature, in each "
             "file. The y axis runs from 0 to 100% in every view, so the two files and all "
             "features are drawn on the same scale.",
             "Why the two files differ, or what would happen to a customer whose value "
             "changed. The per-value intervals are not drawn; the saved table holds the "
             "interval of the difference between the files.")
    if not categorical and pd.notna(d.loc[feature, "churn_rate_step_a"]):
        ui.labelled("S", "Largest churn-rate step in each file",
                    f"A: {d.loc[feature, 'churn_rate_step_a']} "
                    f"({fmt.signed(d.loc[feature, 'churn_rate_jump_a'] * 100, 1)} points). "
                    f"B: {d.loc[feature, 'churn_rate_step_b']} "
                    f"({fmt.signed(d.loc[feature, 'churn_rate_jump_b'] * 100, 1)} points).")
    big = t.loc[t["difference_b_minus_a"].abs().idxmax()]
    ui.labelled("S", "Largest gap between the files",
                f"At {feature} = {_value(big['value'])}:{fmt.pct(big['rate_a'], 1)} in A and "
                f"{fmt.pct(big['rate_b'], 1)} in B (difference "
                f"{fmt.signed(big['difference_b_minus_a'] * 100, 1)} points, 95% CI "
                f"{fmt.signed(big['ci_low'] * 100, 1)} to {fmt.signed(big['ci_high'] * 100, 1)}).")
    ui.source_line(*r.sources)


def _correlations() -> None:
    c = cmp.correlations()
    st.subheader("Strongest feature–feature correlations")
    rows = []
    for exp in cmp.EXPS:
        for pair, rho in c[exp]["pairs"]:
            rows.append({"Experiment": _exp_name(exp), "Pair": pair,
                         "Spearman ρ": fmt.num(rho, 3)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    ui.labelled("O", "Features are more related to each other in A",
                f"The largest |ρ| between two features is {fmt.num(c['a']['max_abs'], 3)} in A "
                f"and {fmt.num(c['b']['max_abs'], 3)} in B. Both are small.")
    ui.source_line(*c["sources"])


def _phase2_ranks() -> None:
    r = cmp.ranks().data
    ra = cmp.rank_agreement()
    a = r[r["exp"] == "a"].set_index("feature").loc[list(paths.FEATURES)]
    b = r[r["exp"] == "b"].set_index("feature").loc[list(paths.FEATURES)]
    order = list(a.sort_values("phase2_rank").index)
    st.subheader("Strength of each relationship, as a ranking")
    _chart(charts.rank_a_vs_b("Phase 2 rank of each feature's<br>relationship with churn",
                              order, [int(a.loc[f, "phase2_rank"]) for f in order],
                              [int(b.loc[f, "phase2_rank"]) for f in order]))
    _reading("Each feature's rank by the size of its relationship with churn (|r| for "
             "numeric, V for categorical), in each file. A long grey line means the feature "
             "moved a long way between the files.",
             "That r and V are on the same scale; they aren't, so this ranking is "
             "approximate.")
    ui.labelled("M", "The rankings differ between the files",
                f"Spearman ρ between the two Phase 2 rankings is "
                f"{fmt.num(ra['rho'][cmp.ACROSS['phase2']], 2)}. {RHO_CAVEAT}")
    ui.source_line(*ra["sources"])


def _data() -> None:
    st.markdown("Phase 1–2 statistics for each file, side by side. Data Intelligence has "
                "the full detail for one file at a time.")
    nav.link(paths.DATA)
    ui.guarded(_distributions)
    ui.guarded(_effects)
    ui.guarded(_rates)
    ui.guarded(_correlations)
    ui.guarded(_phase2_ranks)


# =========================================================================== C. model behaviour

def _settings() -> None:
    s = cmp.summary()
    keys = sorted(s["exp"]["a"]["settings"])
    st.subheader("The same model in both experiments")
    st.dataframe(pd.DataFrame({
        "Setting": keys,
        _exp_name("a"): [str(s["exp"]["a"]["settings"][k]) for k in keys],
        _exp_name("b"): [str(s["exp"]["b"]["settings"].get(k, "–")) for k in keys],
    }), hide_index=True, width="stretch")
    ui.labelled("O", "Identical tuned settings" if s["same_settings"]
                else "The tuned settings differ",
                "Model choice and tuning are unlikely to explain the differences between "
                "the experiments. That doesn't rule out everything else, for example the "
                "different holdout sizes or random variation in fitting."
                if s["same_settings"] else "")
    ui.source_line(*s["settings_sources"])


def _performance_chart(where: str) -> None:
    p = cmp.performance()
    t = p.data
    models = list(MODEL_NAMES)
    pairs = {exp: [(int(t[(t["exp"] == exp) & (t["model"] == m)]["errors"].iloc[0]),
                    int(t[(t["exp"] == exp) & (t["model"] == m)]["rows"].iloc[0]))
                   for m in models] for exp in cmp.EXPS}
    st.subheader("Holdout error rate of each model")
    _chart(charts.error_rates_a_vs_b([MODEL_NAMES[m] for m in models], pairs["a"],
                                     pairs["b"]), key=f"ab_errors_{where}")
    _reading("The share of holdout rows each model gets wrong at a 0.5 cut-off, each "
             "experiment on its own holdout. The axis starts at 0, so the random forests' "
             "near-zero bars are drawn as near zero; the labels give the values.",
             "How either model would do on new customers, or on the other file.")
    ui.source_line(*p.sources)


def _performance_table() -> None:
    p = cmp.performance()
    t = p.data
    names = {**MODEL_NAMES}
    st.dataframe(pd.DataFrame({
        "Experiment": [_short(e) for e in t["exp"]],
        "Model": [names.get(m, m.replace("final @", "Tuned random forest at"))
                  for m in t["model"]],
        "CV PR-AUC": [_score(v) if pd.notna(v) else "–" for v in t["cv_pr_auc"]],
        "Holdout PR-AUC": [_score(v) for v in t["pr_auc"]],
        "Holdout F1": [_score(v) for v in t["f1"]],
        "Errors (FP + FN)": [f"{fmt.count(e)} ({fmt.count(a)} + {fmt.count(b)})"
                             for e, a, b in zip(t["errors"], t["fp"], t["fn"])],
        "Error rate": [fmt.pct(v, 3) for v in t["error_rate"]],
    }), hide_index=True, width="stretch")
    sizes = [fmt.count(t[t["exp"] == e]["rows"].iloc[0]) for e in cmp.EXPS]
    st.caption("Scores near 1 are shown with more decimals; only a saved value of exactly "
               f"1 is printed as 1.0000. The holdouts differ in size ({sizes[0]} rows in A, "
               f"{sizes[1]} in B), so compare rates, not error counts.")
    ui.labelled("O", "Both forests are near-perfect on their own holdout",
                "The logistic regression shows how differently the two files are built: it "
                "makes proportionally more errors in B. Why scores this high say little about "
                "real customers is covered under Overall interpretation.")
    ui.source_line(*p.sources)


def _model_ranks() -> None:
    r = cmp.ranks().data
    ra = cmp.rank_agreement()
    which = _picker("Ranking", ["Phase 4 mean |SHAP|", "Phase 3 permutation importance"],
                    "ab_rank_kind", "Phase 4 mean |SHAP|")
    col = "shap_rank" if which.startswith("Phase 4") else "perm_rank"
    key = "phase4" if col == "shap_rank" else "phase3"
    a = r[r["exp"] == "a"].set_index("feature")
    b = r[r["exp"] == "b"].set_index("feature")
    order = list(a.sort_values(col).index)
    st.subheader("How each model ranks the features")
    _chart(charts.rank_a_vs_b(f"{which} rank<br>each experiment's own model", order,
                              [int(a.loc[f, col]) for f in order],
                              [int(b.loc[f, col]) for f in order]))
    _reading("Each feature's rank in each experiment's own model, 1 being the most "
             "important. A long grey line means the two models rank that feature very "
             "differently.",
             "That a high-ranked feature has any effect on churn, or that one ranking is "
             "right.")
    t = ra["rho"]
    st.dataframe(pd.DataFrame({
        "Comparison": list(t),
        "Spearman ρ": [fmt.num(v, 3) for v in t.values()],
    }), hide_index=True, width="stretch")
    ui.labelled("M", "Similar methods, different learned relationships",
                "Within each experiment, the three rankings (Phase 2 effect sizes, which use "
                "no model; Phase 3 permutation; Phase 4 SHAP) agree closely. Across the "
                f"experiments they don't (ρ {fmt.num(t[cmp.ACROSS['phase4']], 2)}–"
                f"{fmt.num(t[cmp.ACROSS['phase2']], 2)}). Using the same model and settings "
                "doesn't mean the two models learned the same relationships: each one "
                f"follows its own file. {RHO_CAVEAT}")
    ui.source_line(*ra["sources"], *cmp.ranks().sources)


def _thresholds() -> None:
    c = cmp.crossing()
    p = cmp.performance().data
    st.subheader("Thresholds and threshold crossing")
    cols = st.columns(2)
    for col, exp in zip(cols, cmp.EXPS):
        x = c[exp]
        row = p[(p["exp"] == exp) & (p["model"].str.startswith("final @"))].iloc[0]
        with col, st.container(border=True):
            ui.experiment_heading(exp)
            ui.stat("Decision threshold", fmt.num(x["threshold"], 2),
                    "Chosen in Phase 3 to maximise F1 on out-of-fold predictions")
            ui.stat("Holdout errors at this threshold", _err(int(row["errors"]),
                                                             int(row["rows"])))
            for group, (rows, none) in x["no_single"].items():
                ui.stat(f"No single feature can cross: {group}",
                        f"{fmt.count(none)} of {fmt.count(rows)}",
                        f"{fmt.pct(none / rows, 1)} of the group in the 2,000-row sample")
    ui.notice(CROSSING_CAVEAT)
    ui.labelled("M", "The pattern runs the other way in each model",
                "In A, every predicted-stay row can be pushed over the threshold by one "
                "feature, but most predicted-churn rows can't be pulled back by any single "
                "feature. In B it is roughly reversed."
                if _a_stay_all_cross(c) else
                "The two models differ in which group one feature alone can move.")
    st.caption("Threshold crossing finds the smallest change in one feature that flips the "
               "model's output. It describes the model, not a change a customer could or "
               "should make. Groups of fewer than 20 rows are not shown.")
    ui.source_line(*c["sources"])


def _a_stay_all_cross(c: dict) -> bool:
    stay = c["a"]["no_single"].get("non-churner, predicted stay")
    churn_a = c["a"]["no_single"].get("churner, predicted churn")
    churn_b = c["b"]["no_single"].get("churner, predicted churn")
    stay_b = c["b"]["no_single"].get("non-churner, predicted stay")
    if not (stay and churn_a and churn_b and stay_b):
        return False
    return (stay[1] == 0 and churn_a[1] / churn_a[0] > 0.5
            and stay_b[1] / stay_b[0] > churn_b[1] / churn_b[0])


def _model() -> None:
    st.markdown("Phase 3 performance and the main Phase 4 model results, each experiment "
                "on its own holdout.")
    nav.link(paths.PERFORMANCE)
    ui.guarded(_settings)
    ui.guarded(_performance_chart, "model")
    ui.guarded(_performance_table)
    ui.guarded(_model_ranks)
    ui.guarded(_thresholds)


# =========================================================================== D. explainability

def _shap() -> None:
    r = cmp.ranks().data
    ra = cmp.rank_agreement()
    a = r[r["exp"] == "a"].set_index("feature")
    b = r[r["exp"] == "b"].set_index("feature")
    order = list(a.sort_values("shap_rank").index)
    st.subheader("Global SHAP importance")
    _chart(charts.importance_a_vs_b(order, [float(a.loc[f, "shap"]) for f in order],
                                    [float(b.loc[f, "shap"]) for f in order]))
    _reading("Mean |SHAP| per feature: how far, on average, the feature moves a prediction, "
             "each experiment's own model on 2,000 rows of its own holdout. Features are "
             "ordered by A.",
             "That the two models can be compared feature by feature as if they were one "
             "model; each value is relative to its own model.")
    ui.labelled("M", f"Rank correlation across the experiments: "
                     f"ρ = {fmt.num(ra['rho'][cmp.ACROSS['phase4']], 2)}", RHO_CAVEAT)
    ui.source_line(*cmp.ranks().sources)


def _methods() -> None:
    m = cmp.methods()
    c = cmp.correlations()
    st.subheader("Path-dependent vs interventional SHAP")
    st.dataframe(pd.DataFrame({
        "Experiment": [_exp_name(e) for e in cmp.EXPS],
        "Rank agreement (ρ)": [fmt.num(m[e]["rho"], 3) for e in cmp.EXPS],
        "Features where the methods disagree": [fmt.listing(m[e]["flagged"])
                                                if m[e]["flagged"] else "None"
                                                for e in cmp.EXPS],
        "Same top three": ["Yes" if m[e]["same_top3"] else "No" for e in cmp.EXPS],
    }), hide_index=True, width="stretch")
    ui.labelled("S", "The methods agree in B but not fully in A",
                f"{len(m['a']['flagged'])} features are flagged in A and "
                f"{len(m['b']['flagged'])} in B, each on {fmt.count(m['a']['rows'])} rows.")
    ui.labelled("H", "A possible reason: feature dependence",
                f"The largest feature–feature |ρ| is {fmt.num(c['a']['max_abs'], 2)} in A "
                f"and {fmt.num(c['b']['max_abs'], 2)} in B. The two methods treat related "
                "features differently, so stronger dependence in A could explain the "
                "disagreement. I haven't tested this.")
    ui.source_line(*m["sources"], *c["sources"])


def _steps() -> None:
    s = cmp.steps()
    t = s.data
    real = (t["phase2_jump_ci_low"] * t["phase2_jump_ci_high"]) > 0
    st.subheader("Where the steps fall")
    st.dataframe(pd.DataFrame({
        "Experiment": t["experiment"],
        "Feature": t["feature"],
        "Churn-rate step (Phase 2)": [f"{v}" if r else f"{v} (no clear step)"
                                      for v, r in zip(t["phase2_churn_rate_step"], real)],
        "SHAP step (Stage 3)": t["stage3_shap_step"],
        "PDP step (Stage 4)": t["stage4_pdp_step"],
        "Same values": ["Yes" if str(a) == str(b) == "True" else "No" for a, b in
                        zip(t["shap_step_matches_phase2"], t["pdp_step_matches_phase2"])],
    }), hide_index=True, width="stretch")
    match = (t["shap_step_matches_phase2"].astype(str) == "True") & \
        (t["pdp_step_matches_phase2"].astype(str) == "True")
    counts = {e: (int(match[t["experiment"] == key].sum()), int((t["experiment"] == key).sum()))
              for e, key in (("a", "A"), ("b", "B"))}
    unclear = [f"{f} in {k}" for f, k in zip(t.loc[~match & ~real, "feature"],
                                              t.loc[~match & ~real, "experiment"])]
    ui.labelled("M", "Each model's steps sit on its own file's cut-offs",
                "The largest SHAP step and the largest PDP step fall on the same pair of "
                f"values as the file's largest churn-rate step for {counts['a'][0]} of "
                f"{counts['a'][1]} features in A and {counts['b'][0]} of {counts['b'][1]} in B"
                + (f". The exception, {fmt.listing(unclear)}, has no clear churn-rate step "
                   "in that file" if unclear else "")
                + ". The cut-offs themselves differ between the files (for example Payment "
                  "Delay and Tenure).")
    st.caption("'No clear step' means the 95% interval of the Phase 2 jump includes zero.")
    ui.source_line(*s.sources)


def _interactions() -> None:
    x = cmp.interactions()
    ib = cmp.dataset().data["feature"]
    st.subheader("Interactions")
    cols = st.columns(2)
    for col, exp in zip(cols, cmp.EXPS):
        i = x[exp]
        with col, st.container(border=True):
            ui.experiment_heading(exp)
            ui.stat("Pairs by strength", f"{i['counts'].get('clear', 0)} clear, "
                    f"{i['counts'].get('weak', 0)} weak, "
                    f"{i['counts'].get('negligible', 0)} negligible", "of 45 feature pairs")
            st.markdown("**Five strongest pairs**  \n" + "  \n".join(
                f"{n}. {p}" for n, p in enumerate(i["top5"], 1)))
            ui.stat("Interaction share per feature",
                    f"{fmt.pct(i['share_min'], 0)} – {fmt.pct(i['share_max'], 0)}")
    _shares_chart(x, list(ib))
    ui.labelled("M", "Both models combine features heavily",
                "In both experiments a large part of each feature's SHAP value comes from "
                "interactions, and the ranges overlap. The strongest pairs differ: Support "
                f"Calls is in {x['a']['with_support_calls']} of A's top five and "
                f"{x['b']['with_support_calls']} of B's.")
    ui.source_line(*x["sources"])


def _shares_chart(x: dict, features: list[str]) -> None:
    shares = {e: x[e]["shares"] for e in cmp.EXPS}
    _chart(charts.share_a_vs_b("Share of each feature's SHAP value<br>that comes from "
                               "interactions", "Interaction share (%)", features,
                               [float(shares["a"][f]) for f in features],
                               [float(shares["b"][f]) for f in features]))
    _reading("For each feature, how much of its SHAP value the interaction values assign "
             "to pairs with other features rather than to the feature alone.",
             "Which pairs matter for real customers; interaction values describe the model.")


def _pdp() -> None:
    p = cmp.pdp()
    t = p.data
    feats = [f for f in paths.FEATURES]
    get = {e: t[t["experiment"] == k].set_index("feature")["share_rows_unaffected"]
           for e, k in (("a", "A"), ("b", "B"))}
    st.subheader("How much the PDP average hides")
    _chart(charts.share_a_vs_b("Rows that don't move at the<br>largest PDP step",
                               "Share of the 2,000 rows (%)", feats,
                               [float(get["a"][f]) if f in get["a"] else None for f in feats],
                               [float(get["b"][f]) if f in get["b"] else None for f in feats]))
    _reading("At each feature's largest PDP step, the share of individual rows (ICE curves) "
             "whose prediction doesn't change. A missing bar means the feature has no PDP "
             "in that experiment.",
             "That those rows are unaffected by the feature in general; it covers one step "
             "only.")
    conceal = {k: (int(t[t["experiment"] == k]["pdp_conceals_variation"].astype(bool).sum()),
                   int((t["experiment"] == k).sum())) for k in ("A", "B")}
    ui.labelled("M", "The average curve hides large differences between rows",
                f"The PDP hides row-level variation for {conceal['A'][0]} of {conceal['A'][1]} "
                f"features in A and {conceal['B'][0]} of {conceal['B'][1]} in B.")
    ui.source_line(*p.sources)


def _crossing_shares() -> None:
    c = cmp.crossing()
    st.subheader("Which features can move a prediction across the threshold")
    groups = [g for g in c["a"]["groups"] if g in c["b"]["groups"]]
    group = _picker("Group", groups, "ab_cross_group", groups[0])
    feats = list(paths.FEATURES)
    get = {e: c[e]["data"][c[e]["data"]["outcome_at_threshold"] == group]
           .set_index("feature")["share_can_cross"] for e in cmp.EXPS}
    _chart(charts.share_a_vs_b(f"“{group}” rows that one<br>feature alone can move "
                               "across<br>the threshold", "Share of the group (%)", feats,
                               [float(get["a"][f]) if f in get["a"] else None for f in feats],
                               [float(get["b"][f]) if f in get["b"] else None for f in feats]))
    _reading("For one group of correctly predicted rows, the share that changing this one "
             "feature (with the others held fixed) moves across that model's own threshold.",
             "A change a customer could make, or comparable sensitivity between the models.")
    ui.notice(CROSSING_CAVEAT)
    st.caption("Individual explanations are shown here only as aggregate shares. Groups of "
               "fewer than 20 rows are left out.")
    ui.source_line(*c["sources"])


def _explainability() -> None:
    st.markdown("The main Phase 4 differences between the two models. Model Explainability "
                "has each model's results in full.")
    nav.link(paths.EXPLAIN)
    ui.evidence_badge("M", "These results describe each model, not customers.")
    ui.guarded(_shap)
    ui.guarded(_methods)
    ui.guarded(_steps)
    ui.guarded(_interactions)
    ui.guarded(_pdp)
    ui.guarded(_crossing_shares)


# =========================================================================== E. integrity

def _id_order() -> None:
    x = cmp.id_order()
    st.subheader("Row order follows the label")
    cols = st.columns(2)
    for col, exp in zip(cols, cmp.EXPS):
        i = x[exp]
        with col, st.container(border=True):
            ui.experiment_heading(exp)
            ui.stat("CustomerID vs churn (rank-biserial r)", fmt.num(i["effect_size"], 3),
                    f"95% CI {fmt.num(i['ci_low'], 3)} to {fmt.num(i['ci_high'], 3)}")
            ui.stat("Runs of the same label in ID order",
                    f"{fmt.count(i['runs'])}",
                    f"about {fmt.count(round(i['expected_runs']))} expected if the order "
                    "were random")
            ui.stat("Largest |ρ| between ID and a feature, within each class",
                    fmt.num(i["max_within_class"], 3))
    ui.labelled("S", "Both files are sorted by label, in opposite directions",
                "In A churners come first; in B they tend to come later. Within each class, "
                "ID is unrelated to the features. CustomerID was not one of the model's 10 "
                "features, so this sorting doesn't reach the models.")
    st.caption("No CustomerID values or ID ranges are shown.")
    ui.source_line(*x["sources"])


def _decimals() -> None:
    s = cmp.spend_decimals()
    by = s["by_class"].set_index("class")
    blk = s["block"]
    later = blk.iloc[-1]
    st.subheader("Total Spend decimals")
    cols = st.columns(2)
    with cols[0], st.container(border=True):
        ui.experiment_heading("a")
        ui.stat("Decimals vs churn (Cramér's V)", fmt.num(s["v"], 3),
                f"95% CI {fmt.num(s['v_ci'][0], 3)} – {fmt.num(s['v_ci'][1], 3)}")
        ui.stat("Rows with decimals", f"Stayed {fmt.pct(by.loc['Stayed', 'share'], 1)}",
                f"Churned {fmt.pct(by.loc['Churned', 'share'], 1)}")
        ui.stat("Within the block of rows that has decimals",
                f"V = {fmt.num(later['cramers_v'], 3)}",
                f"p = {fmt.num(later['p_value'], 2)}: decimals no longer track churn")
    with cols[1], st.container(border=True):
        ui.experiment_heading("b")
        ui.stat("Total Spend decimals", "None",
                f"Saved note: “{s['b_note']}”" if s["b_note"] else "")
    r = s["rounding"]
    ui.labelled("S", "The decimals mark a batch of rows, not churn",
                "In A, decimals appear only from one point in the row order on. Across the "
                "whole file they track churn, but inside that block they don't. Rounding "
                f"Total Spend to whole numbers moves its effect size from "
                f"{fmt.num(r['rank_biserial_before'], 5)} to "
                f"{fmt.num(r['rank_biserial_after'], 5)}.")
    st.caption("The point in the row order where the decimals start is not shown, because "
               "it would reveal a CustomerID.")
    ui.source_line(*s["sources"])


def _rules() -> None:
    x = cmp.rules()
    a = x["a"][x["a"]["kind"] != "any of the nine"]
    b = x["b"][x["b"]["kind"] != "any of the nine"]
    rules = list(a["rule"])
    st.subheader("The nine training-file rules in both files")
    _chart(_room(charts.rules_both(rules, list(a["churn_rate_flagged"]),
                             list(zip(a["ci_low"], a["ci_high"])),
                             list(b["churn_rate_flagged"]),
                             list(zip(b["ci_low"], b["ci_high"])))))
    _reading("Phase 2 found nine yes/no rules in the training file. For each rule, the "
             "churn rate among the rows it flags, in each file. The rules were described in "
             "B, not applied to B as a model.",
             "That either file's labels were made by these rules; only that they match A's "
             "labels almost exactly.")
    _chart(charts.share_a_vs_b("Share of rows each rule flags", "Rows flagged (%)", rules,
                               list(a["coverage"]), list(b["coverage"])))
    _reading("How many rows each rule flags in each file. The files' different "
             "distributions put many more B rows on the flagged side of several cut-offs.",
             "What the share would be in real customer data.")
    ag = x["agreement"]
    ui.labelled("O", "The rules match A's labels almost exactly, and B's about half the time",
                f"Any-rule agreement with the label: {fmt.pct(ag['a']['agreement'], 3)} in A "
                f"and {fmt.pct(ag['b']['agreement'], 1)} in B, where always predicting the "
                f"larger class would score {fmt.pct(ag['b']['majority_share'], 1)}.")
    ui.labelled("H", "The two files may have been labelled by different processes",
                "This fits the rules, the reversed relationships and the different cut-offs. "
                "Without documentation of how the data was made I can't confirm it, or rule "
                "out one process with different settings or added noise.")
    ui.source_line(*x["sources"])


def _concerns() -> None:
    s = cmp.summary()
    ids = cmp.id_order()
    dec = cmp.spend_decimals()
    c = cmp.correlations()
    d = cmp.dataset().data.set_index("feature")
    a, b = s["exp"]["a"], s["exp"]["b"]
    rows = [
        ("Labels follow simple rules", "O",
         f"Nine rules agree with {fmt.pct(a['rules']['agreement'], 3)} of A's labels; the "
         f"forests make {a['errors']} and {b['errors']} holdout errors."),
        ("Two files from one source disagree", "S",
         f"Tenure r {fmt.num(d.loc['Tenure', 'effect_size_a'], 2)} vs "
         f"{fmt.num(d.loc['Tenure', 'effect_size_b'], 2)}; Contract Length V "
         f"{fmt.num(d.loc['Contract Length', 'effect_size_a'], 2)} vs "
         f"{fmt.num(d.loc['Contract Length', 'effect_size_b'], 2)}."),
        ("Rows sorted by label", "S",
         f"ID vs churn r {fmt.num(ids['a']['effect_size'], 2)} (A), "
         f"{fmt.num(ids['b']['effect_size'], 2)} (B)."),
        ("Total Spend decimals mark a batch (A only)", "S",
         f"V {fmt.num(dec['v'], 2)} overall, near 0 within the block."),
        ("Unusually high churn rates", "O",
         f"{fmt.pct(a['churn_rate']['rate'], 1)} and {fmt.pct(b['churn_rate']['rate'], 1)}."),
        ("Feature dependence created by the labelling", "H",
         f"Largest feature–feature |ρ| {fmt.num(c['a']['max_abs'], 2)} (A) vs "
         f"{fmt.num(c['b']['max_abs'], 2)} (B); may explain the A-only SHAP method gap."),
        ("Different labelling processes", "H",
         "Fits the evidence above; not tested and not documented."),
        ("The data is synthetic", "H",
         "Based on the signs above; the dataset has no documentation to confirm it."),
    ]
    st.subheader("The concerns together")
    st.dataframe(pd.DataFrame({
        "Concern": [r[0] for r in rows], "Evidence": [r[1] for r in rows],
        "What was seen": [r[2] for r in rows],
    }), hide_index=True, width="stretch")
    st.caption("O observed, S statistical, H hypothesis. Hypotheses fit the evidence but "
               "have not been tested.")
    ui.source_line("reports/explainability/stage5_comparative_report.md (section 11)",
                   *s["sources"][:1])


def _integrity() -> None:
    st.markdown("Signs, from Phases 1–2, that the data was generated rather than collected, "
                "and how each one looks in the two files.")
    ui.guarded(_id_order)
    ui.guarded(_decimals)
    ui.guarded(_rules)
    ui.guarded(_concerns)


# =========================================================================== F. interpretation

def _interpretation() -> None:
    s = cmp.summary()
    ra = cmp.rank_agreement()["rho"]
    a, b = s["exp"]["a"], s["exp"]["b"]
    within = [v for k, v in ra.items() if k.startswith("within")]
    st.subheader("What the two experiments show")
    ui.labelled("O", "Each model is near-perfect on its own file",
                f"{_err(a['errors'], a['holdout_rows'])} holdout errors in A and "
                f"{_err(b['errors'], b['holdout_rows'])} in B, with the same model and "
                "settings.")
    ui.labelled("S", "The two files have different feature–churn relationships",
                "Tenure reverses, Payment Delay strengthens, and Contract Length and Last "
                "Interaction weaken (Data and statistics).")
    ui.labelled("M", "Each model follows its own file",
                f"Within each experiment the three rankings agree (ρ {fmt.num(min(within), 2)}–"
                f"{fmt.num(max(within), 2)}); across the experiments they don't. The SHAP and "
                f"PDP steps fall on each file's own cut-offs. {RHO_CAVEAT}")
    ui.labelled("H", "Working explanation", ASSOCIATED + " I think the two files were labelled "
                "by different processes and each model recovered its own file's process. "
                "This is a hypothesis, not an established result.")

    st.subheader("Why the scores are so high")
    ui.labelled("O", "The labels behave like the output of rules",
                f"In A, nine yes/no rules at round cut-offs agree with "
                f"{fmt.pct(a['rules']['agreement'], 3)} of the labels, so a tree model can "
                "copy them. B has no such simple rules, yet its forest still makes only "
                f"{b['errors']} holdout errors.")
    ui.labelled("H", "The scores measure how well each model recovers its file's generator",
                "They are an upper limit that real customer data, which depends on things no "
                "dataset records, would not reach.")

    st.subheader("Why this isn't evidence of real-world capability")
    st.markdown(
        "- There is no independent real-world data. Each model was tested only on a "
        "holdout from its own file, and B is not a validation of A.\n"
        "- The dataset has no documentation: no column definitions, time periods or "
        "collection method, and no way to tell whether features were recorded before churn.\n"
        "- Two files from the same source contradict each other, so there is no single "
        "stable relationship to generalise from.\n"
        f"- Churn rates of {fmt.pct(b['churn_rate']['rate'], 0)} and "
        f"{fmt.pct(a['churn_rate']['rate'], 0)} are far above what is usual, and the "
        f"thresholds ({fmt.num(a['threshold'], 2)} and {fmt.num(b['threshold'], 2)}) "
        "maximise F1 with no costs attached.\n"
        "- SHAP, PDP/ICE and threshold crossing describe the models. None of it is causal.")

    st.subheader("What would be needed")
    st.markdown(
        "- Documented real data, with every feature recorded before the churn date.\n"
        "- Validation over time: train on earlier months, test on later ones.\n"
        "- An independent external sample from a different source.\n"
        "- Realistic churn rates and cost data for choosing a threshold.\n"
        "- Calibration checked against real outcomes, and monitoring after use.")

    st.subheader("What this page does not say")
    st.markdown(
        "- That either file's relationships describe real customers.\n"
        "- That B is right and A wrong, or the other way round.\n"
        "- That a feature's importance means changing it would change churn.")
    ui.source_line("reports/explainability/stage5_comparative_report.md (sections 10–12)",
                   *s["sources"])


# =========================================================================== page

def render() -> None:
    ui.page_header(TITLE, "")
    st.markdown(f'<p class="cip-lead">{PURPOSE}</p>', unsafe_allow_html=True)
    ui.notice(NOT_VALIDATION)
    st.markdown(NOT_CAUSAL)
    st.caption("Each claim carries its evidence label: O observed, S statistical, M "
               "model-derived, H hypothesis (hover over a label for its meaning). Every "
               "number is read from a saved Phase 1–4 output, named under each block.")
    tabs = st.tabs(list(TABS))
    with tabs[0]:
        _executive()
    with tabs[1]:
        _data()
    with tabs[2]:
        _model()
    with tabs[3]:
        _explainability()
    with tabs[4]:
        _integrity()
    with tabs[5]:
        ui.guarded(_interpretation)
