"""Data Intelligence (step 6.4).

What the two files contain, how clean they are, how each feature relates to churn, what
the statistical tests support, and which patterns look like signs of generated data.

One experiment at a time: the selector at the top shows Experiment A or Experiment B on
its own, in five tabs. Only the third choice, "Compare A and B", puts the two files
side by side, and it says that B is not a validation of A.

Every number comes from `core/data_intel.py` or `core/facts.py`, which read saved
Phase 1-2 outputs (with cross-checks where two files hold the same value). Each block
reads all of its numbers first, so a missing or contradicted file replaces that block
with a "not available" panel and the rest of the page still works.

Never shown: CustomerID values (including the edges of the ID bands and the ID where the
Total Spend decimals start), row-level records, and the 25 internal Stage 3 cases. The
two saved PNGs that print CustomerID values on an axis are not used here.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.core import data_intel as di
from app.core import facts, paths
from app.ui import charts, fmt, nav
from app.ui import components as ui

TITLE = "Data Intelligence"

PURPOSE = ("What the data contains, how clean it is, how each feature relates to churn, "
           "and which patterns need caution because they look like signs of generated data.")

VIEWS = {"a": "Experiment A (training file)",
         "b": "Experiment B (testing file)",
         "compare": "Compare A and B"}
TABS = ("Overview", "Data quality", "Features", "Statistics", "Integrity")

NOT_VALIDATION = ("Experiment B is not a validation of Experiment A. The two files are "
                  "separate studies; this view only describes how they differ.")
EXPLORATORY = ("Exploratory: I found these rules by searching the training file. They "
               "describe that file and are not validated business rules.")
ASSOCIATION = ("These are associations in one file, not evidence of cause and effect. "
               "The dataset doesn't say when each column was measured, so some columns "
               "may have been recorded after the customer left.")


def _p(p: float) -> str:
    """p-values as saved; a value stored as 0 is below the smallest float the test gives."""
    if p == 0:
        return "< 1e-300"
    if p < 0.001:
        return f"{p:.1e}".replace("-", fmt.MINUS)
    return f"{p:.3f}"


def _exp_name(exp: str) -> str:
    e = paths.EXPERIMENTS[exp]
    return f"{e['label']} ({e['source']})"


# =========================================================================== overview tab

def _dimensions(exp: str) -> None:
    au = di.audit_overview(exp)
    n = facts.rows(exp)
    rate = facts.churn_rate(exp)
    feats = facts.features(exp)

    st.subheader("What was analysed")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ui.stat("Rows in the file", fmt.count(au["rows"]))
    with c2:
        removed = au["fully_empty_rows"]
        ui.stat("Rows after cleaning", fmt.count(n.value),
                f"{fmt.count(removed)} empty row removed" if removed == 1 else
                f"{fmt.count(removed)} empty rows removed" if removed else "no rows removed")
    with c3:
        ui.stat("Columns", str(au["columns"]),
                f"{len(feats.value['features'])} features, "
                f"{fmt.listing(feats.value['excluded'])}")
    with c4:
        r = rate.value
        ui.stat("Churn rate", fmt.pct(r["rate"]),
                f"95% CI {fmt.pct_range(r['ci_low'], r['ci_high'])}")
    st.caption("Churn is the label (1 = churned). CustomerID is a row number: it is "
               "excluded from every analysis and model input, and never shown here.")
    ui.sources(au["source"], n.source, rate.source, feats.source)


def _target(exp: str) -> None:
    t = di.target_counts(exp)
    rate = facts.churn_rate(exp).value
    stayed, churned = (int(v) for v in t.data["count"])
    st.subheader("How many customers churned")
    st.plotly_chart(charts.target_distribution(exp, stayed, churned),
                    config=charts.CONFIG, width="stretch")
    ui.labelled("S", f"Churn rate {fmt.pct(rate['rate'])} "
                     f"(95% CI {fmt.pct_range(rate['ci_low'], rate['ci_high'])})",
                "The interval is narrow because the file is large. It describes this file "
                "only; nothing says these rows are a sample of a real customer base.")
    ui.source_line(*t.sources)


def _dictionary(exp: str) -> None:
    t = di.dictionary(exp)
    st.subheader("The ten features")
    d = t.data
    df = pd.DataFrame({"Feature": d["feature"], "Type in this file": d["type"],
                       "Values": d["values"], "Likely meaning": d["meaning"]})
    st.dataframe(df, hide_index=True, width="stretch")
    st.caption("The download has no documentation. The meanings are my reading of the "
               "column names, not facts: units and time periods are unknown.")
    ui.source_line(*t.sources)


def _overview_tab(exp: str) -> None:
    ui.guarded(_dimensions, exp)
    ui.guarded(_target, exp)
    ui.guarded(_dictionary, exp)


# =========================================================================== quality tab

def _missing_and_duplicates(exp: str) -> None:
    au = di.audit_overview(exp)
    st.subheader("Missing values and duplicates")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ui.stat("Rows with a missing value", fmt.count(au["rows_with_any_missing"]),
                f"{fmt.count(au['fully_empty_rows'])} of them fully empty")
    with c2:
        ui.stat("Exact duplicate rows", fmt.count(au["exact_duplicate_rows"]))
    with c3:
        ui.stat("Duplicates ignoring the ID", fmt.count(au["duplicate_rows_ignoring_id"]))
    with c4:
        ui.stat("Repeated IDs", fmt.count(au["repeated_ids"]),
                f"{fmt.count(au['missing_ids'])} rows without an ID")
    if au["rows_with_any_missing"] == au["fully_empty_rows"]:
        st.markdown(f"{ui.evidence_badge_html('O')}Every missing value in this file sits in "
                    "a fully empty row, so removing those rows leaves no gaps and nothing "
                    "needs to be filled in.", unsafe_allow_html=True)
    ui.source_line(au["source"])


def _types(exp: str) -> None:
    p = di.column_profile(exp)
    st.subheader("Data types")
    d = p.data
    df = pd.DataFrame({"Feature": d["column"], "Type as read": d["dtype"].astype(str),
                       "Missing": d["missing"], "Distinct values": d["n_unique"]})
    st.dataframe(df, hide_index=True, width="stretch")
    if (p.data["dtype"].astype(str) == "float64").any() and p.data["missing"].sum() > 0:
        st.caption("The numbers are read as decimals (float64) only because the empty row "
                   "forces pandas to allow missing values. After that row is removed, they "
                   "are whole numbers again, except Total Spend (see Integrity).")
    ui.source_line(*p.sources)


def _numeric_quality(exp: str) -> None:
    q = di.numeric_quality(exp)
    st.subheader("Ranges and outliers")
    d = q.data
    df = pd.DataFrame({
        "Feature": d["column"],
        "Min": d["min"].map(lambda v: f"{v:g}"),
        "Median": d["median"].map(lambda v: f"{v:g}"),
        "Max": d["max"].map(lambda v: f"{v:g}"),
        "Negative": d["negative_values"].astype(int).map(fmt.count),
        "Not whole": d["non_integer_values"].astype(int).map(fmt.count),
        "IQR fences": [f"{lo:g} to {hi:g}" for lo, hi in zip(d["lower_fence"],
                                                              d["upper_fence"])],
        "Outside fences": d["outliers"].astype(int).map(fmt.count),
    })
    st.dataframe(df, hide_index=True, width="stretch")
    outliers = int(d["outliers"].sum())
    negatives = int(d["negative_values"].sum())
    st.markdown(
        f"{ui.evidence_badge_html('O')}"
        + (f"No value lies outside its 1.5 × IQR fences and no value is negative. "
           if outliers == 0 and negatives == 0 else
           f"{fmt.count(outliers)} values lie outside their 1.5 × IQR fences and "
           f"{fmt.count(negatives)} are negative. ")
        + "Every feature stays inside a tidy, round-numbered range.",
        unsafe_allow_html=True)
    with st.expander("How the outlier check works"):
        st.markdown("The fences are the first quartile minus 1.5 × the interquartile range "
                    "and the third quartile plus 1.5 × that range. It is a common rule of "
                    "thumb. A value outside the fences would only be flagged for a closer "
                    "look, not removed automatically.")
    ui.source_line(*q.sources)


def _categories(exp: str) -> None:
    c = di.categorical_quality(exp)
    st.subheader("Categories")
    d = c.data
    variants = int(d["case_or_space_variant"].astype(bool).sum())
    cols = st.columns(len(di.CATEGORICAL), gap="medium")
    for col, f in zip(cols, di.CATEGORICAL):
        part = d[d["column"] == f]
        with col:
            st.markdown(f"**{f}**")
            st.dataframe(pd.DataFrame({"Value": part["value"],
                                       "Rows": part["count"].astype(int).map(fmt.count)}),
                         hide_index=True, width="stretch")
    st.markdown(f"{ui.evidence_badge_html('O')}"
                + ("No spelling, case or spacing variants: each category is written one way."
                   if variants == 0 else
                   f"{variants} values differ from another only in case or spacing."),
                unsafe_allow_html=True)
    ui.source_line(*c.sources)


def _cleaning(exp: str) -> None:
    au = di.audit_overview(exp)
    q = di.numeric_quality(exp)
    spend_decimals = int(q.data.loc[q.data["column"] == "Total Spend",
                                    "non_integer_values"].iloc[0])
    empty = au["fully_empty_rows"]
    st.subheader("Cleaning decisions")
    items = [
        (f"Removed the {fmt.count(empty)} fully empty row{'s' if empty != 1 else ''}."
         if empty else "No rows removed: this file has no empty rows."),
        "Stored the numeric columns and Churn as whole numbers"
        + (", except Total Spend, which has decimals in this file." if spend_decimals
           else "."),
        "Left CustomerID out of every analysis and model, because the row order relates "
        "to churn (see Integrity).",
        "Removed no outliers, because the check found none.",
        "Kept every category as written, because none had spelling variants.",
        "Kept Total Spend as recorded. Phase 3 tested rounding and truncating the decimals, "
        "and neither changed the results.",
        "Kept the two files separate: never merged, and each analysed on its own.",
    ]
    st.markdown("\n".join(f"- {i}" for i in items))
    ui.source_line(au["source"], "docs/01_data_quality_report.md",
                   "docs/03_model_development.md")


def _quality_tab(exp: str) -> None:
    ui.guarded(_missing_and_duplicates, exp)
    ui.guarded(_types, exp)
    ui.guarded(_numeric_quality, exp)
    ui.guarded(_categories, exp)
    ui.guarded(_cleaning, exp)


# =========================================================================== features tab

def _numeric_feature(exp: str, feature: str) -> None:
    b = di.binned_distribution(exp, feature)
    whole = feature != "Total Spend"
    by_value = di.rate_by_value(exp, feature) if whole else None
    step, step_source = di.largest_step(exp, feature) if whole else (None, "")
    d = b.data
    banded = str(d["value"].iloc[0]).startswith("(")
    st.plotly_chart(charts.distribution_and_rate(
        exp, feature, list(d["label"]), [int(v) for v in d["n"]],
        [float(v) for v in d["target_rate"]], banded), config=charts.CONFIG, width="stretch")
    st.caption("Bars: rows in each " + ("band" if banded else "value")
               + " (left axis). Line: the share of those rows that churned (right axis)."
               + (" Each band includes its upper edge." if banded else ""))
    ui.source_line(*b.sources)
    if by_value is not None and banded:
        v = by_value.data
        st.plotly_chart(charts.rate_at_each_value(
            exp, feature, [float(x) for x in v["value"]], [float(x) for x in v["rate"]],
            None if step is None else (float(step["from_value"]), float(step["to_value"]))),
            config=charts.CONFIG, width="stretch")
        ui.source_line(*by_value.sources)
    if step is not None:
        ui.labelled("S", f"Largest step: from {step['from_value']:g} to "
                         f"{step['to_value']:g}",
                    f"The churn rate moves from {fmt.pct(step['rate_before'])} to "
                    f"{fmt.pct(step['rate_after'])}, a change of "
                    f"{fmt.signed(step['jump'] * 100, 1)} points (95% CI "
                    f"{fmt.signed(step['ci_low'] * 100, 1)} to "
                    f"{fmt.signed(step['ci_high'] * 100, 1)}). This is the biggest jump "
                    "between neighbouring values; it describes this file only.")
        ui.source_line(step_source)
    elif feature == "Total Spend":
        st.caption("Total Spend has hundreds of distinct values, so it is shown in bands "
                   "only, and no single step is measured.")


def _categorical_feature(exp: str, feature: str) -> None:
    c = di.category_rates(exp, feature)
    d = c.data
    st.plotly_chart(charts.category_rates(
        exp, feature, list(d["value"].astype(str)), [float(v) for v in d["rate"]],
        [float(v) for v in d["ci_low"]], [float(v) for v in d["ci_high"]]),
        config=charts.CONFIG, width="stretch")
    st.caption("Whiskers: 95% Wilson confidence intervals. "
               + "; ".join(f"{v}: {fmt.count(n)} rows" for v, n in zip(d["value"], d["n"])))
    ui.source_line(*c.sources)


def _feature_detail(exp: str, feature: str) -> None:
    if feature in di.NUMERIC:
        _numeric_feature(exp, feature)
    else:
        _categorical_feature(exp, feature)


def _churned_vs_stayed(exp: str) -> None:
    t = di.churned_vs_stayed(exp)
    d = t.data
    st.subheader("Churned and stayed customers compared")
    df = pd.DataFrame({
        "Feature": d["feature"],
        "Median, stayed": d["median_churn_0"].map(lambda v: f"{v:g}"),
        "Median, churned": d["median_churn_1"].map(lambda v: f"{v:g}"),
        "Range, stayed": [f"{lo:g}{fmt.DASH}{hi:g}" for lo, hi in
                          zip(d["min_churn_0"], d["max_churn_0"])],
        "Range, churned": [f"{lo:g}{fmt.DASH}{hi:g}" for lo, hi in
                           zip(d["min_churn_1"], d["max_churn_1"])],
    })
    st.dataframe(df, hide_index=True, width="stretch")
    narrower = [f for f, a0, b0, a1, b1 in zip(d["feature"], d["min_churn_0"],
                                                d["max_churn_0"], d["min_churn_1"],
                                                d["max_churn_1"])
                if (b0 - a0) < (b1 - a1)]
    if narrower:
        st.markdown(f"{ui.evidence_badge_html('O')}For {fmt.listing(narrower)}, the "
                    "customers who stayed cover a narrower range than those who churned: "
                    "outside the stayed range, every row is a churner.",
                    unsafe_allow_html=True)
    ui.source_line(*t.sources)
    ui.figure_frame("eda.fig.numeric_violins", exp,
                    "Distributions by class",
                    "Each violin shows how a feature's values spread among customers who "
                    "stayed and who churned. Wider means more rows at that value.",
                    f"Violin plots of the seven numeric features by churn class, "
                    f"{_exp_name(exp)}.")


def _features_tab(exp: str) -> None:
    st.markdown("Pick a feature to see how many rows take each value and how often those "
                "rows churned.")
    feature = st.selectbox("Feature", di.FEATURES, key=f"di_feature_{exp}")
    ui.guarded(_feature_detail, exp, feature)
    st.caption(ASSOCIATION)
    st.divider()
    ui.guarded(_churned_vs_stayed, exp)


# =========================================================================== statistics tab

def _tests(exp: str) -> None:
    t = di.feature_tests(exp)
    d = t.data
    st.subheader("Which features are associated with churn")
    st.markdown("Each feature was tested against churn: a Mann-Whitney U test for the "
                "numeric features and a chi-square test for the categories. The effect "
                "sizes say how strong each relationship is; the p-values only say whether "
                "it could be chance.")
    num = d[d["feature"].isin(di.NUMERIC)]
    cat = d[d["feature"].isin(di.CATEGORICAL)]
    cols = st.columns([3, 2], gap="medium")
    for col, part in zip(cols, (num, cat)):
        with col:
            st.plotly_chart(charts.effect_sizes(
                exp, str(part["effect_size_name"].iloc[0]).replace("Cramer", "Cramér"),
                list(part["feature"]),
                [float(v) for v in part["effect_size"]], [float(v) for v in part["ci_low"]],
                [float(v) for v in part["ci_high"]]), config=charts.CONFIG, width="stretch")
    st.caption("Dots: effect size. Lines: 95% confidence interval; with this many rows most "
               "intervals are narrower than the dots. Each axis shows the measure's full "
               "range. Rank-biserial r above 0 means churners tend to have "
               "higher values.")
    table = pd.DataFrame({
        "Feature": d["feature"], "Test": d["test"],
        "Effect size": d["effect_size_name"].str.replace("Cramer", "Cramér"),
        "Value": d["effect_size"].map(fmt.signed),
        "95% CI": [f"{fmt.num(lo)} to {fmt.num(hi)}" for lo, hi in
                   zip(d["ci_low"], d["ci_high"])],
        "Size (convention)": d["magnitude"],
        "p": d["p_value"].map(_p),
        "p (Holm)": d["p_holm"].map(_p) if "p_holm" in d else "",
    })
    st.dataframe(table, hide_index=True, width="stretch")

    holm = d["p_holm"] if "p_holm" in d else d["p_value"]
    sig = d[holm < 0.05]
    tiny = sig[sig["magnitude"] == "negligible"]
    not_sig = d[holm >= 0.05]
    text = (f"After the Holm correction, {len(sig)} of {len(d)} features are significant at "
            "the 5% level.")
    if len(tiny):
        text += (f" {len(tiny)} of them ({fmt.listing(tiny['feature'])}) have a "
                 "negligible effect size: with this many rows, even a very small difference "
                 "becomes significant.")
    if len(not_sig):
        text += f" {fmt.listing(not_sig['feature'])}: no evidence of a relationship."
    ui.labelled("S", "Significant is not the same as important", text)
    with st.expander("How to read the tests"):
        st.markdown(
            "- **Effect sizes.** Rank-biserial r runs from −1 to 1 (0 = no difference "
            "between churned and stayed). Cramér's V runs from 0 to 1 (0 = no "
            "association).\n"
            "- **Size labels.** Negligible below 0.1, small from 0.1, medium from 0.3 and "
            "large from 0.5. These are rules of thumb that make the table easier to scan, "
            "not laws.\n"
            "- **Holm correction.** Ten tests per file raise the chance of a false "
            "positive. Holm's method adjusts the p-values to keep the chance of any false "
            "positive at 5%.\n"
            "- **p below 1e-300.** The test returned 0 because the true value is smaller "
            "than the computer can store.\n"
            "- **Confidence intervals.** Approximate 95% intervals from Phase 2.")
    ui.source_line(*t.sources)


def _correlations(exp: str) -> None:
    s = di.spearman(exp)
    v = di.vif(exp)
    m = s.data
    names = list(m.columns)
    st.subheader("How the features relate to each other")
    st.plotly_chart(charts.correlation_heatmap(exp, names, m.values.tolist()),
                    config=charts.CONFIG, width="stretch")
    feats = m.drop(index="Churn", columns="Churn")
    off = feats.where(~pd.DataFrame(
        [[i == j for j in range(len(feats))] for i in range(len(feats))],
        index=feats.index, columns=feats.columns)).abs()
    pair = off.stack().idxmax()
    st.caption("Spearman rank correlation, from −1 to 1. The categories are coded as "
               "numbers for this chart, so their values are a rough guide only.")
    c1, c2 = st.columns([3, 2], gap="medium")
    with c1:
        ui.labelled("O", "The features hardly move together",
                    f"The strongest correlation between two features is "
                    f"ρ = {fmt.signed(feats.loc[pair[0], pair[1]], 2)} ({pair[0]} and "
                    f"{pair[1]}). Every variance inflation factor is at most "
                    f"{v.data['vif'].max():.2f}, so no feature is close to a copy of the "
                    "others.")
    with c2:
        st.dataframe(pd.DataFrame({"Feature": v.data["feature"],
                                   "VIF": v.data["vif"].map(lambda x: f"{x:.2f}")}),
                     hide_index=True, width="stretch")
    ui.source_line(*s.sources, *v.sources)


def _statistics_tab(exp: str) -> None:
    ui.guarded(_tests, exp)
    ui.guarded(_correlations, exp)
    nav.link(paths.EXPLAIN)


# =========================================================================== integrity tab

def _id_order(exp: str) -> None:
    bands = di.id_bands(exp)
    tests = di.id_order_tests(exp)
    io = facts.id_order(exp)
    d = bands.data
    st.subheader("Rows are sorted by label")
    st.plotly_chart(charts.id_band_rates(
        exp, list(d["band"]), [float(x) for x in d["rate"]], [float(x) for x in d["ci_low"]],
        [float(x) for x in d["ci_high"]]), config=charts.CONFIG, width="stretch")
    st.caption("The file is sorted by CustomerID and cut into ten equal parts. Whiskers: "
               "95% confidence intervals. The ID values themselves are not shown.")
    ui.labelled("S", "Churn changes in long blocks along the ID order",
                f"CustomerID order relates to churn with rank-biserial "
                f"r = {fmt.signed(io.value['effect_size'], 2)} (95% CI "
                f"{fmt.signed(io.value['ci_low'], 3)} to "
                f"{fmt.signed(io.value['ci_high'], 3)}). Read in ID order, the labels form "
                f"{fmt.count(tests['runs'])} runs of the same class, where about "
                f"{fmt.count(tests['expected_runs'])} would be expected if the order were "
                f"random. Inside each class, the ID hardly relates to any feature (largest "
                f"|ρ| = {fmt.num(tests['max_within_class'])}).")
    ui.labelled("H", "Possible explanation: the rows were put together in label-sorted "
                     "batches",
                "This fits a file that was assembled from blocks of churners and "
                "non-churners. I can't check how the file was made. Either way, CustomerID "
                "is left out of every model, and every split is shuffled.")
    ui.source_line(*bands.sources, tests["source"])


def _spend_decimals_a() -> None:
    by_class = di.spend_decimals()
    blocks = di.spend_within_block()
    c, b = by_class.data, blocks.data
    st.subheader("Total Spend decimals")
    ui.labelled("O", "Decimals look strongly linked to churn",
                f"{fmt.pct(c.loc[0, 'share'])} of the customers who stayed have a Total "
                f"Spend with decimals, against {fmt.pct(c.loc[1, 'share'])} of those who "
                "churned.")
    st.plotly_chart(charts.spend_decimals_by_block(
        list(b["block"]), [float(x) for x in b["decimals_stayed"]],
        [float(x) for x in b["decimals_churned"]]), config=charts.CONFIG, width="stretch")
    after = b.iloc[1]
    ui.labelled("S", "Within each block of rows, the link disappears",
                f"All decimals sit in one block of the ID order. Before it, no value has "
                f"decimals. From it on, {fmt.pct(after['decimals_stayed'])} of stayed and "
                f"{fmt.pct(after['decimals_churned'])} of churned customers have them "
                f"(Cramér's V = {fmt.num(after['cramers_v'], 4)}, 95% CI "
                f"{fmt.num(after['ci_low'], 4)} to {fmt.num(after['ci_high'], 4)}, "
                f"p = {_p(after['p_value'])}). The overall difference comes from the blocks "
                f"having different churn rates ({fmt.pct(b.iloc[0]['churn_rate'])} and "
                f"{fmt.pct(after['churn_rate'])}).")
    ui.labelled("H", "Possible explanation: the decimals mark a batch of generated rows",
                "Decimals look like a property of how part of the file was produced, not "
                "of the customers. Phase 3 found that rounding them changes nothing.")
    ui.source_line(*by_class.sources, *blocks.sources)


def _spend_decimals_b() -> None:
    q = di.numeric_quality("b")
    n = int(q.data.loc[q.data["column"] == "Total Spend", "non_integer_values"].iloc[0])
    st.subheader("Total Spend decimals")
    ui.labelled("O", "No decimals in this file" if n == 0 else
                f"{fmt.count(n)} Total Spend values have decimals",
                "In the training file, decimals appear in one block of rows only. That "
                "pattern can't be checked here." if n == 0 else "")
    ui.source_line(*q.sources)


def _rules_a() -> None:
    r = di.rules("a")
    agree = facts.rules_label_agreement("a").value
    d = r.data
    st.subheader("Rule-like labels")
    ui.notice(EXPLORATORY)
    single = d[d["kind"] != "any of the nine"]
    union = d[d["kind"] == "any of the nine"].iloc[0]
    st.dataframe(pd.DataFrame({
        "Rule (exploratory)": single["rule"], "Kind": single["kind"],
        "Rows flagged": single["rows_flagged"].astype(int).map(fmt.count),
        "Share of rows": single["coverage"].map(fmt.pct),
        "Churn rate if flagged": [f"{fmt.pct(x)} ({fmt.pct_range(lo, hi)})" for x, lo, hi
                                  in zip(single["churn_rate_flagged"], single["ci_low"],
                                         single["ci_high"])],
        "Churn rate if not": single["churn_rate_not_flagged"].map(fmt.pct),
    }), hide_index=True, width="stretch")
    ui.labelled("O", "Every rule flags churners only",
                f"Each rule picks out rows that all churned. Taken together, \"churned if "
                f"any rule applies\" matches {fmt.pct(agree['agreement'], 3)} of this "
                f"file's labels ({fmt.count(union['rows_flagged'])} rows flagged; "
                f"{fmt.pct(union['churn_rate_not_flagged'], 3)} of the rest churned).")
    st.caption("Brackets: 95% confidence interval for the churn rate among flagged rows. "
               "\"Age < 10 x Support Calls\" means Age is less than ten times the number of "
               "support calls.")
    st.caption("How these rules behave in the testing file is shown under \"Compare A and "
               "B\" at the top of this page.")
    ui.source_line(*r.sources)


def _rules_b() -> None:
    au = di.audit_overview("b")  # read so the block fails cleanly if the audit is missing
    st.subheader("Rule-like labels")
    st.markdown("The nine exploratory rules were found by searching the training file, so "
                "they belong to Experiment A. How they behave in this file is shown under "
                "\"Compare A and B\" at the top of this page, next to the training file, "
                "so that the two are never mixed here.")
    ui.source_line(au["source"])


def _signs(exp: str) -> None:
    io = facts.id_order(exp)
    rate = facts.churn_rate(exp)
    q = di.numeric_quality(exp)
    steps = [di.largest_step(exp, f)[0] for f in di.NUMERIC if f != "Total Spend"]
    steps = [s for s in steps if s is not None]
    big = max(steps, key=lambda s: abs(float(s["jump"])))
    spend_dec = int(q.data.loc[q.data["column"] == "Total Spend",
                               "non_integer_values"].iloc[0])
    st.subheader("Signs of generated data")
    st.markdown("**What I observed in this file**")
    lines = [
        ("O", "No documentation: no column definitions, units, time periods or "
              "description of how the data was made."),
        ("S", f"Rows sorted by label: CustomerID order relates to churn with "
              f"r = {fmt.signed(io.value['effect_size'], 2)}."),
        ("O", f"Step-shaped relationships: the largest single step is in "
              f"{big['feature']}, where the churn rate moves from "
              f"{fmt.pct(big['rate_before'])} to {fmt.pct(big['rate_after'])} between "
              f"{big['from_value']:g} and {big['to_value']:g}."),
        ("O", f"A churn rate of {fmt.pct(rate.value['rate'])}, far above what is usual "
              "for real subscription customers."),
    ]
    if spend_dec:
        lines.append(("O", "Total Spend has decimals in one block of rows only."))
    if exp == "a":
        agree = facts.rules_label_agreement("a").value
        lines.append(("O", f"Nine round-number rules match {fmt.pct(agree['agreement'], 3)} "
                           "of the labels."))
    st.markdown("\n".join(f"- {ui.evidence_badge_html(c)}{t}" for c, t in lines),
                unsafe_allow_html=True)
    st.markdown("**What I think it means**")
    ui.labelled("H", "Together, these suggest the data is synthetic",
                "No single sign settles it, and I can't confirm it from the files alone. "
                "If it is right, the relationships on this page describe how the data was "
                "generated, not how customers behave.")
    ui.source_line(io.source, *q.sources, "docs/01_data_quality_report.md",
                   "docs/02_exploratory_data_analysis.md")


def _integrity_tab(exp: str) -> None:
    st.markdown("Patterns that a model could pick up but that say more about how the file "
                "was made than about customers. Observations (O, S) are kept apart from my "
                "explanations of them (H).")
    ui.guarded(_id_order, exp)
    ui.guarded(_spend_decimals_a if exp == "a" else _spend_decimals_b)
    ui.guarded(_rules_a if exp == "a" else _rules_b)
    ui.guarded(_signs, exp)


# =========================================================================== one experiment

def _experiment(exp: str) -> None:
    ui.experiment_heading(exp)
    st.caption(f"Everything in these tabs describes {_exp_name(exp)} only.")
    tabs = st.tabs(list(TABS))
    with tabs[0]:
        _overview_tab(exp)
    with tabs[1]:
        _quality_tab(exp)
    with tabs[2]:
        _features_tab(exp)
    with tabs[3]:
        _statistics_tab(exp)
    with tabs[4]:
        _integrity_tab(exp)


# =========================================================================== compare A and B

def _compare_card(exp: str) -> None:
    au = di.audit_overview(exp)
    rate = facts.churn_rate(exp).value
    with st.container(border=True):
        ui.experiment_heading(exp)
        c1, c2 = st.columns(2)
        with c1:
            ui.stat("Rows after cleaning", fmt.count(au["rows"] - au["fully_empty_rows"]),
                    f"{fmt.count(au['rows'])} in the file")
        with c2:
            ui.stat("Churn rate", fmt.pct(rate["rate"]),
                    f"95% CI {fmt.pct_range(rate['ci_low'], rate['ci_high'])}")


def _compare_rates() -> None:
    diff = di.churn_difference()
    st.subheader("Size and churn rate")
    cols = st.columns(2, gap="medium")
    for col, exp in zip(cols, paths.EXPERIMENTS):
        with col:
            ui.guarded(_compare_card, exp)
    word = "less" if diff["difference"] < 0 else "more"
    ui.labelled("S", f"The testing file churns {word}: "
                     f"{fmt.signed(diff['difference'] * 100, 1)} points",
                f"B's churn rate minus A's is {fmt.signed(diff['difference'] * 100, 1)} "
                f"percentage points (95% CI {fmt.signed(diff['ci_low'] * 100, 1)} to "
                f"{fmt.signed(diff['ci_high'] * 100, 1)}). The files also differ a lot in "
                "size, so their figures are reported side by side, never pooled.")
    ui.source_line(diff["source"], "reports/audit/audit_summary.json")


def _compare_ids() -> None:
    s = di.shared_ids()
    ag = s["agreement"]
    st.subheader("Same ID numbers, different customers")
    ui.labelled("O", f"{fmt.count(s['shared'])} CustomerID numbers appear in both files",
                f"But the rows behind them don't match: Age agrees for "
                f"{fmt.pct(ag['Age'])} of them, Gender for {fmt.pct(ag['Gender'])} and "
                f"Churn for {fmt.pct(ag['Churn'])}. No row of "
                f"the testing file matches a training row on every feature "
                f"({fmt.count(s['matching_rows'])} matches). So the IDs are row numbers, "
                "not customers, and the files can't be linked.")
    ui.source_line(s["source"])


def _compare_shift() -> None:
    t = di.shift()
    d = t.data
    st.subheader("How the distributions differ")
    st.plotly_chart(charts.shift_sizes(list(d["feature"]),
                                       [float(v) for v in d["effect_size"]],
                                       [str(m).replace("Cramer", "Cramér")
                                        for m in d["effect_size_name"]]),
                    config=charts.CONFIG, width="stretch")
    st.caption("Kolmogorov-Smirnov D: the largest gap between the two files' cumulative "
               "distributions (0 = identical, 1 = no overlap). Cramér's V for the "
               "categories.")
    num = d[d["feature"].isin(di.NUMERIC)]
    st.dataframe(pd.DataFrame({
        "Feature": num["feature"],
        "Median, A": num["median_a"].map(lambda v: f"{v:g}"),
        "Median, B": num["median_b"].map(lambda v: f"{v:g}"),
        "KS D": num["effect_size"].map(lambda v: f"{v:.3f}"),
        "Size (convention)": num["magnitude"],
    }), hide_index=True, width="stretch")
    notable = d[d["magnitude"].isin(["medium", "large"])]
    ui.labelled("S", "Several features are distributed differently",
                (f"Every difference is significant after the Holm correction, because both "
                 f"files are large. " if (d["p_holm"] < 0.05).all() else
                 f"{int((d['p_holm'] < 0.05).sum())} of {len(d)} differences are significant "
                 f"after the Holm correction. ")
                + f"The differences rated medium or larger are in "
                f"{fmt.listing(notable['feature'])}"
                + (" (medians " + "; ".join(
                    f"{r['feature']} {r['median_a']:g} in A, {r['median_b']:g} in B"
                    for _, r in notable[notable["feature"].isin(di.NUMERIC)].iterrows())
                   + ")" if notable["feature"].isin(di.NUMERIC).any() else "")
                + ". The two files describe different populations.")
    ui.source_line(*t.sources)


def _compare_relationships() -> None:
    t = di.relationships()
    d = t.data
    st.subheader("How each feature relates to churn in each file")
    for names in (di.NUMERIC, di.CATEGORICAL):
        part = d[d["feature"].isin(names)]
        st.plotly_chart(charts.effects_a_vs_b(
            str(part["effect_size_name"].iloc[0]).replace("Cramer", "Cramér"),
            list(part["feature"]),
            [float(v) for v in part["effect_size_a"]],
            list(zip(part["ci_low_a"].astype(float), part["ci_high_a"].astype(float))),
            [float(v) for v in part["effect_size_b"]],
            list(zip(part["ci_low_b"].astype(float), part["ci_high_b"].astype(float)))),
            config=charts.CONFIG, width="stretch")
    rev = d[d["direction_reversed"]]
    st.caption("Each file's effect size with its own 95% confidence interval, measured "
               "separately in each file.")
    body = ("The same feature can relate to churn very differently in the two files.")
    if len(rev):
        r0 = rev.iloc[0]
        body += (f" {fmt.listing(rev['feature'])} reverses direction: r = "
                 f"{fmt.signed(r0['effect_size_a'])} in A and "
                 f"{fmt.signed(r0['effect_size_b'])} in B, with both intervals excluding 0.")
    body += (" So a relationship found in one file can't be assumed to hold in the "
             "other.")
    ui.labelled("S", "Relationships differ, and one reverses", body)
    ui.source_line(*t.sources)


def _compare_rules() -> None:
    ra, rb = di.rules("a"), di.rules("b")
    agree = {e: facts.rules_label_agreement(e).value for e in paths.EXPERIMENTS}
    a, b = ra.data, rb.data
    if list(a["rule"]) != list(b["rule"]):
        raise facts.FactError("The two rule tables list different rules.")
    single_a = a[a["kind"] != "any of the nine"]
    single_b = b[b["kind"] != "any of the nine"]
    st.subheader("The training file's rules in both files")
    ui.notice(EXPLORATORY)
    st.plotly_chart(charts.rules_both(
        list(single_a["rule"]),
        [float(v) for v in single_a["churn_rate_flagged"]],
        list(zip(single_a["ci_low"].astype(float), single_a["ci_high"].astype(float))),
        [float(v) for v in single_b["churn_rate_flagged"]],
        list(zip(single_b["ci_low"].astype(float), single_b["ci_high"].astype(float)))),
        config=charts.CONFIG, width="stretch")
    st.caption("Churn rate among the rows each rule flags, with 95% confidence intervals. "
               "The rules were only described in the testing file, never used to model it.")
    ui.labelled("O", "The rules hold in the training file only",
                f"\"Churned if any rule applies\" matches "
                f"{fmt.pct(agree['a']['agreement'], 3)} of A's labels and "
                f"{fmt.pct(agree['b']['agreement'])} of B's, below the "
                f"{fmt.pct(agree['b']['majority_share'])} you'd get in B by labelling "
                "everyone \"stayed\". This is expected for rules searched for in one file, "
                "and it is another sign that the files were labelled differently.")
    ui.source_line(*ra.sources, *rb.sources)


def _compare_hypothesis() -> None:
    ui.labelled("H", "My working explanation: the two files were labelled differently",
                "Different populations, relationships that change or reverse, and rules "
                "that hold in one file only all fit two separate labelling processes. I "
                "haven't tested this, and other explanations remain possible.")
    nav.link(paths.COMPARE)


def _compare() -> None:
    st.markdown(f"#### {VIEWS['compare']}")
    ui.notice(NOT_VALIDATION)
    ui.guarded(_compare_rates)
    ui.guarded(_compare_ids)
    ui.guarded(_compare_shift)
    ui.guarded(_compare_relationships)
    ui.guarded(_compare_rules)
    _compare_hypothesis()


# =========================================================================== page

def _selector() -> str:
    current = st.query_params.get("exp", "a")
    if current not in VIEWS:
        current = "a"
    choice = st.segmented_control("Choose what to look at", list(VIEWS),
                                  format_func=VIEWS.get, default=current,
                                  key="di_view", selection_mode="single")
    if choice is None:  # clicking the selected option again clears it; keep the view
        choice = current
    if st.query_params.get("exp") != choice:
        st.query_params["exp"] = choice
    return choice


def render() -> None:
    ui.page_header(TITLE, "")
    st.markdown(f'<p class="cip-lead">{PURPOSE}</p>', unsafe_allow_html=True)
    st.caption("Each claim carries its evidence label: O observed, S statistical, "
               "H hypothesis (hover over a label for its meaning). Every number is read "
               "from a saved Phase 1 or Phase 2 output, named under each block.")
    view = _selector()
    if view == "compare":
        _compare()
    else:
        _experiment(view)
