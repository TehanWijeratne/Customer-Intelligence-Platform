"""Phase 4, stage 4: SHAP interaction values, PDP/ICE and threshold-crossing sensitivity.

Everything here uses the verified Phase 3 models (`explainability.load_verified_experiment`
runs every check first) and never retrains, tunes or changes them. Experiments A and B
stay separate: each model is only evaluated on rows from its own file, and the Phase 2
training-file rules are only used with Experiment A.

SHAP interaction values
-----------------------
For every explained row, path-dependent TreeSHAP splits each SHAP value phi_i into a
main effect Phi_ii and pairwise terms Phi_ij (i != j), with Phi_ij = Phi_ji and
sum_j Phi_ij = phi_i. On the probability scale used throughout Phase 4,
base + sum_ij Phi_ij = predicted churn probability. Both identities are checked on
every row (`check_interactions`). SHAP 0.54 only gives interaction values for the
path-dependent variant, so the Stage 2 interventional comparison has no counterpart here.

SHAP gives half of a pair's interaction to each feature, so the pair's total
interaction for a row is Phi_ij + Phi_ji = 2 Phi_ij. That total is what is ranked.

One-hot grouping: a categorical feature reaches the model as 2 or 3 0/1 columns. The
grouped term for two different features G and H is the sum of Phi_ij over G's columns i
and H's columns j, which keeps the sums exact. The terms between one feature's own
one-hot columns (e.g. Gender_Female x Gender_Male) are an artefact of the encoding (the
columns are fully dependent, one is 1 exactly when the other is 0), so they are folded
into that feature's main effect and their size is reported separately
(`within_feature_terms`).

PDP and ICE
-----------
ICE curve: one row's predicted churn probability as one feature is set to each grid value
while every other feature keeps the row's own value. PDP: the mean of the ICE curves.
Both are predicted probabilities, not SHAP values. Categorical features are only set to
their real category values (the pipeline then builds the one-hot columns), so no
impossible one-hot combination is ever scored.

Threshold crossing
------------------
One feature is changed at a time, every other feature fixed, and the predicted
probability is compared with the experiment's own Phase 3 threshold (predicted churn
when probability >= threshold, as in Phase 3). These are sensitivity checks of the
model, not customer scenarios, causal effects or retention actions.

The forest's prediction only changes where a tree splits, so for Total Spend the model
is evaluated just below and just above every split value it uses, at the data's own
resolution (0.01 in the training file, 1 in the testing file). That gives the exact
smallest change that crosses the threshold rather than a grid approximation. Integer
features are evaluated at every integer in the experiment's training range.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from churn import explainability as ex
from churn import model_training as mt
from churn import preprocessing as pp
from churn.data import CATEGORICAL_FEATURES
from churn.eda import CATEGORY_ORDER

N_JOBS = min(4, os.cpu_count() or 1)
PRED_BATCH = 250_000            # rows per predict_proba call

# --- Set before any interaction value was computed (probability scale). ---
INTERACTION_CLEAR = 0.01        # pair's mean |total interaction|: CI lower bound >= 1 point
INTERACTION_WEAK = 0.002        # ... >= 0.2 points; below that the pair is called negligible
# --- Set before any PDP was computed. ---
PDP_MIN_IMPORTANCE = 0.01       # Stage 2 mean |SHAP| for a feature to get a PDP/ICE chart
ICE_UNAFFECTED = 0.01           # a row whose ICE moves less than this at a step is "unaffected"
N_ICE_LINES = 200               # ICE curves drawn per chart (all rows are used in the numbers)

FEATURES = list(pp.FEATURES)


# ================================================== SHAP interaction values ===

def _iv_chunk(pipe, values: np.ndarray, columns: list[str]):
    explainer = ex.make_explainer(pipe, "path_dependent")
    return explainer.shap_interaction_values(pd.DataFrame(values, columns=columns))


def interaction_values(pipe, X: pd.DataFrame, n_jobs: int = N_JOBS
                       ) -> tuple[np.ndarray, float, list[str]]:
    """Churn-class SHAP interaction values (rows x 15 x 15) for the model's inputs.

    Rows are split across processes; each row is computed on its own, so the values
    don't depend on the split (tested).
    """
    model = pipe.named_steps["model"]
    Xt = ex.transform(pipe, X)
    churn = int(np.flatnonzero(model.classes_ == 1)[0])
    blocks = [b for b in np.array_split(np.arange(len(Xt)), max(1, 2 * n_jobs)) if len(b)]
    parts = Parallel(n_jobs=n_jobs)(
        delayed(_iv_chunk)(pipe, Xt.to_numpy()[b], list(Xt.columns)) for b in blocks)
    out = []
    for raw in parts:
        if isinstance(raw, list):
            out.append(np.asarray(raw[churn]))
        elif np.ndim(raw) == 4:
            out.append(np.asarray(raw)[..., churn])
        else:
            raise ex.AdditivityError(f"Unexpected interaction output shape {np.shape(raw)}")
    base = float(np.ravel(ex.make_explainer(pipe, "path_dependent").expected_value)[churn])
    return np.concatenate(out), base, list(Xt.columns)


def check_interactions(iv: np.ndarray, base: float, shap_values: np.ndarray,
                       proba: np.ndarray, tol: float = ex.ADDITIVITY_TOL) -> dict:
    """The three identities interaction values must meet; raises above `tol`."""
    errs = {
        "rows_sum_to_shap_values": float(np.abs(iv.sum(axis=2) - shap_values).max()),
        "total_plus_base_equals_prediction":
            float(np.abs(base + iv.sum(axis=(1, 2)) - proba).max()),
        "symmetric": float(np.abs(iv - iv.transpose(0, 2, 1)).max()),
    }
    bad = {k: e for k, e in errs.items() if not np.isfinite(e) or e > tol}
    if bad:
        raise ex.AdditivityError(f"Interaction values fail {bad} (tolerance {tol:.0e}).")
    return errs


def onehot_membership(columns: list[str]) -> np.ndarray:
    """15 x 10 matrix: 1 where a model input column belongs to an original feature."""
    M = np.zeros((len(columns), len(FEATURES)))
    for j, f in enumerate(FEATURES):
        for i, c in enumerate(columns):
            if c == f or (f in CATEGORICAL_FEATURES and c.startswith(f"{f}_")):
                M[i, j] = 1
    if not np.all(M.sum(axis=1) == 1):
        raise KeyError(f"Columns not mapped to exactly one feature: {columns}")
    return M


def group_interactions(iv: np.ndarray, columns: list[str]) -> np.ndarray:
    """Rows x 10 x 10 interaction values for the original features (see module notes)."""
    M = onehot_membership(columns)
    return np.einsum("nij,ia,jb->nab", iv, M, M)


def within_feature_terms(iv: np.ndarray, columns: list[str]) -> pd.DataFrame:
    """Per row, the sum of the terms between one categorical feature's own one-hot columns."""
    out = {}
    for f in CATEGORICAL_FEATURES:
        idx = [i for i, c in enumerate(columns) if c.startswith(f"{f}_")]
        block = iv[:, idx][:, :, idx]
        out[f] = block.sum(axis=(1, 2)) - np.trace(block, axis1=1, axis2=2)
    return pd.DataFrame(out)


def pair_name(f1: str, f2: str) -> str:
    a, b = sorted([f1, f2], key=FEATURES.index)
    return f"{a} x {b}"


def pair_totals(G: np.ndarray) -> pd.DataFrame:
    """Rows x 45: each pair's total interaction, 2 * Phi_ab."""
    cols = {}
    for a in range(len(FEATURES)):
        for b in range(a + 1, len(FEATURES)):
            cols[pair_name(FEATURES[a], FEATURES[b])] = 2 * G[:, a, b]
    return pd.DataFrame(cols)


def strength(ci_low: float) -> str:
    if ci_low >= INTERACTION_CLEAR:
        return "clear"
    if ci_low >= INTERACTION_WEAK:
        return "weak"
    return "negligible"


def interaction_pairs(G: np.ndarray, y: pd.Series, n_boot: int = 1000, seed: int = 42
                      ) -> pd.DataFrame:
    """All 45 pairs ranked by mean |total interaction|, with stratified bootstrap CIs."""
    t = ex.bootstrap_importance(pair_totals(G), y, n_boot, seed).rename(columns={
        "feature": "pair", "mean_abs_shap": "mean_abs_interaction",
        "mean_shap": "mean_interaction", "share_of_total": "share_of_all_pair_interaction"})
    t.insert(1, "feature_1", t["pair"].str.split(" x ").str[0])
    t.insert(2, "feature_2", t["pair"].str.split(" x ").str[1])
    t["strength"] = t["ci_low"].map(strength)
    return t


def interaction_by_feature(G: np.ndarray, within: pd.DataFrame) -> pd.DataFrame:
    """Per feature: main effect, interaction part, and its strongest partner."""
    rows = []
    for a, f in enumerate(FEATURES):
        main = G[:, a, a]
        others = [b for b in range(len(FEATURES)) if b != a]
        # The feature's own share of each pair (SHAP's half, Phi_ab), so a pair is not
        # counted in full for both of its features.
        gross = np.abs(G[:, a, others]).sum(axis=1)
        pair_means = np.abs(2 * G[:, a, others]).mean(axis=0)
        best = int(np.argmax(pair_means))
        rows.append({
            "feature": f,
            "mean_abs_shap": float(np.abs(G[:, a, :].sum(axis=1)).mean()),
            "mean_abs_main_effect": float(np.abs(main).mean()),
            "mean_abs_interaction_part": float(np.abs(G[:, a, :].sum(axis=1) - main).mean()),
            "mean_sum_abs_interaction_terms": float(gross.mean()),
            "interaction_share": float(gross.mean() / (gross.mean() + np.abs(main).mean())),
            "strongest_partner": FEATURES[others[best]],
            "strongest_partner_mean_abs": float(pair_means[best]),
            "mean_abs_within_feature_onehot_terms":
                float(within[f].abs().mean()) if f in within else 0.0,
        })
    return pd.DataFrame(rows)


MIN_CELL_ROWS = 20              # sign-pattern cells with fewer rows are not classified


def interaction_sign_pattern(G: np.ndarray, pair_list: list[str]) -> pd.DataFrame:
    """Is a pair's interaction a saturation effect or a reinforcing one?

    On the probability scale a prediction cannot pass 0 or 1. When two features' main
    effects both push the same way, a model with no "both needed" pattern still gets an
    interaction that opposes them (the combined push is cut short). So, per pair, rows
    are split by the signs of the two main effects, and the mean pair interaction is
    compared with the shared direction:
    * "opposes the shared push (floor/ceiling-like)": negative where both push up and
      positive where both push down;
    * "reinforces the shared push": positive where both push up and negative where both
      push down;
    * "mixed" otherwise. Cells with fewer than MIN_CELL_ROWS rows are not used.
    This test was added after seeing Experiment B's interaction chart; it is a
    description of the values, not a pre-set criterion.
    """
    rows = []
    for pair in pair_list:
        f1, f2 = pair.split(" x ")
        a, b = FEATURES.index(f1), FEATURES.index(f2)
        m1, m2, tot = G[:, a, a], G[:, b, b], 2 * G[:, a, b]
        row = {"pair": pair}
        for name, m in [("both_push_up", (m1 > 0) & (m2 > 0)),
                        ("both_push_down", (m1 < 0) & (m2 < 0)),
                        ("push_opposite_ways", ((m1 > 0) & (m2 < 0)) | ((m1 < 0) & (m2 > 0)))]:
            row[f"{name}_rows"] = int(m.sum())
            row[f"{name}_mean_interaction"] = float(tot[m].mean()) if m.any() else np.nan
        ok_up = row["both_push_up_rows"] >= MIN_CELL_ROWS
        ok_down = row["both_push_down_rows"] >= MIN_CELL_ROWS
        up = row["both_push_up_mean_interaction"] if ok_up else np.nan
        down = row["both_push_down_mean_interaction"] if ok_down else np.nan
        if np.isnan(up) and np.isnan(down):
            pattern = "not classified (too few rows)"
        elif (np.isnan(up) or up < 0) and (np.isnan(down) or down > 0):
            pattern = "opposes the shared push (floor/ceiling-like)"
        elif (np.isnan(up) or up > 0) and (np.isnan(down) or down < 0):
            pattern = "reinforces the shared push"
        else:
            pattern = "mixed"
        row["pattern"] = pattern
        rows.append(row)
    return pd.DataFrame(rows)


# Phase 2 pair rules from the training file (Experiment A only). Conditions are on the
# original feature values; the second condition of Age x Support Calls uses both features.
SUSPECTED_PAIRS_A = [
    ("Age x Support Calls", "Support Calls >= 2 and Age < 10 x Support Calls",
     ("Support Calls >= 2", lambda X: X["Support Calls"] >= 2),
     ("Age < 10 x Support Calls", lambda X: X["Age"] < 10 * X["Support Calls"])),
    ("Last Interaction x Gender", "Gender = Female and Last Interaction > 15",
     ("Gender = Female", lambda X: X["Gender"] == "Female"),
     ("Last Interaction > 15", lambda X: X["Last Interaction"] > 15)),
    ("Tenure x Usage Frequency", "Usage Frequency < 10 and Tenure 12-24",
     ("Usage Frequency < 10", lambda X: X["Usage Frequency"] < 10),
     ("Tenure 12-24", lambda X: X["Tenure"].between(12, 24))),
    ("Tenure x Subscription Type", "Subscription Type = Basic and Tenure <= 5",
     ("Subscription Type = Basic", lambda X: X["Subscription Type"] == "Basic"),
     ("Tenure <= 5", lambda X: X["Tenure"] <= 5)),
]


def _boot_mean_ci(x: np.ndarray, rng: np.random.Generator, n_boot: int) -> tuple[float, float]:
    if len(x) == 0:
        return np.nan, np.nan
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def rule_cells(values: pd.Series, X: pd.DataFrame, cond_a, cond_b, n_boot: int = 1000,
               seed: int = 42) -> pd.DataFrame:
    """Mean of `values` in the four cells of two conditions, with bootstrap 95% CIs."""
    rng = np.random.default_rng(seed)
    (la, fa), (lb, fb) = cond_a, cond_b
    ma, mb = fa(X).to_numpy(), fb(X).to_numpy()
    rows = []
    for a_true in (True, False):
        for b_true in (True, False):
            m = (ma == a_true) & (mb == b_true)
            x = values.to_numpy()[m]
            lo, hi = _boot_mean_ci(x, rng, n_boot)
            rows.append({"condition_1": la, "condition_1_true": a_true,
                         "condition_2": lb, "condition_2_true": b_true, "rows": int(m.sum()),
                         "mean": float(x.mean()) if len(x) else np.nan,
                         "ci_low": lo, "ci_high": hi,
                         "share_positive": float((x > 0).mean()) if len(x) else np.nan})
    return pd.DataFrame(rows)


def evidence(pair_strength: str, rule_cell_ci_low: float) -> str:
    """Pre-set reading of one suspected pair (see SUSPECTED_PAIRS_A)."""
    toward_churn = bool(np.isfinite(rule_cell_ci_low) and rule_cell_ci_low > 0)
    if pair_strength == "clear" and toward_churn:
        return "clear model interaction, toward churn in the rule cell"
    if pair_strength in ("clear", "weak") and toward_churn:
        return "weak model interaction, toward churn in the rule cell"
    if pair_strength in ("clear", "weak"):
        return "model interaction, but not toward churn in the rule cell"
    return "no clear model interaction"


def suspected_pairs_a(G: np.ndarray, grouped_shap: pd.DataFrame, X: pd.DataFrame,
                      pairs: pd.DataFrame, n_boot: int = 1000, seed: int = 42
                      ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Model interaction evidence for the four Phase 2 pair rules, next to the
    descriptive Stage 3 view (mean SHAP of each feature inside vs outside the rule cell)."""
    totals = pair_totals(G)
    cells, summary = [], []
    for pair, rule, ca, cb in SUSPECTED_PAIRS_A:
        c = rule_cells(totals[pair].set_axis(X.index), X, ca, cb, n_boot, seed)
        c.insert(0, "pair", pair)
        c.insert(1, "measure", "pair total interaction")
        cells.append(c)
        p = pairs.set_index("pair").loc[pair]
        rule_cell = c[c["condition_1_true"] & c["condition_2_true"]].iloc[0]
        rest = c[~(c["condition_1_true"] & c["condition_2_true"])]
        in_cell = (ca[1](X) & cb[1](X)).to_numpy()
        row = {"pair": pair, "phase2_rule": rule, "mean_abs_interaction": p["mean_abs_interaction"],
               "ci_low": p["ci_low"], "ci_high": p["ci_high"], "rank_of_45": int(p["rank"]),
               "rank_ci_low": int(p["rank_ci_low"]), "rank_ci_high": int(p["rank_ci_high"]),
               "strength": p["strength"], "rule_cell_rows": int(rule_cell["rows"]),
               "rule_cell_mean_interaction": rule_cell["mean"],
               "rule_cell_ci_low": rule_cell["ci_low"], "rule_cell_ci_high": rule_cell["ci_high"],
               "rest_mean_interaction":
                   float(np.average(rest["mean"].fillna(0), weights=rest["rows"]))}
        for f in pair.split(" x "):
            row[f"descriptive_mean_shap_{f}_in_rule_cell"] = float(grouped_shap[f][in_cell].mean())
            row[f"descriptive_mean_shap_{f}_outside"] = float(grouped_shap[f][~in_cell].mean())
        row["evidence"] = evidence(p["strength"], rule_cell["ci_low"])
        summary.append(row)
    return pd.DataFrame(summary), pd.concat(cells, ignore_index=True)


# Post-hoc (added after seeing the results): the Age x Support Calls rule cell mixes rows
# with 2-5 calls and rows with 6+ calls, where the main effect of Support Calls alone is
# already near the top of its range. This table splits the cell so the two can be read apart.
AGE_SC_BANDS = [("SC 0-1", 0, 1), ("SC 2-5", 2, 5), ("SC 6+", 6, np.inf)]


def age_support_calls_breakdown(totals: pd.Series, X: pd.DataFrame, n_boot: int = 1000,
                                seed: int = 42) -> pd.DataFrame:
    """Mean Age x Support Calls pair interaction by Support Calls band, inside vs outside
    Age < 10 x Support Calls. Post-hoc and descriptive of the model only."""
    rng = np.random.default_rng(seed)
    sc, age = X["Support Calls"].to_numpy(), X["Age"].to_numpy()
    vals = totals.to_numpy()
    inside = age < 10 * sc
    rows = []
    for band, lo, hi in AGE_SC_BANDS:
        in_band = (sc >= lo) & (sc <= hi)
        for flag in (True, False):
            m = in_band & (inside == flag)
            x = vals[m]
            ci_lo, ci_hi = _boot_mean_ci(x, rng, n_boot)
            rows.append({"support_calls_band": band, "age_below_10x_support_calls": flag,
                         "rows": int(m.sum()),
                         "mean_pair_interaction": float(x.mean()) if len(x) else np.nan,
                         "ci_low": ci_lo, "ci_high": ci_hi,
                         "share_positive": float((x > 0).mean()) if len(x) else np.nan,
                         "post_hoc": True})
    return pd.DataFrame(rows)


def onehot_basic_tenure(iv: np.ndarray, columns: list[str], X: pd.DataFrame,
                        n_boot: int = 1000, seed: int = 42) -> pd.DataFrame:
    """The single one-hot column Subscription Type_Basic x Tenure, for comparison only."""
    i, j = columns.index("Subscription Type_Basic"), columns.index("Tenure")
    vals = pd.Series(2 * iv[:, i, j], index=X.index)
    _, _, ca, cb = SUSPECTED_PAIRS_A[3]
    c = rule_cells(vals, X, ca, cb, n_boot, seed)
    c.insert(0, "pair", "Subscription Type_Basic (one-hot column) x Tenure")
    c.insert(1, "measure", "pair total interaction, one column only")
    return c


# ============================================================ PDP and ICE ===

def feature_grid(X_train: pd.DataFrame, feature: str) -> np.ndarray:
    """Values a feature is set to: real categories, or every integer in the training range."""
    if feature in CATEGORICAL_FEATURES:
        present = set(X_train[feature])
        return np.array([lv for lv in CATEGORY_ORDER.get(feature, sorted(present))
                         if lv in present], dtype=object)
    lo, hi = X_train[feature].min(), X_train[feature].max()
    return np.arange(int(np.ceil(lo)), int(np.floor(hi)) + 1)


def ice_matrix(pipe, X: pd.DataFrame, feature: str, values: np.ndarray,
               batch: int = PRED_BATCH) -> np.ndarray:
    """Rows x values matrix of predicted churn probability with `feature` set to each value."""
    n, k = len(X), len(values)
    per = max(1, batch // k)
    out = np.empty((n, k))
    base = X.reset_index(drop=True)
    for s in range(0, n, per):
        part = base.iloc[s:s + per]
        big = part.iloc[np.repeat(np.arange(len(part)), k)].reset_index(drop=True)
        big[feature] = np.tile(values, len(part))
        out[s:s + len(part)] = mt.churn_proba(pipe, big).reshape(len(part), k)
    return out


def pdp_summary(ice: np.ndarray, grid: np.ndarray, feature: str) -> dict:
    """PDP range and its largest jump, and how individual rows behave at that same jump.

    Largest jump: numeric features, the largest absolute change in the PDP between two
    adjacent grid values; categorical features, the lowest-PDP level vs the highest.
    `pdp_conceals_variation` (set in advance): the row-level changes at that jump have a
    standard deviation larger than the jump itself.
    """
    pdp = ice.mean(axis=0)
    if feature in CATEGORICAL_FEATURES:
        lo, hi = int(np.argmin(pdp)), int(np.argmax(pdp))
    else:
        k = int(np.argmax(np.abs(np.diff(pdp))))
        lo, hi = k, k + 1
    change = ice[:, hi] - ice[:, lo]
    jump = float(change.mean())
    direction = np.sign(jump) if jump != 0 else 1.0
    row_range = ice.max(axis=1) - ice.min(axis=1)
    return {
        "feature": feature, "grid_points": len(grid),
        "pdp_min": float(pdp.min()), "pdp_max": float(pdp.max()),
        "pdp_range": float(pdp.max() - pdp.min()),
        "jump_from": grid[lo], "jump_to": grid[hi], "pdp_jump": jump,
        "row_change_sd": float(change.std()),
        "row_change_p10": float(np.percentile(change, 10)),
        "row_change_median": float(np.median(change)),
        "row_change_p90": float(np.percentile(change, 90)),
        "share_rows_unaffected": float((np.abs(change) < ICE_UNAFFECTED).mean()),
        "share_rows_same_direction": float((direction * change >= ICE_UNAFFECTED).mean()),
        "share_rows_opposite_direction": float((-direction * change >= ICE_UNAFFECTED).mean()),
        "share_rows_over_twice_jump": float((direction * change > 2 * abs(jump)).mean()),
        "ice_row_range_median": float(np.median(row_range)),
        "ice_row_range_p90": float(np.percentile(row_range, 90)),
        "ice_row_range_max": float(row_range.max()),
        "pdp_conceals_variation": bool(change.std() > abs(jump)),
    }


SC_BANDS = [("SC 0-1", 0, 1), ("SC 2", 2, 2), ("SC 3", 3, 3), ("SC 4", 4, 4), ("SC 5", 5, 5),
            ("SC 6+", 6, 99)]
AGE_BANDS = [("Age 18-19", 18, 19), ("Age 20-29", 20, 29), ("Age 30-39", 30, 39),
             ("Age 40-49", 40, 49), ("Age 50", 50, 50), ("Age 51+", 51, 200)]


def _bands(x: pd.Series, bands) -> pd.Series:
    out = pd.Series("", index=x.index)
    for name, lo, hi in bands:
        out[x.between(lo, hi)] = name
    return out


# Partner groups taken from the Phase 2 pair rules (Experiment A only).
RULE_PARTNERS_A = {
    "Age": ("Support Calls (pair rule: Support Calls >= 2 and Age < 10 x Support Calls)",
            lambda X: _bands(X["Support Calls"], SC_BANDS)),
    "Support Calls": ("Age (pair rule: Support Calls >= 2 and Age < 10 x Support Calls)",
                      lambda X: _bands(X["Age"], AGE_BANDS)),
    "Gender": ("Last Interaction (pair rule: Female and Last Interaction > 15)",
               lambda X: np.where(X["Last Interaction"] > 15, "Last Interaction > 15",
                                  "Last Interaction <= 15")),
    "Last Interaction": ("Gender (pair rule: Female and Last Interaction > 15)",
                         lambda X: X["Gender"].astype(str).to_numpy()),
    "Tenure": ("Usage Frequency and Subscription Type (pair rules: Usage < 10 and Tenure 12-24; "
               "Basic and Tenure <= 5)",
               lambda X: (np.where(X["Usage Frequency"] < 10, "Usage < 10", "Usage >= 10")
                          + np.where(X["Subscription Type"] == "Basic", ", Basic", ", not Basic"))),
    "Usage Frequency": ("Tenure (pair rule: Usage < 10 and Tenure 12-24)",
                        lambda X: np.where(X["Tenure"].between(12, 24), "Tenure 12-24",
                                           "Tenure outside 12-24")),
    "Subscription Type": ("Tenure (pair rule: Basic and Tenure <= 5)",
                          lambda X: np.where(X["Tenure"] <= 5, "Tenure <= 5", "Tenure > 5")),
}


def partner_groups(feature: str, X: pd.DataFrame, dataset: str, by_feature: pd.DataFrame,
                   steps: pd.DataFrame) -> tuple[str, pd.Series]:
    """Groups the ICE curves are coloured and averaged by.

    Experiment A, features in a Phase 2 pair rule: the rule's partner condition.
    Otherwise: the feature's strongest SHAP interaction partner in this experiment, split
    at that partner's largest Stage 3 SHAP step (or by its categories).
    """
    if dataset == "train" and feature in RULE_PARTNERS_A:
        desc, fn = RULE_PARTNERS_A[feature]
        return desc, pd.Series(np.asarray(fn(X)), index=X.index)
    partner = by_feature.set_index("feature").loc[feature, "strongest_partner"]
    if partner in CATEGORICAL_FEATURES:
        return (f"{partner} (strongest SHAP interaction partner)",
                X[partner].astype(str))
    cut, how = _partner_cut(steps, X, partner)
    return (f"{partner} (strongest SHAP interaction partner, split at {how})",
            pd.Series(np.where(X[partner] < cut, f"{partner} < {cut:g}",
                               f"{partner} >= {cut:g}"), index=X.index))


def _partner_cut(steps: pd.DataFrame, X: pd.DataFrame, feature: str) -> tuple[float, str]:
    """Where to split a numeric feature into two groups: its largest Stage 3 SHAP step,
    or its median when Stage 3 found no step for it."""
    s = steps.set_index("feature")
    cut = s.loc[feature, "step_boundary"] if "step_boundary" in s.columns else np.nan
    if pd.notna(cut):
        return float(cut), "its largest SHAP step"
    return float(X[feature].median()) + 0.5 * (feature != "Total Spend"), "its median"


def group_order(groups: pd.Series) -> list[str]:
    """Groups in a readable order: the band lists first, then sorted."""
    known = [b[0] for b in SC_BANDS + AGE_BANDS]
    present = list(dict.fromkeys(groups))
    return ([g for g in known if g in present]
            + sorted(g for g in present if g not in known))


def pdp_features(dataset: str, importance: pd.DataFrame) -> pd.DataFrame:
    """Which features get PDP/ICE, and why (criteria set in advance)."""
    rows = []
    imp = importance.set_index("feature")["mean_abs_shap"]
    for f in FEATURES:
        reasons = []
        if imp[f] >= PDP_MIN_IMPORTANCE:
            reasons.append(f"Stage 2 mean |SHAP| {imp[f]:.3f} >= {PDP_MIN_IMPORTANCE}")
        if dataset == "train" and f in RULE_PARTNERS_A:
            reasons.append("in a Phase 2 pair rule (suspected interaction)")
        rows.append({"feature": f, "stage2_mean_abs_shap": float(imp[f]),
                     "included": bool(reasons), "reason": "; ".join(reasons) or
                     f"Stage 2 mean |SHAP| below {PDP_MIN_IMPORTANCE} and in no pair rule"})
    return pd.DataFrame(rows)


# ===================================================== threshold crossing ===

MAX_SPEND_DECIMALS = 4   # the trees compare in float32 (spacing ~6e-5 near 1,000)


def spend_decimals(*frames: pd.DataFrame) -> int:
    """Fewest decimals (0-4) that reproduce every Total Spend value in the frames.

    The exact crossing search needs the values on a fixed grid that float32 can still
    tell apart; data needing more decimals is refused rather than searched approximately.
    """
    s = np.concatenate([f["Total Spend"].to_numpy(dtype=float) for f in frames])
    for k in range(MAX_SPEND_DECIMALS + 1):
        if np.allclose(s, np.round(s, k), rtol=0, atol=1e-9):
            return k
    raise ex.ModelArtefactError(
        f"Total Spend needs more than {MAX_SPEND_DECIMALS} decimals; the exact "
        f"threshold-crossing search is not supported for it.")


def spend_resolution(*frames: pd.DataFrame) -> float:
    return 10.0 ** -spend_decimals(*frames)


def _f32(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float32).astype(np.float64)


def crossing_values(v: "ex.VerifiedExperiment", feature: str) -> np.ndarray:
    """Every value at which the model's prediction for this feature can differ."""
    if feature != "Total Spend":
        return feature_grid(v.X_train, feature)
    cols = list(ex.transform(v.pipe, v.X_train.iloc[:5]).columns)
    j = cols.index("Total Spend")
    sample = v.X_train.iloc[:200]
    if not np.allclose(ex.transform(v.pipe, sample)["Total Spend"].to_numpy(),
                       sample["Total Spend"].to_numpy()):
        raise ex.ModelArtefactError("Total Spend reaches the model rescaled; the exact "
                                    "crossing search assumes original units.")
    thr = np.concatenate([t.tree_.threshold[t.tree_.feature == j]
                          for t in v.model.estimators_])
    k = spend_decimals(v.X_train, v.X_holdout)
    r = 10.0 ** -k
    lo_v, hi_v = float(v.X_train["Total Spend"].min()), float(v.X_train["Total Spend"].max())
    # Trees send a row left when float32(value) <= split, so "below" and "above" are
    # chosen by that same comparison (a split can sit exactly on a grid value).
    below = np.round(np.floor(thr / r + 1e-9) * r, k)
    while (fix := _f32(below) > thr).any():                 # too high: step down
        below[fix] = np.round(below[fix] - r, k)
    while (fix := _f32(np.round(below + r, k)) <= thr).any():  # next one still left: step up
        below[fix] = np.round(below[fix] + r, k)
    above = np.round(below + r, k)                           # smallest value going right
    vals = np.concatenate([below, above, [lo_v, hi_v]])
    vals = vals[(vals >= lo_v) & (vals <= hi_v)]
    return np.unique(vals)


def _piece_value(values: np.ndarray, x0: np.ndarray) -> np.ndarray:
    """For each x0, the largest candidate <= x0 (same forest 'piece'), or the smallest."""
    idx = np.searchsorted(values, x0, side="right") - 1
    return values[np.clip(idx, 0, len(values) - 1)]


def crossing_table(pipe, X: pd.DataFrame, p0: np.ndarray, feature: str,
                   values: np.ndarray, threshold: float) -> pd.DataFrame:
    """Smallest one-feature change that moves each row across the threshold.

    Ties in size between an increase and a decrease are reported as the increase.
    """
    ice = ice_matrix(pipe, X, feature, values)
    cls0 = p0 >= threshold
    cross = (ice >= threshold) != cls0[:, None]
    out = pd.DataFrame({"feature": feature, "original_probability": p0,
                        "predicted_churn_at_threshold": cls0,
                        "can_cross": cross.any(axis=1),
                        "max_increase": ice.max(axis=1) - p0,
                        "max_decrease": ice.min(axis=1) - p0})
    if feature in CATEGORICAL_FEATURES:
        x0 = X[feature].astype(str).to_numpy()
        out["original_value"] = x0
        out["crossing_levels"] = [", ".join(values[c]) if c.any() else "" for c in cross]
        out["nearest_crossing_value"] = [values[c][0] if c.any() else None for c in cross]
        out["change"] = None
        out["probability_at_crossing"] = [ice[i, np.flatnonzero(c)[0]] if c.any() else np.nan
                                          for i, c in enumerate(cross)]
        return out
    x0 = X[feature].to_numpy(dtype=float)
    dist = values[None, :].astype(float) - x0[:, None]
    up = np.where(cross & (dist > 0), dist, np.inf).min(axis=1)
    down = np.where(cross & (dist < 0), -dist, np.inf).min(axis=1)
    use_up = up <= down
    change = np.where(use_up, up, -down)
    change[~np.isfinite(change)] = np.nan
    nearest = x0 + change
    p_at = np.full(len(x0), np.nan)
    for i in np.flatnonzero(np.isfinite(change)):
        p_at[i] = ice[i, int(np.argmin(np.abs(values.astype(float) - nearest[i])))]
    out["original_value"] = x0
    out["crossing_levels"] = ""
    out["nearest_crossing_value"] = np.round(nearest, 6)
    out["change"] = np.round(change, 6)
    out["smallest_increase_that_crosses"] = np.where(np.isfinite(up), np.round(up, 6), np.nan)
    out["smallest_decrease_that_crosses"] = np.where(np.isfinite(down), np.round(down, 6), np.nan)
    out["probability_at_crossing"] = p_at
    return out


def check_crossing_baseline(pipe, X: pd.DataFrame, p0: np.ndarray, feature: str,
                            values: np.ndarray) -> float:
    """The candidate grid reproduces each row's own prediction (largest gap)."""
    Xc = X.copy()
    if feature in CATEGORICAL_FEATURES:
        return 0.0                               # the row's own level is one of the values
    Xc[feature] = _piece_value(np.asarray(values, dtype=float),
                               X[feature].to_numpy(dtype=float))
    return float(np.abs(mt.churn_proba(pipe, Xc) - p0).max())


def crossing_summary(long: pd.DataFrame, X_train: pd.DataFrame) -> pd.DataFrame:
    """Per feature and outcome group: how often one feature alone can cross, and by how much."""
    rows = []
    for (f, grp), d in long.groupby(["feature", "outcome_at_threshold"], sort=False):
        rng = (np.nan if f in CATEGORICAL_FEATURES
               else float(X_train[f].max() - X_train[f].min()))
        ch = d.loc[d["can_cross"], "change"].astype(float).abs() if rng == rng else pd.Series(
            dtype=float)
        rows.append({"feature": f, "outcome_at_threshold": grp, "rows": len(d),
                     "share_can_cross": float(d["can_cross"].mean()),
                     "median_abs_change_when_crossing": float(ch.median()) if len(ch) else np.nan,
                     "p25_abs_change": float(ch.quantile(0.25)) if len(ch) else np.nan,
                     "p75_abs_change": float(ch.quantile(0.75)) if len(ch) else np.nan,
                     "median_change_share_of_training_range":
                         float(ch.median() / rng) if len(ch) else np.nan})
    return pd.DataFrame(rows)


def outcome_labels(y: np.ndarray, p: np.ndarray, threshold: float) -> np.ndarray:
    pred = p >= threshold
    return np.select([pred & (y == 1), ~pred & (y == 0), pred & (y == 0)],
                     ["churner, predicted churn", "non-churner, predicted stay",
                      "non-churner, predicted churn (FP)"],
                     "churner, predicted stay (FN)")


# ================================================================ runners ===

def _setup(cfg: "ex.ExplainConfig"):
    from churn.eda import set_style
    set_style()
    v = ex.load_verified_experiment(cfg)
    threshold = float(ex._read_json(cfg.phase3_dir / "metrics.json")["threshold"])
    return (v, ex.FILE_LABELS[cfg.dataset], cfg.out_dir / "tables", cfg.out_dir / "figures",
            threshold)


def _split_labels(X: pd.DataFrame, feature: str, steps: pd.DataFrame) -> tuple[str, pd.Series]:
    """Colour groups for a feature: its categories, or below/above its largest SHAP step."""
    if feature in CATEGORICAL_FEATURES:
        return feature, X[feature].astype(str)
    cut, how = _partner_cut(steps, X, feature)
    return (f"{feature} (split at {how})",
            pd.Series(np.where(X[feature] < cut, f"{feature} < {cut:g}",
                               f"{feature} >= {cut:g}"), index=X.index))


def run_interactions(cfg: "ex.ExplainConfig", n_boot: int = 1000) -> dict:
    """Stage 4a: SHAP interaction values on the Stage 2 sample of holdout rows."""
    from churn import explainability_plots as xp
    from churn.eda import save_figure
    from churn.experiment import _write_csv, _write_json

    v, label, tabs, figs, threshold = _setup(cfg)
    X, y = ex.stratified_sample(v.X_holdout, v.y_holdout, cfg.n_explain, cfg.seed)
    iv, base, cols = interaction_values(v.pipe, X)
    res = ex.explain(v.pipe, ex.make_explainer(v.pipe, "path_dependent"), X)
    if abs(res.base_value - base) > 1e-12:
        raise ex.AdditivityError(f"Base values differ: {base} vs {res.base_value}")
    errs = check_interactions(iv, base, res.values.to_numpy(), res.proba)
    G = group_interactions(iv, cols)
    grouped_shap = pd.DataFrame(G.sum(axis=2), columns=FEATURES, index=X.index)
    saved = pd.read_csv(tabs / "shap_values_sample.csv")
    gap = float(np.abs(saved[[f"shap_{f}" for f in FEATURES]].to_numpy()
                       - grouped_shap.to_numpy()).max())
    if gap > 1e-6:
        raise RuntimeError(f"Interaction row sums differ from the saved Stage 2 SHAP values by {gap}")

    within = within_feature_terms(iv, cols)
    pairs = interaction_pairs(G, y, n_boot, cfg.seed)
    by_feature = interaction_by_feature(G, within)
    agree = pd.read_csv(tabs / "shap_method_agreement.csv")[
        ["feature", "substantial_disagreement", "row_correlation"]].rename(columns={
            "substantial_disagreement": "stage2_methods_disagree",
            "row_correlation": "stage2_method_row_correlation"})
    by_feature = by_feature.merge(agree, on="feature", how="left")
    _write_csv(pairs, tabs / "interaction_pairs.csv")
    _write_csv(by_feature, tabs / "interaction_by_feature.csv")
    wide = pd.concat([pd.DataFrame({"sample_row": np.arange(len(X)), "churn": y.to_numpy()}),
                      pd.DataFrame({f"main_{f}": G[:, a, a] for a, f in enumerate(FEATURES)}),
                      pair_totals(G)], axis=1)
    _write_csv(wide, tabs / "interaction_values_sample.csv")

    steps = pd.read_csv(tabs / "shap_steps.csv")
    totals = pair_totals(G).set_axis(X.index)
    sign_pairs = list(pairs["pair"].head(6))
    if cfg.dataset == "train":
        sign_pairs += [p for p, *_ in SUSPECTED_PAIRS_A if p not in sign_pairs]
    sign = interaction_sign_pattern(G, sign_pairs)
    _write_csv(sign, tabs / "interaction_sign_pattern.csv")
    summary_a = None
    if cfg.dataset == "train":
        summary_a, cells = suspected_pairs_a(G, grouped_shap, X, pairs, n_boot, cfg.seed)
        _write_csv(summary_a, tabs / "interaction_suspected_pairs.csv")
        _write_csv(pd.concat([cells, onehot_basic_tenure(iv, cols, X, n_boot, cfg.seed)],
                             ignore_index=True), tabs / "interaction_rule_cells.csv")
        _write_csv(age_support_calls_breakdown(totals["Age x Support Calls"], X, n_boot,
                                               cfg.seed),
                   tabs / "interaction_age_support_calls_posthoc.csv")
        panels = [
            ("Age x Support Calls", "Age", "Support Calls",
             pd.Series(_bands(X["Support Calls"], SC_BANDS), index=X.index)),
            ("Last Interaction x Gender", "Last Interaction", "Gender", X["Gender"].astype(str)),
            ("Tenure x Usage Frequency", "Tenure", "Usage Frequency",
             pd.Series(np.where(X["Usage Frequency"] < 10, "Usage < 10", "Usage >= 10"),
                       index=X.index)),
            ("Tenure x Subscription Type", "Tenure", "Subscription Type",
             pd.Series(np.where(X["Subscription Type"] == "Basic", "Basic", "not Basic"),
                       index=X.index)),
        ]
        detail_title = "the four Phase 2 pair rules (training file)"
    else:
        panels = []
        for _, p in pairs.head(4).iterrows():
            f1, f2 = p["feature_1"], p["feature_2"]
            xf, cf = (f2, f1) if (f1 in CATEGORICAL_FEATURES and f2 not in CATEGORICAL_FEATURES) \
                else (f1, f2)
            title_c, groups = _split_labels(X, cf, steps)
            panels.append((p["pair"], xf, title_c, groups))
        detail_title = "the four strongest pairs in this experiment"
    save_figure(xp.plot_interaction_heatmap(
        G, FEATURES, f"{label}: SHAP interaction values ({len(X):,} holdout rows)",
        cfg.key), figs / "interaction_heatmap.png")
    save_figure(xp.plot_interaction_pairs(
        pairs, f"{label}: strongest feature pairs by mean |pair interaction|",
        xp.EXP_COLORS[cfg.key], INTERACTION_CLEAR, INTERACTION_WEAK),
        figs / "interaction_top_pairs.png")
    save_figure(xp.plot_interaction_detail(
        [(name, X[xf], colour_title, groups, totals[name]) for name, xf, colour_title, groups
         in panels], f"{label}: pair interaction values for {detail_title}", seed=cfg.seed),
        figs / "interaction_detail.png")

    out = {
        "experiment": cfg.name, "label": label, "model": v.model_name, "rows": len(X),
        "method": "path-dependent TreeSHAP interaction values (churn class, probability scale)",
        "processes": N_JOBS, "base_value": base,
        "checks": {k: ex._error_bound(e) for k, e in errs.items()},
        "row_sums_vs_saved_stage2_shap_max_gap": f"{gap:.1e}",
        "criteria": {"clear": f"bootstrap 95% CI lower bound of mean |pair total| >= "
                              f"{INTERACTION_CLEAR}",
                     "weak": f"... >= {INTERACTION_WEAK}", "negligible": "below that",
                     "suspected pair evidence": "strength plus rule-cell mean pair "
                                                "interaction CI above 0 (toward churn)"},
        "top_pairs": pairs.head(5)[["pair", "mean_abs_interaction", "ci_low", "ci_high",
                                    "rank_ci_low", "rank_ci_high", "strength"]]
        .to_dict("records"),
        "strength_counts": pairs["strength"].value_counts().to_dict(),
        "sign_pattern": sign[["pair", "pattern"]].to_dict("records"),
    }
    if summary_a is not None:
        out["suspected_pairs"] = summary_a[["pair", "rank_of_45", "strength", "evidence"]] \
            .to_dict("records")
        out["post_hoc"] = ("interaction_age_support_calls_posthoc.csv and the sign-pattern "
                           "labels were added after seeing the results; they are not part of "
                           "the pre-set criteria")
    _write_json(out, cfg.out_dir / "interaction_summary.json")
    return out


def run_pdp_ice(cfg: "ex.ExplainConfig") -> dict:
    """Stage 4b: PDP and ICE curves (predicted probability) on the Stage 2 sample."""
    from churn import explainability_plots as xp
    from churn.eda import save_figure
    from churn.experiment import _write_csv, _write_json

    v, label, tabs, figs, threshold = _setup(cfg)
    X, y = ex.stratified_sample(v.X_holdout, v.y_holdout, cfg.n_explain, cfg.seed)
    p0 = mt.churn_proba(v.pipe, X)
    by_feature = pd.read_csv(tabs / "interaction_by_feature.csv")     # needs stage 4a
    steps = pd.read_csv(tabs / "shap_steps.csv")
    chosen = pdp_features(cfg.dataset, pd.read_csv(tabs / "shap_global_importance.csv"))
    _write_csv(chosen, tabs / "pdp_features.csv")
    summaries, values, own_gap = [], [], 0.0
    for f in chosen.loc[chosen["included"], "feature"]:
        grid = feature_grid(v.X_train, f)
        ice = ice_matrix(v.pipe, X, f, grid)
        if f != "Total Spend":       # every row's own value is on the grid: must reproduce p0
            pos = pd.Index(grid).get_indexer(X[f].to_numpy())
            if (pos < 0).any():
                raise RuntimeError(f"{f}: some holdout values are outside the training range")
            own_gap = max(own_gap, float(np.abs(ice[np.arange(len(X)), pos] - p0).max()))
        s = pdp_summary(ice, grid, f)
        desc, groups = partner_groups(f, X, cfg.dataset, by_feature, steps)
        s["ice_groups"] = desc
        summaries.append(s)
        order = group_order(groups)
        gm = {g: (int((groups == g).sum()), ice[(groups == g).to_numpy()].mean(axis=0))
              for g in order}
        values.append(pd.DataFrame({"feature": f, "group": "all rows", "rows": len(X),
                                    "value": grid, "mean_predicted_probability": ice.mean(0)}))
        for g, (n, m) in gm.items():
            values.append(pd.DataFrame({"feature": f, "group": g, "rows": n, "value": grid,
                                        "mean_predicted_probability": m}))
        save_figure(xp.plot_pdp_ice(
            grid, ice, groups, order, f, threshold, s, desc,
            f"{label}: PDP and ICE, {f} ({len(X):,} holdout rows)", seed=cfg.seed,
            n_lines=N_ICE_LINES), figs / f"pdp_ice_{f.lower().replace(' ', '_')}.png")
    if own_gap > 1e-9:
        raise RuntimeError(f"ICE at each row's own value misses its prediction by {own_gap}")
    summary = pd.DataFrame(summaries)
    _write_csv(summary, tabs / "pdp_ice_summary.csv")
    _write_csv(pd.concat(values, ignore_index=True), tabs / "pdp_values.csv")
    save_figure(xp.plot_pdp_heterogeneity(
        summary, f"{label}: PDP jump vs individual rows' change at the same step",
        xp.EXP_COLORS[cfg.key]), figs / "pdp_ice_heterogeneity.png")
    out = {"experiment": cfg.name, "label": label, "model": v.model_name, "rows": len(X),
           "threshold": threshold, "features": summary["feature"].tolist(),
           "ice_at_own_value_max_gap": f"{own_gap:.1e}",
           "criteria": {"features": f"Stage 2 mean |SHAP| >= {PDP_MIN_IMPORTANCE}, plus (A) "
                                    "features in a Phase 2 pair rule",
                        "unaffected_row": f"|ICE change at the PDP's largest jump| < "
                                          f"{ICE_UNAFFECTED}",
                        "pdp_conceals_variation": "sd of row-level changes at the largest "
                                                  "jump > the PDP jump"},
           "pdp_conceals_variation": summary.loc[summary["pdp_conceals_variation"],
                                                 "feature"].tolist()}
    _write_json(out, cfg.out_dir / "pdp_summary.json")
    return out


def run_threshold_crossing(cfg: "ex.ExplainConfig") -> dict:
    """Stage 4c: smallest one-feature change that crosses the Phase 3 threshold."""
    from churn import explainability_plots as xp
    from churn.eda import save_figure
    from churn.experiment import _write_csv, _write_json

    v, label, tabs, figs, threshold = _setup(cfg)
    # The Stage 3 cases, rebuilt from the whole holdout and checked against local_cases.csv.
    p_hold = mt.churn_proba(v.pipe, v.X_holdout)
    cases = ex.select_cases(p_hold, v.y_holdout.to_numpy(), threshold, cfg.seed)
    saved = pd.read_csv(tabs / "local_cases.csv")
    if (list(saved["case"]) != list(cases["case"]) or not np.allclose(
            saved["predicted_probability"], cases["predicted_probability"], atol=1e-6)):
        raise RuntimeError("Rebuilt cases don't match the Stage 3 local_cases.csv")
    Xc = v.X_holdout.iloc[cases["holdout_position"].to_numpy()]
    pc = cases["predicted_probability"].to_numpy()
    X, y = ex.stratified_sample(v.X_holdout, v.y_holdout, cfg.n_explain, cfg.seed)
    ps = mt.churn_proba(v.pipe, X)

    case_tabs, sample_tabs, grid_sizes, base_gap = [], [], {}, 0.0
    for f in FEATURES:
        vals = crossing_values(v, f)
        grid_sizes[f] = len(vals)
        base_gap = max(base_gap, check_crossing_baseline(v.pipe, Xc, pc, f, vals),
                       check_crossing_baseline(v.pipe, X, ps, f, vals))
        c = crossing_table(v.pipe, Xc, pc, f, vals, threshold)
        c.insert(0, "case", cases["case"].to_numpy())
        c.insert(1, "category", cases["category"].to_numpy())
        c.insert(2, "actual", cases["actual"].to_numpy())
        case_tabs.append(c)
        s = crossing_table(v.pipe, X, ps, f, vals, threshold)
        s.insert(0, "sample_row", np.arange(len(X)))
        s.insert(1, "actual", y.to_numpy())
        s.insert(2, "outcome_at_threshold", outcome_labels(y.to_numpy(), ps, threshold))
        sample_tabs.append(s)
    if base_gap > 1e-9:
        raise RuntimeError(f"Crossing grid misses the rows' own predictions by {base_gap}")
    case_long = pd.concat(case_tabs, ignore_index=True)
    sample_long = pd.concat(sample_tabs, ignore_index=True)
    summary = crossing_summary(sample_long, v.X_train)
    none_rows = (sample_long.groupby(["sample_row", "outcome_at_threshold"])["can_cross"].any()
                 .rename("any_feature_can_cross").reset_index())
    no_cross = none_rows.groupby("outcome_at_threshold")["any_feature_can_cross"].agg(
        rows="size", rows_no_single_feature_crosses=lambda s: int((~s).sum())).reset_index()
    case_any = case_long.groupby("case", sort=False)["can_cross"].any()
    _write_csv(case_long, tabs / "threshold_crossing_cases.csv")
    _write_csv(sample_long, tabs / "threshold_crossing_sample.csv")
    _write_csv(summary, tabs / "threshold_crossing_summary.csv")
    _write_csv(no_cross, tabs / "threshold_crossing_no_single_feature.csv")

    top4 = pd.read_csv(tabs / "shap_global_importance.csv")["feature"].head(4).tolist()
    err = cases[cases["error_at_threshold"]]
    curves = []
    for _, r in err.iterrows():
        row = v.X_holdout.iloc[[int(r["holdout_position"])]]
        for f in top4:
            vals = crossing_values(v, f)
            curves.append((r["case"], f, vals, ice_matrix(v.pipe, row, f, vals)[0],
                           row[f].iloc[0], r["predicted_probability"], int(r["actual"])))
    note = ("one feature changed at a time, all others fixed: model sensitivity, "
            "not a customer scenario or a causal effect")
    save_figure(xp.plot_crossing_cases(case_long, v.X_train, threshold,
                                       f"{label}: smallest one-feature change that crosses "
                                       f"the threshold {threshold:.2f}\n({note})"),
                figs / "threshold_crossing_cases.png")
    save_figure(xp.plot_crossing_summary(summary, f"{label}: share of {len(X):,} holdout rows "
                                         f"one feature alone can move across {threshold:.2f}"
                                         f"\n({note})"),
                figs / "threshold_crossing_summary.png")
    if curves:
        save_figure(xp.plot_crossing_curves(curves, threshold,
                                            f"{label}: predicted probability of the "
                                            f"misclassified cases (at {threshold:.2f}) as one "
                                            f"feature changes\n({note})"),
                    figs / "threshold_crossing_error_cases.png")
    out = {"experiment": cfg.name, "label": label, "model": v.model_name,
           "threshold": threshold, "rule": "predicted churn when probability >= threshold",
           "sample_rows": len(X), "cases": len(cases),
           "cases_match_stage3": True,
           "candidate_values_per_feature": grid_sizes,
           "total_spend_resolution": spend_resolution(v.X_train, v.X_holdout),
           "own_prediction_reproduced_max_gap": f"{base_gap:.1e}",
           "cases_no_single_feature_crosses": case_any[~case_any].index.tolist(),
           "sample_no_single_feature_crosses": no_cross.to_dict("records")}
    _write_json(out, cfg.out_dir / "crossing_summary.json")
    return out
