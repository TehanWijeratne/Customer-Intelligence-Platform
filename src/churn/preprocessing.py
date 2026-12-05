"""Preprocessing for the Phase 3 models.

Everything that learns from data (imputers, scaler, one-hot encoder) lives
inside a scikit-learn Pipeline, so during cross-validation it is fitted on the
training folds only. The Total Spend precision step learns nothing (it is a
fixed rule), so it cannot leak information between folds either.

CustomerID is never a feature. It is excluded twice: `split_features_target`
does not put it in X, and the ColumnTransformer only passes the named feature
columns through (remainder="drop"). Phase 2 showed the ID is linked to churn
only through how the rows are ordered.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn.data import CATEGORICAL_FEATURES, ID_COL, NUMERIC_FEATURES, TARGET

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
SPEND_COL = "Total Spend"
SPEND_MODES = ("original", "truncate", "round")


class SpendPrecision(BaseEstimator, TransformerMixin):
    """Normalise the decimal precision of one column.

    mode = "original": leave values unchanged.
    mode = "truncate": drop the decimals (floor). Keeps "x < 500" exactly,
                       because x < 500 is the same as floor(x) < 500.
    mode = "round":    round to the nearest whole number (NumPy rounds exact
                       halves to the nearest even number).

    The transformer is stateless: `fit` learns nothing, so it behaves the same
    on any fold and cannot carry holdout information into training.
    """

    def __init__(self, mode: str = "original", column: str = SPEND_COL):
        self.mode = mode
        self.column = column

    def fit(self, X, y=None):
        if self.mode not in SPEND_MODES:
            raise ValueError(f"mode must be one of {SPEND_MODES}, got {self.mode!r}")
        if not isinstance(X, pd.DataFrame) or self.column not in X.columns:
            raise ValueError(f"SpendPrecision needs a DataFrame with a '{self.column}' column")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        out = X.copy()
        if self.mode == "truncate":
            out[self.column] = np.floor(out[self.column].astype(float))
        elif self.mode == "round":
            out[self.column] = np.round(out[self.column].astype(float))
        return out

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


def build_preprocessor(scale_numeric: bool, spend_mode: str = "original") -> Pipeline:
    """Spend precision step followed by a ColumnTransformer.

    Numeric columns: median imputation, then standard scaling if
    `scale_numeric` (needed for logistic regression, not for trees).
    Categorical columns: most-frequent imputation, then one-hot encoding.
    `handle_unknown="ignore"` turns a category never seen in training into an
    all-zero row instead of an error.
    """
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    categorical_steps = [
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    columns = ColumnTransformer(
        [("num", Pipeline(numeric_steps), NUMERIC_FEATURES),
         ("cat", Pipeline(categorical_steps), CATEGORICAL_FEATURES)],
        remainder="drop", verbose_feature_names_out=False)
    return Pipeline([("spend_precision", SpendPrecision(mode=spend_mode)),
                     ("columns", columns)])


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """X = the ten feature columns only (no CustomerID), y = Churn."""
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    return df[FEATURES].copy(), df[TARGET].astype(int).copy()


def holdout_split(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42) -> dict:
    """Shuffled, stratified split into a training portion and a holdout.

    Shuffling matters here: both files are ordered by label (Phase 2), so an
    unshuffled split would put mostly one class on each side. Stratifying
    keeps the churn rate the same in both parts.

    The CustomerIDs are returned separately so predictions can be traced back
    to rows, but they are never part of X.
    """
    X, y = split_features_target(df)
    ids = df[ID_COL] if ID_COL in df.columns else pd.Series(df.index, index=df.index)
    X_tr, X_ho, y_tr, y_ho, id_tr, id_ho = train_test_split(
        X, y, ids, test_size=test_size, stratify=y, shuffle=True, random_state=seed)
    return {"X_train": X_tr, "X_holdout": X_ho, "y_train": y_tr, "y_holdout": y_ho,
            "id_train": id_tr, "id_holdout": id_ho}


def make_cv(n_splits: int = 5, seed: int = 42) -> StratifiedKFold:
    """Shuffled, stratified K-fold with a fixed seed (same folds every run)."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def spend_precision_summary(X: pd.DataFrame, threshold: float = 500.0) -> pd.DataFrame:
    """How many values each precision mode changes, and how many it moves
    across a threshold (500 is the training-file cut-off from Phase 2)."""
    original = X[SPEND_COL].astype(float)
    rows = []
    for mode in SPEND_MODES:
        new = SpendPrecision(mode).fit(X).transform(X)[SPEND_COL]
        rows.append({"mode": mode, "rows_changed": int((new != original).sum()),
                     "max_abs_change": float((new - original).abs().max()),
                     "rows_crossing_threshold": int(((original < threshold)
                                                     != (new < threshold)).sum())})
    return pd.DataFrame(rows)
