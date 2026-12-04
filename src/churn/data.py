"""Loading and light cleaning of the two raw Kaggle files.

Every analysis script loads data through this module so that all of them see
exactly the same rows and types. Nothing here writes to disk: the raw CSV
files are only ever read.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

RAW_FILES = {
    "train": "customer_churn_dataset-training-master.csv",
    "test": "customer_churn_dataset-testing-master.csv",
}

# Short labels used in tables and chart titles.
DATASET_LABELS = {
    "train": "Training file (Experiment A)",
    "test": "Testing file (Experiment B)",
}

ID_COL = "CustomerID"
TARGET = "Churn"
NUMERIC_FEATURES = [
    "Age", "Tenure", "Usage Frequency", "Support Calls",
    "Payment Delay", "Total Spend", "Last Interaction",
]
CATEGORICAL_FEATURES = ["Gender", "Subscription Type", "Contract Length"]
EXPECTED_COLUMNS = [ID_COL, "Age", "Gender", "Tenure", "Usage Frequency",
                    "Support Calls", "Payment Delay", "Subscription Type",
                    "Contract Length", "Total Spend", "Last Interaction", TARGET]
# Columns that hold whole numbers once the empty row is removed.
INTEGER_COLUMNS = [ID_COL, TARGET, "Age", "Tenure", "Usage Frequency",
                   "Support Calls", "Payment Delay", "Last Interaction"]


def raw_path(name: str, raw_dir: Path = RAW_DIR) -> Path:
    """Path of one raw file. Raises a clear error if the name or file is wrong."""
    if name not in RAW_FILES:
        raise KeyError(f"Unknown dataset '{name}'. Use one of {list(RAW_FILES)}.")
    path = raw_dir / RAW_FILES[name]
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the Kaggle files into data/raw/ "
            "(see data/README.md).")
    return path


def validate_schema(df: pd.DataFrame) -> None:
    """Stop early if the file does not have the columns the analysis expects."""
    if list(df.columns) != EXPECTED_COLUMNS:
        missing = sorted(set(EXPECTED_COLUMNS) - set(df.columns))
        extra = sorted(set(df.columns) - set(EXPECTED_COLUMNS))
        raise ValueError(f"Unexpected columns. Missing: {missing}. Extra: {extra}.")


def clean_for_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy: fully empty rows dropped, whole-number columns
    cast to integers. Values are not changed in any other way. In particular
    Total Spend keeps its decimals, because they are one of the things
    Phase 2 investigates.
    """
    out = df.dropna(how="all").copy()
    if out.isna().any().any():
        raise ValueError("Partly missing rows found; the Phase 1 audit found none, "
                         "so the raw file may have changed.")
    for col in INTEGER_COLUMNS:
        if not (out[col] % 1 == 0).all():
            raise ValueError(f"Column {col} has non-integer values.")
        out[col] = out[col].astype("int64")
    return out.reset_index(drop=True)


def load_dataset(name: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Read, check and clean one raw file ('train' or 'test')."""
    df = pd.read_csv(raw_path(name, raw_dir))
    validate_schema(df)
    return clean_for_analysis(df)
