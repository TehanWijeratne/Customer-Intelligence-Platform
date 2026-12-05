"""The ten model inputs: what each one accepts, and validation of entered values.

No Streamlit import here. The schema for each experiment is read from that experiment's
own file summaries (Phase 1 audit), never typed in:
- numeric bounds from `reports/audit/{file}_numeric_summary.csv` (min and max);
- whole numbers for every numeric feature with no non-integer values in that summary;
- category levels from `reports/audit/{file}_categorical_values.csv` (blank excluded),
  in the order used by the Phase 2 charts (`churn.eda.CATEGORY_ORDER`).

Validation has three layers, and each problem says which layer it comes from:

1. **Structure**: exactly the ten features, no more and no fewer. Anything else
   (including `CustomerID`) is rejected, so an identifier can never reach a model.
2. **Format** (technical): a value must be present (no None, NaN or blank), numbers
   must be real finite numbers (not text, not True/False), whole numbers where the
   feature only has whole numbers, Total Spend at most two decimal places, and
   categories must be text.
3. **Model range**: the value must lie inside what that experiment's file contains,
   and a category must be one of the file's levels. This is a limit of the data the
   model learned from: outside it the model has no information. It is *not* a rule
   about real customers.

**No business validation.** The dataset comes with no documentation of units or
definitions (for example whether Tenure is in months, or what counts as a support call),
so the app doesn't check whether a combination of values is realistic (such as a Tenure
longer than the customer's adult life). `BUSINESS_RULES` is empty on purpose.

Missing values: the research pipelines contain imputers (median / most frequent), but
the app never relies on them. Every value must be entered, so an output always reflects
the values given.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

import numpy as np
import pandas as pd

from app.core import artefacts, paths
from churn.data import CATEGORICAL_FEATURES, ID_COL, NUMERIC_FEATURES
from churn.preprocessing import FEATURES, SPEND_COL

# Total Spend is stored with at most two decimal places (cents). This is a format rule,
# not a result: the decimals carry no information the models can use (Phase 3, 3.3).
SPEND_DECIMALS = 2

# Deliberately empty: no documented business definitions exist for this dataset.
BUSINESS_RULES: tuple = ()

STRUCTURE, FORMAT, MODEL_RANGE = "structure", "format", "model range"

# Order of the categorical levels, as in the Phase 2 charts (churn.eda.CATEGORY_ORDER).
# Read lazily: churn.eda imports the plotting libraries.
_CATEGORY_ORDER: dict | None = None


def _category_order() -> dict:
    global _CATEGORY_ORDER
    if _CATEGORY_ORDER is None:
        from churn.eda import CATEGORY_ORDER
        _CATEGORY_ORDER = {k: list(v) for k, v in CATEGORY_ORDER.items()}
    return _CATEGORY_ORDER


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    kind: str                         # "int", "float" or "category"
    minimum: float | None = None
    maximum: float | None = None
    decimals: int = 0                 # allowed decimal places for numbers
    levels: tuple[str, ...] = ()
    source: str = ""


@dataclass(frozen=True)
class Schema:
    exp: str
    features: dict[str, FeatureSpec]
    sources: tuple[str, ...]

    def __getitem__(self, name: str) -> FeatureSpec:
        return self.features[name]


@dataclass(frozen=True)
class Problem:
    feature: str
    layer: str                        # structure, format or model range
    message: str


class InputError(ValueError):
    """Every problem with one set of inputs, listed together."""

    def __init__(self, problems: list[Problem]):
        self.problems = list(problems)
        super().__init__("; ".join(p.message for p in self.problems))


class SchemaUnavailable(artefacts.ArtefactError):
    """The file summaries the schema is built from are missing or inconsistent."""


# --------------------------------------------------------------------------- schema

def _schema_error(msg: str, src: str) -> SchemaUnavailable:
    return SchemaUnavailable(f"The input rules can't be built from `{src}`: {msg}")


def schema(exp: str) -> Schema:
    """The input schema for one experiment, read from its own file summaries."""
    if exp not in paths.EXPERIMENTS:
        raise ValueError(f"Unknown experiment {exp!r}; use 'a' or 'b'.")
    try:
        num = artefacts.load_table("audit.numeric_summary", exp)
        cat = artefacts.load_table("audit.categorical_values", exp)
    except artefacts.ArtefactError as err:
        raise SchemaUnavailable(str(err), err.artefact, err.exp) from err

    specs: dict[str, FeatureSpec] = {}
    ntab = num.data.set_index("column")
    for f in NUMERIC_FEATURES:
        if f not in ntab.index:
            raise _schema_error(f"no row for {f}", num.source)
        row = ntab.loc[f]
        lo, hi = float(row["min"]), float(row["max"])
        if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
            raise _schema_error(f"the range of {f} is not usable ({lo}, {hi})", num.source)
        whole = "non_integer_values" in ntab.columns and int(row["non_integer_values"]) == 0
        if f == SPEND_COL:
            specs[f] = FeatureSpec(f, "float", lo, hi, SPEND_DECIMALS, source=num.source)
        elif whole:
            specs[f] = FeatureSpec(f, "int", lo, hi, 0, source=num.source)
        else:
            raise _schema_error(f"{f} is expected to hold whole numbers only", num.source)

    order = _category_order()
    ctab = cat.data
    for f in CATEGORICAL_FEATURES:
        values = ctab.loc[ctab["column"] == f, "value"]
        observed = {str(v) for v in values if isinstance(v, str) and v.strip()}
        if not observed:
            raise _schema_error(f"no levels for {f}", cat.source)
        levels = [v for v in order.get(f, []) if v in observed]
        levels += sorted(observed - set(levels))
        specs[f] = FeatureSpec(f, "category", levels=tuple(levels), source=cat.source)

    return Schema(exp, {f: specs[f] for f in FEATURES}, (num.source, cat.source))


# --------------------------------------------------------------------------- validation

def _fmt(x: float) -> str:
    return f"{x:g}" if float(x).is_integer() else f"{x:.2f}"


def _is_missing(v) -> bool:
    if v is None or v is pd.NA or v is pd.NaT:
        return True
    if isinstance(v, str):
        return not v.strip()
    try:
        return isinstance(v, numbers.Real) and math.isnan(v)
    except TypeError:
        return False


def _decimal_places(x: float) -> int:
    try:
        d = Decimal(repr(float(x))).normalize()
    except InvalidOperation:
        return 99
    return max(0, -d.as_tuple().exponent)


def _check_number(spec: FeatureSpec, v, schema_: Schema) -> tuple[object, list[Problem]]:
    f = spec.name
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, numbers.Real):
        return None, [Problem(f, FORMAT, f"{f} must be a number, not {type(v).__name__} "
                                         f"({v!r}).")]
    x = float(v)
    if not math.isfinite(x):
        return None, [Problem(f, FORMAT, f"{f} must be a finite number.")]
    if spec.kind == "int" and not x.is_integer():
        return None, [Problem(f, FORMAT, f"{f} must be a whole number; {v!r} has decimals.")]
    if spec.kind == "float" and _decimal_places(x) > spec.decimals:
        return None, [Problem(f, FORMAT, f"{f} can have at most {spec.decimals} decimal "
                                         f"places; {v!r} has more.")]
    if not spec.minimum <= x <= spec.maximum:
        e = paths.EXPERIMENTS[schema_.exp]
        return None, [Problem(f, MODEL_RANGE,
                              f"{f} = {_fmt(x)} is outside {_fmt(spec.minimum)}–"
                              f"{_fmt(spec.maximum)}, the range in the {e['source']} that "
                              f"Model {e['key']} learned from. The model has no information "
                              "outside that range. This is a limit of the data, not a rule "
                              "about real customers.")]
    return (int(x) if spec.kind == "int" else x), []


def _check_category(spec: FeatureSpec, v, schema_: Schema) -> tuple[object, list[Problem]]:
    f = spec.name
    if not isinstance(v, str):
        return None, [Problem(f, FORMAT, f"{f} must be text, one of "
                                         f"{', '.join(spec.levels)}; got {v!r}.")]
    if v not in spec.levels:
        e = paths.EXPERIMENTS[schema_.exp]
        return None, [Problem(f, MODEL_RANGE,
                              f"{f} = {v!r} is not one of the values in the {e['source']} "
                              f"({', '.join(spec.levels)}). Values must match exactly.")]
    return v, []


def validate(values, exp: str, schema_: Schema | None = None) -> pd.DataFrame:
    """Check one set of entered values for one experiment.

    Returns a one-row DataFrame with the ten features in `FEATURES` order, ready for the
    saved pipeline. Raises `InputError` listing every problem found (not just the first).
    """
    s = schema_ or schema(exp)
    if s.exp != exp:
        raise ValueError(f"Schema for experiment {s.exp!r} used for experiment {exp!r}.")
    if not isinstance(values, dict):
        raise InputError([Problem("(input)", STRUCTURE,
                                  "Inputs must be given as feature name → value pairs.")])

    problems: list[Problem] = []
    for key in values:
        if key in s.features:
            continue
        if key == ID_COL or artefacts.identifier_columns([key]):
            problems.append(Problem(str(key), STRUCTURE,
                                    f"{key!r} is an identifier, not a model input. It is "
                                    "never used by the models (Phase 2: it only reflects "
                                    "row order)."))
        else:
            problems.append(Problem(str(key), STRUCTURE,
                                    f"{key!r} is not one of the ten model inputs."))

    clean: dict[str, object] = {}
    for f, spec in s.features.items():
        if f not in values:
            problems.append(Problem(f, STRUCTURE, f"{f} is missing."))
            continue
        v = values[f]
        if _is_missing(v):
            problems.append(Problem(f, FORMAT, f"{f} has no value. Every input is required; "
                                               "missing values are not filled in."))
            continue
        checker = _check_category if spec.kind == "category" else _check_number
        val, found = checker(spec, v, s)
        problems += found
        if not found:
            clean[f] = val

    if problems:
        raise InputError(problems)
    return to_frame(clean)


def to_frame(clean: dict) -> pd.DataFrame:
    """One row in FEATURES order with the column types the research data had."""
    data = {}
    for f in FEATURES:
        if f in CATEGORICAL_FEATURES:
            data[f] = pd.Series([clean[f]], dtype=object)
        elif f == SPEND_COL:
            data[f] = pd.Series([float(clean[f])], dtype="float64")
        else:
            data[f] = pd.Series([int(clean[f])], dtype="int64")
    return pd.DataFrame(data)[FEATURES]

