"""Make the hypothetical reference inputs recorded in `app/model_manifest.json`.

Used only by `app/tools/write_model_manifest.py`, by hand, on the machine that holds the
raw Kaggle files. The app never runs it.

What the reference inputs are:
- **Made-up values, not customer records.** They are drawn from a fixed random seed,
  uniformly inside the app's own input rules for one experiment (numbers inside the
  range found in that experiment's file, categories from its levels). Each is checked
  against both raw files: none may equal a real row on all ten features.
- **An integrity and reproducibility fixture.** The probabilities recorded for them are
  what the original saved model gives. Re-scoring them shows that a copy of the model
  (for example in a fresh clone) behaves exactly like the original. Passing says nothing
  about accuracy, generalisation or how a model would do on real customers.

How they are chosen (deterministic: same seed, same models, same inputs):
1. Draw a pool of `POOL_SIZE` hypothetical inputs for the experiment and score them.
   Probabilities are rounded to 9 decimals for choosing only, so tiny floating-point
   differences can't change the choice. Any input whose probability is within the
   tolerance (1e-6) of 0.5 or of the threshold is never chosen: its class must not
   depend on rounding.
2. Near the threshold: the `NEAR_THRESHOLD` inputs with the highest probability below the
   threshold and the `NEAR_THRESHOLD` with the lowest probability above it.
3. Bands: the first `PER_BAND` remaining inputs (in pool order) from each of six
   mutually exclusive probability bands (p = rounded probability, t = threshold):
     exactly 0        p == 0
     0 to 0.05        0 < p < 0.05
     0.05 to t        0.05 <= p < t
     t to 0.95        t <= p < 0.95
     0.95 to 1        0.95 <= p < 1
     exactly 1        p == 1
   A band with fewer inputs in the pool gives fewer (possibly none); the counts are
   recorded.
4. Fixed rows: every number at its minimum (first category level), and every number at
   its maximum (last level).
5. A Total Spend pair: the first pool input whose probability changes by more than 0.001
   when Total Spend is set to 500.00 and then to 500.01, recorded as two rows. This
   checks that Total Spend decimals reach the model exactly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.core import inputs
from churn.data import RAW_FILES, RAW_DIR
from churn.model_training import churn_proba
from churn.preprocessing import FEATURES, SPEND_COL

SEED = 2026
POOL_SIZE = 100_000
PER_BAND = 4
NEAR_THRESHOLD = 2
SPEND_PAIR = (500.00, 500.01)
SPEND_PAIR_MIN_CHANGE = 1e-3
CHOICE_DECIMALS = 9

DESCRIPTION = ("Hypothetical inputs made up for this check from a fixed random seed, inside "
               "the app's input rules for this experiment. They are not customer records: "
               "none equals a row of either raw file on all ten features (checked when the "
               "manifest was written).")
PURPOSE = ("Integrity and reproducibility fixture. Re-scoring these inputs shows that this "
           "copy of the model gives the same outputs as the original saved model. It is not "
           "a test of accuracy, generalisation or real-world reliability.")


class ReferenceRefused(RuntimeError):
    pass


def bands(threshold: float) -> list[tuple[str, callable]]:
    """The six mutually exclusive bands, in order, as (label, test on rounded p)."""
    if not 0.05 < threshold < 0.95:
        raise ReferenceRefused(f"Threshold {threshold} is outside (0.05, 0.95); the bands "
                               "would overlap.")
    t = threshold
    return [("exactly 0", lambda p: p == 0),
            ("above 0, below 0.05", lambda p: (p > 0) & (p < 0.05)),
            (f"0.05 to below {t:g}", lambda p: (p >= 0.05) & (p < t)),
            (f"{t:g} to below 0.95", lambda p: (p >= t) & (p < 0.95)),
            ("0.95 to below 1", lambda p: (p >= 0.95) & (p < 1)),
            ("exactly 1", lambda p: p == 1)]


def band_of(p: float, threshold: float) -> str:
    r = round(float(p), CHOICE_DECIMALS)
    (label,) = [lab for lab, test in bands(threshold) if bool(test(np.float64(r)))]
    return label


def pool(schema_: inputs.Schema, size: int = POOL_SIZE, seed: int = SEED) -> pd.DataFrame:
    """Hypothetical inputs drawn uniformly inside one experiment's input rules, typed like
    `inputs.to_frame`."""
    rng = np.random.default_rng(seed)
    data = {}
    for f in FEATURES:
        s = schema_.features[f]
        if s.kind == "category":
            data[f] = pd.Series(rng.choice(np.array(s.levels, dtype=object), size),
                                dtype=object)
        elif s.kind == "int":
            data[f] = pd.Series(rng.integers(int(s.minimum), int(s.maximum) + 1, size),
                                dtype="int64")
        else:
            data[f] = pd.Series(np.round(rng.uniform(s.minimum, s.maximum, size),
                                         s.decimals), dtype="float64")
    return pd.DataFrame(data)[FEATURES]


def row_values(row: pd.Series) -> dict:
    """Plain JSON values for one input, in FEATURES order."""
    out = {}
    for f in FEATURES:
        v = row[f]
        if f == SPEND_COL:
            out[f] = round(float(v), inputs.SPEND_DECIMALS)
        elif isinstance(v, (np.integer, int)) and not isinstance(v, bool):
            out[f] = int(v)
        else:
            out[f] = str(v)
    return out


def _edge(schema_: inputs.Schema, high: bool) -> dict:
    out = {}
    for f in FEATURES:
        s = schema_.features[f]
        if s.kind == "category":
            out[f] = s.levels[-1] if high else s.levels[0]
        elif s.kind == "int":
            out[f] = int(s.maximum if high else s.minimum)
        else:
            out[f] = round(float(s.maximum if high else s.minimum), s.decimals)
    return out


def raw_keys() -> set[tuple]:
    """Every row of both raw files as a tuple of its ten features (numbers as floats)."""
    keys: set[tuple] = set()
    for name in RAW_FILES:
        path = RAW_DIR / RAW_FILES[name]
        if not path.is_file():
            raise ReferenceRefused(f"`data/raw/{RAW_FILES[name]}` is needed to check that no "
                                   "reference input equals a real row.")
        df = pd.read_csv(path, usecols=FEATURES).dropna(how="all")
        for f in FEATURES:
            df[f] = (df[f].astype(float) if pd.api.types.is_numeric_dtype(df[f])
                     else df[f].astype(str))
        keys |= set(df.itertuples(index=False, name=None))
    return keys


def value_key(values: dict) -> tuple:
    return tuple(str(values[f]) if isinstance(values[f], str) else float(values[f])
                 for f in FEATURES)


def build(exp: str, pipe, threshold: float, tolerance: float,
          real_rows: set[tuple]) -> dict:
    """The `reference_inputs` entry for one model."""
    schema_ = inputs.schema(exp)
    X = pool(schema_)
    p = np.round(churn_proba(pipe, X), CHOICE_DECIMALS)
    clear = (np.abs(p - threshold) > tolerance) & (np.abs(p - 0.5) > tolerance)

    chosen: list[tuple[int, str]] = []      # (pool index, how it was selected)
    taken: set[int] = set()
    below = np.where(clear & (p < threshold))[0]
    above = np.where(clear & (p > threshold))[0]
    # highest below / lowest above; ties broken by pool order (stable sort)
    for i in below[np.argsort(-p[below], kind="stable")][:NEAR_THRESHOLD]:
        chosen.append((int(i), "near threshold, below"))
        taken.add(int(i))
    for i in above[np.argsort(p[above], kind="stable")][:NEAR_THRESHOLD]:
        chosen.append((int(i), "near threshold, at or above"))
        taken.add(int(i))
    for label, test in bands(threshold):
        idx = [int(i) for i in np.where(clear & test(p))[0] if int(i) not in taken]
        for i in idx[:PER_BAND]:
            chosen.append((i, f"band: {label}"))
            taken.add(i)

    candidates = [(row_values(X.iloc[i]), how) for i, how in chosen]
    candidates.append((_edge(schema_, high=False), "fixed: every input at its minimum"))
    candidates.append((_edge(schema_, high=True), "fixed: every input at its maximum"))

    # Total Spend pair: first pool input (in pool order) whose output moves.
    pair = None
    for start in range(0, len(X), 2000):
        part = X.iloc[start:start + 2000]
        lo, hi = part.copy(), part.copy()
        lo[SPEND_COL], hi[SPEND_COL] = SPEND_PAIR
        plo, phi = churn_proba(pipe, lo), churn_proba(pipe, hi)
        ok = ((np.abs(plo - phi) > SPEND_PAIR_MIN_CHANGE)
              & (np.abs(plo - threshold) > tolerance) & (np.abs(phi - threshold) > tolerance)
              & (np.abs(plo - 0.5) > tolerance) & (np.abs(phi - 0.5) > tolerance))
        hits = np.where(ok)[0]
        if len(hits):
            base = row_values(part.iloc[int(hits[0])])
            pair = [dict(base, **{SPEND_COL: SPEND_PAIR[0]}),
                    dict(base, **{SPEND_COL: SPEND_PAIR[1]})]
            break
    if pair is None:
        raise ReferenceRefused(f"Model {exp.upper()}: no Total Spend 500.00/500.01 pair "
                               "changes the output.")
    candidates.append((pair[0], "fixed: Total Spend pair, 500.00"))
    candidates.append((pair[1], "fixed: Total Spend pair, 500.01"))

    # Check every input, then score them exactly as the app's check will.
    frames = []
    for values, how in candidates:
        try:
            frames.append(inputs.validate(values, exp, schema_))
        except inputs.InputError as err:
            raise ReferenceRefused(f"Model {exp.upper()}: a {how} input breaks the input "
                                   f"rules: {err}") from err
        if value_key(values) in real_rows:
            raise ReferenceRefused(f"Model {exp.upper()}: a {how} input equals a real row.")
    keys = [value_key(v) for v, _ in candidates]
    if len(set(keys)) != len(keys):
        raise ReferenceRefused(f"Model {exp.upper()}: two reference inputs are the same.")
    proba = churn_proba(pipe, pd.concat(frames, ignore_index=True))
    for (values, how), pr in zip(candidates, proba):
        if abs(pr - threshold) <= tolerance or abs(pr - 0.5) <= tolerance:
            raise ReferenceRefused(f"Model {exp.upper()}: the {how} input scores within "
                                   "the tolerance of a cut-off, so its class isn't stable.")

    key = exp.upper()
    rows = [{"id": f"H-{key}-{n:02d}", "selected_as": how,
             "band": band_of(pr, threshold), "values": values,
             "probability": float(pr), "class_at_0.5": int(pr >= 0.5),
             "class_at_threshold": int(pr >= threshold)}
            for n, ((values, how), pr) in enumerate(zip(candidates, proba), start=1)]
    by_band = {label: sum(r["band"] == label for r in rows) for label, _ in bands(threshold)}
    by_selection = {}
    for r in rows:
        group = r["selected_as"].split(":")[0].split(",")[0]
        by_selection[group] = by_selection.get(group, 0) + 1
    return {
        "hypothetical": True,
        "description": DESCRIPTION,
        "purpose": PURPOSE,
        "method": {
            "generator": "app/tools/reference_inputs.py",
            "seed": SEED, "pool_size": POOL_SIZE, "per_band": PER_BAND,
            "near_threshold_each_side": NEAR_THRESHOLD,
            "choice_rounding_decimals": CHOICE_DECIMALS,
            "excluded_within_tolerance_of": [0.5, threshold],
            "bands": [label for label, _ in bands(threshold)],
            "total_spend_pair": list(SPEND_PAIR),
            "raw_row_check": "no input equals a row of either raw file on all ten features",
        },
        "count": len(rows),
        "count_by_band": by_band,
        "count_by_selection": by_selection,
        "rows": rows,
    }

