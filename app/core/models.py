"""Check the two saved final models, then load them. Nothing is ever retrained.

No Streamlit import here. The expected state of each model is recorded once in
`app/model_manifest.json` (written by `app/tools/write_model_manifest.py`). The app only
reads that manifest; it never writes or refreshes it. If a model no longer matches it,
the model is turned off and the reason is shown. A changed fingerprint has to be
investigated and the manifest replaced by hand, with approval (decision D3).

The checks, in order. The first failure stops the rest, and a model is offered for
prediction only if checks 1 to 10 pass:

1. manifest          the manifest exists, is readable and has an entry for the model
2. versions          installed scikit-learn equals the manifest's version (exact)
3. file              the model file exists and has the recorded size
4. fingerprint       SHA-256 of the file equals the manifest, *before* anything is unpickled
5. transformer       the custom step `churn.preprocessing.SpendPrecision` can be imported
6. load              the fingerprinted bytes are unpickled (the same bytes that were hashed)
7. pipeline          steps, Total Spend mode, model class, tuned settings, the ten input
                     features (no CustomerID), category levels and classes equal the manifest
8. threshold         the manifest threshold equals `reports/models/{exp}/metrics.json`
9. reference inputs  the manifest holds this model's hypothetical reference inputs, and
                     every one passes the app's own input rules for this experiment
10. reference scores every reference input is re-scored; each probability must match the
                     recorded full-precision value within the recorded tolerance (1e-6),
                     and the class at 0.5 and at the threshold must match too
11. internal cases   optional. Where the internal Stage 3 cases file exists (it is kept out
                     of the public repository), it must have its recorded SHA-256 and every
                     case must re-score within the tolerance; a failure turns the model off.
                     Where the file is absent, the check is reported as "not run", never
                     as passed.

The reference inputs are made-up values, not customer records (see
`app/tools/reference_inputs.py`). They are an integrity and reproducibility fixture: they
show that this copy of the model gives the same outputs as the original. They say nothing
about accuracy or about how a model would do on real customers.

The internal cases are never displayed. Results report only counts and the largest
difference, never a case's feature values or probabilities.
"""

from __future__ import annotations

import hashlib
import importlib
import io
import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline

from app.core import artefacts, facts, paths
from churn.data import CATEGORICAL_FEATURES, ID_COL
from churn.model_training import churn_proba
from churn.preprocessing import FEATURES

MANIFEST_PATH = paths.REPO_ROOT / "app" / "model_manifest.json"
MANIFEST_VERSION = 2
FINAL_MODEL = "random_forest_tuned"
CUSTOM_TRANSFORMERS = ("churn.preprocessing.SpendPrecision",)
# Default tolerance for the saved-case check (architecture plan, section 6.3). The
# manifest records the value actually used.
PROBABILITY_TOLERANCE = 1e-6
CHECK_NAMES = ("manifest", "versions", "file", "fingerprint", "transformer", "load",
               "pipeline", "threshold", "reference inputs", "reference scores",
               "internal cases")
# Checks that may be "not run" without turning a model off. Only the internal-case check,
# because its file is deliberately kept out of the public repository.
OPTIONAL_CHECKS = ("internal cases",)
INTERNAL_NOT_RUN = ("Not run: the internal Stage 3 cases are not in this copy. They are "
                    "kept out of the public repository on purpose; checks 1 to 10 decide.")


class ModelUnavailable(Exception):
    """A model failed a check. The message says which check and why."""

    def __init__(self, exp: str, check: str, message: str):
        super().__init__(message)
        self.exp = exp
        self.check = check


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool | None          # None = not run (an earlier check failed, or optional + absent)
    detail: str = ""
    warnings: tuple[str, ...] = ()
    optional: bool = False   # True only for an optional check that was not run


@dataclass
class VerifiedModel:
    """A model that passed every check. It belongs to one experiment only."""

    exp: str
    pipeline: Pipeline
    threshold: float
    threshold_source: str
    sha256: str
    file: str


@dataclass
class ModelStatus:
    exp: str
    checks: list[Check] = field(default_factory=list)
    model: VerifiedModel | None = None

    @property
    def ok(self) -> bool:
        return self.model is not None and all(
            c.ok or (c.ok is None and c.optional and c.name in OPTIONAL_CHECKS)
            for c in self.checks)

    @property
    def failure(self) -> Check | None:
        return next((c for c in self.checks if c.ok is False), None)


# --------------------------------------------------------------------------- helpers

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def model_relpath(exp: str) -> str:
    return f"models/{paths.EXPERIMENTS[exp]['dir']}/{FINAL_MODEL}.joblib"


def _read_bytes(path: Path) -> bytes:
    with open(path, "rb") as fh:          # read-only
        return fh.read()


def read_manifest(path: Path | None = None) -> dict:
    path = Path(path or MANIFEST_PATH)
    if not path.is_file():
        raise FileNotFoundError(
            f"The model manifest `{path.name}` was not found. It is written once by "
            "`app/tools/write_model_manifest.py`, after the models have been checked.")
    data = json.loads(_read_bytes(path).decode("utf-8"))
    if data.get("manifest_version") != MANIFEST_VERSION or "models" not in data:
        raise ValueError(f"`{path.name}` is not a version {MANIFEST_VERSION} model manifest.")
    return data


def _plain(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_plain(x) for x in v]
    return v


def describe_pipeline(pipe) -> dict:
    """What the manifest records about a loaded pipeline (and what is compared later)."""
    if not isinstance(pipe, Pipeline):
        raise TypeError(f"Expected a scikit-learn Pipeline, found {type(pipe).__name__}.")
    pre = pipe.named_steps.get("preprocess")
    model = pipe.named_steps.get("model")
    out = {"steps": [n for n, _ in pipe.steps]}
    if isinstance(pre, Pipeline):
        out["preprocess_steps"] = [n for n, _ in pre.steps]
        spend = pre.named_steps.get("spend_precision")
        out["spend_mode"] = getattr(spend, "mode", None)
        out["spend_step_class"] = f"{type(spend).__module__}.{type(spend).__name__}"
        cols = pre.named_steps.get("columns")
        cat = getattr(cols, "named_transformers_", {}).get("cat")
        onehot = cat.named_steps.get("onehot") if isinstance(cat, Pipeline) else None
        if onehot is not None and hasattr(onehot, "categories_"):
            out["categories"] = {f: [str(c) for c in cats]
                                 for f, cats in zip(CATEGORICAL_FEATURES, onehot.categories_)}
    out["model_class"] = f"{type(model).__module__}.{type(model).__name__}"
    params = model.get_params() if hasattr(model, "get_params") else {}
    out["model_params"] = {k: _plain(params[k]) for k in sorted(params)
                           if isinstance(params[k], (int, float, str, bool, type(None),
                                                     np.generic))}
    out["feature_names_in"] = [str(c) for c in getattr(pipe, "feature_names_in_", [])]
    out["classes"] = _plain(getattr(model, "classes_", []))
    out["n_estimators_fitted"] = len(getattr(model, "estimators_", []))
    return out


def _check_transformers() -> None:
    for dotted in CUSTOM_TRANSFORMERS:
        module, name = dotted.rsplit(".", 1)
        try:
            obj = getattr(importlib.import_module(module), name)
        except (ImportError, AttributeError) as err:
            raise RuntimeError(f"The custom preprocessing step `{dotted}` can't be imported "
                               f"({err}). The saved pipeline needs it to load.") from err
        if not isinstance(obj, type):
            raise RuntimeError(f"`{dotted}` is not a class.")


def _compare_pipeline(found: dict, expected: dict) -> list[str]:
    """Differences between a loaded pipeline and the manifest (empty list = same)."""
    diffs = []
    for key in ("steps", "preprocess_steps", "spend_mode", "spend_step_class", "model_class",
                "feature_names_in", "classes", "categories", "n_estimators_fitted"):
        if found.get(key) != expected.get(key):
            diffs.append(f"{key}: expected {expected.get(key)!r}, found {found.get(key)!r}")
    for k, v in expected.get("model_params", {}).items():
        if found.get("model_params", {}).get(k) != v:
            diffs.append(f"model setting {k}: expected {v!r}, "
                         f"found {found.get('model_params', {}).get(k)!r}")
    if found.get("feature_names_in") != list(FEATURES):
        diffs.append("the model's inputs are not the ten research features in order")
    if ID_COL in (found.get("feature_names_in") or []):
        diffs.append(f"{ID_COL} is a model input")
    return diffs


def internal_cases_path(exp: str) -> Path:
    """Where the internal Stage 3 cases would be (the file may be absent)."""
    return paths.get("explain.local_cases").resolve(exp)


def internal_cases(exp: str) -> tuple[pd.DataFrame, str, str]:
    """The saved Stage 3 cases (internal reference values), their source and SHA-256."""
    path = internal_cases_path(exp)
    loaded = artefacts.load_table("explain.local_cases", exp)
    return loaded.data, loaded.source, sha256_bytes(_read_bytes(path))


def case_frame(cases: pd.DataFrame) -> pd.DataFrame:
    """The ten features of the saved cases, typed like the research data."""
    from app.core.inputs import to_frame
    return pd.concat([to_frame({f: row[f] for f in FEATURES})
                      for _, row in cases.iterrows()], ignore_index=True)


def compare_scores(proba: np.ndarray, saved: np.ndarray, saved_05: np.ndarray,
                   saved_thr: np.ndarray, threshold: float, tolerance: float,
                   what: str) -> tuple[bool, str]:
    """Compare re-scored probabilities and classes with recorded ones. Returns
    (all matched, summary with counts and the largest difference only)."""
    diff = np.abs(np.asarray(proba, dtype=float) - np.asarray(saved, dtype=float))
    n = len(diff)
    prob_ok = int((diff <= tolerance).sum())
    cls05 = int(((proba >= 0.5).astype(int) == np.asarray(saved_05, dtype=int)).sum())
    clsthr = int(((proba >= threshold).astype(int) == np.asarray(saved_thr, dtype=int)).sum())
    ok = n > 0 and prob_ok == n and cls05 == n and clsthr == n
    largest = f"{diff.max():.1e}" if n else "n/a"
    summary = (f"{prob_ok} of {n} {what} within {tolerance:g} of the recorded values "
               f"(largest difference {largest}); class at 0.5 matches for {cls05} of {n}, "
               f"at the threshold for {clsthr} of {n}.")
    return ok, summary


def score_cases(pipe: Pipeline, cases: pd.DataFrame, threshold: float,
                tolerance: float) -> tuple[bool, str]:
    """Re-score the internal cases. Returns (all matched, summary without case values)."""
    proba = churn_proba(pipe, case_frame(cases))
    return compare_scores(proba, cases["predicted_probability"].to_numpy(dtype=float),
                          cases["predicted_at_0.5"].to_numpy(),
                          cases["predicted_at_threshold"].to_numpy(),
                          threshold, tolerance, "internal-case probabilities")


REFERENCE_ROW_KEYS = ("id", "selected_as", "band", "values", "probability", "class_at_0.5",
                      "class_at_threshold")


def reference_frame(ref: dict, exp: str) -> tuple[pd.DataFrame, list[dict]]:
    """The hypothetical reference inputs of one model as a typed frame, each one checked
    with the app's own input rules. Raises ValueError naming the problem."""
    from app.core import inputs
    if not isinstance(ref, dict) or ref.get("hypothetical") is not True:
        raise ValueError("the reference inputs are not marked as hypothetical")
    rows = ref.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("there are no reference inputs")
    if ref.get("count") != len(rows):
        raise ValueError(f"{len(rows)} reference inputs are listed but the count says "
                         f"{ref.get('count')}")
    schema_ = inputs.schema(exp)
    frames = []
    for row in rows:
        if not isinstance(row, dict) or any(k not in row for k in REFERENCE_ROW_KEYS):
            raise ValueError("a reference input is incomplete")
        try:
            frames.append(inputs.validate(row["values"], exp, schema_))
        except inputs.InputError as err:
            raise ValueError(f"reference input {row['id']} breaks the input rules: "
                             + "; ".join(p.message for p in err.problems)) from err
    return pd.concat(frames, ignore_index=True), rows


def score_reference(pipe: Pipeline, frame: pd.DataFrame, rows: list[dict],
                    threshold: float, tolerance: float) -> tuple[bool, str]:
    proba = churn_proba(pipe, frame)
    return compare_scores(proba, np.array([r["probability"] for r in rows], dtype=float),
                          np.array([r["class_at_0.5"] for r in rows]),
                          np.array([r["class_at_threshold"] for r in rows]),
                          threshold, tolerance, "reference probabilities")


# --------------------------------------------------------------------------- verification

def verify(exp: str, manifest_path: Path | None = None) -> ModelStatus:
    """Run every check for one experiment's final model. Never raises for a bad model:
    the returned status says which check failed and why."""
    if exp not in paths.EXPERIMENTS:
        raise ValueError(f"Unknown experiment {exp!r}; use 'a' or 'b'.")
    status = ModelStatus(exp)
    step = iter(CHECK_NAMES)

    def passed(detail: str, warnings: tuple[str, ...] = ()) -> None:
        status.checks.append(Check(next(step), True, detail, warnings))

    def failed(detail: str) -> ModelStatus:
        status.checks.append(Check(next(step), False, detail))
        status.checks.extend(Check(name, None, "Not run.") for name in step)
        return status

    # 1. manifest
    try:
        manifest = read_manifest(manifest_path)
        entry = manifest["models"][exp]
        tolerance = float(manifest["tolerance"]["probability"])
    except FileNotFoundError as err:            # read_manifest's own message, no path
        return failed(f"The model manifest can't be used: {err}")
    except OSError as err:          # the system's message would name the full path
        return failed(f"The model manifest `{Path(manifest_path or MANIFEST_PATH).name}` "
                      f"can't be read ({type(err).__name__}).")
    except (ValueError, KeyError, TypeError) as err:
        return failed(f"The model manifest can't be used: {err}")
    passed(f"Entry for Model {paths.EXPERIMENTS[exp]['key']} found.")

    # 2. versions
    expected_sk = manifest["environment"].get("scikit-learn")
    if sklearn.__version__ != expected_sk:
        return failed(f"scikit-learn {sklearn.__version__} is installed, but the model was "
                      f"saved and checked with {expected_sk}. Prediction stays off: models "
                      "saved with one version are not guaranteed to load or behave the same "
                      "in another.")
    warn = tuple(f"{lib} {mod.__version__} is installed; the manifest records "
                 f"{manifest['environment'][lib]}. The saved-case check below decides."
                 for lib, mod in (("numpy", np), ("pandas", pd), ("joblib", joblib))
                 if lib in manifest["environment"]
                 and mod.__version__ != manifest["environment"][lib])
    passed(f"scikit-learn {sklearn.__version__}, as recorded.", warn)

    # 3. file
    path = paths.project_root() / entry["file"]
    if entry["file"] != model_relpath(exp):
        return failed(f"The manifest points Model {exp.upper()} at `{entry['file']}`, not "
                      f"`{model_relpath(exp)}`.")
    if not path.is_file():
        return failed(f"`{entry['file']}` was not found. It is part of the repository, so "
                      "this copy is incomplete: get the file from the repository again. A "
                      "retrained model would have a different SHA-256 and would not be "
                      "accepted; the app never retrains it.")
    data = _read_bytes(path)
    if len(data) != entry["size_bytes"]:
        return failed(f"`{entry['file']}` is {len(data):,} bytes; the manifest records "
                      f"{entry['size_bytes']:,}. The file has changed.")
    passed(f"`{entry['file']}`, {len(data):,} bytes.")

    # 4. fingerprint (before unpickling)
    digest = sha256_bytes(data)
    if digest != entry["sha256"]:
        return failed(f"The SHA-256 of `{entry['file']}` doesn't match the manifest. The "
                      "file is not the one that was checked, so it is not loaded. This needs "
                      "investigating; the manifest is never updated automatically.")
    passed(f"SHA-256 {digest[:12]}… matches.")

    # 5. custom transformer
    try:
        _check_transformers()
    except RuntimeError as err:
        return failed(str(err))
    passed("`churn.preprocessing.SpendPrecision` is available.")

    # 6. load: unpickle exactly the bytes that were hashed
    try:
        pipe = joblib.load(io.BytesIO(data))
    except Exception as err:  # noqa: BLE001 - any unpickling failure turns the model off
        return failed(f"The file could not be loaded: {type(err).__name__}: {err}")
    passed("Loaded from the fingerprinted bytes. Nothing was refitted.")

    # 7. pipeline
    try:
        found = describe_pipeline(pipe)
    except Exception as err:  # noqa: BLE001
        return failed(f"The loaded object is not the expected pipeline: {err}")
    diffs = _compare_pipeline(found, entry["pipeline"])
    # The levels the input form accepts must be exactly the levels the encoder learned;
    # otherwise an accepted value could be silently encoded as "unknown" (all zeros).
    try:
        from app.core.inputs import schema
        levels = {f: sorted(schema(exp)[f].levels) for f in CATEGORICAL_FEATURES}
    except artefacts.ArtefactError as err:
        return failed(f"The input rules can't be read to compare with the model: {err}")
    if levels != {f: sorted(v) for f, v in found.get("categories", {}).items()}:
        diffs.append("the category levels in the file summary differ from those the model "
                     "learned")
    if diffs:
        return failed("The loaded pipeline differs from the manifest: " + "; ".join(diffs))
    passed(f"{found['model_class'].rsplit('.', 1)[1]} with "
           f"{found['n_estimators_fitted']} trees; Total Spend mode "
           f"'{found['spend_mode']}'; ten inputs, no {ID_COL}.")

    # 8. threshold
    try:
        thr = facts.threshold(exp)
    except artefacts.ArtefactError as err:
        return failed(f"The threshold can't be confirmed: {err}")
    if thr.value != entry["threshold"]:
        return failed(f"The manifest threshold {entry['threshold']} differs from "
                      f"{thr.value} in `{thr.source}`.")
    passed(f"{thr.value:g}, as in `{thr.source}`.")

    # 9. hypothetical reference inputs (public, in the manifest)
    try:
        frame, rows = reference_frame(entry.get("reference_inputs"), exp)
    except artefacts.ArtefactError as err:
        return failed(f"The input rules can't be read to check the reference inputs: {err}")
    except (ValueError, TypeError, KeyError) as err:
        return failed(f"The reference inputs in the manifest can't be used: {err}")
    passed(f"{len(rows)} hypothetical reference inputs (made up, not customer records), "
           "all inside the input rules.")

    # 10. re-score the reference inputs
    try:
        ok, summary = score_reference(pipe, frame, rows, thr.value, tolerance)
    except Exception as err:  # noqa: BLE001
        return failed(f"The reference inputs could not be scored: {type(err).__name__}: {err}")
    if not ok:
        return failed("The model does not reproduce its recorded reference outputs: "
                      + summary)
    passed(summary)

    # 11. internal cases (optional: only where the private file exists)
    internal = entry.get("internal_cases")
    if not isinstance(internal, dict) or "sha256" not in internal:
        return failed("The manifest has no record of the internal cases file.")
    if not internal_cases_path(exp).is_file():
        status.checks.append(Check(next(step), None, INTERNAL_NOT_RUN, optional=True))
    else:
        try:
            cases, src, cases_sha = internal_cases(exp)
        except artefacts.ArtefactError as err:
            return failed(f"The internal cases file exists but can't be read: {err}")
        if src != internal["file"] or cases_sha != internal["sha256"]:
            return failed(f"`{src}` has changed since the manifest was written (SHA-256 "
                          "differs), so it can't serve as a reference.")
        if len(cases) != internal.get("count"):
            return failed(f"`{src}` doesn't hold the recorded number of cases.")
        try:
            ok, summary = score_cases(pipe, cases, thr.value, tolerance)
        except Exception as err:  # noqa: BLE001
            return failed(f"The internal cases could not be re-scored: "
                          f"{type(err).__name__}: {err}")
        if not ok:
            return failed("The model does not reproduce its saved internal results: "
                          + summary)
        passed(summary)

    status.model = VerifiedModel(exp, pipe, thr.value, thr.source, digest, entry["file"])
    return status


def load_verified(exp: str, manifest_path: Path | None = None) -> VerifiedModel:
    """The verified model, or `ModelUnavailable` naming the failed check."""
    status = verify(exp, manifest_path)
    if not status.ok:
        bad = status.failure
        raise ModelUnavailable(exp, bad.name if bad else "unknown",
                               bad.detail if bad else "The model did not pass its checks.")
    return status.model
