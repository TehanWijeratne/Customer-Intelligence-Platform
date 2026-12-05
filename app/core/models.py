"""Check the two saved final models, then load them. Nothing is ever retrained.

No Streamlit import here. The expected state of each model is recorded once in
`app/model_manifest.json` (written by `app/tools/write_model_manifest.py`). The app only
reads that manifest; it never writes or refreshes it. If a model no longer matches it,
the model is turned off and the reason is shown. A changed fingerprint has to be
investigated and the manifest replaced by hand, with approval (decision D3).

The checks, in order. The first failure stops the rest, and a model is offered for
prediction only if every check passes:

1. manifest      the manifest exists, is readable and has an entry for the model
2. versions      installed scikit-learn equals the manifest's version (exact)
3. file          the model file exists and has the recorded size
4. fingerprint   SHA-256 of the file equals the manifest, *before* anything is unpickled
5. transformer   the custom step `churn.preprocessing.SpendPrecision` can be imported
6. load          the fingerprinted bytes are unpickled (the same bytes that were hashed)
7. pipeline      steps, Total Spend mode, model class, tuned settings, the ten input
                 features (no CustomerID), category levels and classes equal the manifest
8. threshold     the manifest threshold equals `reports/models/{exp}/metrics.json`
9. reference     the saved Stage 3 cases file has its recorded SHA-256 and case IDs
10. saved cases  every saved case is re-scored; each probability must match the saved
                 value within the recorded tolerance (1e-6), and the class at 0.5 and at
                 the threshold must match too

The saved cases are internal reference values. Results report only counts and the
largest difference, never a case's feature values or probabilities.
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
MANIFEST_VERSION = 1
FINAL_MODEL = "random_forest_tuned"
CUSTOM_TRANSFORMERS = ("churn.preprocessing.SpendPrecision",)
# Default tolerance for the saved-case check (architecture plan, section 6.3). The
# manifest records the value actually used.
PROBABILITY_TOLERANCE = 1e-6
CHECK_NAMES = ("manifest", "versions", "file", "fingerprint", "transformer", "load",
               "pipeline", "threshold", "reference", "saved cases")


class ModelUnavailable(Exception):
    """A model failed a check. The message says which check and why."""

    def __init__(self, exp: str, check: str, message: str):
        super().__init__(message)
        self.exp = exp
        self.check = check


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool | None          # None = not run, because an earlier check failed
    detail: str = ""
    warnings: tuple[str, ...] = ()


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
        return self.model is not None and all(c.ok for c in self.checks)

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


def reference_cases(exp: str) -> tuple[pd.DataFrame, str, str]:
    """The saved Stage 3 cases (internal reference values), their source and SHA-256."""
    art = paths.get("explain.local_cases")
    path = art.resolve(exp)
    loaded = artefacts.load_table("explain.local_cases", exp)
    return loaded.data, loaded.source, sha256_bytes(_read_bytes(path))


def case_frame(cases: pd.DataFrame) -> pd.DataFrame:
    """The ten features of the saved cases, typed like the research data."""
    from app.core.inputs import to_frame
    return pd.concat([to_frame({f: row[f] for f in FEATURES})
                      for _, row in cases.iterrows()], ignore_index=True)


def score_cases(pipe: Pipeline, cases: pd.DataFrame, threshold: float,
                tolerance: float) -> tuple[bool, str]:
    """Re-score the saved cases. Returns (all matched, summary without case values)."""
    proba = churn_proba(pipe, case_frame(cases))
    saved = cases["predicted_probability"].to_numpy(dtype=float)
    diff = np.abs(proba - saved)
    n = len(cases)
    prob_ok = int((diff <= tolerance).sum())
    cls05 = int(((proba >= 0.5).astype(int) == cases["predicted_at_0.5"].astype(int)).sum())
    clsthr = int(((proba >= threshold).astype(int)
                  == cases["predicted_at_threshold"].astype(int)).sum())
    ok = n > 0 and prob_ok == n and cls05 == n and clsthr == n
    summary = (f"{prob_ok} of {n} probabilities within {tolerance:g} of the saved values "
               f"(largest difference {diff.max():.1e}); class at 0.5 matches for {cls05} of "
               f"{n}, at the threshold for {clsthr} of {n}.")
    return ok, summary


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
    except (OSError, ValueError, KeyError, TypeError) as err:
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
        return failed(f"`{entry['file']}` was not found. It is created by "
                      f"`scripts/run_experiment_{exp}.py`; the app never retrains it.")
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

    # 9. reference cases file
    try:
        cases, src, cases_sha = reference_cases(exp)
    except artefacts.ArtefactError as err:
        return failed(f"The saved reference cases can't be read: {err}")
    ref = entry["reference_cases"]
    if src != ref["file"] or cases_sha != ref["sha256"]:
        return failed(f"`{src}` has changed since the manifest was written (SHA-256 "
                      "differs), so it can't serve as a reference.")
    if list(cases["case"]) != ref["case_ids"]:
        return failed(f"`{src}` doesn't hold the recorded case IDs.")
    passed(f"{len(cases)} saved cases, file unchanged.")

    # 10. re-score the saved cases
    try:
        ok, summary = score_cases(pipe, cases, thr.value, tolerance)
    except Exception as err:  # noqa: BLE001
        return failed(f"The saved cases could not be re-scored: {type(err).__name__}: {err}")
    if not ok:
        return failed("The model does not reproduce its saved results: " + summary)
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
