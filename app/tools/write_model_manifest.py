"""Write `app/model_manifest.json`: the recorded state of the two final models.

Run once, by hand, from the repository root:

    .\\.venv\\Scripts\\python.exe -m app.tools.write_model_manifest

What it does:
- reads each final model file (never writes to models/ or reports/);
- records its size, SHA-256, pipeline structure, tuned settings, the threshold from
  `metrics.json`, the installed library versions and the saved Stage 3 cases used as
  reference values (file SHA-256 and case IDs, no values);
- re-scores the saved cases first and refuses to write anything if they don't match.

It never overwrites a manifest silently:
- if a manifest exists and everything still matches, it reports that and writes nothing;
- if anything differs, it lists the differences and stops with an error;
- replacing a manifest needs `--replace --reason "..."`. The reason and the previous
  fingerprints are kept in the new manifest's `history`. Use this only after the change
  has been investigated and approved.
"""

from __future__ import annotations

import argparse
import io
import json
import platform
import sys
from datetime import date
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
for _p in (_ROOT, _ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402

from app.core import artefacts, facts, models, paths  # noqa: E402

TOLERANCE_SOURCE = "docs/06_application_architecture.md, section 6.3"


class ManifestRefused(RuntimeError):
    pass


def build_entry(exp: str) -> dict:
    rel = models.model_relpath(exp)
    path = paths.project_root() / rel
    if not path.is_file():
        raise ManifestRefused(f"{rel} not found.")
    with open(path, "rb") as fh:
        data = fh.read()
    models._check_transformers()
    pipe = joblib.load(io.BytesIO(data))
    desc = models.describe_pipeline(pipe)

    selection = artefacts.load_json("models.selection", exp)
    tuned = selection.data["tuned_params"]
    if selection.data["chosen_model"] != models.FINAL_MODEL:
        raise ManifestRefused(f"{selection.source} chose {selection.data['chosen_model']}, "
                              f"not {models.FINAL_MODEL}.")
    for k, v in tuned.items():
        if desc["model_params"].get(k) != v:
            raise ManifestRefused(f"Model {exp.upper()}: {k} is {desc['model_params'].get(k)!r}"
                                  f" in the file but {v!r} in {selection.source}.")

    thr = facts.threshold(exp)
    cases, src, cases_sha = models.reference_cases(exp)
    ok, summary = models.score_cases(pipe, cases, thr.value, models.PROBABILITY_TOLERANCE)
    if not ok:
        raise ManifestRefused(f"Model {exp.upper()} does not reproduce its saved cases: "
                              f"{summary}")
    print(f"Model {exp.upper()}: {summary}")

    return {
        "file": rel,
        "size_bytes": len(data),
        "sha256": models.sha256_bytes(data),
        "final_model": models.FINAL_MODEL,
        "final_model_source": selection.source,
        "tuned_params": tuned,
        "threshold": thr.value,
        "threshold_source": thr.source,
        "pipeline": desc,
        "custom_transformers": list(models.CUSTOM_TRANSFORMERS),
        "reference_cases": {"file": src, "sha256": cases_sha,
                            "case_ids": [str(c) for c in cases["case"]],
                            "count": int(len(cases)),
                            "note": "Internal reference values; never displayed."},
    }


def build_manifest() -> dict:
    saved_with = {}
    for exp in paths.EXPERIMENTS:
        v = artefacts.load_json("models.config", exp).data["versions"]
        saved_with[exp] = {k: v[k] for k in ("python", "scikit-learn", "numpy", "pandas")
                           if k in v}
        if v.get("scikit-learn") != sklearn.__version__:
            raise ManifestRefused(
                f"Model {exp.upper()} was saved with scikit-learn {v.get('scikit-learn')}, "
                f"but {sklearn.__version__} is installed.")
    return {
        "manifest_version": models.MANIFEST_VERSION,
        "written": date.today().isoformat(),
        "purpose": "Expected state of the two final models. Read by app/core/models.py; "
                   "never updated by the app.",
        "environment": {"python": platform.python_version(),
                        "scikit-learn": sklearn.__version__, "numpy": np.__version__,
                        "pandas": pd.__version__, "joblib": joblib.__version__},
        "saved_with": saved_with,
        "tolerance": {"probability": models.PROBABILITY_TOLERANCE,
                      "source": TOLERANCE_SOURCE},
        "models": {exp: build_entry(exp) for exp in paths.EXPERIMENTS},
        "history": [],
    }


def _differences(old: dict, new: dict) -> list[str]:
    diffs = []
    for exp in paths.EXPERIMENTS:
        o, n = old.get("models", {}).get(exp, {}), new["models"][exp]
        for key in ("file", "size_bytes", "sha256", "threshold", "tuned_params", "pipeline",
                    "reference_cases"):
            if o.get(key) != n.get(key):
                diffs.append(f"Model {exp.upper()}: {key} differs")
    for key in ("environment", "tolerance"):
        if old.get(key) != new.get(key):
            diffs.append(f"{key} differs: {old.get(key)} -> {new.get(key)}")
    return diffs


def main(argv: list[str] | None = None, out: Path | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--replace", action="store_true",
                    help="replace an existing manifest that differs (needs --reason)")
    ap.add_argument("--reason", default="", help="why the change was approved")
    args = ap.parse_args(argv)
    out = Path(out or models.MANIFEST_PATH)

    try:
        new = build_manifest()
    except (ManifestRefused, artefacts.ArtefactError, OSError) as err:
        print(f"Refused: {err}", file=sys.stderr)
        return 1

    if out.exists():
        old = models.read_manifest(out)
        diffs = _differences(old, new)
        if not diffs:
            print(f"{out.name} already matches both models. Nothing written.")
            return 0
        print("The models no longer match the manifest:\n  " + "\n  ".join(diffs),
              file=sys.stderr)
        if not (args.replace and args.reason.strip()):
            print("Nothing written. Investigate the change first. To replace the manifest "
                  "after approval, run again with --replace --reason \"...\".", file=sys.stderr)
            return 2
        new["history"] = old.get("history", []) + [{
            "replaced": date.today().isoformat(), "reason": args.reason.strip(),
            "previous_sha256": {e: old["models"][e]["sha256"]
                                for e in old.get("models", {})},
            "differences": diffs}]

    out.write_text(json.dumps(new, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
