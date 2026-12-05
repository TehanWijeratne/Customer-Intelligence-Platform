"""Phase 4, Stage 5: compare Experiment A and Experiment B from saved outputs.

Usage (from the project root, after Phases 2-4 have been run):
    .venv/Scripts/python.exe scripts/run_explainability_comparison.py

Reads reports/statistical_analysis/, reports/eda/tables/, reports/models/comparison/
and reports/explainability/experiment_a|b/. Writes reports/explainability/comparison/.
It loads no model and reads no raw data.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from churn import explainability_comparison as cx  # noqa: E402


def main() -> int:
    s = cx.run_comparison(ROOT / "reports")
    print("rank agreement:")
    for k, v in s["rank_agreement"].items():
        print(f"  {k}: {v:.3f}")
    print(f"wrote {len(s['files'])} files to reports/explainability/comparison/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
