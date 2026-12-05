"""Phase 3, Experiment A: model development on the training CSV only.

Usage (from the project root):
    .venv/Scripts/python.exe scripts/run_experiment_a.py

The file is split into a training portion (80%) and a holdout (20%) with a
fixed seed. All model choices are made with cross-validation on the training
portion; the holdout is scored once at the end. The testing CSV is not used
at all (Option C: the two files are separate experiments).

Outputs: reports/models/experiment_a/ (tables, figures, JSON) and the fitted
pipelines in models/experiment_a/ (not tracked by Git). The log is written
to reports/models/experiment_a/run.log.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from churn.experiment import ExperimentConfig, run_experiment, setup_logging  # noqa: E402


def main() -> int:
    cfg = ExperimentConfig(key="a", dataset="train")
    setup_logging(cfg.out_dir / "run.log")
    try:
        run_experiment(cfg)
    except FileNotFoundError as exc:
        print(f"Missing input: {exc}. See data/README.md for where the raw files go.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
