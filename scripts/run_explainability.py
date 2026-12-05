"""Phase 4: explain the saved Phase 3 final models, one experiment at a time.

Usage (from the project root):
    .venv/Scripts/python.exe scripts/run_explainability.py            # both experiments
    .venv/Scripts/python.exe scripts/run_explainability.py --experiment a --stage feature

Stages (run in this order; --stage picks one, default runs both):
  global   Stage 2: global SHAP, bootstrap CIs, path-dependent vs interventional
  feature  Stage 3: SHAP dependence plots and single-row waterfall explanations
           (needs the Stage 2 output, which it recomputes and checks)
  interaction  Stage 4a: SHAP interaction values (needs Stage 2 and 3 output)
  pdp          Stage 4b: PDP and ICE curves (needs 4a for interaction partners)
  crossing     Stage 4c: threshold-crossing sensitivity (needs Stage 3 cases)
  stage4       4a, 4b and 4c in that order
Experiments A and B are run separately and write to
reports/explainability/experiment_a/ and experiment_b/.

The models are loaded and verified, never retrained. The script stops if a
saved model or its Phase 3 records are missing or don't match.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")  # SHAP's progress bar; doesn't affect results

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from churn import explainability as ex  # noqa: E402
from churn import explainability_effects as fx  # noqa: E402

EXPERIMENTS = {"a": "train", "b": "test"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=["a", "b", "both"], default="both")
    parser.add_argument("--stage", choices=["global", "feature", "interaction", "pdp", "crossing", "stage4", "all"], default="all")
    args = parser.parse_args()
    keys = ["a", "b"] if args.experiment == "both" else [args.experiment]
    for key in keys:
        cfg = ex.ExplainConfig(key, EXPERIMENTS[key])
        t = time.perf_counter()
        try:
            if args.stage in ("global", "all"):
                s = ex.run_global_shap(cfg)
                print(f"{cfg.name} global: {s['settings']['n_explain']} rows explained, "
                      f"ranking {s['ranking'][:3]}..., method rank correlation "
                      f"{s['method_agreement']['spearman_rank_correlation']:.3f}")
            if args.stage in ("feature", "all"):
                s = ex.run_feature_and_local(cfg)
                print(f"{cfg.name} feature/local: cases {s['case_counts']}")
            if args.stage in ("interaction", "stage4", "all"):
                s = fx.run_interactions(cfg)
                print(f"{cfg.name} interactions: {s['strength_counts']}, top "
                      f"{[p['pair'] for p in s['top_pairs'][:3]]}")
            if args.stage in ("pdp", "stage4", "all"):
                s = fx.run_pdp_ice(cfg)
                print(f"{cfg.name} PDP/ICE: {len(s['features'])} features, PDP conceals "
                      f"variation for {s['pdp_conceals_variation']}")
            if args.stage in ("crossing", "stage4", "all"):
                s = fx.run_threshold_crossing(cfg)
                print(f"{cfg.name} crossing: threshold {s['threshold']}, cases with no "
                      f"single-feature crossing {s['cases_no_single_feature_crosses']}")
        except (FileNotFoundError, ex.ModelArtefactError, ex.AdditivityError,
                RuntimeError) as exc:
            print(f"{cfg.name}: stopped: {exc}")
            return 1
        print(f"{cfg.name}: done ({time.perf_counter() - t:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
