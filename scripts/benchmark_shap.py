"""Phase 4, stage 1: verify the saved Phase 3 models and time SHAP before the full run.

Usage (from the project root):
    .venv/Scripts/python.exe scripts/benchmark_shap.py

For each experiment separately it:
1. loads the Phase 3 final model and runs every check in
   `explainability.load_verified_experiment` (no retraining, ever);
2. explains 100 stratified holdout rows with path-dependent TreeSHAP, and with
   interventional TreeSHAP using 100 and 500 background rows from the
   experiment's own training portion, checking additivity on the probability
   scale each time;
3. times SHAP interaction values (path-dependent, 20 rows) and plain
   prediction, which set the cost of the later PDP and pair-rule stages.

Timings depend on the machine, so the output goes to
reports/explainability/benchmark/stage1_benchmark.json and is not meant to be
byte-reproducible. The checks and additivity errors are.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import shap  # noqa: E402
import sklearn  # noqa: E402

from churn import explainability as ex  # noqa: E402

OUT = ROOT / "reports" / "explainability" / "benchmark"
EXPERIMENTS = [("a", "train"), ("b", "test")]
N_ROWS, N_INTERACTION, N_PREDICT = 100, 20, 20_000


def timed(fn):
    t = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t


def bench(key: str, dataset: str) -> dict:
    cfg = ex.ExplainConfig(key, dataset)
    v, t_load = timed(lambda: ex.load_verified_experiment(cfg))
    print(f"\n{cfg.name}: {v.model_name} verified in {t_load:.1f}s "
          f"(holdout {v.checks['holdout_rows']:,} rows, FP/FN at 0.5 = "
          f"{v.checks['holdout_fp_fn_at_0.5']})")
    X, y = ex.stratified_sample(v.X_holdout, v.y_holdout, N_ROWS, cfg.seed)
    runs = {}
    for label, method, n_bg in [("path_dependent", "path_dependent", 0),
                                ("interventional_bg100", "interventional", 100),
                                ("interventional_bg500", "interventional", 500)]:
        bg = ex.stratified_sample(v.X_train, v.y_train, n_bg, cfg.seed)[0] if n_bg else None
        explainer, t_init = timed(lambda: ex.make_explainer(v.pipe, method, bg))
        res, t_explain = timed(lambda: ex.explain(v.pipe, explainer, X))
        used = ex.background_rows(explainer) if n_bg else 0
        if used != n_bg:
            raise ex.ModelArtefactError(f"asked for {n_bg} background rows, SHAP used {used}")
        runs[label] = {"background_rows": n_bg, "background_rows_used": used,
                       "init_s": t_init, "explain_s": t_explain,
                       "s_per_row": t_explain / N_ROWS, "base_value": res.base_value,
                       "max_additivity_error": res.max_additivity_error,
                       "est_s_2000_rows": 2000 * t_explain / N_ROWS,
                       "est_s_500_rows": 500 * t_explain / N_ROWS}
        print(f"  {label:<22} {t_explain:6.2f}s for {N_ROWS} rows "
              f"({1000 * t_explain / N_ROWS:6.1f} ms/row)  base {res.base_value:.4f}  "
              f"max additivity error {res.max_additivity_error:.1e}")
    # Same rows explained twice give identical values (reproducibility).
    e = ex.make_explainer(v.pipe)
    same = ex.explain(v.pipe, e, X).values.equals(ex.explain(v.pipe, e, X).values)

    Xt = ex.transform(v.pipe, X.iloc[:N_INTERACTION])
    _, t_int = timed(lambda: e.shap_interaction_values(Xt))
    Xp = ex.stratified_sample(v.X_train, v.y_train, N_PREDICT, cfg.seed)[0]
    _, t_pred = timed(lambda: v.pipe.predict_proba(Xp))
    print(f"  interaction values     {t_int:6.2f}s for {N_INTERACTION} rows "
          f"(est. {500 * t_int / N_INTERACTION / 60:.1f} min for 500)")
    print(f"  predict_proba          {t_pred:6.2f}s for {N_PREDICT:,} rows "
          f"(one 2,000-row x 50-point PDP grid = 100,000 predictions "
          f"~ {100_000 * t_pred / N_PREDICT:.1f}s)")
    return {"model": v.model_name, "checks": v.checks, "load_and_verify_s": t_load,
            "explained_rows": N_ROWS, "shap": runs, "repeat_identical": bool(same),
            "interaction_values": {"rows": N_INTERACTION, "s": t_int,
                                   "est_s_500_rows": 500 * t_int / N_INTERACTION},
            "predict_proba": {"rows": N_PREDICT, "s": t_pred,
                              "est_s_per_100k_predictions": 100_000 * t_pred / N_PREDICT}}


def main() -> int:
    try:
        results = {key: bench(key, ds) for key, ds in EXPERIMENTS}
    except (FileNotFoundError, ex.ModelArtefactError, ex.AdditivityError) as exc:
        print(f"Stopped: {exc}")
        return 1
    results["machine"] = {"python": platform.python_version(), "cpu_count": os.cpu_count(),
                          "platform": platform.platform(), "shap": shap.__version__,
                          "scikit-learn": sklearn.__version__, "numpy": np.__version__,
                          "note": "timings are machine-specific and vary between runs"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stage1_benchmark.json").write_text(
        json.dumps(results, indent=2, default=float) + "\n", encoding="utf-8")
    print(f"\nWritten to {(OUT / 'stage1_benchmark.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
