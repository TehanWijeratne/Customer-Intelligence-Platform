"""Phase 3: compare Experiment A and Experiment B from their saved outputs.

Usage (from the project root, after both experiment scripts have run):
    .venv/Scripts/python.exe scripts/run_model_comparison.py

Nothing is refitted and no model is scored on the other experiment's file.
Outputs go to reports/models/comparison/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from churn import model_comparison as mc  # noqa: E402
from churn.eda import save_figure, set_style  # noqa: E402

OUT = ROOT / "reports" / "models" / "comparison"


def save(df, name: str) -> None:
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "tables" / f"{name}.csv", index=False, float_format="%.6f",
              lineterminator="\n")


def main() -> int:
    try:
        a, b = mc.load_experiment("a"), mc.load_experiment("b")
    except FileNotFoundError as exc:
        print(exc)
        return 1
    set_style()
    figs = OUT / "figures"

    head = mc.headline_table([a, b])
    gaps = mc.overfitting_table([a, b])
    coef = mc.coefficient_table(a, b)
    perm_lr = mc.importance_table(a, b, "perm_lr")
    perm_final = mc.importance_table(a, b, "perm_final")
    for df, name in [(head, "headline_cv_and_holdout"), (gaps, "cv_train_validation_gaps"),
                     (coef, "lr_coefficients_a_vs_b"), (perm_lr, "permutation_importance_lr"),
                     (perm_final, "permutation_importance_final_models")]:
        save(df, name)

    summary = {
        "final_models": {"A": a["metrics"]["final_model"], "B": b["metrics"]["final_model"]},
        "spend_mode": {"A": a["metrics"]["spend_mode"], "B": b["metrics"]["spend_mode"]},
        "thresholds": {"A": a["metrics"]["threshold"], "B": b["metrics"]["threshold"]},
        "lr_sign_flips": coef.loc[coef["sign_flip"], "feature"].tolist(),
        "lr_near_zero_in_one_file": coef.loc[coef["change"] == "near zero in one file",
                                             "feature"].tolist(),
        "rank_agreement_lr": mc.rank_agreement(perm_lr),
        "rank_agreement_final": mc.rank_agreement(perm_final),
        "label_permutation": {"A": a["leakage"]["label_permutation"],
                              "B": b["leakage"]["label_permutation"]},
    }
    (OUT / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8")

    save_figure(mc.plot_headline(head), figs / "holdout_scores_a_vs_b.png")
    save_figure(mc.plot_coefficients(coef), figs / "lr_coefficients_a_vs_b.png")
    save_figure(mc.plot_importance_shares(
        perm_lr, "Permutation importance, logistic regression: A vs B\n(each on its own holdout)"),
        figs / "permutation_importance_lr_a_vs_b.png")
    save_figure(mc.plot_importance_shares(
        perm_final, f"Permutation importance, final models: A ({summary['final_models']['A']}) "
                    f"vs B ({summary['final_models']['B']})"),
        figs / "permutation_importance_final_a_vs_b.png")
    save_figure(mc.plot_gaps(gaps), figs / "cv_train_validation_gaps.png")
    print(f"Comparison written to {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
