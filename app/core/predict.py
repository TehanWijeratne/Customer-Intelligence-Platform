"""One prediction from one verified model, for values a visitor entered.

No Streamlit import here. Each call uses exactly one experiment's verified model and that
experiment's own input rules and threshold. A and B are never scored together, never
averaged and never ranked: they are separate models of two different files, and the
research can't say which one is right for a given input (decision D6).

What a prediction is and isn't (shown with every result in the Laboratory):
- the probability is the model's output for the values entered, not a calibrated,
  real-world churn risk for any customer;
- the class uses the threshold chosen in Phase 3, which maximised F1 on out-of-fold
  predictions of that experiment's training portion. It was not set from the costs of
  real retention decisions;
- the models were trained on a synthetic-looking Kaggle file and are not validated for
  decisions about real customers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from app.core import inputs, paths
from app.core.models import VerifiedModel
from churn.model_training import churn_proba

NOTICE = ("Experimental demonstration. This is what a model trained on a synthetic-looking "
          "Kaggle file outputs for values you entered. It is not a validated churn-risk "
          "assessment and must not be used for decisions about real customers.")
PROBABILITY_NOTE = ("Model output for the values entered. It is not a calibrated, "
                    "real-world churn risk for any customer.")
THRESHOLD_NOTE = ("Model {key}'s threshold ({threshold:g}) was chosen in Phase 3 as the "
                  "value that maximised F1 on out-of-fold predictions for the 80% of the "
                  "{source} used to develop the model. It was not set from the costs of "
                  "real retention decisions. Source: {threshold_source}.")
SEPARATION_NOTE = ("Each model describes its own file. Results from Model A and Model B are "
                   "not compared, and neither is treated as more reliable.")

CLASS_LABELS = {1: "churn", 0: "no churn"}


class PredictionError(RuntimeError):
    """The model gave an output that can't be a probability; nothing is shown."""


@dataclass(frozen=True)
class Prediction:
    exp: str
    probability: float          # model output for the class "churn"
    threshold: float            # this experiment's own Phase 3 threshold
    predicted_class: int        # 1 if probability >= threshold, as in Phase 3
    class_at_0_5: int           # the same rule at 0.5, for reference
    threshold_source: str
    model_file: str
    model_sha256: str

    @property
    def label(self) -> str:
        return CLASS_LABELS[self.predicted_class]

    def notes(self) -> list[str]:
        e = paths.EXPERIMENTS[self.exp]
        return [NOTICE, PROBABILITY_NOTE,
                THRESHOLD_NOTE.format(key=e["key"], threshold=self.threshold,
                                      source=e["source"],
                                      threshold_source=self.threshold_source),
                SEPARATION_NOTE]


def apply_threshold(probability: float, threshold: float) -> int:
    """Phase 3 rule: churn when the probability is at or above the threshold."""
    return int(probability >= threshold)


def predict(model: VerifiedModel, values: dict, exp: str,
            schema: inputs.Schema | None = None) -> Prediction:
    """Validate `values` with experiment `exp`'s rules and score them with its model.

    `exp` must name the model's own experiment: a Model A input is never sent to
    Model B or the other way round. Raises `inputs.InputError` for bad values.
    """
    if not isinstance(model, VerifiedModel):
        raise TypeError("predict needs a VerifiedModel from models.load_verified().")
    if exp not in paths.EXPERIMENTS:
        raise ValueError(f"Unknown experiment {exp!r}; use 'a' or 'b'.")
    if model.exp != exp:
        raise ValueError(f"This is Model {model.exp.upper()}; it can't score inputs for "
                         f"experiment {exp.upper()}. The experiments are kept separate.")
    X = inputs.validate(values, exp, schema)
    p = float(churn_proba(model.pipeline, X)[0])
    if not (math.isfinite(p) and 0.0 <= p <= 1.0):
        raise PredictionError(f"Model {exp.upper()} returned {p!r}, which is not a "
                              "probability. Nothing is shown.")
    return Prediction(exp, p, model.threshold, apply_threshold(p, model.threshold),
                      apply_threshold(p, 0.5), model.threshold_source, model.file,
                      model.sha256)
