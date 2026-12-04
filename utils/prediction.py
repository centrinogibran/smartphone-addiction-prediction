"""Inference helpers shared by the Streamlit app and the verification script."""

from __future__ import annotations

import numpy as np
import pandas as pd

from utils.config import (
    FEATURE_COLUMNS,
    FEATURE_LABELS,
    LABEL_NAMES,
    POSITIVE_LABEL,
    RISK_BANDS,
)


def positive_probability(model, X: pd.DataFrame) -> np.ndarray:
    """Return P(addicted=1) for any fitted classifier."""
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X))[:, 1]
    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(X)).ravel()
        return 1.0 / (1.0 + np.exp(-scores))
    raise AttributeError("The fitted model does not expose probability estimates.")


def predict_one(model, user_input: dict) -> dict:
    """Predict one observation and return a compact, UI-friendly result."""
    row = pd.DataFrame([user_input])[FEATURE_COLUMNS]
    probability = float(positive_probability(model, row)[0])
    label = int(probability >= 0.5)
    band_name, band_text = risk_band(probability)
    return {
        "probability": probability,
        "label": label,
        "label_name": LABEL_NAMES[label],
        "risk_band": band_name,
        "risk_text": band_text,
        "input_frame": row,
    }


def risk_band(probability: float) -> tuple[str, str]:
    """Map a probability to a human-readable risk band."""
    for lower, upper, name, text in RISK_BANDS:
        if lower <= probability < upper:
            return name, text
    return RISK_BANDS[-1][2], RISK_BANDS[-1][3]


def local_sensitivity(
    model,
    user_input: dict,
    reference_values: dict,
) -> pd.DataFrame:
    """Model-based local sensitivity for one prediction.

    For each feature we replace the user's value with the training-set typical
    value (median for numeric, mode for categorical) and measure how much the
    predicted addiction probability changes. A positive delta means the user's
    value pushes the estimate above the typical profile; a negative delta means
    it pushes the estimate below it. This is a sensitivity analysis, not a
    causal explanation.
    """
    row = pd.DataFrame([user_input])[FEATURE_COLUMNS]
    base_probability = float(positive_probability(model, row)[0])

    records = []
    for feature in FEATURE_COLUMNS:
        modified = row.copy()
        modified.at[0, feature] = reference_values[feature]
        probability = float(positive_probability(model, modified)[0])
        delta = base_probability - probability
        records.append(
            {
                "feature": feature,
                "label": FEATURE_LABELS.get(feature, feature),
                "user_value": row.at[0, feature],
                "typical_value": reference_values[feature],
                "probability_with_typical": probability,
                "delta": delta,
                "abs_delta": abs(delta),
                "direction": "Increases risk" if delta > 0 else ("Decreases risk" if delta < 0 else "Neutral"),
            }
        )

    return pd.DataFrame(records).sort_values("abs_delta", ascending=False).reset_index(drop=True)


def top_sensitivity_factors(sensitivity: pd.DataFrame, threshold: float = 0.01) -> pd.DataFrame:
    """Keep factors whose local effect is large enough to be worth showing."""
    factors = sensitivity[sensitivity["abs_delta"] >= threshold].copy()
    if factors.empty:
        factors = sensitivity.head(3).copy()
    return factors.head(6)


def explanation_sentence(result: dict) -> str:
    """Short plain-language summary of the prediction."""
    probability = result["probability"]
    label = result["label_name"]
    if result["label"] == POSITIVE_LABEL:
        return (
            f"The model classifies this profile as {label.lower()} with a "
            f"{probability:.1%} estimated probability. The pattern is driven mainly "
            "by the usage factors shown below."
        )
    return (
        f"The model classifies this profile as {label.lower()} with a "
        f"{probability:.1%} estimated probability of addiction. The usage pattern "
        "is closer to the non-addicted group in the training data."
    )
