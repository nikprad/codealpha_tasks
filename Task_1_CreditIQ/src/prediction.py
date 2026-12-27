"""Validated inference helpers for trained CreditIQ pipelines."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import math

import joblib
import pandas as pd

from src.data_loader import (
    BAD_RISK,
    CATEGORICAL_FEATURES,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
)

NUMERIC_RULES = {
    "duration_months": (1, 120),
    "credit_amount": (1, 100000),
    "installment_rate": (1, 4),
    "residence_since": (1, 4),
    "age_years": (18, 100),
    "existing_credits": (1, 10),
    "num_dependents": (1, 10),
}


def validate_prediction_input(
    values: dict[str, Any], dataset: pd.DataFrame
) -> pd.DataFrame:
    missing = [column for column in MODEL_FEATURES if column not in values]
    if missing:
        raise ValueError(f"Missing required fields: {', '.join(missing)}")

    for feature in NUMERIC_FEATURES:
        if feature not in NUMERIC_RULES:
            raise ValueError(f"No validation rule is configured for {feature}.")
        minimum, maximum = NUMERIC_RULES[feature]
        try:
            number = float(values[feature])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{feature} must be numeric.") from exc
        if not minimum <= number <= maximum:
            raise ValueError(
                f"{feature} must be between {minimum} and {maximum}."
            )
        if not float(number).is_integer():
            raise ValueError(f"{feature} must be a whole number.")

    for feature in CATEGORICAL_FEATURES:
        value = str(values[feature])
        allowed = set(dataset[feature].astype(str).unique())
        if value not in allowed:
            raise ValueError(
                f"Unsupported value '{value}' for {feature}. "
                "Choose a value shown by the UCI dataset."
            )

    record = {
        feature: (
            int(values[feature])
            if feature in NUMERIC_FEATURES
            else str(values[feature])
        )
        for feature in MODEL_FEATURES
    }
    return pd.DataFrame([record], columns=MODEL_FEATURES)


def predict_credit_risk(
    model_path: str | Path, profile: pd.DataFrame, *, threshold: float = 0.5
) -> tuple[str, dict[str, float] | None]:
    if not math.isfinite(threshold):
        raise ValueError("The decision threshold must be a finite number.")
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {path}. Run `python train.py` first."
        )

    model = joblib.load(path)
    prediction = str(model.predict(profile)[0])
    if prediction not in {"Good Credit Risk", BAD_RISK}:
        raise ValueError(f"The model returned an unknown risk label: {prediction}")

    probabilities: dict[str, float] | None = None
    if hasattr(model, "predict_proba"):
        classes = list(model.classes_)
        values = model.predict_proba(profile)[0]
        probabilities = {
            str(class_name): float(value)
            for class_name, value in zip(classes, values, strict=True)
        }
        if BAD_RISK in probabilities:
            prediction = (
                BAD_RISK
                if probabilities[BAD_RISK] >= threshold
                else next(label for label in classes if label != BAD_RISK)
            )
    return prediction, probabilities
