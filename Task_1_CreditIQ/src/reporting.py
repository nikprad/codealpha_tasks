"""Reusable model and prediction report exports."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import MODELS_DIR, REPORTS_DIR


def model_metadata() -> dict[str, Any]:
    path = MODELS_DIR / "model_metadata.json"
    if not path.exists():
        return {"best_model_name": "Not available"}
    return json.loads(path.read_text(encoding="utf-8"))


def prediction_report(
    profile: pd.DataFrame,
    prediction: str,
    probabilities: dict[str, float] | None,
    model_name: str,
    contributions: pd.DataFrame | None = None,
) -> tuple[bytes, str]:
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    metadata = {
        "timestamp_utc": timestamp,
        "model_name": model_name,
        "model_version": str(model_metadata().get("model_version", "unknown")),
        "predicted_risk": prediction,
        "probabilities": probabilities or {},
        "disclaimer": "Educational use only; not for real lending decisions.",
    }

    lines = [
        "CreditIQ Educational Prediction Report",
        "=" * 38,
        *(f"{key}: {value}" for key, value in metadata.items()),
        "",
        "Customer profile",
        "-" * 16,
        profile.transpose().to_string(header=False),
    ]
    if contributions is not None and not contributions.empty:
        lines.extend(
            [
                "",
                "Local contribution estimates",
                "-" * 28,
                contributions.to_string(index=False),
            ]
        )
    text = "\n".join(lines)

    csv_path = REPORTS_DIR / "prediction_history.csv"
    row = {
        "timestamp_utc": timestamp,
        "model_name": model_name,
        "model_version": str(model_metadata().get("model_version", "unknown")),
        "predicted_risk": prediction,
        **{
            feature: str(profile.iloc[0][feature])
            for feature in profile.columns
        },
        **(
            {f"probability_{name.lower().replace(' ', '_')}": value
             for name, value in probabilities.items()}
            if probabilities
            else {}
        ),
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    history = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()
    pd.concat([history, pd.DataFrame([row])], ignore_index=True).to_csv(
        csv_path, index=False
    )
    return text.encode("utf-8"), f"creditiq_prediction_{timestamp[:10]}.txt"
