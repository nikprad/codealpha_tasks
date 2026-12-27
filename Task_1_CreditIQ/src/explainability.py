"""SHAP and source-feature explanation helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data_loader import BAD_RISK, MODEL_FEATURES
from src.logging_config import get_logger
from src.preprocessing import ENGINEERED_FEATURES

logger = get_logger(__name__)


def _aggregate_transformed_contributions(
    transformed_names: list[str],
    values: np.ndarray,
) -> pd.DataFrame:
    aggregated: dict[str, float] = {}
    for name, value in zip(transformed_names, values, strict=True):
        source_name = str(name).split("__", maxsplit=1)[-1]
        source_feature = next(
            (
                feature
                for feature in [*MODEL_FEATURES, *ENGINEERED_FEATURES]
                if source_name == feature or source_name.startswith(f"{feature}_")
            ),
            source_name,
        )
        aggregated[source_feature] = aggregated.get(source_feature, 0.0) + float(value)
    return pd.DataFrame(
        [
            {"feature": feature, "contribution": contribution}
            for feature, contribution in aggregated.items()
        ]
    ).sort_values("contribution", key=np.abs, ascending=False)


def calculate_prediction_contributions(
    model: Any, profile: pd.DataFrame
) -> tuple[pd.DataFrame | None, str]:
    """Calculate local SHAP contributions for supported tree and linear pipelines."""
    try:
        import shap
    except ImportError:
        return None, "SHAP is not installed in this environment."

    try:
        feature_engineering = model.named_steps["feature_engineering"]
        preprocessor = model.named_steps["preprocessor"]
        classifier = model.named_steps["classifier"]
        engineered_profile = feature_engineering.transform(profile)
        transformed = preprocessor.transform(engineered_profile)
        names = list(preprocessor.get_feature_names_out(engineered_profile.columns))

        if classifier.__class__.__name__ == "RandomForestClassifier":
            explainer = shap.TreeExplainer(classifier)
            raw = explainer.shap_values(transformed)
        elif classifier.__class__.__name__ == "LogisticRegression":
            explainer = shap.LinearExplainer(classifier, transformed)
            raw = explainer.shap_values(transformed)
        else:
            return None, "Local SHAP is not supported for the selected Decision Tree pipeline."

        classes = list(classifier.classes_)
        bad_index = classes.index(BAD_RISK)
        array = np.asarray(raw)
        if isinstance(raw, list):
            values = np.asarray(raw[bad_index])[0]
        elif array.ndim == 3 and array.shape[0] == len(classes):
            values = array[bad_index, 0, :]
        elif array.ndim == 3 and array.shape[-1] == len(classes):
            values = array[0, :, bad_index]
        elif array.ndim == 2:
            values = array[0]
            if bad_index == 0:
                values = -values
        elif array.ndim == 1:
            values = array
        else:
            return None, "SHAP returned an unsupported value shape."

        return (
            _aggregate_transformed_contributions(names, np.asarray(values).ravel()),
            "SHAP local contribution estimate",
        )
    except Exception as exc:
        logger.warning("SHAP explanation generation failed: %s", exc)
        return None, "SHAP explanation is unavailable for this prediction."
