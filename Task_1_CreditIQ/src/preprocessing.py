"""Leakage-safe feature preprocessing and stratified data splitting."""

from __future__ import annotations

from typing import Any

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_loader import (
    CATEGORICAL_FEATURES,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)

RANDOM_STATE = 42
TEST_SIZE = 0.2
ENGINEERED_FEATURES = ["monthly_amount", "amount_per_age"]
MODEL_NUMERIC_FEATURES = [*NUMERIC_FEATURES, *ENGINEERED_FEATURES]


def add_engineered_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add monthly credit amount and credit amount per year of age."""
    engineered = data.copy()
    engineered["monthly_amount"] = (
        engineered["credit_amount"] / engineered["duration_months"].replace(0, np.nan)
    )
    engineered["amount_per_age"] = (
        engineered["credit_amount"] / engineered["age_years"].replace(0, np.nan)
    )
    return engineered


def engineered_feature_names(
    _transformer: Any, input_features: np.ndarray
) -> np.ndarray:
    """Return input and derived feature names for scikit-learn introspection."""
    return np.append(input_features, ENGINEERED_FEATURES)


def make_preprocessor(*, scale_numeric: bool) -> ColumnTransformer:
    """Build imputers/encoders that are fitted only within each model pipeline."""
    numeric_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median"))
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(steps=numeric_steps)
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, MODEL_NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def split_features_target(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a reproducible, stratified holdout before any preprocessing fit."""
    missing_columns = set([*MODEL_FEATURES, TARGET_COLUMN]) - set(data.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    features = data[MODEL_FEATURES]
    target = data[TARGET_COLUMN]
    return train_test_split(
        features,
        target,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=target,
    )
