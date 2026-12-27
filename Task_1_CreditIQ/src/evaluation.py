"""Evaluation helpers for the credit-risk classifiers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.data_loader import BAD_RISK, GOOD_RISK

CLASS_LABELS = [GOOD_RISK, BAD_RISK]


def bad_risk_roc_auc_scorer(
    estimator: Any, features: pd.DataFrame, target: pd.Series
) -> float:
    """Score the risk class explicitly so alphabetical labels cannot invert AUC."""
    model_classes = list(estimator.classes_)
    bad_risk_index = model_classes.index(BAD_RISK)
    bad_risk_scores = estimator.predict_proba(features)[:, bad_risk_index]
    binary_target = np.asarray(target) == BAD_RISK
    return float(roc_auc_score(binary_target, bad_risk_scores))


def evaluate_predictions(
    actual: np.ndarray, predicted: np.ndarray, bad_risk_scores: np.ndarray
) -> tuple[dict[str, float | int], np.ndarray, str]:
    """Calculate holdout metrics with 'Bad Credit Risk' treated as positive."""
    matrix = confusion_matrix(actual, predicted, labels=CLASS_LABELS)
    true_good, false_bad, false_good, true_bad = matrix.ravel()
    bad_risk_target = actual == BAD_RISK
    expected_cost = int(false_bad + (5 * false_good))
    metrics: dict[str, float | int] = {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(
            precision_score(actual, predicted, pos_label=BAD_RISK, zero_division=0)
        ),
        "recall": float(recall_score(actual, predicted, pos_label=BAD_RISK, zero_division=0)),
        "f1_score": float(f1_score(actual, predicted, pos_label=BAD_RISK, zero_division=0)),
        "roc_auc": float(roc_auc_score(bad_risk_target, bad_risk_scores)),
        "specificity": float(true_good / (true_good + false_bad)) if true_good + false_bad else 0.0,
        "expected_error_cost": expected_cost,
        "expected_cost_per_customer": float(expected_cost / len(actual)) if len(actual) else 0.0,
    }
    report = classification_report(
        actual,
        predicted,
        labels=CLASS_LABELS,
        target_names=CLASS_LABELS,
        zero_division=0,
        digits=4,
    )
    return metrics, matrix, report
