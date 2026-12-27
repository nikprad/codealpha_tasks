"""Model definitions, cross-validation, fitting, and feature importance."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier

from src.data_loader import (
    BAD_RISK,
    MODEL_FEATURES,
)
from src.evaluation import bad_risk_roc_auc_scorer, evaluate_predictions
from src.preprocessing import (
    ENGINEERED_FEATURES,
    RANDOM_STATE,
    add_engineered_features,
    engineered_feature_names,
    make_preprocessor,
)

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree": "decision_tree.pkl",
    "Random Forest": "random_forest.pkl",
}


def build_model_pipelines() -> dict[str, Pipeline]:
    """Create the requested estimators with preprocessing inside each pipeline."""
    specifications: dict[str, tuple[Any, bool]] = {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            True,
        ),
        "Decision Tree": (
            DecisionTreeClassifier(
                max_depth=6,
                min_samples_leaf=8,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            False,
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=3,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
            False,
        ),
    }
    return {
        name: Pipeline(
            steps=[
                (
                    "feature_engineering",
                    FunctionTransformer(
                        add_engineered_features,
                        validate=False,
                        feature_names_out=engineered_feature_names,
                    ),
                ),
                ("preprocessor", make_preprocessor(scale_numeric=scale_numeric)),
                ("classifier", estimator),
            ]
        )
        for name, (estimator, scale_numeric) in specifications.items()
    }


def _source_feature_name(transformed_name: str) -> str:
    raw_name = transformed_name.split("__", maxsplit=1)[-1]
    for feature in [*MODEL_FEATURES, *ENGINEERED_FEATURES]:
        if raw_name == feature or raw_name.startswith(f"{feature}_"):
            return feature
    return raw_name


def calculate_feature_importance(
    model_name: str, pipeline: Pipeline
) -> pd.DataFrame:
    """Aggregate transformed-feature weights/importances back to source fields."""
    classifier = pipeline.named_steps["classifier"]
    engineered_names = pipeline.named_steps[
        "feature_engineering"
    ].get_feature_names_out(MODEL_FEATURES)
    transformed_names = pipeline.named_steps["preprocessor"].get_feature_names_out(
        engineered_names
    )
    if hasattr(classifier, "feature_importances_"):
        values = np.asarray(classifier.feature_importances_, dtype=float)
        method = "Impurity-based importance"
    elif hasattr(classifier, "coef_"):
        values = np.abs(np.asarray(classifier.coef_, dtype=float)).mean(axis=0)
        method = "Absolute logistic coefficient"
    else:
        return pd.DataFrame(columns=["model", "feature", "importance", "method"])

    aggregated: dict[str, float] = {}
    for transformed_name, value in zip(transformed_names, values, strict=True):
        feature = _source_feature_name(str(transformed_name))
        aggregated[feature] = aggregated.get(feature, 0.0) + float(value)
    return pd.DataFrame(
        [
            {"model": model_name, "feature": feature, "importance": importance, "method": method}
            for feature, importance in sorted(
                aggregated.items(), key=lambda item: item[1], reverse=True
            )
        ]
    )


def train_and_compare(
    train_features: pd.DataFrame,
    test_features: pd.DataFrame,
    train_target: pd.Series,
    test_target: pd.Series,
) -> dict[str, Any]:
    """Cross-validate then fit each complete pipeline and evaluate one holdout."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    metrics_rows: list[dict[str, Any]] = []
    predictions: list[pd.DataFrame] = []
    reports: dict[str, str] = {}
    reports_0_50: dict[str, str] = {}
    confusion_matrices: dict[str, np.ndarray] = {}
    confusion_matrices_0_50: dict[str, np.ndarray] = {}
    feature_importance: list[pd.DataFrame] = []
    fitted_models: dict[str, Pipeline] = {}
    thresholds: dict[str, float] = {}

    for model_name, pipeline in build_model_pipelines().items():
        cv_results = cross_validate(
            pipeline,
            train_features,
            train_target,
            cv=cv,
            scoring=bad_risk_roc_auc_scorer,
            n_jobs=1,
            error_score="raise",
            return_estimator=True,
            return_indices=True,
        )
        bad_risk_scores_oof = np.empty(len(train_target), dtype=float)
        for fold_model, validation_indices in zip(
            cv_results["estimator"], cv_results["indices"]["test"], strict=True
        ):
            fold_classes = list(fold_model.classes_)
            bad_risk_scores_oof[validation_indices] = fold_model.predict_proba(
                train_features.iloc[validation_indices]
            )[:, fold_classes.index(BAD_RISK)]
        threshold = select_cost_threshold(
            train_target.to_numpy(), bad_risk_scores_oof
        )
        thresholds[model_name] = threshold

        pipeline.fit(train_features, train_target)
        classes = list(pipeline.classes_)
        bad_risk_scores = pipeline.predict_proba(test_features)[:, classes.index(BAD_RISK)]
        predicted_0_50 = np.where(
            bad_risk_scores >= 0.5,
            BAD_RISK,
            next(label for label in classes if label != BAD_RISK),
        )
        predicted = np.where(
            bad_risk_scores >= threshold,
            BAD_RISK,
            next(label for label in classes if label != BAD_RISK),
        )
        metrics, matrix, report = evaluate_predictions(
            test_target.to_numpy(),
            np.asarray(predicted),
            np.asarray(bad_risk_scores),
        )
        metrics_0_50, matrix_0_50, report_0_50 = evaluate_predictions(
            test_target.to_numpy(),
            np.asarray(predicted_0_50),
            np.asarray(bad_risk_scores),
        )
        metrics_rows.append(
            {
                "model": model_name,
                **metrics,
                "threshold": threshold,
                **{
                    f"{metric}_at_0_50": value
                    for metric, value in metrics_0_50.items()
                },
                "cv_roc_auc_mean": float(cv_results["test_score"].mean()),
                "cv_roc_auc_std": float(cv_results["test_score"].std(ddof=1)),
            }
        )
        predictions.append(
            pd.DataFrame(
                {
                    "model": model_name,
                    "actual": test_target.to_numpy(),
                    "predicted": predicted,
                    "predicted_0_50": predicted_0_50,
                    "bad_risk_score": bad_risk_scores,
                }
            )
        )
        reports[model_name] = report
        reports_0_50[model_name] = report_0_50
        confusion_matrices[model_name] = matrix
        confusion_matrices_0_50[model_name] = matrix_0_50
        feature_importance.append(calculate_feature_importance(model_name, pipeline))
        fitted_models[model_name] = pipeline

    metrics_frame = pd.DataFrame(metrics_rows).sort_values(
        "cv_roc_auc_mean", ascending=False, ignore_index=True
    )
    best_model_name = str(metrics_frame.iloc[0]["model"])
    return {
        "metrics": metrics_frame,
        "predictions": pd.concat(predictions, ignore_index=True),
        "reports": reports,
        "reports_0_50": reports_0_50,
        "confusion_matrices": confusion_matrices,
        "confusion_matrices_0_50": confusion_matrices_0_50,
        "feature_importance": pd.concat(feature_importance, ignore_index=True),
        "models": fitted_models,
        "best_model_name": best_model_name,
        "thresholds": thresholds,
    }


def select_cost_threshold(actual: np.ndarray, bad_risk_scores: np.ndarray) -> float:
    """Choose the OOF probability cutoff with the lowest UCI error cost."""
    unique_scores = np.unique(np.asarray(bad_risk_scores, dtype=float))
    candidates = np.unique(
        np.append(unique_scores, np.nextafter(unique_scores[-1], np.inf))
    )
    actual_bad = np.asarray(actual) == BAD_RISK
    ranked_candidates = []
    for threshold in candidates:
        predicted_bad = bad_risk_scores >= threshold
        false_negatives = int(np.sum(actual_bad & ~predicted_bad))
        false_positives = int(np.sum(~actual_bad & predicted_bad))
        cost = 5 * false_negatives + false_positives
        ranked_candidates.append((cost, abs(float(threshold) - 0.5), threshold))
    return float(min(ranked_candidates)[2])
