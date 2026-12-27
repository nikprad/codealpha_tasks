"""Train and evaluate the three educational German Credit classifiers."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data_loader import (
    DATASET_URL,
    DEFAULT_DATA_PATH,
    FEATURE_COLUMNS,
    MODEL_FEATURES,
    TARGET_COLUMN,
    load_dataset,
)
from src.evaluation import CLASS_LABELS
from src.model_training import MODEL_FILES, train_and_compare
from src.preprocessing import RANDOM_STATE, TEST_SIZE
from src.visualization import save_training_visualizations

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


def _write_evaluation_report(
    data: pd.DataFrame, results: dict[str, object], report_path: Path
) -> None:
    metrics = results["metrics"]
    rows = [
        "CodeAlpha Credit Scoring Model — evaluation report",
        "=" * 58,
        f"Dataset: UCI Statlog German Credit Data ({DATASET_URL})",
        f"Local file: {DEFAULT_DATA_PATH.relative_to(PROJECT_ROOT)}",
        f"Records: {len(data)}",
        f"Raw predictors: {len(FEATURE_COLUMNS)}",
        f"Model inputs: {len(MODEL_FEATURES)}",
        "Excluded from model inputs: personal_status_sex, foreign_worker.",
        f"Missing input values: {int(data[FEATURE_COLUMNS].isna().sum().sum())}",
        f"Target distribution: {data[TARGET_COLUMN].value_counts().to_dict()}",
        (
            f"Holdout: {TEST_SIZE:.0%}, stratified, random_state={RANDOM_STATE}; "
            "preprocessing is fitted within each training pipeline."
        ),
        "Positive class for precision, recall, F1, and ROC-AUC: Bad Credit Risk.",
        (
            "Best model is selected by mean 5-fold stratified training-set ROC-AUC; "
            "the holdout set is reserved for final evaluation."
        ),
        (
            "For each model, an OOF training-only probability threshold minimizes "
            "UCI cost (5 for bad predicted good; 1 for good predicted bad)."
        ),
        (
            "Standard metric columns use that selected threshold; *_at_0_50 "
            "columns report the same holdout metrics at threshold 0.50."
        ),
        "Confidence scores are not presented as calibrated probabilities.",
        "",
        "Holdout metrics (standard columns use the model's selected threshold):",
        metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"),
        "",
    ]
    for model_name, report in results["reports"].items():
        matrix = results["confusion_matrices"][model_name]
        matrix_0_50 = results["confusion_matrices_0_50"][model_name]
        rows.extend(
            [
                (
                    f"{model_name} — confusion matrix at selected threshold "
                    f"{results['thresholds'][model_name]:.6f} "
                    "(actual rows, predicted columns)"
                ),
                f"Class order: {CLASS_LABELS}",
                str(matrix),
                "",
                f"{model_name} — selected-threshold classification report",
                report,
                "",
                f"{model_name} — confusion matrix at threshold 0.50",
                f"Class order: {CLASS_LABELS}",
                str(matrix_0_50),
                "",
                f"{model_name} — classification report at threshold 0.50",
                results["reports_0_50"][model_name],
                "",
            ]
        )
    rows.extend(
        [
            "Dataset limitations",
            "---------------",
            (
                "This historical dataset represents German credit applicants and "
                "is not representative of present-day populations or lending."
            ),
            (
                "It includes sensitive/proxy attributes such as personal status/sex "
                "and foreign-worker status; model outputs may reproduce historical bias."
            ),
            (
                "The selected cost-minimizing thresholds are educational and are "
                "not operational lending decision thresholds."
            ),
            (
                "Results from a single small holdout are uncertain and should not "
                "be interpreted as production performance or a credit decision."
            ),
            "",
        ]
    )
    report_path.write_text("\n".join(rows), encoding="utf-8")


def run_training() -> dict[str, object]:
    """Create model files, predictions, reports, and visualizations."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    data = load_dataset()
    train_features, test_features, train_target, test_target = train_test_split(
        data[MODEL_FEATURES],
        data[TARGET_COLUMN],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=data[TARGET_COLUMN],
    )
    results = train_and_compare(
        train_features, test_features, train_target, test_target
    )

    for model_name, model in results["models"].items():
        joblib.dump(model, MODELS_DIR / MODEL_FILES[model_name])
    best_model_name = str(results["best_model_name"])
    joblib.dump(results["models"][best_model_name], MODELS_DIR / "best_model.pkl")

    dataset_hash = hashlib.sha256(DEFAULT_DATA_PATH.read_bytes()).hexdigest()
    best_metrics = results["metrics"].loc[
        results["metrics"]["model"] == best_model_name
    ].iloc[0]
    metadata = {
        "model_name": "CreditIQ Credit Risk Classifier",
        "model_version": f"1.0.0-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "best_model_name": best_model_name,
        "dataset": {
            "source": DATASET_URL,
            "records": len(data),
            "raw_predictors": len(FEATURE_COLUMNS),
            "predictors": len(MODEL_FEATURES),
            "model_features": MODEL_FEATURES,
            "excluded_model_features": ["personal_status_sex", "foreign_worker"],
            "sha256": dataset_hash,
        },
        "thresholds": results["thresholds"],
        "threshold_cost": {
            "bad_predicted_good": 5,
            "good_predicted_bad": 1,
            "selection": "minimum cost over out-of-fold training predictions",
        },
        "training": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "cross_validation": "5-fold stratified",
            "model_selection_metric": "mean training CV ROC-AUC",
        },
        "selected_model_holdout": {
            key: float(value)
            for key, value in best_metrics.items()
            if key not in {"model"}
        },
    }
    (MODELS_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    results["metrics"].to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    results["predictions"].to_csv(REPORTS_DIR / "test_predictions.csv", index=False)
    results["feature_importance"].to_csv(
        REPORTS_DIR / "feature_importance.csv", index=False
    )
    (REPORTS_DIR / "classification_reports.json").write_text(
        json.dumps(results["reports"], indent=2),
        encoding="utf-8",
    )
    _write_evaluation_report(data, results, REPORTS_DIR / "evaluation_report.txt")
    save_training_visualizations(data, results, REPORTS_DIR)

    print(f"Dataset saved at: {DEFAULT_DATA_PATH}")
    print(f"Best model (mean CV ROC-AUC): {best_model_name}")
    print(results["metrics"].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Models and reports saved under: {PROJECT_ROOT}")
    return results


if __name__ == "__main__":
    run_training()
