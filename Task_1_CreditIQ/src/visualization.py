"""Create reproducible EDA and model-evaluation report figures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve

from src.data_loader import BAD_RISK, GOOD_RISK, NUMERIC_FEATURES, TARGET_COLUMN

PALETTE = ["#315C8C", "#D97742", "#4D8B78"]


def save_training_visualizations(
    data: pd.DataFrame, results: dict[str, Any], reports_dir: Path
) -> None:
    """Save class balance, correlation, comparison, confusion, ROC, and importance plots."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    fig, axis = plt.subplots(figsize=(7, 4))
    sns.countplot(data=data, x=TARGET_COLUMN, order=[GOOD_RISK, BAD_RISK], ax=axis)
    axis.set(title="German Credit class distribution", xlabel="Credit risk", ylabel="Records")
    fig.tight_layout()
    fig.savefig(reports_dir / "class_distribution.png", dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        data[NUMERIC_FEATURES].corr(numeric_only=True),
        cmap="vlag",
        center=0,
        annot=True,
        fmt=".2f",
        square=True,
        ax=axis,
    )
    axis.set_title("Correlation among numerical predictors")
    fig.tight_layout()
    fig.savefig(reports_dir / "numeric_correlation.png", dpi=160)
    plt.close(fig)

    metrics = results["metrics"]
    metric_names = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    fig, axis = plt.subplots(figsize=(10, 5))
    metrics.set_index("model")[metric_names].plot(
        kind="bar", ax=axis, color=PALETTE[: len(metric_names)]
    )
    axis.set(title="Holdout model comparison", ylabel="Score", ylim=(0, 1))
    axis.set_xlabel("")
    axis.tick_params(axis="x", rotation=0)
    axis.legend(title="Metric", loc="lower right")
    fig.tight_layout()
    fig.savefig(reports_dir / "model_comparison.png", dpi=160)
    plt.close(fig)

    model_names = list(results["models"])
    fig, axes = plt.subplots(1, len(model_names), figsize=(15, 4.5))
    for axis, model_name in zip(axes, model_names, strict=True):
        ConfusionMatrixDisplay(
            results["confusion_matrices"][model_name],
            display_labels=["Good", "Bad"],
        ).plot(ax=axis, colorbar=False, cmap="Blues", values_format="d")
        axis.set_title(model_name)
        axis.set_xlabel("Predicted risk")
        axis.set_ylabel("Actual risk")
    fig.suptitle("Holdout confusion matrices")
    fig.tight_layout()
    fig.savefig(reports_dir / "confusion_matrices.png", dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 6))
    for index, model_name in enumerate(model_names):
        model_rows = results["predictions"].loc[
            results["predictions"]["model"] == model_name
        ]
        actual_bad = model_rows["actual"].eq(BAD_RISK)
        false_positive_rate, true_positive_rate, _ = roc_curve(
            actual_bad, model_rows["bad_risk_score"]
        )
        auc = metrics.loc[metrics["model"] == model_name, "roc_auc"].iloc[0]
        axis.plot(
            false_positive_rate,
            true_positive_rate,
            color=PALETTE[index % len(PALETTE)],
            label=f"{model_name} (AUC = {auc:.3f})",
        )
    axis.plot([0, 1], [0, 1], linestyle="--", color="#777777", label="Chance")
    axis.set(
        title="ROC curves for bad-credit-risk detection",
        xlabel="False positive rate",
        ylabel="True positive rate",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    axis.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(reports_dir / "roc_curves.png", dpi=160)
    plt.close(fig)

    importance = results["feature_importance"]
    fig, axes = plt.subplots(1, len(model_names), figsize=(15, 6))
    for axis, model_name in zip(axes, model_names, strict=True):
        selected = importance.loc[importance["model"] == model_name].nlargest(10, "importance")
        axis.barh(selected["feature"].iloc[::-1], selected["importance"].iloc[::-1])
        axis.set_title(model_name)
        axis.set_xlabel("Aggregated importance")
        axis.set_ylabel("")
    fig.suptitle("Top source-feature importances")
    fig.tight_layout()
    fig.savefig(reports_dir / "feature_importance.png", dpi=160)
    plt.close(fig)
