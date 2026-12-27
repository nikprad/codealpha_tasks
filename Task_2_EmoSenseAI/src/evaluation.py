"""Compute genuine test metrics and generate evaluation artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)

from src.config import (
    CLASSIFICATION_REPORT_PATH,
    EVALUATION_PATH,
    REPORTS_DIR,
)


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    emotion_names: list[str],
) -> tuple[dict, str]:
    labels = list(range(len(emotion_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=emotion_names,
        zero_division=0,
    )
    per_class = {
        emotion_names[index]: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1_score": float(f1[index]),
            "support": int(support[index]),
        }
        for index in range(len(emotion_names))
    }
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "held_out_test_samples": int(len(y_true)),
    }
    return metrics, report_text


def save_evaluation_artifacts(
    metrics: dict,
    report_text: str,
    emotion_names: list[str],
) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with EVALUATION_PATH.open("w", encoding="utf-8") as stream:
        json.dump(metrics, stream, indent=2)
    CLASSIFICATION_REPORT_PATH.write_text(report_text, encoding="utf-8")

    cm = np.asarray(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=emotion_names,
        yticklabels=emotion_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted emotion")
    ax.set_ylabel("Actual emotion")
    ax.set_title("Actor-independent held-out confusion matrix")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=180)
    plt.close(fig)


def save_training_curves(history: dict) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.get("accuracy", []), label="Training")
    axes[0].plot(history.get("val_accuracy", []), label="Validation")
    axes[0].set_title("Accuracy")
    axes[0].legend()
    axes[1].plot(history.get("loss", []), label="Training")
    axes[1].plot(history.get("val_loss", []), label="Validation")
    axes[1].set_title("Loss")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "training_curves.png", dpi=180)
    plt.close(fig)
