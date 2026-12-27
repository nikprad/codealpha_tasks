"""Model performance reports."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from app_pages.ui import page_header
from src.config import (
    CLASSIFICATION_REPORT_PATH,
    EVALUATION_PATH,
    REPORTS_DIR,
)
from src.utils import read_json

page_header("Model Performance", "Actor-independent held-out test results.")

evaluation = read_json(EVALUATION_PATH)
if not evaluation:
    st.warning(
        "No genuine evaluation report is available. Run python train.py to "
        "generate reports/model_evaluation.json.",
    )
else:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Test accuracy", f"{evaluation['accuracy']:.1%}", border=True)
    col2.metric("Macro precision", f"{evaluation['macro_precision']:.1%}", border=True)
    col3.metric("Macro recall", f"{evaluation['macro_recall']:.1%}", border=True)
    col4.metric("Weighted F1", f"{evaluation['weighted_f1']:.1%}", border=True)

    with st.container(border=True):
        st.subheader("Per-emotion performance")
        rows = [
            {
                "Emotion": emotion.title(),
                "Precision": values["precision"],
                "Recall": values["recall"],
                "F1 score": values["f1_score"],
                "Support": values["support"],
            }
            for emotion, values in evaluation["per_class"].items()
        ]
        per_class = pd.DataFrame(rows)
        st.dataframe(
            per_class,
            hide_index=True,
            alt="Held-out test precision, recall, F1 score, and support by emotion",
        )

    confusion_path = REPORTS_DIR / "confusion_matrix.png"
    if confusion_path.is_file():
        st.image(
            str(confusion_path),
            alt="Confusion matrix calculated from held-out RAVDESS test predictions",
        )

    if CLASSIFICATION_REPORT_PATH.is_file():
        with st.container(border=True):
            st.subheader("Classification report")
            st.code(
                CLASSIFICATION_REPORT_PATH.read_text(encoding="utf-8"),
                language="text",
            )

with st.container(border=True):
    st.subheader("Model limitations")
    st.write(
        "RAVDESS contains controlled acted emotions. Results may not generalize "
        "to spontaneous or natural conversations, and the model cannot infer a "
        "person's psychological state or provide a clinical diagnosis."
    )
