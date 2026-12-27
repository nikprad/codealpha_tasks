"""Model laboratory."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app_pages.ui import page_header
from src.config import HISTORY_PATH, METADATA_PATH, MODEL_PATH
from src.utils import read_json

page_header("Model Laboratory", "Review the CNN configuration and real training status.")

metadata = read_json(METADATA_PATH)
model_exists = MODEL_PATH.is_file()
history_exists = HISTORY_PATH.is_file()

if model_exists:
    st.success("A trained emotion CNN is present.")
else:
    st.warning(
        "No trained model is present. Run python train.py after preparing the dataset."
    )

left, right = st.columns(2)
with left:
    with st.container(border=True):
        st.subheader("Architecture")
        st.write(
            "Conv2D -> Batch Normalization -> ReLU -> Max Pooling -> "
            "Dropout -> Conv2D blocks -> Global Average Pooling -> Dense -> Softmax"
        )
        st.write("Input: MFCC plus delta and delta-delta channels")
        st.write("Output: Eight emotion classes")
        if metadata:
            st.write(f"Input shape: {metadata.get('input_shape')}")
with right:
    with st.container(border=True):
        st.subheader("Training configuration")
        training = metadata.get("training", {}) if metadata else {}
        st.write(f"Optimizer: {training.get('optimizer', 'Adam') if training else 'Adam'}")
        st.write(f"Batch size: {training.get('batch_size', 'Not trained')}")
        st.write(f"Requested epochs: {training.get('epochs_requested', 'Not trained')}")
        st.write(f"Completed epochs: {training.get('epochs_completed', 'Not trained')}")
        st.write("Loss: Sparse categorical cross-entropy")

with st.container(border=True):
    st.subheader("Training history")
    if history_exists:
        history = pd.read_csv(HISTORY_PATH)
        st.line_chart(
            history,
            x=None,
            y=["accuracy", "val_accuracy"] if "val_accuracy" in history else ["accuracy"],
            alt="Training and validation accuracy over completed epochs",
        )
        st.line_chart(
            history,
            x=None,
            y=["loss", "val_loss"] if "val_loss" in history else ["loss"],
            alt="Training and validation loss over completed epochs",
        )
        st.dataframe(history, hide_index=True, alt="Training history for each completed epoch")
    else:
        st.info(
            "Training history is unavailable because no successful training run "
            "has created reports/training_history.csv.",
            title="No training history",
        )
