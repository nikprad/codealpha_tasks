"""Executive dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app_pages.ui import page_header
from src.config import ACTOR_SPLIT_PATH, EVALUATION_PATH, REPORTS_DIR
from src.data_loader import scan_ravdess_dataset
from src.utils import read_json

page_header(
    "Speech Emotion Intelligence",
    "Analyze vocal patterns and understand expressed emotions through AI.",
)

scan = scan_ravdess_dataset()
evaluation = read_json(EVALUATION_PATH)
actors = sorted({record.actor_id for record in scan.records})
emotion_counts = pd.Series(
    [record.emotion for record in scan.records],
    name="emotion",
).value_counts() if scan.records else pd.Series(dtype="int64")
model_ready = bool(evaluation)

with st.container(horizontal=True):
    st.metric("Audio samples", f"{len(scan.records):,}", border=True)
    st.metric(
        "Emotion categories",
        str(len(emotion_counts)) if scan.records else "8",
        border=True,
    )
    st.metric("Actors", str(len(actors)), border=True)
    st.metric(
        "Model test accuracy",
        f"{evaluation.get('accuracy', 0):.1%}" if model_ready else "Not trained",
        border=True,
    )

left, right = st.columns(2)
with left:
    with st.container(border=True):
        st.subheader("Emotion distribution")
        if not emotion_counts.empty:
            chart_data = emotion_counts.rename_axis("Emotion").reset_index(name="Samples")
            st.bar_chart(
                chart_data,
                x="Emotion",
                y="Samples",
                alt="Emotion category sample counts",
            )
        else:
            st.info(
                "The RAVDESS dataset is not available. Add data to data/raw "
                "to populate this chart.",
                title="Dataset not loaded",
            )

with right:
    with st.container(border=True):
        st.subheader("Actor distribution")
        actor_counts = pd.Series(
            [record.actor_id for record in scan.records],
            name="Actor",
        ).value_counts().sort_index() if scan.records else pd.Series(dtype="int64")
        if not actor_counts.empty:
            chart_data = actor_counts.rename_axis("Actor").reset_index(name="Samples")
            st.bar_chart(
                chart_data,
                x="Actor",
                y="Samples",
                alt="Audio sample counts for each RAVDESS actor",
            )
        else:
            st.info(
                "Actor distribution will appear after the dataset is loaded.",
                title="No actor data",
            )

left, right = st.columns(2)
with left:
    with st.container(border=True):
        st.subheader("Dataset validation")
        if not scan.records and not scan.corrupt_files:
            st.error(
                "RAVDESS speech audio not found. Place Actor_01 through Actor_24 "
                "inside data/raw.",
                icon=":material/folder_off:",
            )
        else:
            st.success(f"{len(scan.records):,} usable recordings", icon=":material/check_circle:")
            if scan.corrupt_files:
                st.warning(f"{len(scan.corrupt_files)} corrupted files excluded")
            if scan.missing_files:
                st.warning(f"{len(scan.missing_files)} expected files missing")

with right:
    with st.container(border=True):
        st.subheader("Model status")
        if model_ready:
            st.success("A trained model and held-out evaluation are available")
        else:
            st.warning(
                "No trained model found. Run python train.py after installing "
                "the RAVDESS dataset.",
            )

with st.container(border=True):
    st.subheader("Project information")
    st.write(
        "**EmoSense AI** is a RAVDESS-based speech emotion recognition system "
        "using MFCC feature sequences and a TensorFlow CNN."
    )
    st.caption(
        "The model may be used for educational and exploratory analysis only."
    )
