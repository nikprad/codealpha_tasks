"""RAVDESS dataset explorer."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app_pages.ui import page_header
from src.data_loader import scan_ravdess_dataset

page_header("Dataset Explorer", "Inspect and validate the local RAVDESS speech dataset.")

scan = scan_ravdess_dataset()
records = [
    {
        "Filename": record.path.name,
        "Actor": record.actor_id,
        "Emotion": record.emotion.title(),
        "Emotion code": record.emotion_code,
        "Sample rate": record.sample_rate,
        "Channels": record.channels,
        "Frames": record.frames,
        "Path": str(record.path),
    }
    for record in scan.records
]

table = pd.DataFrame(records)
st.metric("Usable audio samples", f"{len(table):,}", border=True)
col1, col2, col3 = st.columns(3)
col1.metric("Actors", str(table["Actor"].nunique()) if not table.empty else "0", border=True)
col2.metric("Emotion categories", str(table["Emotion"].nunique()) if not table.empty else "0", border=True)
col3.metric("Corrupt files", str(len(scan.corrupt_files)), border=True)

if table.empty:
    st.error(
        "No valid RAVDESS speech recordings were found.",
        title="Dataset setup required",
    )
    st.code(
        "data/raw/\\n"
        "  Actor_01/\\n"
        "  Actor_02/\\n"
        "  ...\\n"
        "  Actor_24/",
        language="text",
    )
else:
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.subheader("Emotion distribution")
            emotion_data = table["Emotion"].value_counts().rename_axis("Emotion").reset_index(name="Samples")
            st.bar_chart(
                emotion_data,
                x="Emotion",
                y="Samples",
                alt="Usable RAVDESS samples by emotion",
            )
    with right:
        with st.container(border=True):
            st.subheader("Actor distribution")
            actor_data = table["Actor"].value_counts().sort_index().rename_axis("Actor").reset_index(name="Samples")
            st.bar_chart(
                actor_data,
                x="Actor",
                y="Samples",
                alt="Usable RAVDESS samples by actor",
            )

    with st.container(border=True):
        st.subheader("Dataset table")
        st.dataframe(
            table,
            hide_index=True,
            alt="Interactive inventory of validated RAVDESS speech recordings",
            height=420,
        )

        selected_actor = st.selectbox(
            "Preview actor",
            sorted(table["Actor"].unique()),
            key="dataset_preview_actor",
        )
        selected_rows = table[table["Actor"] == selected_actor]
        if not selected_rows.empty:
            selected = st.selectbox(
                "Preview recording",
                selected_rows["Filename"].tolist(),
                key="dataset_preview_filename",
            )
            row = selected_rows[selected_rows["Filename"] == selected].iloc[0]
            st.audio(row["Path"])

with st.container(border=True):
    st.subheader("Validation status")
    st.write(f"Missing expected files: {len(scan.missing_files)}")
    st.write(f"Corrupted or unreadable files: {len(scan.corrupt_files)}")
    st.write(f"Duplicate content groups: {len(scan.duplicate_groups)}")
    st.write(f"Unexpected WAV files: {len(scan.unexpected_files)}")
