"""Audio feature studio."""

from __future__ import annotations

import tempfile
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import streamlit as st

from app_pages.ui import page_header
from src.feature_extraction import extract_feature_set
from src.visualization import waveform_figure


def _mel_figure(mel: np.ndarray):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.imshow(mel, aspect="auto", origin="lower", cmap="magma")
    ax.set_xlabel("Frame")
    ax.set_ylabel("Mel band")
    fig.tight_layout()
    return fig

page_header("Audio Feature Studio", "Explore waveform and spectro-temporal features.")

uploaded = st.file_uploader(
    "Choose WAV audio",
    type=["wav"],
    key="feature_audio",
)

if uploaded is None:
    st.info(
        "Upload a WAV file to calculate MFCC, mel, chroma, and spectral features.",
        title="Audio file required",
    )
else:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp:
        temp.write(uploaded.getbuffer())
        temp_path = Path(temp.name)
    try:
        features = extract_feature_set(temp_path)
    except Exception as error:
        st.error(f"Feature extraction failed: {error}")
    else:
        st.audio(uploaded.getvalue(), format="audio/wav")
        col1, col2 = st.columns(2)
        with col1:
            with st.container(border=True):
                st.subheader("Waveform")
                st.plotly_chart(
                    waveform_figure(features["waveform"], 16_000),
                    alt=f"Waveform of {uploaded.name}",
                    width="stretch",
                )
        with col2:
            with st.container(border=True):
                st.subheader("MFCC")
                st.line_chart(
                    pd.DataFrame(features["mfcc"].T),
                    alt=f"MFCC coefficient trajectories for {uploaded.name}",
                )

        st.subheader("Mel spectrogram")
        st.pyplot(
            _mel_figure(features["mel"]),
            alt=f"Mel spectrogram for {uploaded.name}",
            width="stretch",
        )

        col1, col2 = st.columns(2)
        with col1:
            with st.container(border=True):
                st.subheader("Chroma")
                st.line_chart(
                    pd.DataFrame(features["chroma"].T),
                    alt=f"Chroma pitch-class energy for {uploaded.name}",
                )
        with col2:
            with st.container(border=True):
                st.subheader("Spectral and energy features")
                st.line_chart(
                    pd.DataFrame(
                        {
                            "Spectral centroid": features["centroid"][0],
                            "RMS energy": features["rms"][0],
                            "Zero crossing rate": features["zero_crossing"][0],
                        }
                    ),
                    alt=f"Spectral centroid, RMS energy, and zero crossing rate for {uploaded.name}",
                )
