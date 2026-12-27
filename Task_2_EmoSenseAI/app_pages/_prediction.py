"""Emotion prediction studio."""

from __future__ import annotations

import tempfile
from pathlib import Path

import librosa
import streamlit as st

from app_pages.ui import page_header
from src.prediction import MissingModelError, predict_audio
from src.visualization import probability_figure, spectrogram_figure, waveform_figure

page_header(
    "Emotion Prediction Studio",
    "Upload a WAV recording to analyze its vocal characteristics.",
)

uploaded = st.file_uploader(
    "Upload WAV audio",
    type=["wav"],
    help="Use a clear spoken audio recording in WAV format.",
)

if uploaded is None:
    st.info(
        "Choose a WAV file to begin. The prediction model is only used after "
        "the uploaded recording passes validation.",
        title="Upload an audio recording",
    )
else:
    if uploaded.size == 0:
        st.error("The uploaded file is empty.")
    else:
        suffix = Path(uploaded.name).suffix.lower()
        if suffix != ".wav":
            st.error("Only WAV audio files are supported.")
        else:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp:
                temp.write(uploaded.getbuffer())
                temp_path = Path(temp.name)

            try:
                waveform, sample_rate = librosa.load(temp_path, sr=None, mono=True)
            except Exception as error:
                st.error(f"Unable to decode this WAV file: {error}")
            else:
                st.audio(uploaded.getvalue(), format="audio/wav")
                st.caption(f"Filename: {uploaded.name}")

                col1, col2 = st.columns(2)
                with col1:
                    with st.container(border=True):
                        st.subheader("Waveform")
                        st.plotly_chart(
                            waveform_figure(waveform, sample_rate),
                            alt=f"Waveform of {uploaded.name}",
                            width="stretch",
                        )
                with col2:
                    with st.container(border=True):
                        st.subheader("Spectrogram")
                        st.plotly_chart(
                            spectrogram_figure(waveform, sample_rate),
                            alt=f"Frequency spectrogram of {uploaded.name}",
                            width="stretch",
                        )

                predict = st.button(
                    "Predict emotion",
                    icon=":material/psychology:",
                    type="primary",
                    width="stretch",
                )
                if predict:
                    try:
                        emotion, probabilities, _ = predict_audio(temp_path)
                    except MissingModelError as error:
                        st.error(str(error), title="Trained model unavailable")
                    except Exception as error:
                        st.error(f"Inference failed: {error}", title="Prediction error")
                    else:
                        predicted_card, chart_card = st.columns([1, 2])
                        with predicted_card:
                            with st.container(border=True):
                                st.markdown("**Predicted emotion**")
                                st.markdown(f"# {emotion.title()}")
                                st.metric(
                                    "Top confidence",
                                    f"{max(probabilities.values()) * 100:.1f}%",
                                )
                        with chart_card:
                            with st.container(border=True):
                                st.subheader("Emotion confidence")
                                st.plotly_chart(
                                    probability_figure(probabilities),
                                    alt=f"Confidence probabilities across eight emotions. Predicted emotion: {emotion}",
                                    width="stretch",
                                )
                        st.caption(
                            "Model output is an estimate of expressed emotion in the "
                            "recording, not a psychological state or clinical diagnosis."
                        )
