"""Plot and chart helpers for Streamlit pages."""

from __future__ import annotations

import librosa
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def waveform_figure(waveform: np.ndarray, sample_rate: int) -> go.Figure:
    times = np.arange(len(waveform)) / sample_rate
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=times, y=waveform, mode="lines", line={"color": "#2563EB"}))
    fig.update_layout(
        margin={"l": 35, "r": 20, "t": 20, "b": 35},
        height=260,
        xaxis_title="Time (seconds)",
        yaxis_title="Amplitude",
        template="plotly_white",
    )
    return fig


def spectrogram_figure(waveform: np.ndarray, sample_rate: int) -> go.Figure:
    spectrogram = librosa.amplitude_to_db(
        np.abs(librosa.stft(waveform)),
        ref=np.max,
    )
    fig = go.Figure(
        go.Heatmap(
            z=spectrogram,
            x=np.linspace(0, len(waveform) / sample_rate, spectrogram.shape[1]),
            y=librosa.fft_frequencies(sr=sample_rate),
            colorscale="Viridis",
        )
    )
    fig.update_layout(
        margin={"l": 45, "r": 20, "t": 20, "b": 45},
        height=300,
        xaxis_title="Time (seconds)",
        yaxis_title="Frequency (Hz)",
        template="plotly_white",
    )
    return fig


def probability_figure(probabilities: dict[str, float]) -> go.Figure:
    items = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
    names = [item[0].title() for item in items]
    values = [item[1] * 100 for item in items]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=names,
            orientation="h",
            marker={"color": ["#2563EB" if index == 0 else "#94A3B8" for index in range(len(values))]},
            text=[f"{value:.1f}%" for value in values],
            textposition="outside",
        )
    )
    fig.update_layout(
        margin={"l": 90, "r": 25, "t": 10, "b": 35},
        height=380,
        xaxis={"range": [0, 100], "title": "Confidence"},
        template="plotly_white",
    )
    return fig
