"""Fixed-size feature extraction and feature caching."""

from __future__ import annotations

import json
from pathlib import Path

import librosa
import numpy as np

from src.preprocessing import DEFAULT_CONFIG, PreprocessingConfig, preprocess_audio_file


def extract_feature_set(
    path: str | Path,
    config: PreprocessingConfig = DEFAULT_CONFIG,
) -> dict[str, np.ndarray]:
    """Extract MFCC, mel, chroma, and spectral summaries for one recording."""
    audio, sample_rate = librosa.load(path, sr=None, mono=True)
    if sample_rate != config.sample_rate:
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=config.sample_rate)
    audio, _ = librosa.effects.trim(audio, top_db=config.trim_top_db)
    if audio.size == 0:
        raise ValueError(f"audio is empty after silence trimming: {path}")
    audio = librosa.util.fix_length(audio, size=config.target_samples)

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=config.sample_rate,
        n_mfcc=config.n_mfcc,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
    )
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=config.sample_rate,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
    )
    chroma = librosa.feature.chroma_stft(
        y=audio,
        sr=config.sample_rate,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
    )
    centroid = librosa.feature.spectral_centroid(
        y=audio,
        sr=config.sample_rate,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
    )
    bandwidth = librosa.feature.spectral_bandwidth(
        y=audio,
        sr=config.sample_rate,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
    )
    zero_crossing = librosa.feature.zero_crossing_rate(audio)
    rms = librosa.feature.rms(
        y=audio,
        frame_length=config.n_fft,
        hop_length=config.hop_length,
    )

    return {
        "mfcc_model": preprocess_audio_file(path, config),
        "mfcc": mfcc,
        "mel": librosa.power_to_db(mel, ref=np.max),
        "chroma": chroma,
        "centroid": centroid,
        "bandwidth": bandwidth,
        "zero_crossing": zero_crossing,
        "rms": rms,
        "waveform": audio,
        "sample_rate": np.asarray(config.sample_rate),
    }


def save_feature_config(
    output_path: str | Path,
    config: PreprocessingConfig = DEFAULT_CONFIG,
) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(
            {
                "sample_rate": config.sample_rate,
                "duration_seconds": config.duration_seconds,
                "trim_top_db": config.trim_top_db,
                "n_mfcc": config.n_mfcc,
                "n_fft": config.n_fft,
                "hop_length": config.hop_length,
                "expected_shape": list(config.expected_shape),
            },
            stream,
            indent=2,
        )
