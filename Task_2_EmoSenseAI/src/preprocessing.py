"""Shared audio-to-MFCC preprocessing for training and inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np


@dataclass(frozen=True)
class PreprocessingConfig:
    sample_rate: int = 16_000
    duration_seconds: int = 3
    trim_top_db: int = 30
    n_mfcc: int = 40
    n_fft: int = 1024
    hop_length: int = 512

    @property
    def target_samples(self) -> int:
        return self.sample_rate * self.duration_seconds

    @property
    def expected_shape(self) -> tuple[int, int, int]:
        frame_count = 1 + self.target_samples // self.hop_length
        return self.n_mfcc, frame_count, 3


DEFAULT_CONFIG = PreprocessingConfig()


def preprocess_audio(
    audio: np.ndarray,
    sample_rate: int,
    config: PreprocessingConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Convert mono or channel-first audio to (MFCC, frames, feature channels)."""
    waveform = np.asarray(audio, dtype=np.float32)
    if waveform.ndim == 2:
        waveform = librosa.to_mono(waveform)
    elif waveform.ndim != 1:
        raise ValueError("audio must be mono or a channels-first 2D array")
    if waveform.size == 0:
        raise ValueError("audio must contain at least one sample")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if not np.isfinite(waveform).all():
        raise ValueError("audio contains non-finite samples")

    if sample_rate != config.sample_rate:
        waveform = librosa.resample(
            y=waveform,
            orig_sr=sample_rate,
            target_sr=config.sample_rate,
        )

    waveform, _ = librosa.effects.trim(waveform, top_db=config.trim_top_db)
    if waveform.size == 0:
        waveform = np.zeros(1, dtype=np.float32)

    peak = float(np.max(np.abs(waveform)))
    if peak > 0:
        waveform = waveform / peak

    if waveform.size < config.target_samples:
        waveform = np.pad(waveform, (0, config.target_samples - waveform.size))
    else:
        waveform = waveform[: config.target_samples]

    mfcc = librosa.feature.mfcc(
        y=waveform,
        sr=config.sample_rate,
        n_mfcc=config.n_mfcc,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
    )
    features = np.stack(
        (
            mfcc,
            librosa.feature.delta(mfcc, order=1),
            librosa.feature.delta(mfcc, order=2),
        ),
        axis=-1,
    )
    if features.shape != config.expected_shape:
        raise RuntimeError(
            f"unexpected feature shape {features.shape}; "
            f"expected {config.expected_shape}"
        )
    return np.asarray(features, dtype=np.float32)


def preprocess_audio_file(
    path: str | Path,
    config: PreprocessingConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Load an audio file and apply the same pipeline used for training."""
    audio, sample_rate = librosa.load(path, sr=None, mono=False)
    return preprocess_audio(audio, sample_rate, config)


@dataclass(frozen=True)
class FeatureNormalizer:
    mean: np.ndarray
    scale: np.ndarray

    def transform(self, features: np.ndarray) -> np.ndarray:
        values = np.asarray(features, dtype=np.float32)
        if values.shape[-3:] != DEFAULT_CONFIG.expected_shape:
            raise ValueError(
                f"expected feature shape {DEFAULT_CONFIG.expected_shape}, "
                f"got {values.shape}"
            )
        if values.ndim == 3:
            return (values - self.mean) / self.scale
        if values.ndim == 4:
            return (values - self.mean[None, ...]) / self.scale[None, ...]
        raise ValueError("features must be a single example or a batch")


def fit_feature_normalizer(training_features: np.ndarray) -> FeatureNormalizer:
    """Fit per-coefficient, per-channel statistics using training data only."""
    values = np.asarray(training_features, dtype=np.float32)
    if values.ndim != 4 or values.shape[0] == 0:
        raise ValueError("training_features must be a non-empty feature batch")
    if values.shape[1:] != DEFAULT_CONFIG.expected_shape:
        raise ValueError(
            f"expected feature shape {DEFAULT_CONFIG.expected_shape}, "
            f"got {values.shape[1:]}"
        )
    if not np.isfinite(values).all():
        raise ValueError("training_features contains non-finite values")

    mean = np.mean(values, axis=(0, 2), keepdims=True)[0]
    standard_deviation = np.std(values, axis=(0, 2), keepdims=True)[0]
    scale = np.maximum(standard_deviation, 1e-6)
    return FeatureNormalizer(mean=mean, scale=scale)
