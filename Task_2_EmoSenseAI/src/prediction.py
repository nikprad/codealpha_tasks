"""Real model loading and audio inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.config import METADATA_PATH, MODEL_PATH, NORMALIZER_PATH
from src.preprocessing import DEFAULT_CONFIG, preprocess_audio_file

EMOTION_NAMES = (
    "neutral",
    "calm",
    "happy",
    "sad",
    "angry",
    "fearful",
    "disgust",
    "surprised",
)


class MissingModelError(FileNotFoundError):
    pass


def load_metadata() -> dict[str, Any]:
    if not METADATA_PATH.is_file():
        raise MissingModelError(
            f"Model metadata is missing: {METADATA_PATH}. Run python train.py."
        )
    with METADATA_PATH.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def load_predictor() -> tuple[Any, dict[str, Any], np.ndarray, np.ndarray]:
    if not MODEL_PATH.is_file():
        raise MissingModelError(
            f"Trained model is missing: {MODEL_PATH}. Run python train.py."
        )
    if not NORMALIZER_PATH.is_file():
        raise MissingModelError(
            f"Feature normalizer is missing: {NORMALIZER_PATH}. Run python train.py."
        )
    import tensorflow as tf

    model = tf.keras.models.load_model(MODEL_PATH)
    metadata = load_metadata()
    normalizer = np.load(NORMALIZER_PATH)
    mean = normalizer["mean"]
    scale = normalizer["scale"]
    return model, metadata, mean, scale


def predict_audio(
    path: str | Path,
) -> tuple[str, dict[str, float], np.ndarray]:
    model, metadata, mean, scale = load_predictor()
    features = preprocess_audio_file(path, DEFAULT_CONFIG)
    features = ((features - mean) / scale)[None, ...]
    probabilities = np.asarray(model.predict(features, verbose=0)[0], dtype=np.float64)
    if probabilities.shape[0] != len(EMOTION_NAMES):
        raise RuntimeError(
            f"model returned {probabilities.shape[0]} probabilities; expected 8"
        )
    probabilities = probabilities / probabilities.sum()
    class_ids = metadata.get("class_to_index", {})
    index_to_name = {
        int(index): name for name, index in class_ids.items()
    }
    if set(index_to_name) != set(range(8)):
        raise RuntimeError("model class mapping does not cover indices 0 through 7")

    predicted_index = int(np.argmax(probabilities))
    predicted_name = index_to_name[predicted_index]
    probability_map = {
        index_to_name[index]: float(probabilities[index]) for index in range(8)
    }
    return predicted_name, probability_map, probabilities
