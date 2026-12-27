"""Train and evaluate the EmoSense CNN with actor-independent splits."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from src.config import (
    ACTOR_SPLIT_PATH,
    DATA_PROCESSED,
    HISTORY_PATH,
    METADATA_PATH,
    MODELS_DIR,
    MODEL_PATH,
    NORMALIZER_PATH,
    REPORTS_DIR,
)
from src.data_loader import scan_ravdess_dataset
from src.dataset_split import (
    TEST_ACTORS,
    TRAIN_ACTORS,
    VALIDATION_ACTORS,
    split_records_by_actor,
)
from src.evaluation import (
    evaluate_predictions,
    save_evaluation_artifacts,
    save_training_curves,
)
from src.model import build_emotion_cnn
from src.preprocessing import DEFAULT_CONFIG, fit_feature_normalizer, preprocess_audio_file

EMOTION_NAMES = [
    "neutral",
    "calm",
    "happy",
    "sad",
    "angry",
    "fearful",
    "disgust",
    "surprised",
]
EMOTION_TO_INDEX = {name: index for index, name in enumerate(EMOTION_NAMES)}


def set_reproducible_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def extract_features(records, augment_training: bool = False) -> tuple[np.ndarray, np.ndarray]:
    features: list[np.ndarray] = []
    labels: list[int] = []
    cache_path = DATA_PROCESSED / "features.npz"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    for record in records:
        try:
            feature = preprocess_audio_file(record.path, DEFAULT_CONFIG)
        except Exception as error:
            raise RuntimeError(f"failed to preprocess {record.path}: {error}") from error
        features.append(feature)
        labels.append(EMOTION_TO_INDEX[record.emotion])

        if augment_training:
            rng = np.random.default_rng(record.actor_id * 1000 + int(record.path.stem[-2:]))
            import librosa

            raw, sr = librosa.load(record.path, sr=DEFAULT_CONFIG.sample_rate, mono=True)
            raw, _ = librosa.effects.trim(raw, top_db=DEFAULT_CONFIG.trim_top_db)
            raw = librosa.util.fix_length(raw, size=DEFAULT_CONFIG.target_samples)
            noisy = raw + rng.normal(0.0, 0.003, raw.shape)
            augmented = noisy
            peak = float(np.max(np.abs(augmented)))
            if peak > 0:
                augmented = augmented / peak
            from src.preprocessing import preprocess_audio

            try:
                feature_augmented = preprocess_audio(augmented, DEFAULT_CONFIG.sample_rate, DEFAULT_CONFIG)
            except Exception as error:
                raise RuntimeError(f"failed to augment {record.path}: {error}") from error
            features.append(feature_augmented)
            labels.append(EMOTION_TO_INDEX[record.emotion])

    np.savez_compressed(
        cache_path,
        features=np.asarray(features, dtype=np.float32),
        labels=np.asarray(labels, dtype=np.int32),
    )
    return np.asarray(features, dtype=np.float32), np.asarray(labels, dtype=np.int32)


def write_dataset_reports(scan, split) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "path": str(record.path),
            "actor_id": record.actor_id,
            "emotion_code": record.emotion_code,
            "emotion": record.emotion,
            "sample_rate": record.sample_rate,
            "channels": record.channels,
            "sample_width": record.sample_width,
            "frames": record.frames,
        }
        for record in scan.records
    ]
    pd.DataFrame(rows).to_csv(REPORTS_DIR / "dataset_summary.csv", index=False)

    actor_summary = {
        "train_actors": sorted(TRAIN_ACTORS),
        "validation_actors": sorted(VALIDATION_ACTORS),
        "test_actors": sorted(TEST_ACTORS),
        "train_samples": len(split.train),
        "validation_samples": len(split.validation),
        "test_samples": len(split.test),
        "missing_files": len(scan.missing_files),
        "corrupt_files": len(scan.corrupt_files),
        "unexpected_files": len(scan.unexpected_files),
        "duplicate_groups": len(scan.duplicate_groups),
        "usable_samples": len(scan.records),
    }
    with ACTOR_SPLIT_PATH.open("w", encoding="utf-8") as stream:
        json.dump(actor_summary, stream, indent=2)


def main() -> int:
    set_reproducible_seeds()
    scan = scan_ravdess_dataset()
    split = split_records_by_actor(scan.records)
    write_dataset_reports(scan, split)

    if len(scan.records) == 0:
        print(
            "Training stopped: no valid RAVDESS speech audio files were found. "
            "Place Audio_Speech_Actors_01-24.zip contents under data/raw/Actor_01 "
            "through data/raw/Actor_24, then run python train.py again.",
            file=sys.stderr,
        )
        return 2
    if scan.corrupt_files:
        print(
            f"Warning: {len(scan.corrupt_files)} corrupted WAV file(s) will be excluded.",
            file=sys.stderr,
        )
    if len(split.train) == 0 or len(split.validation) == 0 or len(split.test) == 0:
        print(
            "Training stopped: actor-independent partitions require data in all splits.",
            file=sys.stderr,
        )
        return 2

    train_features, train_labels = extract_features(split.train, augment_training=True)
    validation_features, validation_labels = extract_features(split.validation)
    test_features, test_labels = extract_features(split.test)

    normalizer = fit_feature_normalizer(train_features)
    train_features = normalizer.transform(train_features)
    validation_features = normalizer.transform(validation_features)
    test_features = normalizer.transform(test_features)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(NORMALIZER_PATH, mean=normalizer.mean, scale=normalizer.scale)

    model = build_emotion_cnn(train_features.shape[1:], len(EMOTION_NAMES))
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_loss",
            save_best_only=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
        ),
    ]
    history = model.fit(
        train_features,
        train_labels,
        validation_data=(validation_features, validation_labels),
        epochs=60,
        batch_size=32,
        callbacks=callbacks,
        verbose=2,
        shuffle=True,
    )

    pd.DataFrame(history.history).to_csv(HISTORY_PATH, index=False)
    save_training_curves(history.history)

    test_probabilities = model.predict(test_features, batch_size=32, verbose=0)
    test_predictions = np.argmax(test_probabilities, axis=1)
    metrics, report_text = evaluate_predictions(
        test_labels,
        test_predictions,
        EMOTION_NAMES,
    )
    save_evaluation_artifacts(metrics, report_text, EMOTION_NAMES)

    metadata = {
        "model_name": "emosense_cnn",
        "model_path": str(MODEL_PATH),
        "sample_rate": DEFAULT_CONFIG.sample_rate,
        "input_shape": list(train_features.shape[1:]),
        "class_to_index": EMOTION_TO_INDEX,
        "index_to_class": {index: name for name, index in EMOTION_TO_INDEX.items()},
        "preprocessing": {
            "duration_seconds": DEFAULT_CONFIG.duration_seconds,
            "trim_top_db": DEFAULT_CONFIG.trim_top_db,
            "n_mfcc": DEFAULT_CONFIG.n_mfcc,
            "n_fft": DEFAULT_CONFIG.n_fft,
            "hop_length": DEFAULT_CONFIG.hop_length,
        },
        "actor_split": {
            "train": sorted(TRAIN_ACTORS),
            "validation": sorted(VALIDATION_ACTORS),
            "test": sorted(TEST_ACTORS),
        },
        "training": {
            "epochs_requested": 60,
            "epochs_completed": len(history.history["loss"]),
            "batch_size": 32,
            "optimizer": "Adam",
            "learning_rate": 0.001,
            "seed": 42,
        },
        "test_accuracy": metrics["accuracy"],
        "training_completed": True,
    }
    with METADATA_PATH.open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)

    print(
        f"Training completed. Held-out test accuracy: "
        f"{metrics['accuracy']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
