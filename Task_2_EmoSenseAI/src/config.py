"""Shared project paths and artifact locations."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

MODEL_PATH = MODELS_DIR / "emotion_cnn.keras"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
NORMALIZER_PATH = MODELS_DIR / "feature_normalizer.npz"
ACTOR_SPLIT_PATH = REPORTS_DIR / "actor_split_summary.json"
EVALUATION_PATH = REPORTS_DIR / "model_evaluation.json"
CLASSIFICATION_REPORT_PATH = REPORTS_DIR / "classification_report.txt"
HISTORY_PATH = REPORTS_DIR / "training_history.csv"
