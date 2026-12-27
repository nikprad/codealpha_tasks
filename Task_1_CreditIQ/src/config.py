"""Centralized application constants and paths."""

from pathlib import Path

APP_NAME = "CreditIQ"
APP_SUBTITLE = "Intelligent Credit Risk Analytics Platform"
PROJECT_NAME = "CodeAlpha Credit Scoring Model"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
DATA_DIR = PROJECT_ROOT / "data"
LOGS_DIR = PROJECT_ROOT / "logs"
DEFAULT_DATA_PATH = DATA_DIR / "german_credit_data.csv"

NAVY = "#14213D"
SECONDARY_NAVY = "#23395B"
BLUE = "#3B82F6"
BACKGROUND = "#F5F7FB"
SURFACE = "#FFFFFF"
SUCCESS = "#16A34A"
WARNING = "#F59E0B"
DANGER = "#DC2626"
