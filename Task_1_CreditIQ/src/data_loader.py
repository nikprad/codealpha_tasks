"""Download and validate the authentic UCI Statlog German Credit dataset."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd

DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/144/"
    "statlog+german+credit+data.zip"
)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "german_credit_data.csv"

FEATURE_COLUMNS = [
    "checking_account_status",
    "duration_months",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings_status",
    "employment_since",
    "installment_rate",
    "personal_status_sex",
    "other_debtors",
    "residence_since",
    "property",
    "age_years",
    "other_installment_plans",
    "housing",
    "existing_credits",
    "job",
    "num_dependents",
    "telephone",
    "foreign_worker",
]
MODEL_FEATURES = [
    feature
    for feature in FEATURE_COLUMNS
    if feature not in {"personal_status_sex", "foreign_worker"}
]
TARGET_COLUMN = "credit_risk"
DATASET_COLUMNS = [*FEATURE_COLUMNS, TARGET_COLUMN]

NUMERIC_FEATURES = [
    "duration_months",
    "credit_amount",
    "installment_rate",
    "residence_since",
    "age_years",
    "existing_credits",
    "num_dependents",
]
CATEGORICAL_FEATURES = [
    feature for feature in MODEL_FEATURES if feature not in NUMERIC_FEATURES
]

GOOD_RISK = "Good Credit Risk"
BAD_RISK = "Bad Credit Risk"
TARGET_LABELS = {"1": GOOD_RISK, "2": BAD_RISK}

CATEGORY_DESCRIPTIONS = {
    "checking_account_status": {
        "A11": "Below 0 DM",
        "A12": "0 to below 200 DM",
        "A13": "200 DM or more / salary assignments",
        "A14": "No checking account",
    },
    "credit_history": {
        "A30": "No prior credit / all paid duly",
        "A31": "All credits at this bank paid duly",
        "A32": "Existing credits paid duly",
        "A33": "Delays in the past",
        "A34": "Critical account / other credits",
    },
    "purpose": {
        "A40": "New car",
        "A41": "Used car",
        "A42": "Furniture or equipment",
        "A43": "Radio or television",
        "A44": "Domestic appliances",
        "A45": "Repairs",
        "A46": "Education",
        "A48": "Retraining",
        "A49": "Business",
        "A410": "Other",
    },
    "savings_status": {
        "A61": "Below 100 DM / no savings",
        "A62": "100 to below 500 DM",
        "A63": "500 to below 1,000 DM",
        "A64": "1,000 DM or more",
        "A65": "Unknown / no savings account",
    },
    "employment_since": {
        "A71": "Unemployed",
        "A72": "Below 1 year",
        "A73": "1 to below 4 years",
        "A74": "4 to below 7 years",
        "A75": "7 years or more",
    },
    "personal_status_sex": {
        "A91": "Male: divorced or separated",
        "A92": "Female: divorced, separated, or married",
        "A93": "Male: single",
        "A94": "Male: married or widowed",
        "A95": "Female: single",
    },
    "other_debtors": {
        "A101": "None",
        "A102": "Co-applicant",
        "A103": "Guarantor",
    },
    "property": {
        "A121": "Real estate",
        "A122": "Building-society savings / life insurance",
        "A123": "Car or other property",
        "A124": "Unknown / no property",
    },
    "other_installment_plans": {
        "A141": "Bank",
        "A142": "Stores",
        "A143": "None",
    },
    "housing": {"A151": "Rent", "A152": "Own", "A153": "Free"},
    "job": {
        "A171": "Unemployed / unskilled non-resident",
        "A172": "Unskilled resident",
        "A173": "Skilled employee / official",
        "A174": "Management / self-employed / highly qualified",
    },
    "telephone": {"A191": "No telephone", "A192": "Registered telephone"},
    "foreign_worker": {"A201": "Yes", "A202": "No"},
}


class DatasetDownloadError(RuntimeError):
    """Raised when the official dataset cannot be downloaded or parsed."""


def _validate_dataset(data: pd.DataFrame) -> pd.DataFrame:
    if list(data.columns) != DATASET_COLUMNS:
        raise ValueError(
            "The dataset columns do not match the 20 UCI predictors and target. "
            f"Expected {len(DATASET_COLUMNS)} columns in the documented order."
        )
    if data.empty:
        raise ValueError("The German Credit dataset contains no records.")

    validated = data.copy()
    for column in NUMERIC_FEATURES:
        validated[column] = pd.to_numeric(validated[column], errors="raise")

    if validated[TARGET_COLUMN].isna().any():
        raise ValueError("The credit_risk target contains missing values.")
    allowed_targets = {GOOD_RISK, BAD_RISK}
    target_values = set(validated[TARGET_COLUMN].dropna().unique())
    if not target_values.issubset(allowed_targets):
        raise ValueError(
            "The credit_risk target must contain only 'Good Credit Risk' "
            "and 'Bad Credit Risk'."
        )
    return validated


def _download_and_save(path: Path) -> pd.DataFrame:
    request = Request(DATASET_URL, headers={"User-Agent": "credit-scoring-educational-project"})
    try:
        with urlopen(request, timeout=30) as response:
            archive_bytes = response.read()
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            raw_data = archive.read("german.data")
        raw = pd.read_csv(
            io.BytesIO(raw_data),
            sep=r"\s+",
            header=None,
            names=DATASET_COLUMNS,
            dtype=str,
        )
        raw[TARGET_COLUMN] = raw[TARGET_COLUMN].map(TARGET_LABELS)
        data = _validate_dataset(raw)
    except (HTTPError, URLError, TimeoutError, zipfile.BadZipFile, KeyError, OSError) as exc:
        raise DatasetDownloadError(
            "Could not retrieve the official German Credit dataset from UCI. "
            f"Check the network connection and retry. Source: {DATASET_URL}"
        ) from exc
    except (ValueError, pd.errors.ParserError) as exc:
        raise DatasetDownloadError(
            "The downloaded UCI archive did not match the documented German "
            "Credit dataset format."
        ) from exc

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    data.to_csv(temporary_path, index=False)
    temporary_path.replace(path)
    return data


def load_dataset(
    path: str | Path = DEFAULT_DATA_PATH, *, download_if_missing: bool = True
) -> pd.DataFrame:
    """Load the local CSV, downloading the official UCI source if needed."""
    dataset_path = Path(path)
    if not dataset_path.exists():
        if not download_if_missing:
            raise FileNotFoundError(
                f"Dataset not found at {dataset_path}. Run `python train.py` "
                "to download the official UCI data and train the models."
            )
        return _download_and_save(dataset_path)

    data = pd.read_csv(dataset_path)
    return _validate_dataset(data)
