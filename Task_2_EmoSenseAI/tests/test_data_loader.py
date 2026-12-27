from pathlib import Path

import pytest

from src.data_loader import parse_ravdess_filename, scan_ravdess_dataset


def test_ravdess_filename_parsing():
    metadata = parse_ravdess_filename(
        "03-01-05-02-01-01-16.wav"
    )
    assert metadata.actor_id == 16
    assert metadata.emotion_code == "05"
    assert metadata.emotion == "angry"


@pytest.mark.parametrize(
    "filename",
    [
        "02-01-05-02-01-01-16.wav",
        "03-01-09-02-01-01-16.wav",
        "03-01-05-02-01-01-25.wav",
        "not-ravdess.wav",
    ],
)
def test_invalid_ravdess_filename(filename):
    with pytest.raises(ValueError):
        parse_ravdess_filename(filename)


def test_missing_dataset_is_reported(tmp_path: Path):
    scan = scan_ravdess_dataset(tmp_path)
    assert len(scan.records) == 0
    assert len(scan.missing_files) > 0
