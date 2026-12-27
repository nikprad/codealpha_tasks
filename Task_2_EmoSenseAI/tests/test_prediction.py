import numpy as np
import pytest

from src.prediction import MissingModelError, load_predictor


def test_probability_dimension_rules():
    probabilities = np.array([0.1, 0.2, 0.1, 0.1, 0.2, 0.1, 0.1, 0.1])
    assert probabilities.shape == (8,)
    assert np.isclose(probabilities.sum(), 1.0)


def test_missing_model_is_explicit(tmp_path, monkeypatch):
    monkeypatch.setattr("src.prediction.MODEL_PATH", tmp_path / "missing.keras")
    monkeypatch.setattr(
        "src.prediction.NORMALIZER_PATH",
        tmp_path / "missing.npz",
    )
    with pytest.raises(MissingModelError):
        load_predictor()
