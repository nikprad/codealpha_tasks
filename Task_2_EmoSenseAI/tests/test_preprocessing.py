import numpy as np

from src.preprocessing import DEFAULT_CONFIG, preprocess_audio


def test_empty_audio_is_rejected():
    try:
        preprocess_audio(np.array([]), 16_000)
    except ValueError as error:
        assert "at least one sample" in str(error)
    else:
        raise AssertionError("empty audio should be rejected")


def test_preprocessing_produces_fixed_feature_dimensions():
    rng = np.random.default_rng(42)
    audio = rng.normal(0, 0.1, 16_000)
    features = preprocess_audio(audio, 16_000)
    assert features.shape == DEFAULT_CONFIG.expected_shape
    assert features.dtype == np.float32
    assert np.isfinite(features).all()
