import numpy as np

from src.preprocessing import DEFAULT_CONFIG, fit_feature_normalizer


def test_feature_normalizer_is_fitted_and_applied_consistently():
    rng = np.random.default_rng(7)
    features = rng.normal(size=(4, *DEFAULT_CONFIG.expected_shape)).astype(np.float32)
    normalizer = fit_feature_normalizer(features)
    normalized = normalizer.transform(features)
    assert normalized.shape == features.shape
    assert np.isfinite(normalized).all()
