from src.data_loader import FEATURE_COLUMNS, MODEL_FEATURES, load_dataset
from src.prediction import predict_credit_risk, validate_prediction_input
from src.utils import MODELS_DIR


def test_validate_and_predict_sample_profile():
    data = load_dataset()
    sample = data.loc[data.index[0], FEATURE_COLUMNS].to_dict()
    profile = validate_prediction_input(sample, data)

    assert profile.shape == (1, 18)
    assert list(profile.columns) == MODEL_FEATURES

    model_path = MODELS_DIR / "best_model.pkl"
    assert model_path.exists()
    prediction, probabilities = predict_credit_risk(model_path, profile)
    assert prediction in {"Good Credit Risk", "Bad Credit Risk"}
    assert probabilities is not None
    assert set(probabilities) == {"Good Credit Risk", "Bad Credit Risk"}
    assert abs(sum(probabilities.values()) - 1.0) < 1e-9


def test_sensitive_fields_are_not_required_for_prediction():
    data = load_dataset()
    sample = data.loc[data.index[0], FEATURE_COLUMNS].to_dict()
    sample.pop("personal_status_sex")
    sample.pop("foreign_worker")

    profile = validate_prediction_input(sample, data)

    assert list(profile.columns) == MODEL_FEATURES


def test_reject_invalid_numeric_input():
    data = load_dataset()
    sample = data.loc[data.index[0], FEATURE_COLUMNS].to_dict()
    sample["age_years"] = -1

    try:
        validate_prediction_input(sample, data)
    except ValueError as exc:
        assert "between" in str(exc)
    else:
        raise AssertionError("Invalid age should be rejected")
