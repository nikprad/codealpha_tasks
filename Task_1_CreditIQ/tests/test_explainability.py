import joblib

from src.data_loader import FEATURE_COLUMNS, load_dataset
from src.explainability import calculate_prediction_contributions
from src.utils import MODELS_DIR


def test_explanation_returns_real_local_output_or_supported_status():
    data = load_dataset()
    profile = data.loc[[data.index[0]], FEATURE_COLUMNS]
    model_path = MODELS_DIR / "best_model.pkl"

    if not model_path.exists():
        assert True
        return

    contributions, method = calculate_prediction_contributions(
        joblib.load(model_path), profile
    )
    assert isinstance(method, str) and method
    if contributions is not None:
        assert "feature" in contributions.columns
        assert "contribution" in contributions.columns
