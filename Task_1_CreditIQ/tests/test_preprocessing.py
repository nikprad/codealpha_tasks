from src.data_loader import MODEL_FEATURES, load_dataset
from src.model_training import build_model_pipelines
from src.preprocessing import (
    add_engineered_features,
    make_preprocessor,
    split_features_target,
)


def test_stratified_split_and_preprocessor():
    data = load_dataset()
    train_x, test_x, train_y, test_y = split_features_target(data)

    assert len(train_x) == 800
    assert len(test_x) == 200
    assert set(train_x.columns) == set(MODEL_FEATURES)
    engineered = add_engineered_features(train_x)
    assert (
        engineered["monthly_amount"]
        == train_x["credit_amount"] / train_x["duration_months"]
    ).all()
    assert (
        engineered["amount_per_age"]
        == train_x["credit_amount"] / train_x["age_years"]
    ).all()
    preprocessor = make_preprocessor(scale_numeric=True)
    transformed = preprocessor.fit_transform(engineered)
    assert transformed.shape[0] == len(train_x)
    assert train_y.value_counts().sum() == 800
    assert test_y.value_counts().sum() == 200


def test_feature_engineering_is_the_first_pipeline_step():
    pipeline = build_model_pipelines()["Logistic Regression"]

    assert list(pipeline.named_steps) == [
        "feature_engineering",
        "preprocessor",
        "classifier",
    ]
    names = pipeline.named_steps["feature_engineering"].get_feature_names_out(
        MODEL_FEATURES
    )
    assert names[-2:].tolist() == ["monthly_amount", "amount_per_age"]
