from src.data_loader import (
    DATASET_COLUMNS,
    FEATURE_COLUMNS,
    MODEL_FEATURES,
    GOOD_RISK,
    BAD_RISK,
    TARGET_COLUMN,
    load_dataset,
)


def test_authentic_dataset_schema_and_shape():
    data = load_dataset()
    assert data.shape == (1000, 21)
    assert list(data.columns) == DATASET_COLUMNS
    assert len(FEATURE_COLUMNS) == 20
    assert len(MODEL_FEATURES) == 18
    assert "personal_status_sex" not in MODEL_FEATURES
    assert "foreign_worker" not in MODEL_FEATURES
    assert data[TARGET_COLUMN].value_counts().to_dict() == {
        GOOD_RISK: 700,
        BAD_RISK: 300,
    }
