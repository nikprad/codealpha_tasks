from __future__ import annotations

import unittest

import numpy as np

from src.data_loader import (
    BAD_RISK,
    DATASET_COLUMNS,
    FEATURE_COLUMNS,
    GOOD_RISK,
    MODEL_FEATURES,
    TARGET_COLUMN,
    load_dataset,
    _validate_dataset,
)
from src.evaluation import evaluate_predictions
from src.model_training import select_cost_threshold
from src.preprocessing import (
    add_engineered_features,
    make_preprocessor,
    split_features_target,
)


class CreditScoringProjectTests(unittest.TestCase):
    def test_official_dataset_has_expected_shape_and_labels(self) -> None:
        data = load_dataset()

        self.assertEqual(data.shape, (1000, 21))
        self.assertEqual(list(data.columns), DATASET_COLUMNS)
        self.assertEqual(
            data[TARGET_COLUMN].value_counts().to_dict(),
            {GOOD_RISK: 700, BAD_RISK: 300},
        )

    def test_split_is_stratified_and_preprocessor_fits_training_features(self) -> None:
        train_x, test_x, train_y, test_y = split_features_target(load_dataset())

        self.assertEqual(len(test_x), 200)
        self.assertLess(
            abs(train_y.eq(BAD_RISK).mean() - test_y.eq(BAD_RISK).mean()), 0.01
        )
        self.assertEqual(len(MODEL_FEATURES), 18)
        self.assertNotIn("personal_status_sex", train_x.columns)
        self.assertNotIn("foreign_worker", train_x.columns)
        transformed = make_preprocessor(scale_numeric=True).fit_transform(
            add_engineered_features(train_x)
        )
        self.assertEqual(transformed.shape[0], len(train_x))
        self.assertEqual(set(train_x.columns), set(MODEL_FEATURES))

    def test_cost_threshold_minimizes_asymmetric_error_cost(self) -> None:
        actual = np.array([BAD_RISK, BAD_RISK, GOOD_RISK, GOOD_RISK])
        scores = np.array([0.2, 0.4, 0.4, 0.8])

        self.assertEqual(select_cost_threshold(actual, scores), 0.2)

    def test_evaluation_uses_bad_risk_as_positive_and_source_cost_matrix(self) -> None:
        actual = np.array([GOOD_RISK, GOOD_RISK, BAD_RISK, BAD_RISK])
        predicted = np.array([GOOD_RISK, BAD_RISK, GOOD_RISK, BAD_RISK])
        scores = np.array([0.1, 0.8, 0.7, 0.9])

        metrics, matrix, _ = evaluate_predictions(actual, predicted, scores)

        self.assertEqual(matrix.tolist(), [[1, 1], [1, 1]])
        self.assertEqual(metrics["precision"], 0.5)
        self.assertEqual(metrics["recall"], 0.5)
        self.assertEqual(metrics["expected_error_cost"], 6)

    def test_missing_target_values_are_rejected(self) -> None:
        data = load_dataset()
        data.loc[data.index[0], TARGET_COLUMN] = None

        with self.assertRaisesRegex(ValueError, "target contains missing values"):
            _validate_dataset(data)


if __name__ == "__main__":
    unittest.main()
