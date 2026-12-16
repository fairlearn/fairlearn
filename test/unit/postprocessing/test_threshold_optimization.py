# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

import re
from contextlib import nullcontext as does_not_raise
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.datasets import make_classification

from fairlearn.postprocessing import ThresholdOptimizer
from fairlearn.postprocessing._threshold_optimizer import (
    BASE_ESTIMATOR_NONE_ERROR_MESSAGE,
    NOT_SUPPORTED_CONSTRAINTS_ERROR_MESSAGE,
)
from fairlearn.postprocessing._tradeoff_curve_utilities import (
    DEGENERATE_LABELS_ERROR_MESSAGE,
)
from fairlearn.utils._input_validation import (
    _LABELS_NOT_0_1_ERROR_MESSAGE,
    _MESSAGE_SENSITIVE_FEATURES_NONE,
    _MESSAGE_X_Y_ROWS,
    _MESSAGE_Y_NONE,
)
from test.unit.input_convertors import _map_into_single_column

from .conftest import (
    ExamplePredictor,
    X_ex,
    _get_predictions_by_sensitive_feature,
    candidate_A_transforms,
    candidate_X_transforms,
    candidate_Y_transforms,
    degenerate_labels_ex,
    is_invalid_transformation,
    labels_ex,
    scores_ex,
    sensitive_feature_names_ex1,
    sensitive_features_ex1,
)


@pytest.mark.parametrize("X_transform", candidate_X_transforms)
@pytest.mark.parametrize("sensitive_features_transform", candidate_A_transforms)
@pytest.mark.parametrize("predict_method_name", ["predict", "_pmf_predict"])
@pytest.mark.parametrize("constraints", ["demographic_parity", "equalized_odds"])
def test_predict_before_fit_error(
    X_transform, sensitive_features_transform, predict_method_name, constraints
):
    X = X_transform(sensitive_features_ex1)
    sensitive_features = sensitive_features_transform(sensitive_features_ex1)
    adjusted_predictor = ThresholdOptimizer(
        estimator=ExamplePredictor(scores_ex),
        constraints=constraints,
        prefit=False,
        predict_method="predict",
    )

    with pytest.raises(ValueError, match="instance is not fitted yet"):
        getattr(adjusted_predictor, predict_method_name)(X, sensitive_features=sensitive_features)


@pytest.mark.parametrize("constraints", ["demographic_parity", "equalized_odds"])
def test_no_estimator_error(constraints):
    with pytest.raises(ValueError, match=BASE_ESTIMATOR_NONE_ERROR_MESSAGE):
        ThresholdOptimizer(constraints=constraints).fit(
            X_ex, labels_ex, sensitive_features=sensitive_features_ex1
        )


def test_constraints_not_supported():
    with pytest.raises(ValueError, match=NOT_SUPPORTED_CONSTRAINTS_ERROR_MESSAGE):
        ThresholdOptimizer(
            estimator=ExamplePredictor(scores_ex),
            constraints="UnsupportedConstraints",
            predict_method="predict",
        ).fit(X_ex, labels_ex, sensitive_features=sensitive_features_ex1)


@pytest.mark.parametrize("X", [None, X_ex])
@pytest.mark.parametrize("y", [None, labels_ex])
@pytest.mark.parametrize("sensitive_features", [None, sensitive_features_ex1])
@pytest.mark.parametrize("constraints", ["demographic_parity", "equalized_odds"])
def test_none_input_data(X, y, sensitive_features, constraints):
    adjusted_predictor = ThresholdOptimizer(
        estimator=ExamplePredictor(scores_ex),
        constraints=constraints,
        predict_method="predict",
    )

    if y is None:
        with pytest.raises(ValueError, match=re.escape(_MESSAGE_Y_NONE)):
            adjusted_predictor.fit(X, y, sensitive_features=sensitive_features)
    elif X is None:
        with pytest.raises(ValueError, match="Expected 2D array, got scalar array instead"):
            adjusted_predictor.fit(X, y, sensitive_features=sensitive_features)
    elif sensitive_features is None:
        with pytest.raises(ValueError, match=re.escape(_MESSAGE_SENSITIVE_FEATURES_NONE)):
            adjusted_predictor.fit(X, y, sensitive_features=sensitive_features)
    else:
        # skip since no arguments are None
        pass


@pytest.mark.parametrize("constraints", ["demographic_parity", "equalized_odds"])
@pytest.mark.uncollect_if(func=is_invalid_transformation)
def test_threshold_optimization_non_binary_labels(data_X_y_sf, constraints):
    non_binary_y = deepcopy(data_X_y_sf.y)
    non_binary_y[0] = 2

    adjusted_predictor = ThresholdOptimizer(
        estimator=ExamplePredictor(scores_ex),
        constraints=constraints,
        predict_method="predict",
    )

    with pytest.raises(ValueError, match=_LABELS_NOT_0_1_ERROR_MESSAGE):
        adjusted_predictor.fit(
            data_X_y_sf.X,
            non_binary_y,
            sensitive_features=data_X_y_sf.sensitive_features,
        )


_degenerate_labels_feature_name = {
    "example 1": "A",
    "example 2": "Y",
    "example 3": "A,Y",
}


@pytest.mark.parametrize("y_transform", candidate_Y_transforms)
@pytest.mark.parametrize("constraints", ["demographic_parity", "equalized_odds"])
@pytest.mark.uncollect_if(func=is_invalid_transformation)
def test_threshold_optimization_degenerate_labels(data_X_sf, y_transform, constraints):
    y = y_transform(degenerate_labels_ex)

    adjusted_predictor = ThresholdOptimizer(
        estimator=ExamplePredictor(scores_ex),
        constraints=constraints,
        predict_method="predict",
    )

    feature_name = _degenerate_labels_feature_name[data_X_sf.example_name]
    with pytest.raises(ValueError, match=DEGENERATE_LABELS_ERROR_MESSAGE.format(feature_name)):
        adjusted_predictor.fit(data_X_sf.X, y, sensitive_features=data_X_sf.sensitive_features)


@pytest.mark.parametrize("constraints", ["demographic_parity", "equalized_odds"])
@pytest.mark.uncollect_if(func=is_invalid_transformation)
def test_threshold_optimization_different_input_lengths(data_X_y_sf, constraints):
    n = len(X_ex)
    inconsistent_exception_messages = {
        "inconsistent_sklearn": "Found input variables with inconsistent numbers of samples",
        "inconsistent_pandas": "All arrays must be of the same length",
        "inconsistent_fairlearn": "X and y must have same number of rows",
    }

    empty_exception_messages = {
        "empty_sklearn": (
            "Found array with 0 sample(s) (shape=(0,)) while a minimum of 1 is required."
        ),
        "empty_pandas": "Found array with 0 sample",
        "empty_fairlearn": _MESSAGE_Y_NONE,
    }

    for permutation in [(0, 1), (1, 0)]:
        with pytest.raises(ValueError) as e:
            adjusted_predictor = ThresholdOptimizer(
                estimator=ExamplePredictor(scores_ex),
                constraints=constraints,
                predict_method="predict",
            )
            adjusted_predictor.fit(
                data_X_y_sf.X[: n - permutation[0]],
                data_X_y_sf.y[: n - permutation[1]],
                sensitive_features=data_X_y_sf.sensitive_features,
            )
        assert any(message in str(e.value) for message in inconsistent_exception_messages.values())

    # try providing empty lists in all combinations
    for permutation in [(0, n), (n, 0)]:
        adjusted_predictor = ThresholdOptimizer(
            estimator=ExamplePredictor(scores_ex),
            constraints=constraints,
            predict_method="predict",
        )
        with pytest.raises(ValueError) as e:
            adjusted_predictor.fit(
                data_X_y_sf.X[: n - permutation[0]],
                data_X_y_sf.y[: n - permutation[1]],
                sensitive_features=data_X_y_sf.sensitive_features,
            )
        assert any(message in str(e.value) for message in empty_exception_messages.values())


class PassThroughPredictor(BaseEstimator):
    def __init__(self, transform=None):
        self.transform = transform

    def fit(self, X, y=None, **kwargs):
        self.transform_ = self.transform
        return self

    def predict(self, X):
        if self.transform_ is None:
            return X[0]
        else:
            return self.transform_(X[0])


@pytest.mark.parametrize("score_transform", candidate_Y_transforms)
@pytest.mark.parametrize("y_transform", candidate_Y_transforms)
@pytest.mark.parametrize("sensitive_features_transform", candidate_A_transforms)
def test_threshold_optimization_demographic_parity(
    score_transform, y_transform, sensitive_features_transform
):
    y = y_transform(labels_ex)
    sensitive_features = sensitive_features_transform(sensitive_features_ex1)
    # PassThroughPredictor takes scores_ex as input in predict and
    # returns score_transform(scores_ex) as output
    estimator = ThresholdOptimizer(
        estimator=PassThroughPredictor(score_transform),
        constraints="demographic_parity",
        flip=True,
        predict_method="predict",
    )
    estimator.fit(pd.DataFrame(scores_ex), y, sensitive_features=sensitive_features)

    def prob_pred(sensitive_features, scores):
        return estimator._pmf_predict(pd.DataFrame(scores), sensitive_features=sensitive_features)[
            0, 1
        ]

    # For Demographic Parity we can ignore p_ignore since it's always 0.

    # sensitive feature value A
    value_for_less_than_2_5 = 0.8008
    assert np.isclose(value_for_less_than_2_5, prob_pred([sensitive_feature_names_ex1[0]], [0]))
    assert np.isclose(
        value_for_less_than_2_5, prob_pred([sensitive_feature_names_ex1[0]], [2.499])
    )
    assert prob_pred([sensitive_feature_names_ex1[0]], [2.5]) == 0
    assert prob_pred([sensitive_feature_names_ex1[0]], [100]) == 0

    # sensitive feature value B
    value_for_less_than_0_5 = 0.00133333333333
    assert np.isclose(value_for_less_than_0_5, prob_pred([sensitive_feature_names_ex1[1]], [0]))
    assert np.isclose(value_for_less_than_0_5, prob_pred([sensitive_feature_names_ex1[1]], [0.5]))
    assert prob_pred([sensitive_feature_names_ex1[1]], [0.51]) == 1
    assert prob_pred([sensitive_feature_names_ex1[1]], [1]) == 1
    assert prob_pred([sensitive_feature_names_ex1[1]], [100]) == 1

    # sensitive feature value C
    value_between_0_5_and_1_5 = 0.608
    assert prob_pred([sensitive_feature_names_ex1[2]], [0]) == 0
    assert prob_pred([sensitive_feature_names_ex1[2]], [0.5]) == 0
    assert np.isclose(
        value_between_0_5_and_1_5, prob_pred([sensitive_feature_names_ex1[2]], [0.51])
    )
    assert np.isclose(value_between_0_5_and_1_5, prob_pred([sensitive_feature_names_ex1[2]], [1]))
    assert np.isclose(
        value_between_0_5_and_1_5, prob_pred([sensitive_feature_names_ex1[2]], [1.5])
    )
    assert prob_pred([sensitive_feature_names_ex1[2]], [1.51]) == 1
    assert prob_pred([sensitive_feature_names_ex1[2]], [100]) == 1

    # Assert Demographic Parity actually holds
    predictions_by_sensitive_feature = _get_predictions_by_sensitive_feature(
        prob_pred, sensitive_features_ex1, scores_ex, labels_ex
    )

    def _average_prediction(sensitive_feature_value, predictions_by_sensitive_feature):
        relevant_predictions = predictions_by_sensitive_feature[sensitive_feature_value]
        predictions = [lp.prediction for lp in relevant_predictions]
        return np.sum(predictions) / len(relevant_predictions)

    average_probabilities_by_sensitive_feature = []
    for sensitive_feature_value in sorted(predictions_by_sensitive_feature):
        average_probabilities_by_sensitive_feature.append(
            _average_prediction(sensitive_feature_value, predictions_by_sensitive_feature)
        )
    assert np.isclose(average_probabilities_by_sensitive_feature, [0.572] * 3).all()


@pytest.mark.parametrize("score_transform", candidate_Y_transforms)
@pytest.mark.parametrize("y_transform", candidate_Y_transforms)
@pytest.mark.parametrize("sensitive_features_transform", candidate_A_transforms)
def test_threshold_optimization_equalized_odds(
    score_transform, y_transform, sensitive_features_transform
):
    y = y_transform(labels_ex)
    sensitive_features = sensitive_features_transform(sensitive_features_ex1)
    # PassThroughPredictor takes scores_ex as input in predict and
    # returns score_transform(scores_ex) as output
    estimator = ThresholdOptimizer(
        estimator=PassThroughPredictor(score_transform),
        constraints="equalized_odds",
        flip=True,
        predict_method="predict",
    )
    estimator.fit(pd.DataFrame(scores_ex), y, sensitive_features=sensitive_features)

    def prob_pred(sensitive_features, scores):
        return estimator._pmf_predict(pd.DataFrame(scores), sensitive_features=sensitive_features)[
            0, 1
        ]

    # For Equalized Odds we need to factor in that the output is calculated by
    # p_ignore * prediction_constant + (1 - p_ignore) * (p0 * pred0(x) + p1 * pred1(x))
    # with p_ignore != 0 and prediction_constant != 0 for at least some sensitive feature values.
    prediction_constant = 0.334

    # sensitive feature value A
    # p_ignore is almost 0 which means there's almost no adjustment
    p_ignore = 0.001996007984031716
    base_value = prediction_constant * p_ignore
    value_for_less_than_2_5 = base_value + (1 - p_ignore) * 0.668

    assert np.isclose(value_for_less_than_2_5, prob_pred([sensitive_feature_names_ex1[0]], [0]))
    assert np.isclose(
        value_for_less_than_2_5, prob_pred([sensitive_feature_names_ex1[0]], [2.499])
    )
    assert base_value == prob_pred([sensitive_feature_names_ex1[0]], [2.5])
    assert base_value == prob_pred([sensitive_feature_names_ex1[0]], [100])

    # sensitive feature value B
    # p_ignore is the largest among the three classes indicating a large adjustment
    p_ignore = 0.1991991991991991
    base_value = prediction_constant * p_ignore
    value_for_less_than_0_5 = base_value + (1 - p_ignore) * 0.001
    assert np.isclose(value_for_less_than_0_5, prob_pred([sensitive_feature_names_ex1[1]], [0]))
    assert np.isclose(value_for_less_than_0_5, prob_pred([sensitive_feature_names_ex1[1]], [0.5]))
    assert base_value + 1 - p_ignore == prob_pred([sensitive_feature_names_ex1[1]], [0.51])
    assert base_value + 1 - p_ignore == prob_pred([sensitive_feature_names_ex1[1]], [1])
    assert base_value + 1 - p_ignore == prob_pred([sensitive_feature_names_ex1[1]], [100])

    # sensitive feature value C
    # p_ignore is 0 which means there's no adjustment
    p_ignore = 0
    base_value = prediction_constant * p_ignore
    value_between_0_5_and_1_5 = base_value + (1 - p_ignore) * 0.501
    assert base_value == prob_pred([sensitive_feature_names_ex1[2]], [0])
    assert base_value == prob_pred([sensitive_feature_names_ex1[2]], [0.5])
    assert np.isclose(
        value_between_0_5_and_1_5, prob_pred([sensitive_feature_names_ex1[2]], [0.51])
    )
    assert np.isclose(value_between_0_5_and_1_5, prob_pred([sensitive_feature_names_ex1[2]], [1]))
    assert np.isclose(
        value_between_0_5_and_1_5, prob_pred([sensitive_feature_names_ex1[2]], [1.5])
    )
    assert base_value + 1 - p_ignore == prob_pred([sensitive_feature_names_ex1[2]], [1.51])
    assert base_value + 1 - p_ignore == prob_pred([sensitive_feature_names_ex1[2]], [100])

    # Assert Equalized Odds actually holds
    predictions_by_sensitive_feature = _get_predictions_by_sensitive_feature(
        prob_pred, sensitive_features_ex1, scores_ex, labels_ex
    )

    def _average_prediction_for_label(
        label, sensitive_feature_value, predictions_by_sensitive_feature
    ):
        relevant_predictions = predictions_by_sensitive_feature[sensitive_feature_value]
        predictions_for_label = [lp.prediction for lp in relevant_predictions if lp.label == label]
        sum_of_predictions_for_label = np.sum(predictions_for_label)
        n_predictions_for_label = len([lp for lp in relevant_predictions if lp.label == label])
        return sum_of_predictions_for_label / n_predictions_for_label

    predictions_based_on_label = {0: [], 1: []}
    for label in [0, 1]:
        for sensitive_feature_value in sorted(predictions_by_sensitive_feature):
            predictions_based_on_label[label].append(
                _average_prediction_for_label(
                    label, sensitive_feature_value, predictions_by_sensitive_feature
                )
            )

    # assert counts of positive predictions for negative labels
    assert np.isclose(predictions_based_on_label[0], [0.334] * 3).all()
    # assert counts of positive predictions for positive labels
    assert np.isclose(predictions_based_on_label[1], [0.66733333] * 3).all()


_P0 = "p0"
_P1 = "p1"
_expected_ps_demographic_parity = {
    "example 1": {_P0: 0.428, _P1: 0.572},
    "example 2": {_P0: 0.6, _P1: 0.4},
    "example 3": {_P0: 0.5, _P1: 0.5},
}


@pytest.mark.uncollect_if(func=is_invalid_transformation)
def test_threshold_optimization_demographic_parity_e2e(data_X_y_sf):
    adjusted_predictor = ThresholdOptimizer(
        estimator=ExamplePredictor(scores_ex),
        constraints="demographic_parity",
        flip=True,
        predict_method="predict",
    )
    adjusted_predictor.fit(
        data_X_y_sf.X, data_X_y_sf.y, sensitive_features=data_X_y_sf.sensitive_features
    )
    predictions = adjusted_predictor._pmf_predict(
        data_X_y_sf.X, sensitive_features=data_X_y_sf.sensitive_features
    )

    expected_ps = _expected_ps_demographic_parity[data_X_y_sf.example_name]

    # assert demographic parity
    for sensitive_feature_name in data_X_y_sf.feature_names:
        average_probs = np.average(
            predictions[
                _map_into_single_column(data_X_y_sf.sensitive_features) == sensitive_feature_name
            ],
            axis=0,
        )
        assert np.isclose(average_probs[0], expected_ps[_P0])
        assert np.isclose(average_probs[1], expected_ps[_P1])


_POS_P0 = "positive_p0"
_POS_P1 = "positive_p1"
_NEG_P0 = "negative_p0"
_NEG_P1 = "negative_p1"
_expected_ps_equalized_odds = {
    "example 1": {
        _POS_P0: 0.33266666,
        _POS_P1: 0.66733333,
        _NEG_P0: 0.666,
        _NEG_P1: 0.334,
    },
    "example 2": {_POS_P0: 0.112, _POS_P1: 0.888, _NEG_P0: 0.334, _NEG_P1: 0.666},
    "example 3": {
        _POS_P0: 0.33333333333333337,
        _POS_P1: 0.6666666666666666,
        _NEG_P0: 0.5,
        _NEG_P1: 0.5,
    },
}


@pytest.mark.uncollect_if(func=is_invalid_transformation)
def test_threshold_optimization_equalized_odds_e2e(data_X_y_sf):
    adjusted_predictor = ThresholdOptimizer(
        estimator=ExamplePredictor(scores_ex),
        constraints="equalized_odds",
        flip=True,
        predict_method="predict",
    )
    adjusted_predictor.fit(
        data_X_y_sf.X, data_X_y_sf.y, sensitive_features=data_X_y_sf.sensitive_features
    )

    predictions = adjusted_predictor._pmf_predict(
        data_X_y_sf.X, sensitive_features=data_X_y_sf.sensitive_features
    )

    expected_ps = _expected_ps_equalized_odds[data_X_y_sf.example_name]
    mapped_sensitive_features = _map_into_single_column(data_X_y_sf.sensitive_features)

    # assert equalized odds
    for a in data_X_y_sf.feature_names:
        pos_indices = (mapped_sensitive_features == a) * (labels_ex == 1)
        neg_indices = (mapped_sensitive_features == a) * (labels_ex == 0)
        average_probs_positive_indices = np.average(predictions[pos_indices], axis=0)
        average_probs_negative_indices = np.average(predictions[neg_indices], axis=0)
        assert np.isclose(average_probs_positive_indices[0], expected_ps[_POS_P0])
        assert np.isclose(average_probs_positive_indices[1], expected_ps[_POS_P1])
        assert np.isclose(average_probs_negative_indices[0], expected_ps[_NEG_P0])
        assert np.isclose(average_probs_negative_indices[1], expected_ps[_NEG_P1])


@pytest.mark.parametrize("constraints", ["demographic_parity", "equalized_odds"])
@pytest.mark.uncollect_if(func=is_invalid_transformation)
def test_predict_output_0_or_1(data_X_y_sf, constraints):
    adjusted_predictor = ThresholdOptimizer(
        estimator=ExamplePredictor(scores_ex),
        constraints=constraints,
        predict_method="predict",
    )
    adjusted_predictor.fit(
        data_X_y_sf.X, data_X_y_sf.y, sensitive_features=data_X_y_sf.sensitive_features
    )

    predictions = adjusted_predictor.predict(
        data_X_y_sf.X, sensitive_features=data_X_y_sf.sensitive_features
    )
    for prediction in predictions:
        assert prediction in [0, 1]


@pytest.mark.parametrize("constraints", ["demographic_parity", "equalized_odds"])
@pytest.mark.uncollect_if(func=is_invalid_transformation)
def test_predict_different_argument_lengths(data_X_y_sf, constraints):
    adjusted_predictor = ThresholdOptimizer(
        estimator=ExamplePredictor(scores_ex),
        constraints=constraints,
        predict_method="predict",
    )
    adjusted_predictor.fit(
        data_X_y_sf.X, data_X_y_sf.y, sensitive_features=data_X_y_sf.sensitive_features
    )

    with pytest.raises(
        ValueError,
        match=re.escape("Found input variables with inconsistent numbers of samples: [20, 19]"),
    ):
        adjusted_predictor.predict(
            data_X_y_sf.X, sensitive_features=data_X_y_sf.sensitive_features[:-1]
        )

    with pytest.raises(ValueError, match=_MESSAGE_X_Y_ROWS):
        adjusted_predictor.predict(
            data_X_y_sf.X[:-1], sensitive_features=data_X_y_sf.sensitive_features
        )


constraints_list = [
    "selection_rate_parity",
    "demographic_parity",
    "false_positive_rate_parity",
    "false_negative_rate_parity",
    "true_positive_rate_parity",
    "true_negative_rate_parity",
    "equalized_odds",
    "bad_constraints",
]

objectives_list = [
    "accuracy_score",
    "balanced_accuracy_score",
    "selection_rate",
    "true_positive_rate",
    "true_negative_rate",
    "bad_objective",
]

# For each combination of constraints and objective,
# provide the returned solution as a dictionary, or
# a string that represents the ValueError if the combination
# is invalid.
results = {
    "selection_rate_parity, accuracy_score": {
        0: {
            "p0": 0.625,
            "op0": ">",
            "thr0": 1.5,
            "p1": 0.375,
            "op1": ">",
            "thr1": -np.inf,
        },
        1: {"p0": 0.0, "op0": ">", "thr0": np.inf, "p1": 1.0, "op1": ">", "thr1": 0.5},
    },
    "selection_rate_parity, balanced_accuracy_score": {
        0: {"p0": 1.0, "op0": ">", "thr0": 1.5, "p1": 0.0, "op1": ">", "thr1": -np.inf},
        1: {"p0": 0.2, "op0": ">", "thr0": np.inf, "p1": 0.8, "op1": ">", "thr1": 0.5},
    },
    "selection_rate_parity, selection_rate": {
        0: {
            "p0": 0.0,
            "op0": ">",
            "thr0": np.inf,
            "p1": 1.0,
            "op1": ">",
            "thr1": -np.inf,
        },
        1: {
            "p0": 0.0,
            "op0": ">",
            "thr0": np.inf,
            "p1": 1.0,
            "op1": ">",
            "thr1": -np.inf,
        },
    },
    "selection_rate_parity, true_positive_rate": {
        0: {"p0": 0.0, "op0": ">", "thr0": 1.5, "p1": 1.0, "op1": ">", "thr1": -np.inf},
        1: {"p0": 0.0, "op0": ">", "thr0": 0.5, "p1": 1.0, "op1": ">", "thr1": -np.inf},
    },
    "selection_rate_parity, true_negative_rate": {
        0: {"p0": 1.0, "op0": ">", "thr0": np.inf, "p1": 0.0, "op1": ">", "thr1": 1.5},
        1: {"p0": 1.0, "op0": ">", "thr0": np.inf, "p1": 0.0, "op1": ">", "thr1": 0.5},
    },
    "selection_rate_parity, bad_objective": (
        "For selection_rate_parity only the following objectives are supported"
    ),
    "demographic_parity, accuracy_score": {
        0: {
            "p0": 0.625,
            "op0": ">",
            "thr0": 1.5,
            "p1": 0.375,
            "op1": ">",
            "thr1": -np.inf,
        },
        1: {"p0": 0.0, "op0": ">", "thr0": np.inf, "p1": 1.0, "op1": ">", "thr1": 0.5},
    },
    "demographic_parity, balanced_accuracy_score": {
        0: {"p0": 1.0, "op0": ">", "thr0": 1.5, "p1": 0.0, "op1": ">", "thr1": -np.inf},
        1: {"p0": 0.2, "op0": ">", "thr0": np.inf, "p1": 0.8, "op1": ">", "thr1": 0.5},
    },
    "demographic_parity, selection_rate": {
        0: {
            "p0": 0.0,
            "op0": ">",
            "thr0": np.inf,
            "p1": 1.0,
            "op1": ">",
            "thr1": -np.inf,
        },
        1: {
            "p0": 0.0,
            "op0": ">",
            "thr0": np.inf,
            "p1": 1.0,
            "op1": ">",
            "thr1": -np.inf,
        },
    },
    "demographic_parity, true_positive_rate": {
        0: {"p0": 0.0, "op0": ">", "thr0": 1.5, "p1": 1.0, "op1": ">", "thr1": -np.inf},
        1: {"p0": 0.0, "op0": ">", "thr0": 0.5, "p1": 1.0, "op1": ">", "thr1": -np.inf},
    },
    "demographic_parity, true_negative_rate": {
        0: {"p0": 1.0, "op0": ">", "thr0": np.inf, "p1": 0.0, "op1": ">", "thr1": 1.5},
        1: {"p0": 1.0, "op0": ">", "thr0": np.inf, "p1": 0.0, "op1": ">", "thr1": 0.5},
    },
    "demographic_parity, bad_objective": (
        "For demographic_parity only the following objectives are supported"
    ),
    "false_positive_rate_parity, accuracy_score": {
        0: {"p0": 1.0, "op0": ">", "thr0": 1.5, "p1": 0.0, "op1": ">", "thr1": -np.inf},
        1: {"p0": 1.0, "op0": ">", "thr0": 0.5, "p1": 0.0, "op1": ">", "thr1": -np.inf},
    },
    "false_positive_rate_parity, balanced_accuracy_score": {
        0: {"p0": 1.0, "op0": ">", "thr0": 1.5, "p1": 0.0, "op1": ">", "thr1": -np.inf},
        1: {"p0": 1.0, "op0": ">", "thr0": 0.5, "p1": 0.0, "op1": ">", "thr1": -np.inf},
    },
    "false_positive_rate_parity, selection_rate": {
        0: {"p0": 0.0, "op0": ">", "thr0": 1.5, "p1": 1.0, "op1": ">", "thr1": -np.inf},
        1: {"p0": 0.0, "op0": ">", "thr0": 0.5, "p1": 1.0, "op1": ">", "thr1": -np.inf},
    },
    "false_positive_rate_parity, true_positive_rate": {
        0: {"p0": 0.0, "op0": ">", "thr0": 1.5, "p1": 1.0, "op1": ">", "thr1": -np.inf},
        1: {"p0": 0.0, "op0": ">", "thr0": 0.5, "p1": 1.0, "op1": ">", "thr1": -np.inf},
    },
    "false_positive_rate_parity, true_negative_rate": {
        0: {
            "p0": 1.0,
            "op0": ">",
            "thr0": np.inf,
            "p1": 0.0,
            "op1": ">",
            "thr1": -np.inf,
        },
        1: {
            "p0": 1.0,
            "op0": ">",
            "thr0": np.inf,
            "p1": 0.0,
            "op1": ">",
            "thr1": -np.inf,
        },
    },
    "false_positive_rate_parity, bad_objective": (
        "For false_positive_rate_parity only the following objectives are supported"
    ),
    "false_negative_rate_parity, accuracy_score": {
        0: {"p0": 1.0, "op0": ">", "thr0": -np.inf, "p1": 0.0, "op1": ">", "thr1": 1.5},
        1: {"p0": 1.0, "op0": ">", "thr0": 0.5, "p1": 0.0, "op1": ">", "thr1": np.inf},
    },
    "false_negative_rate_parity, balanced_accuracy_score": {
        0: {"p0": 0.0, "op0": ">", "thr0": -np.inf, "p1": 1.0, "op1": ">", "thr1": 1.5},
        1: {
            "p0": 0.75,
            "op0": ">",
            "thr0": 0.5,
            "p1": 0.25,
            "op1": ">",
            "thr1": np.inf,
        },
    },
    "false_negative_rate_parity, selection_rate": {
        0: {"p0": 1.0, "op0": ">", "thr0": -np.inf, "p1": 0.0, "op1": ">", "thr1": 0.5},
        1: {
            "p0": 1.0,
            "op0": ">",
            "thr0": -np.inf,
            "p1": 0.0,
            "op1": ">",
            "thr1": np.inf,
        },
    },
    "false_negative_rate_parity, true_positive_rate": {
        0: {
            "p0": 1.0,
            "op0": ">",
            "thr0": -np.inf,
            "p1": 0.0,
            "op1": ">",
            "thr1": np.inf,
        },
        1: {"p0": 1.0, "op0": ">", "thr0": 0.5, "p1": 0.0, "op1": ">", "thr1": np.inf},
    },
    "false_negative_rate_parity, true_negative_rate": {
        0: {"p0": 0.0, "op0": ">", "thr0": -np.inf, "p1": 1.0, "op1": ">", "thr1": 1.5},
        1: {
            "p0": 0.75,
            "op0": ">",
            "thr0": 0.5,
            "p1": 0.25,
            "op1": ">",
            "thr1": np.inf,
        },
    },
    "false_negative_rate_parity, bad_objective": (
        "For false_negative_rate_parity only the following objectives are supported"
    ),
    "true_positive_rate_parity, accuracy_score": {
        0: {"p0": 0.0, "op0": ">", "thr0": 1.5, "p1": 1.0, "op1": ">", "thr1": -np.inf},
        1: {"p0": 0.0, "op0": ">", "thr0": np.inf, "p1": 1.0, "op1": ">", "thr1": 0.5},
    },
    "true_positive_rate_parity, balanced_accuracy_score": {
        0: {"p0": 0.0, "op0": ">", "thr0": np.inf, "p1": 1.0, "op1": ">", "thr1": 1.5},
        1: {
            "p0": 0.25,
            "op0": ">",
            "thr0": np.inf,
            "p1": 0.75,
            "op1": ">",
            "thr1": 0.5,
        },
    },
    "true_positive_rate_parity, selection_rate": {
        0: {"p0": 0.0, "op0": ">", "thr0": 0.5, "p1": 1.0, "op1": ">", "thr1": -np.inf},
        1: {
            "p0": 0.0,
            "op0": ">",
            "thr0": np.inf,
            "p1": 1.0,
            "op1": ">",
            "thr1": -np.inf,
        },
    },
    "true_positive_rate_parity, true_positive_rate": {
        0: {
            "p0": 0.0,
            "op0": ">",
            "thr0": np.inf,
            "p1": 1.0,
            "op1": ">",
            "thr1": -np.inf,
        },
        1: {
            "p0": 0.0,
            "op0": ">",
            "thr0": np.inf,
            "p1": 1.0,
            "op1": ">",
            "thr1": -np.inf,
        },
    },
    "true_positive_rate_parity, true_negative_rate": {
        0: {"p0": 1.0, "op0": ">", "thr0": np.inf, "p1": 0.0, "op1": ">", "thr1": 1.5},
        1: {"p0": 1.0, "op0": ">", "thr0": np.inf, "p1": 0.0, "op1": ">", "thr1": 0.5},
    },
    "true_positive_rate_parity, bad_objective": (
        "For true_positive_rate_parity only the following objectives are supported"
    ),
    "true_negative_rate_parity, accuracy_score": {
        0: {"p0": 0.0, "op0": ">", "thr0": -np.inf, "p1": 1.0, "op1": ">", "thr1": 1.5},
        1: {"p0": 0.0, "op0": ">", "thr0": -np.inf, "p1": 1.0, "op1": ">", "thr1": 0.5},
    },
    "true_negative_rate_parity, balanced_accuracy_score": {
        0: {"p0": 0.0, "op0": ">", "thr0": -np.inf, "p1": 1.0, "op1": ">", "thr1": 1.5},
        1: {"p0": 0.0, "op0": ">", "thr0": -np.inf, "p1": 1.0, "op1": ">", "thr1": 0.5},
    },
    "true_negative_rate_parity, selection_rate": {
        0: {"p0": 1.0, "op0": ">", "thr0": -np.inf, "p1": 0.0, "op1": ">", "thr1": 1.5},
        1: {"p0": 1.0, "op0": ">", "thr0": -np.inf, "p1": 0.0, "op1": ">", "thr1": 0.5},
    },
    "true_negative_rate_parity, true_positive_rate": {
        0: {"p0": 1.0, "op0": ">", "thr0": -np.inf, "p1": 0.0, "op1": ">", "thr1": 1.5},
        1: {"p0": 1.0, "op0": ">", "thr0": -np.inf, "p1": 0.0, "op1": ">", "thr1": 0.5},
    },
    "true_negative_rate_parity, true_negative_rate": {
        0: {"p0": 0.0, "op0": ">", "thr0": 0.5, "p1": 1.0, "op1": ">", "thr1": 1.5},
        1: {"p0": 0.0, "op0": ">", "thr0": -np.inf, "p1": 1.0, "op1": ">", "thr1": 0.5},
    },
    "true_negative_rate_parity, bad_objective": (
        "For true_negative_rate_parity only the following objectives are supported"
    ),
    "equalized_odds, accuracy_score": {
        0: {
            "p_ignore": 0.0,
            "prediction_constant": 0.0,
            "p0": 1.0,
            "op0": ">",
            "thr0": 1.5,
            "p1": 0.0,
            "op1": ">",
            "thr1": -np.inf,
        },
        1: {
            "p_ignore": 0.25,
            "prediction_constant": 0.0,
            "p0": 1.0,
            "op0": ">",
            "thr0": 0.5,
            "p1": 0.0,
            "op1": ">",
            "thr1": -np.inf,
        },
    },
    "equalized_odds, balanced_accuracy_score": {
        0: {
            "p_ignore": 0.0,
            "prediction_constant": 0.0,
            "p0": 1.0,
            "op0": ">",
            "thr0": 1.5,
            "p1": 0.0,
            "op1": ">",
            "thr1": -np.inf,
        },
        1: {
            "p_ignore": 0.25,
            "prediction_constant": 0.0,
            "p0": 1.0,
            "op0": ">",
            "thr0": 0.5,
            "p1": 0.0,
            "op1": ">",
            "thr1": -np.inf,
        },
    },
    "equalized_odds, selection_rate": (
        "For equalized_odds only the following objectives are supported"
    ),
    "equalized_odds, true_positive_rate": (
        "For equalized_odds only the following objectives are supported"
    ),
    "equalized_odds, true_negative_rate": (
        "For equalized_odds only the following objectives are supported"
    ),
    "equalized_odds, bad_objective": (
        "For equalized_odds only the following objectives are supported"
    ),
    "bad_constraints, accuracy_score": "Currently only the following constraints are supported",
    "bad_constraints, balanced_accuracy_score": (
        "Currently only the following constraints are supported"
    ),
    "bad_constraints, selection_rate": "Currently only the following constraints are supported",
    "bad_constraints, true_positive_rate": (
        "Currently only the following constraints are supported"
    ),
    "bad_constraints, true_negative_rate": (
        "Currently only the following constraints are supported"
    ),
    "bad_constraints, bad_objective": "Currently only the following constraints are supported",
}

PREC = 1e-6


@pytest.mark.parametrize("constraints", constraints_list)
@pytest.mark.parametrize("objective", objectives_list)
def test_constraints_objective_pairs(constraints, objective):
    X = pd.Series([0, 1, 2, 3, 4, 0, 1, 2, 3]).to_frame()
    sf = pd.Series([0, 0, 0, 0, 0, 1, 1, 1, 1])
    y = pd.Series([1, 0, 1, 1, 1, 0, 1, 1, 1])
    thr_optimizer = ThresholdOptimizer(
        estimator=PassThroughPredictor(),
        constraints=constraints,
        objective=objective,
        grid_size=20,
        predict_method="predict",
    )
    expected = results[constraints + ", " + objective]
    if isinstance(expected, str):
        with pytest.raises(ValueError) as error_info:
            thr_optimizer.fit(X, y, sensitive_features=sf)
        assert str(error_info.value).startswith(expected)
    else:
        thr_optimizer.fit(X, y, sensitive_features=sf)
        res = thr_optimizer.interpolated_thresholder_.interpolation_dict
        for key in [0, 1]:
            assert res[key]["p0"] == pytest.approx(expected[key]["p0"], PREC)
            assert res[key]["operation0"]._operator == expected[key]["op0"]
            assert res[key]["operation0"]._threshold == pytest.approx(expected[key]["thr0"], PREC)
            assert res[key]["p1"] == pytest.approx(expected[key]["p1"], PREC)
            assert res[key]["operation1"]._operator == expected[key]["op1"]
            assert res[key]["operation1"]._threshold == pytest.approx(expected[key]["thr1"], PREC)
            if "p_ignore" in expected[key]:
                assert res[key]["p_ignore"] == pytest.approx(expected[key]["p_ignore"], PREC)
                assert res[key]["prediction_constant"] == pytest.approx(
                    expected[key]["prediction_constant"], PREC
                )
            else:
                assert "p_ignore" not in res[key]


@pytest.mark.parametrize(
    "predict_method", ["predict", "decision_function", "predict_proba", "auto"]
)
def test_predict_method(predict_method):
    class Dummy(BaseEstimator, ClassifierMixin):
        def fit(self, X, y):
            return self

        def predict(self, X):
            raise Exception("predict")

        def predict_proba(self, X):
            raise Exception("predict_proba")

        def decision_function(self, X):
            raise Exception("decision_function")

    X, y = make_classification()
    sensitive_feature = np.random.randint(0, 2, len(y))
    clf = ThresholdOptimizer(estimator=Dummy(), predict_method=predict_method)
    exception = "predict_proba" if predict_method == "auto" else predict_method
    with pytest.raises(Exception, match=exception):
        clf.fit(X, y, sensitive_features=sensitive_feature)


def test_ThresholdOptimize_handles_X_with_ndims_greater_than_2() -> None:
    class DummyEstimator(BaseEstimator, ClassifierMixin):
        def fit(self, X, y, **kwargs):
            self.fitted_ = True
            return self

        def predict(self, X):
            return np.array([0, 1] * (len(X) // 2))

        def predict_proba(self, X):
            return np.array([[0.6, 0.4], [0.4, 0.6]] * (len(X) // 2))

    X = np.random.rand(10, 5, 3)
    y = np.array([0, 1] * 5)
    sensitive_features = ["A"] * 5 + ["B"] * 5

    threshold_optimizer = ThresholdOptimizer(
        estimator=DummyEstimator(), grid_size=10, prefit=False
    )

    with does_not_raise():
        threshold_optimizer.fit(X, y, sensitive_features=sensitive_features)
        threshold_optimizer.predict(X, sensitive_features=sensitive_features)


# -------------------------------------------------------------------------
# Additional edge-case tests for ThresholdOptimizer
# These tests focus on edge scenarios that were previously untested:
#   1) single sensitive feature group
#   2) prefit estimator behavior
#   3) floating-point tie thresholds
#   4) support for X with ndim > 2 (e.g., image-like tensors)
# -------------------------------------------------------------------------


def test_all_sensitive_features_one_group():
    """All points belong to the same sensitive feature group."""
    X = pd.DataFrame(np.arange(10).reshape(-1, 1))
    y = pd.Series([0, 1] * 5)
    sf = pd.Series([0] * 10)  # only one sensitive group

    thr_optimizer = ThresholdOptimizer(
        estimator=PassThroughPredictor(),
        constraints="demographic_parity",
        grid_size=5,
    )

    thr_optimizer.fit(X, y, sensitive_features=sf)
    preds = thr_optimizer.predict(X, sensitive_features=sf)

    # still must produce binary predictions
    assert set(preds).issubset({0, 1})


@pytest.mark.parametrize("constraints", ["demographic_parity", "equalized_odds"])
def test_predict_unseen_sensitive_feature_value(constraints):
    """Groups that were not seen during fit have no threshold, so predict raises."""
    X = pd.DataFrame(np.arange(8).reshape(-1, 1))
    y = pd.Series([0, 1] * 4)
    sf = pd.Series(["a", "a", "b", "b"] * 2)

    thr_optimizer = ThresholdOptimizer(
        estimator=PassThroughPredictor(),
        constraints=constraints,
        grid_size=5,
    )
    thr_optimizer.fit(X, y, sensitive_features=sf)

    sf_new = pd.Series(["a", "c", "b", "c"])
    msg = "No threshold is available for the sensitive feature values ['c']."
    with pytest.raises(ValueError, match=re.escape(msg)):
        thr_optimizer.predict(X.iloc[:4], sensitive_features=sf_new)
    with pytest.raises(ValueError, match=re.escape(msg)):
        thr_optimizer._pmf_predict(X.iloc[:4], sensitive_features=sf_new)

    # groups seen during fit still work
    preds = thr_optimizer.predict(X.iloc[:4], sensitive_features=sf.iloc[:4])
    assert set(preds).issubset({0, 1})


def test_prefit_estimator_small_grid():
    """Check that prefit=True path works and supports small grid sizes."""
    X = pd.DataFrame(np.arange(6).reshape(-1, 1))
    y = pd.Series([0, 1, 0, 1, 1, 0])
    sf = pd.Series([0, 0, 1, 1, 0, 1])

    base_est = PassThroughPredictor()
    base_est.fit(X, y)

    thr_optimizer = ThresholdOptimizer(
        estimator=base_est,
        constraints="equalized_odds",
        grid_size=2,
        prefit=True,
    )

    thr_optimizer.fit(X, y, sensitive_features=sf)
    preds = thr_optimizer.predict(X, sensitive_features=sf)

    assert set(preds).issubset({0, 1})


def test_threshold_optimizer_tie_thresholds():
    """Handle ties in threshold values without numerical instability."""
    X = pd.DataFrame([0.5, 0.5, 0.5, 1.0, 1.0, 1.0])
    y = pd.Series([0, 1, 0, 1, 0, 1])
    sf = pd.Series([0, 0, 1, 1, 0, 1])

    thr_optimizer = ThresholdOptimizer(
        estimator=PassThroughPredictor(),
        constraints="demographic_parity",
        grid_size=3,
    )

    thr_optimizer.fit(X, y, sensitive_features=sf)
    preds = thr_optimizer.predict(X, sensitive_features=sf)

    assert set(preds).issubset({0, 1})


def test_threshold_optimizer_works_with_3d_X():
    # 3-D feature array (e.g., images or time-series windows)
    rng = np.random.RandomState(42)
    X = rng.rand(20, 3, 2)  # shape = (n_samples, dim1, dim2)

    y = rng.randint(0, 2, size=20)
    sensitive_features = rng.randint(0, 2, size=20)

    # simple score function
    scores = rng.rand(20)

    # ThresholdOptimizer should handle 3-D X inputs without shape errors
    # The estimator is already prefit; behavior should not depend on X dimensionality
    class DummyEstimator(BaseEstimator):
        def fit(self, X, y=None):
            # mark as fitted
            self.fitted_ = True
            return self

        def predict(self, X):
            return np.zeros(X.shape[0], dtype=int)

        def predict_proba(self, X):
            p0 = np.zeros(X.shape[0])
            p1 = np.ones(X.shape[0])
            return np.vstack([p0, p1]).T

    # prefit the estimator
    est = DummyEstimator()
    est.fit(np.zeros((1, 1)), np.zeros(1))  # dummy fit

    postprocessor = ThresholdOptimizer(
        estimator=est,
        constraints="demographic_parity",
        prefit=True,
    )

    postprocessor.fit(
        X=X,
        y=y,
        sensitive_features=sensitive_features,
        predicted_scores=scores,
    )

    # predict should run without error on 3-D X
    preds = postprocessor.predict(
        X=X,
        sensitive_features=sensitive_features,
    )

    assert len(preds) == len(y)


def _expected_objective(objective, y, p_positive):
    """Evaluate an objective on the expected predictions of a randomized classifier."""
    tpr = p_positive[y == 1].mean()
    tnr = 1 - p_positive[y == 0].mean()
    return {
        "accuracy_score": np.mean(np.where(y == 1, p_positive, 1 - p_positive)),
        "balanced_accuracy_score": 0.5 * (tpr + tnr),
        "true_positive_rate": tpr,
        "true_negative_rate": tnr,
    }[objective]


@pytest.mark.parametrize(
    "constraints",
    [
        "demographic_parity",
        "false_positive_rate_parity",
        "false_negative_rate_parity",
        "true_positive_rate_parity",
        "true_negative_rate_parity",
    ],
)
@pytest.mark.parametrize("objective", ["accuracy_score", "balanced_accuracy_score"])
def test_threshold_optimization_maximizes_overall_objective(constraints, objective):
    """The selected point maximizes the objective on the whole dataset, not a group average."""
    rng = np.random.RandomState(0)
    sf = np.array([0] * 300 + [1] * 100)
    y = (rng.rand(400) < np.where(sf == 0, 0.05, 0.5)).astype(int)
    scores = np.clip(rng.normal(0.35 + 0.3 * y + 0.1 * sf, 0.15), 0, 1)
    X = pd.DataFrame(scores)

    thr_optimizer = ThresholdOptimizer(
        estimator=PassThroughPredictor(),
        constraints=constraints,
        objective=objective,
        grid_size=50,
        predict_method="predict",
    )
    thr_optimizer.fit(X, y, sensitive_features=sf)
    p_positive = thr_optimizer._pmf_predict(X, sensitive_features=sf)[:, 1]
    selected = _expected_objective(objective, y, p_positive)

    # Every grid point of the strict constraint is a feasible alternative.
    best = -np.inf
    for i in range(len(thr_optimizer._x_grid)):
        p_positive = np.zeros(len(y))
        for group, curve in thr_optimizer._tradeoff_curve.items():
            point = curve.iloc[i]
            in_group = sf == group
            p_positive[in_group] = point.p0 * point.operation0(scores[in_group]) + (
                point.p1 * point.operation1(scores[in_group])
            )
        best = max(best, _expected_objective(objective, y, p_positive))
    assert selected == pytest.approx(best)
    assert thr_optimizer._y_best == pytest.approx(selected)


@pytest.mark.parametrize("objective", ["accuracy_score", "balanced_accuracy_score"])
def test_relaxed_threshold_optimization_reports_overall_objective(objective):
    rng = np.random.RandomState(0)
    sf = np.array([0] * 300 + [1] * 100)
    y = (rng.rand(400) < np.where(sf == 0, 0.05, 0.5)).astype(int)
    scores = np.clip(rng.normal(0.35 + 0.3 * y + 0.1 * sf, 0.15), 0, 1)
    X = pd.DataFrame(scores)

    thr_optimizer = ThresholdOptimizer(
        estimator=PassThroughPredictor(),
        constraints="demographic_parity",
        objective=objective,
        grid_size=50,
        predict_method="predict",
        tol=0.1,
    )
    thr_optimizer.fit(X, y, sensitive_features=sf)
    p_positive = thr_optimizer._pmf_predict(X, sensitive_features=sf)[:, 1]
    assert thr_optimizer._y_best == pytest.approx(_expected_objective(objective, y, p_positive))
