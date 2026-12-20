# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

import numpy as np
import pytest

import fairlearn.metrics as metrics
from fairlearn.metrics._base_metrics import _EMPTY_INPUT_PREDICTIONS_ERROR_MESSAGE


def test_selection_rate_empty():
    with pytest.raises(ValueError) as exc:
        _ = metrics.selection_rate([], [])
    assert exc.value.args[0] == _EMPTY_INPUT_PREDICTIONS_ERROR_MESSAGE


@pytest.mark.parametrize(
    ("y_true", "y_pred", "expected"),
    (
        ([1], [1], 1),
        ([0], [1], 1),
        ([1], [0], 0),
        ([0], [0], 0),
        (1, 1, 1),
        (0, 0, 0),
        (0, 1, 1),
        (1, 0, 0),
        ([False], [False], 0),
        ([True], [True], 1),
        (False, False, 0),
        (True, True, 1),
    ),
)
def test_selection_rate_single_element(y_true, y_pred, expected):
    assert expected == metrics.selection_rate(y_true, y_pred)


def test_selection_rate_unweighted():
    y_true = [0, 0, 0, 0, 0, 0, 0, 0]
    y_pred = [0, 0, 0, 1, 1, 1, 1, 1]

    result = metrics.selection_rate(y_true, y_pred)

    assert result == 0.625


def test_selection_rate_weighted():
    y_true = [0, 0, 0, 0, 0, 0, 0, 0]
    y_pred = [0, 1, 1, 0, 0, 0, 0, 0]
    weight = [1, 2, 3, 4, 1, 2, 1, 2]

    result = metrics.selection_rate(y_true, y_pred, sample_weight=weight)

    assert result == 0.3125


@pytest.mark.parametrize("y_pred", [[1], [0]])
def test_selection_rate_weighted_single_element_is_scalar(y_pred):
    result = metrics.selection_rate([1], y_pred, sample_weight=[2])

    assert np.ndim(result) == 0
    assert result == y_pred[0]


def test_demographic_parity_difference_weighted_with_single_member_group():
    # Group "b" has a single sample. Its selection rate must be a scalar, or
    # the between-groups difference comes out wrong.
    y_true = [0, 1, 1, 0]
    y_pred = [1, 0, 1, 1]
    sensitive_features = ["a", "a", "a", "b"]
    weight = [1, 1, 2, 3]

    mf = metrics.MetricFrame(
        metrics=metrics.selection_rate,
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive_features,
        sample_params={"sample_weight": weight},
    )
    assert mf.by_group.to_dict() == {"a": 0.75, "b": 1.0}

    result = metrics.demographic_parity_difference(
        y_true, y_pred, sensitive_features=sensitive_features, sample_weight=weight
    )
    assert result == pytest.approx(0.25)


def test_selection_rate_non_numeric():
    a = "a"
    b = "b"
    y_true = [a, b, a, b, a, b, a, b]
    y_pred = [a, a, a, b, b, b, a, a]

    result = metrics.selection_rate(y_true, y_pred, pos_label=b)

    assert result == 0.375


def test_weighted_metrics_do_not_overflow_on_huge_finite_weights():
    # Weighted rates are invariant to rescaling all weights, so finite
    # weights whose sum overflows float64 must still give the exact rate.
    huge = [1e308, 1e308]
    assert metrics.selection_rate([0, 0], [1, 1], sample_weight=huge) == 1.0
    assert metrics.selection_rate([0, 0], [1, 0], sample_weight=huge) == 0.5
    assert metrics.mean_prediction([0, 0], [1, 0], sample_weight=huge) == 0.5
    assert metrics.true_positive_rate([1, 1], [1, 1], sample_weight=huge) == 1.0
    assert metrics.true_negative_rate([0, 0], [0, 1], sample_weight=huge) == 0.5
    assert metrics.false_positive_rate([0, 0], [1, 0], sample_weight=huge) == 0.5
    assert metrics.false_negative_rate([1, 1], [0, 1], sample_weight=huge) == 0.5

    # Large integer weights must not overflow in integer arithmetic either.
    int_weights = np.array([2**62, 2**62], dtype=np.int64)
    assert metrics.selection_rate([0, 0], [1, 0], sample_weight=int_weights) == 0.5

    # Accumulated integer weights and arbitrary precision integer weights.
    accumulated = np.array([2**53] * 1025, dtype=np.int64)
    assert metrics.mean_prediction([1] * 1025, [1] * 1025, sample_weight=accumulated) == 1.0
    object_weights = [10**400, 10**400]
    assert metrics.true_positive_rate([1, 0], [1, 0], sample_weight=object_weights) == 1.0
    assert metrics.selection_rate([0, 0], [1, 0], sample_weight=object_weights) == 0.5

    # Narrow dtypes accumulate in their own dtype, so even small weights
    # can overflow the dot product and the sum.
    y_pred = [1] * 33 + [0] * 7
    small_int_weights = np.full(40, 4, dtype=np.int8)
    assert (
        metrics.selection_rate([0] * 40, y_pred, sample_weight=small_int_weights)
        == 0.825
    )
    assert (
        metrics.mean_prediction([0] * 40, y_pred, sample_weight=small_int_weights)
        == 0.825
    )
    uint8_weights = np.full(40, 10, dtype=np.uint8)
    assert metrics.selection_rate([0] * 40, y_pred, sample_weight=uint8_weights) == 0.825
    float16_weights = np.full(40, 60000, dtype=np.float16)
    assert (
        metrics.selection_rate([0] * 40, y_pred, sample_weight=float16_weights) == 0.825
    )
    float32_weights = np.full(40, 1e38, dtype=np.float32)
    assert metrics.selection_rate(
        [0] * 40, y_pred, sample_weight=float32_weights
    ) == pytest.approx(0.825)

    # Large predictions with large weights must not overflow the dot product.
    assert metrics.mean_prediction([0, 0], [1e308, 1e308], sample_weight=huge) == 1e308
    # Mixed magnitude weights keep the small weight contribution.
    assert metrics.mean_prediction(
        [0, 0], [0, 1e308], sample_weight=[1e308, 1.0]
    ) == pytest.approx(1.0)

    # The derived fairness metrics inherit the fix through the base metrics.
    assert (
        metrics.demographic_parity_difference(
            [1, 0, 1, 0],
            [1, 1, 0, 0],
            sensitive_features=[0, 0, 1, 1],
            sample_weight=[1e308, 1e308, 1, 1],
        )
        == 1.0
    )
    assert (
        metrics.equalized_odds_difference(
            [1, 1, 0, 0, 1, 0],
            [1, 1, 0, 0, 1, 0],
            sensitive_features=[0, 0, 0, 0, 1, 1],
            sample_weight=[1e308, 1e308, 1, 1, 1, 1],
        )
        == 0.0
    )
