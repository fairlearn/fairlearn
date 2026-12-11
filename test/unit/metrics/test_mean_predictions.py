# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

import pytest

import fairlearn.metrics as metrics


def test_mean_prediction_unweighted():
    y_pred = [0, 1, 2, 3, 4]
    y_true = None

    result = metrics.mean_prediction(y_true, y_pred)

    assert result == 2


def test_mean_prediction_single():
    y_pred = [42]
    y_true = None

    result = metrics.mean_prediction(y_true, y_pred)

    assert result == 42


def test_mean_prediction_weighted():
    y_pred = [0, 1, 2, 3, 4]
    y_true = None
    weight = [8, 2, 1, 2, 1]

    result = metrics.mean_prediction(y_true, y_pred, weight)

    assert result == 1


def test_mean_prediction_weighted_single():
    y_pred = [42]
    y_true = None
    weight = [2]

    result = metrics.mean_prediction(y_true, y_pred, weight)

    assert result == 42


@pytest.mark.parametrize(
    "weight",
    (
        [-1, 2],
        [float("nan"), 1],
        [float("inf"), 1],
        [0, 0],
        [1],
    ),
)
def test_mean_prediction_invalid_sample_weight(weight):
    with pytest.raises(ValueError, match="sample_weight|Sample weights|inconsistent"):
        metrics.mean_prediction(None, [1, 2], sample_weight=weight)
