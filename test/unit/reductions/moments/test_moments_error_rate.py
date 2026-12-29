# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

import numpy as np
import pandas as pd
import pytest

from fairlearn.reductions import ErrorRate, ErrorRateParity
from fairlearn.reductions._moments.error_rate import _MESSAGE_BAD_COSTS

BAD_COSTS_EXAMPLES = [
    {"fp": 0.0, "fn": 0.0},
    {"fp": -1.0, "fn": 1.0},
    {"fp": 1.0, "fn": -1.0},
    {},
    {"FP": 1.0, "FN": 1.0},
    {"fp": 1.0},
    {"fn": 1.0},
]


@pytest.mark.parametrize("bad_costs", BAD_COSTS_EXAMPLES)
def test_bad_costs(bad_costs):
    with pytest.raises(ValueError) as execInfo:
        _ = ErrorRate(costs=bad_costs)
        assert _MESSAGE_BAD_COSTS in execInfo.value.args[0]


@pytest.fixture
def error_rate_parity():
    moment = ErrorRateParity()
    y = np.array([0, 1, 0, 1], dtype=np.uint8)
    moment.load_data(np.zeros((4, 1)), y, sensitive_features=["a", "a", "b", "b"])
    return moment


def test_gamma_with_unsigned_labels(error_rate_parity):
    gamma = error_rate_parity.gamma(lambda _: np.array([0, 1, 0, 0]))

    # Error rates are 0 in group a, 1/2 in group b and 1/4 overall.
    assert gamma["+", "all", "a"] == -0.25
    assert gamma["+", "all", "b"] == 0.25


def test_signed_weights_with_unsigned_labels(error_rate_parity):
    lambda_vec = pd.Series(0.0, index=error_rate_parity.index)
    lambda_vec["+", "all", "a"] = 1.0

    weights = error_rate_parity.signed_weights(lambda_vec)
    np.testing.assert_array_equal(weights, [-1, 1, 1, -1])


def test_error_rate_gamma_with_unsigned_labels_and_predictions():
    moment = ErrorRate(costs={"fp": 2.0, "fn": 1.0})
    y = np.array([0, 0, 1, 1], dtype=np.uint8)
    moment.load_data(np.zeros((4, 1)), y, sensitive_features=["a", "a", "b", "b"])

    gamma = moment.gamma(lambda _: np.array([1, 0, 1, 0], dtype=np.uint8))

    # One false positive (cost 2) and one false negative (cost 1) over 4 samples.
    assert gamma["all"] == 0.75
