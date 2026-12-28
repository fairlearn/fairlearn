# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from fairlearn.reductions import AbsoluteLoss, BoundedGroupLoss, MeanLoss, SquareLoss, ZeroOneLoss
from test.unit.reductions.grid_search.utilities import _quick_data


class TestBoundedGroupLoss:
    def test_eps(self):
        X, Y, A = _quick_data()
        eps = 0.01
        self.estimator = LinearRegression().fit(X, Y)

        def predictor(x):
            return self.estimator.predict(x)

        self.disparity_criterion = BoundedGroupLoss(SquareLoss(-np.inf, np.inf), upper_bound=eps)
        self.disparity_criterion.load_data(X, Y, sensitive_features=A)
        bnd = self.disparity_criterion.bound()
        loss_eps = self.disparity_criterion.gamma(predictor) - bnd
        loss = self.disparity_criterion.gamma(predictor)
        assert np.all(np.isclose(loss - eps, loss_eps))

    def test_bgl_gpa_data(self):
        names = [
            "gender",
            "physics",
            "biology",
            "history",
            "second_language",
            "geography",
            "literature",
            "portuguese",
            "math",
            "chemistry",
            "gpa",
        ]
        data = pd.DataFrame(
            np.array(
                [
                    [
                        0,
                        622.6,
                        491.56,
                        439.93,
                        707.64,
                        663.65,
                        557.09,
                        711.37,
                        731.31,
                        509.8,
                        1.33333,
                    ],
                    [
                        1,
                        538,
                        490.58,
                        406.59,
                        529.05,
                        532.28,
                        447.23,
                        527.58,
                        379.14,
                        488.64,
                        2.98333,
                    ],
                    [
                        1,
                        455.18,
                        440,
                        570.86,
                        417.54,
                        453.53,
                        425.87,
                        475.63,
                        476.11,
                        407.15,
                        1.97333,
                    ],
                    [
                        0,
                        756.91,
                        679.62,
                        531.28,
                        583.63,
                        534.42,
                        521.4,
                        592.41,
                        783.76,
                        588.26,
                        2.53333,
                    ],
                    [
                        1,
                        584.54,
                        649.84,
                        637.43,
                        609.06,
                        670.46,
                        515.38,
                        572.52,
                        581.25,
                        529.04,
                        1.58667,
                    ],
                    [
                        1,
                        325.99,
                        466.74,
                        597.06,
                        554.43,
                        535.77,
                        717.03,
                        477.6,
                        503.82,
                        422.92,
                        1.66667,
                    ],
                    [
                        0,
                        622.6,
                        587.04,
                        598.85,
                        603.32,
                        690.7,
                        652.86,
                        533.05,
                        755.3,
                        628.73,
                        3.72333,
                    ],
                    [
                        1,
                        527.65,
                        559.99,
                        758.37,
                        669.71,
                        645.62,
                        648.67,
                        539.23,
                        470.78,
                        486.13,
                        3.08333,
                    ],
                ]
            ),
            columns=names,
        )
        X = data.iloc[:, :-1]
        A = X.gender
        del X["gender"]

        X = X.subtract(X.min(axis=0)).divide(X.max(axis=0) - X.min(axis=0))
        assert np.all(X.max(axis=0) == 1)
        assert np.all(X.min(axis=0) == 0)

        X["gender"] = A
        Y = data.gpa
        y = data.gpa
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        A_train = X_train.gender
        A_test = X_test.gender
        del X_train["gender"]
        del X_test["gender"]

        X_train = X_train.reset_index(drop=True)
        X_test = X_test.reset_index(drop=True)
        A_train = A_train.reset_index(drop=True)
        A_test = A_test.reset_index(drop=True)
        y_train = y_train.reset_index(drop=True)
        y_test = y_test.reset_index(drop=True)

        estimator = LinearRegression().fit(X, Y)

        def predictor(x):
            return estimator.predict(x)

        eps = 0.05

        disparity_criterion = BoundedGroupLoss(SquareLoss(-np.inf, np.inf), upper_bound=eps)
        disparity_criterion.load_data(X, Y, sensitive_features=A)
        bnd = disparity_criterion.bound()
        loss_eps = disparity_criterion.gamma(predictor)
        loss = disparity_criterion.gamma(predictor)

        assert not np.any(loss - loss_eps)
        assert bnd.shape == loss.shape

    def test_signed_weights(self):
        X = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]})
        y = pd.Series([0.1, 0.4, 0.2, 0.9, 0.5, 0.3])
        A = pd.Series(["b", "a", "b", "c", "b", "a"])

        bgl = BoundedGroupLoss(SquareLoss(0, 1), upper_bound=0.1)
        bgl.load_data(X, y, sensitive_features=A)
        # gamma adds the prediction and loss columns to tags, as during fit
        bgl.gamma(lambda x: x["x"].to_numpy() / 5)

        # prob_attr is a: 2/6, b: 3/6, c: 1/6
        lambda_vec = pd.Series([0.2, 0.6, 0.3], index=bgl.index)
        expected = pd.Series([1.2, 0.6, 1.2, 1.8, 1.2, 0.6])
        pd.testing.assert_series_equal(bgl.signed_weights(lambda_vec), expected)

        pd.testing.assert_series_equal(bgl.signed_weights(), pd.Series([1.0] * 6))


@pytest.mark.parametrize(
    "loss, y_pred, expected",
    [
        (ZeroOneLoss(), [1, 0, 1, 0], [1, 1, 0, 0]),
        (AbsoluteLoss(0, 20), [20, 0, 1, 0], [20, 1, 0, 0]),
        (SquareLoss(0, 20), [20, 0, 1, 0], [400, 1, 0, 0]),
    ],
)
def test_loss_eval_with_unsigned_labels_and_predictions(loss, y_pred, expected):
    y_true = np.array([0, 1, 1, 0], dtype=np.uint8)
    y_pred = np.array(y_pred, dtype=np.uint8)

    np.testing.assert_array_equal(loss.eval(y_true, y_pred), expected)


def test_gamma_zero_one_loss_with_unsigned_labels_and_predictions():
    X = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0]})
    y = pd.Series([0, 1, 1, 0], dtype=np.uint8)
    A = pd.Series(["a", "a", "b", "b"])

    bgl = BoundedGroupLoss(ZeroOneLoss(), upper_bound=0.1)
    bgl.load_data(X, y, sensitive_features=A)
    gamma = bgl.gamma(lambda _: np.array([1, 0, 1, 0], dtype=np.uint8))

    # Both samples of group a are misclassified, none of group b.
    np.testing.assert_array_equal(gamma.to_numpy(), [1.0, 0.0])


@pytest.mark.parametrize(
    "moment_factory",
    [
        lambda: BoundedGroupLoss(SquareLoss(0, 1), upper_bound=0.1),
        lambda: MeanLoss(SquareLoss(0, 1)),
    ],
)
def test_gamma_uses_prediction_values_not_pandas_index(moment_factory):
    """Indexed Series predictions align positionally rather than by DataFrame index labels."""
    X = pd.DataFrame({"x": [0.0, 1.0, 0.5, 0.5]}, index=[10, 20, 30, 40])
    y = pd.Series([0.0, 1.0, 0.5, 0.5], index=X.index)
    A = pd.Series(["a", "a", "b", "b"], index=X.index)

    moment = moment_factory()
    moment.load_data(X, y, sensitive_features=A)

    gamma_array = moment.gamma(lambda data: data["x"].to_numpy())
    gamma_series = moment.gamma(lambda data: pd.Series(data["x"].to_numpy(), index=data.index))

    pd.testing.assert_series_equal(gamma_series, gamma_array)
    assert np.allclose(gamma_series.to_numpy(), 0.0)


def test_gamma_squeezes_single_column_2d_predictions():
    X = pd.DataFrame({"x": [0.0, 1.0]}, index=[10, 20])
    y = pd.Series([0.0, 1.0], index=X.index)
    A = pd.Series(["a", "b"], index=X.index)

    bgl = BoundedGroupLoss(SquareLoss(0, 1), upper_bound=0.1)
    bgl.load_data(X, y, sensitive_features=A)
    gamma = bgl.gamma(lambda data: data["x"].to_numpy().reshape(-1, 1))

    np.testing.assert_allclose(gamma.to_numpy(), [0.0, 0.0])
