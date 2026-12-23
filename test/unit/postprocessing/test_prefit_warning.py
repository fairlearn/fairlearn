# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

import warnings
from contextlib import nullcontext

import numpy as np
import pytest
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression

from fairlearn.postprocessing import ThresholdOptimizer
from fairlearn.postprocessing._constants import BASE_ESTIMATOR_NOT_FITTED_WARNING
from fairlearn.postprocessing._interpolated_thresholder import InterpolatedThresholder

from .conftest import ExamplePredictor, X_ex, labels_ex, scores_ex, sensitive_features_ex1


class NonSklearnFittedPredictor(BaseEstimator):
    """A predictor that is ready to use but has none of the attributes sklearn looks for.

    ``check_is_fitted`` considers an estimator fitted if it has an attribute
    ending in an underscore, so it cannot tell that this predictor is fitted.
    """

    def __init__(self, scores):
        self.scores = scores
        self.fit_called = False

    def fit(self, X, y=None, **kwargs):
        self.fit_called = True
        return self

    def predict(self, X):
        return self.scores


def _make_threshold_optimizer(estimator, prefit):
    return ThresholdOptimizer(
        estimator=estimator,
        constraints="demographic_parity",
        predict_method="predict",
        prefit=prefit,
    )


def _make_interpolated_thresholder(estimator, prefit):
    return InterpolatedThresholder(
        estimator=estimator,
        interpolation_dict={},
        predict_method="predict",
        prefit=prefit,
    )


def _fit_threshold_optimizer(optimizer):
    optimizer.fit(X_ex, labels_ex, sensitive_features=sensitive_features_ex1)


def _fit_interpolated_thresholder(thresholder):
    thresholder.fit(X_ex, labels_ex)


postprocessors = pytest.mark.parametrize(
    "make_postprocessor, fit_postprocessor, name",
    [
        (_make_threshold_optimizer, _fit_threshold_optimizer, "ThresholdOptimizer"),
        (_make_interpolated_thresholder, _fit_interpolated_thresholder, "InterpolatedThresholder"),
    ],
)


@postprocessors
def test_prefit_warning_for_estimator_unrecognized_as_fitted(
    make_postprocessor, fit_postprocessor, name
):
    postprocessor = make_postprocessor(NonSklearnFittedPredictor(scores_ex), prefit=True)

    with pytest.warns(UserWarning) as record:
        fit_postprocessor(postprocessor)

    assert [str(w.message) for w in record] == [BASE_ESTIMATOR_NOT_FITTED_WARNING.format(name)]
    # The estimator is still used as is, so the warning does not stop the user.
    assert postprocessor.estimator_ is postprocessor.estimator


@postprocessors
def test_prefit_warning_for_unfitted_sklearn_estimator(
    make_postprocessor, fit_postprocessor, name
):
    postprocessor = make_postprocessor(ExamplePredictor(scores_ex), prefit=True)

    # ThresholdOptimizer then fails when predicting with the unfitted estimator
    expected_error = (
        pytest.raises(AttributeError, match="scores_")
        if name == "ThresholdOptimizer"
        else nullcontext()
    )
    with (
        pytest.warns(UserWarning, match="could not confirm that the base estimator"),
        expected_error,
    ):
        fit_postprocessor(postprocessor)


@postprocessors
def test_prefit_no_warning_for_fitted_sklearn_estimator(
    make_postprocessor, fit_postprocessor, name
):
    estimator = ExamplePredictor(scores_ex).fit(X_ex, labels_ex)
    postprocessor = make_postprocessor(estimator, prefit=True)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit_postprocessor(postprocessor)

    assert postprocessor.estimator_ is estimator


@postprocessors
def test_no_prefit_warning_when_estimator_is_fitted_by_postprocessor(
    make_postprocessor, fit_postprocessor, name
):
    postprocessor = make_postprocessor(NonSklearnFittedPredictor(scores_ex), prefit=False)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit_postprocessor(postprocessor)

    assert postprocessor.estimator_ is not postprocessor.estimator
    assert postprocessor.estimator_.fit_called
    assert not postprocessor.estimator.fit_called


def test_prefit_no_warning_for_fitted_logistic_regression():
    X = np.random.RandomState(0).normal(size=(len(labels_ex), 2))
    estimator = LogisticRegression().fit(X, labels_ex)
    optimizer = ThresholdOptimizer(
        estimator=estimator,
        constraints="demographic_parity",
        predict_method="predict",
        prefit=True,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        optimizer.fit(X, labels_ex, sensitive_features=sensitive_features_ex1)


@pytest.mark.parametrize("keyword", ["`prefit=True`", "`prefit=False`", "`check_is_fitted`"])
def test_prefit_warning_message_explains_prefit_and_next_steps(keyword):
    message = BASE_ESTIMATOR_NOT_FITTED_WARNING.format("ThresholdOptimizer")

    assert keyword in message
    assert "already been trained" in message
    assert "you can ignore this warning and continue" in message
    assert "has not been fitted" in message
    assert "has been cloned" in message
