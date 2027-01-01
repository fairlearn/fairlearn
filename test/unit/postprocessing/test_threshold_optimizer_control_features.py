# Copyright (c) Fairlearn contributors.
# Licensed under the MIT License.

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from fairlearn.metrics import (
    MetricFrame,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from fairlearn.postprocessing import ThresholdOptimizer, plot_threshold_optimizer
from test.unit.input_convertors import conversions_for_1d, ensure_dataframe, ensure_ndarray

CONSTRAINED_METRICS = {
    "demographic_parity": [selection_rate],
    "true_positive_rate_parity": [true_positive_rate],
    "equalized_odds": [true_positive_rate, false_positive_rate],
}


@pytest.fixture(scope="module")
def data():
    """Loan-like data: the base rate depends on the income and on the sensitive feature."""
    rng = np.random.default_rng(0)
    n = 2000
    income = rng.choice(["high", "low"], n)
    # group a has a high income more often
    sensitive = np.where(rng.random(n) < np.where(income == "high", 0.7, 0.3), "a", "b")
    signal = 1.0 * (income == "high") + 0.5 * (sensitive == "a") + rng.normal(size=n)
    y = (signal + rng.normal(size=n) > 1).astype(int)
    X = pd.DataFrame({"signal": signal, "income": income == "high"}).astype(float)
    return X, y, sensitive, income


def _expected_rates(metric, y, probabilities, **features):
    """Compute the metric in expectation over the randomized predictions."""
    # selection_rate, true_positive_rate and false_positive_rate are means of the predictions
    selected = {
        selection_rate: np.ones(len(y), dtype=bool),
        true_positive_rate: y == 1,
        false_positive_rate: y == 0,
    }[metric]
    return MetricFrame(
        metrics=lambda y_true, y_pred: y_pred.mean(),
        y_true=y[selected],
        y_pred=probabilities[selected],
        **{name: values[selected] for name, values in features.items()},
    )


@pytest.mark.parametrize("constraints", CONSTRAINED_METRICS)
def test_constraint_holds_within_each_control_feature_value(data, constraints):
    X, y, sensitive, income = data
    optimizer = ThresholdOptimizer(estimator=LogisticRegression(), constraints=constraints)
    optimizer.fit(X, y, sensitive_features=sensitive, control_features=income)
    probabilities = optimizer._pmf_predict(
        X, sensitive_features=sensitive, control_features=income
    )[:, 1]

    for metric in CONSTRAINED_METRICS[constraints]:
        rates = _expected_rates(
            metric, y, probabilities, sensitive_features=sensitive, control_features=income
        )
        assert (rates.difference() < 1e-8).all()
        # the values of the control feature are not made equal to each other
        assert rates.overall["high"] - rates.overall["low"] > 0.1


def test_tolerance_applies_within_each_control_feature_value(data):
    X, y, sensitive, income = data
    optimizer = ThresholdOptimizer(estimator=LogisticRegression(), tol=0.05)
    optimizer.fit(X, y, sensitive_features=sensitive, control_features=income)
    probabilities = optimizer._pmf_predict(
        X, sensitive_features=sensitive, control_features=income
    )[:, 1]
    rates = _expected_rates(
        selection_rate, y, probabilities, sensitive_features=sensitive, control_features=income
    )
    assert rates.difference().between(0.04, 0.05 + 1e-8).all()


def test_same_as_one_optimizer_per_control_feature_value(data):
    X, y, sensitive, income = data
    estimator = LogisticRegression().fit(X, y)
    params = {"estimator": estimator, "prefit": True, "constraints": "equalized_odds"}
    features = {"sensitive_features": sensitive, "control_features": income}
    combined = ThresholdOptimizer(**params).fit(X, y, **features)._pmf_predict(X, **features)

    for value in ["high", "low"]:
        rows = income == value
        separate = ThresholdOptimizer(**params)
        separate.fit(X[rows], y[rows], sensitive_features=sensitive[rows])
        expected = separate._pmf_predict(X[rows], sensitive_features=sensitive[rows])
        np.testing.assert_allclose(combined[rows], expected)


def test_estimator_is_fitted_once_on_all_data(data, mocker):
    X, y, sensitive, income = data
    fit = mocker.spy(LogisticRegression, "fit")
    ThresholdOptimizer(estimator=LogisticRegression()).fit(
        X, y, sensitive_features=sensitive, control_features=income
    )
    assert fit.call_count == 1
    assert fit.call_args.args[1] is X


@pytest.mark.parametrize("transform_X", [ensure_ndarray, ensure_dataframe])
@pytest.mark.parametrize("transform", conversions_for_1d)
def test_input_types(data, transform_X, transform):
    X, y, sensitive, income = data
    expected = (
        ThresholdOptimizer(estimator=LogisticRegression())
        .fit(X.to_numpy(), y, sensitive_features=sensitive, control_features=income)
        .predict(
            X.to_numpy(), sensitive_features=sensitive, control_features=income, random_state=0
        )
    )
    features = {
        "sensitive_features": transform(sensitive),
        "control_features": transform(income),
    }
    estimator = LogisticRegression().fit(X.to_numpy(), y)
    optimizer = ThresholdOptimizer(estimator=estimator, prefit=True)
    optimizer.fit(transform_X(X.to_numpy()), transform(y), **features)
    actual = optimizer.predict(transform_X(X.to_numpy()), random_state=0, **features)
    np.testing.assert_array_equal(actual, expected)


def test_multiple_control_features(data):
    X, y, sensitive, income = data
    region = np.resize([1, 2], len(y))
    control = pd.DataFrame({"income": income, "region": region})
    optimizer = ThresholdOptimizer(estimator=LogisticRegression())
    optimizer.fit(X, y, sensitive_features=sensitive, control_features=control)
    assert set(optimizer.control_feature_optimizers_) == {"high,1", "high,2", "low,1", "low,2"}


def test_refit_without_control_features(data):
    X, y, sensitive, income = data
    optimizer = ThresholdOptimizer(estimator=LogisticRegression())
    expected = optimizer.fit(X, y, sensitive_features=sensitive).predict(
        X, sensitive_features=sensitive, random_state=0
    )
    optimizer.fit(X, y, sensitive_features=sensitive, control_features=income)
    assert optimizer.interpolated_thresholder_ is None
    optimizer.fit(X, y, sensitive_features=sensitive)
    assert optimizer.control_feature_optimizers_ is None
    actual = optimizer.predict(X, sensitive_features=sensitive, random_state=0)
    np.testing.assert_array_equal(actual, expected)


def test_optimizer_pickled_by_an_older_version(data):
    X, y, sensitive, _ = data
    optimizer = ThresholdOptimizer(estimator=LogisticRegression())
    optimizer.fit(X, y, sensitive_features=sensitive)
    expected = optimizer.predict(X, sensitive_features=sensitive, random_state=0)
    del optimizer.control_feature_optimizers_
    actual = optimizer.predict(X, sensitive_features=sensitive, random_state=0)
    np.testing.assert_array_equal(actual, expected)


def test_predict_needs_the_same_features_as_fit(data):
    X, y, sensitive, income = data
    optimizer = ThresholdOptimizer(estimator=LogisticRegression())
    optimizer.fit(X, y, sensitive_features=sensitive)
    with pytest.raises(ValueError, match="if and only if they were passed to `fit`"):
        optimizer.predict(X, sensitive_features=sensitive, control_features=income)
    optimizer.fit(X, y, sensitive_features=sensitive, control_features=income)
    with pytest.raises(ValueError, match="if and only if they were passed to `fit`"):
        optimizer.predict(X, sensitive_features=sensitive)


def test_values_without_thresholds_raise(data):
    X, y, sensitive, income = data
    seen = ~((sensitive == "b") & (income == "low"))
    optimizer = ThresholdOptimizer(estimator=LogisticRegression())
    optimizer.fit(
        X[seen], y[seen], sensitive_features=sensitive[seen], control_features=income[seen]
    )
    with pytest.raises(ValueError, match=r"Control feature value low: .* values \['b'\]"):
        optimizer.predict(X, sensitive_features=sensitive, control_features=income)
    with pytest.raises(ValueError, match="control feature value medium"):
        optimizer.predict(X[:1], sensitive_features=["a"], control_features=["medium"])


def test_degenerate_labels_name_the_control_feature_value(data):
    X, y, sensitive, income = data
    y = np.where((sensitive == "b") & (income == "low"), 0, y)
    optimizer = ThresholdOptimizer(estimator=LogisticRegression())
    with pytest.raises(
        ValueError,
        match="Control feature value low: Degenerate labels for sensitive feature value b",
    ):
        optimizer.fit(X, y, sensitive_features=sensitive, control_features=income)
    # the thresholds of the other value are not kept
    assert not hasattr(optimizer, "control_feature_optimizers_")


def test_plot_each_control_feature_value(data):
    plt = pytest.importorskip("matplotlib.pyplot")
    X, y, sensitive, income = data
    optimizer = ThresholdOptimizer(estimator=LogisticRegression())
    optimizer.fit(X, y, sensitive_features=sensitive, control_features=income)
    with pytest.raises(ValueError, match="fitted with control features"):
        plot_threshold_optimizer(optimizer, show_plot=False)
    fig, ax = plt.subplots()
    plot_threshold_optimizer(optimizer.control_feature_optimizers_["low"], ax=ax, show_plot=False)
    assert ax.lines
    plt.close(fig)
