# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

import re
from contextlib import nullcontext as does_not_raise
from copy import deepcopy

import narwhals.stable.v1 as nw
import numpy as np
import pytest

from fairlearn.preprocessing import CorrelationRemover
from test._sklearn_compat import parametrize_with_checks

pytestmark = pytest.mark.narwhals


@parametrize_with_checks(
    [
        CorrelationRemover(sensitive_feature_ids=[]),
        CorrelationRemover(sensitive_feature_ids=[0]),
    ],
)
def test_sklearn_compatible_estimator(estimator, check):
    check(estimator)


@pytest.mark.parametrize(
    ["sensitive_feature_ids", "X", "expected_result"],
    [
        (
            [0],
            np.array(
                [
                    [0, 0, 1, 1],
                    [1, 1, 2, 2],
                    [0.1, 0.2, 1.2, 1.1],
                ]
            ).T,
            np.array([[1.5, 0.6], [1.5, 0.7], [1.5, 0.7], [1.5, 0.6]]),
        ),
    ],
)
def test_linear_dependence_array(sensitive_feature_ids, X, expected_result) -> None:
    X_tfm = CorrelationRemover(sensitive_feature_ids=sensitive_feature_ids).fit_transform(X)
    np.testing.assert_array_almost_equal(expected_result, X_tfm)


def test_linear_dependence_dataframe(constructor) -> None:
    sensitive_feature_ids = "a"
    data = {"a": [0, 0, 1, 1], "b": [1, 1, 2, 2], "c": [0.1, 0.2, 1.2, 1.1]}
    X_ = constructor(data)
    expected_result = np.array([[1.5, 0.6], [1.5, 0.7], [1.5, 0.7], [1.5, 0.6]])

    X_tfm = CorrelationRemover(sensitive_feature_ids=sensitive_feature_ids).fit_transform(X_)
    np.testing.assert_array_almost_equal(expected_result, X_tfm)


@pytest.mark.parametrize(
    ["alpha", "expected_result"],
    [
        (0.0, np.array([[2, 3], [5, 6], [8, 9]])),
        (0.5, np.array([[3.5, 4.5], [5, 6], [6.5, 7.5]])),
        (1.0, np.array([[5, 6], [5, 6], [5, 6]])),
    ],
)
def test_correlation_remover_handles_alpha(alpha, expected_result) -> None:
    X = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

    X_tfm = CorrelationRemover(sensitive_feature_ids=[0], alpha=alpha).fit_transform(X)
    np.testing.assert_array_almost_equal(expected_result, X_tfm)


@pytest.mark.parametrize("X", [np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])])
def test_correlation_remover_handles_default_sensitive_features(X) -> None:
    X = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

    X_tfm = CorrelationRemover().fit_transform(X)
    np.testing.assert_array_equal(np.array(X), X_tfm)


def test_correlation_remover_handles_default_sensitive_features_dataframe(constructor) -> None:
    data = {"a": [1, 4, 7], "b": [2, 5, 8], "c": [3, 6, 9]}
    X = constructor(data)
    X_tfm = CorrelationRemover().fit_transform(X)
    np.testing.assert_array_equal(nw.from_native(X, eager_only=True).to_numpy(), X_tfm)


@pytest.mark.parametrize(
    ["sensitive_feature_ids", "X", "expectation"],
    [
        (None, np.array([]), does_not_raise()),
        ([], np.array([[1, 2], [3, 4]]), does_not_raise()),
        ([0], np.array([[1, 2], [3, 4]]), does_not_raise()),
        ((1, 0), np.array([[1, 2]]), does_not_raise()),
        (
            [-1, 0, 3, 4],
            np.array([[1, 2], [3, 4]]),
            pytest.raises(
                ValueError, match=re.escape("Columns [-1, 3, 4] not found in the input data.")
            ),
        ),
    ],
)
def test__check_sensitive_features_in_X_array(sensitive_feature_ids, X, expectation) -> None:
    remover = CorrelationRemover(sensitive_feature_ids=sensitive_feature_ids)

    with expectation:
        remover._check_sensitive_features_in_X(X)


@pytest.mark.parametrize(
    ["sensitive_feature_ids", "data", "expectation"],
    [
        (["a", "b"], {"a": [1, 2], "b": [3, 4], "c": [5, 6]}, does_not_raise()),
        (
            ["a", "b", "c", "d"],
            {"a": [1, 2], "b": [3, 4]},
            pytest.raises(
                ValueError, match=re.escape("Columns ['c', 'd'] not found in the input data.")
            ),
        ),
    ],
)
def test__check_sensitive_features_in_X_array_dataframe(
    constructor, sensitive_feature_ids, data, expectation
) -> None:
    X = constructor(data)
    remover = CorrelationRemover(sensitive_feature_ids=sensitive_feature_ids)

    with expectation:
        remover._check_sensitive_features_in_X(X)


def test_correlation_remover_centers_each_sensitive_feature_separately(constructor) -> None:
    # Two sensitive features with very different means, e.g. a one-hot column
    # and a numeric one. Each must be centered by its own mean, otherwise the
    # filtered features stay correlated with the sensitive features.
    rng = np.random.default_rng(0)
    s1 = rng.integers(0, 2, 200).astype(float)
    s2 = rng.normal(10, 1, 200)
    z1 = 2 * s1 + 3 * s2 + rng.normal(0, 1, 200)
    z2 = -s1 + 0.5 * s2 + rng.normal(0, 1, 200)
    X = constructor({"s1": s1, "s2": s2, "z1": z1, "z2": z2})

    remover = CorrelationRemover(sensitive_feature_ids=["s1", "s2"]).fit(X)
    X_tfm = remover.transform(X)

    for sensitive in (s1, s2):
        for column in X_tfm.T:
            assert abs(np.corrcoef(column, sensitive)[0, 1]) < 1e-8
    # Only the part explained by the centered sensitive features is removed,
    # so the means of the non-sensitive features are preserved.
    np.testing.assert_array_almost_equal(X_tfm.mean(axis=0), [z1.mean(), z2.mean()])
    np.testing.assert_array_almost_equal(remover.sensitive_mean_, [s1.mean(), s2.mean()])


@pytest.mark.parametrize(
    "columns",
    [
        {"feature": [10.0, 20.0, 30.0, 40.0], "sensitive": [0.0, 1.0, 0.0, 1.0]},
        {"sensitive": [0.0, 1.0, 0.0, 1.0], "renamed": [10.0, 20.0, 30.0, 40.0]},
        {"sensitive": [0.0, 1.0, 0.0, 1.0]},
        {
            "sensitive": [0.0, 1.0, 0.0, 1.0],
            "feature": [10.0, 20.0, 30.0, 40.0],
            "extra": [1.0, 2.0, 3.0, 4.0],
        },
    ],
)
def test_transform_rejects_mismatched_named_columns(constructor, columns):
    X = constructor({"sensitive": [0.0, 1.0, 0.0, 1.0], "feature": [10.0, 20.0, 30.0, 40.0]})
    remover = CorrelationRemover(sensitive_feature_ids=["sensitive"]).fit(X)
    expected = remover.transform(X)

    with pytest.raises(ValueError, match="columns and order seen during fit") as exc:
        remover.transform(constructor(columns))

    assert "Expected columns: ['sensitive', 'feature']" in str(exc.value)
    assert f"got: {list(columns)}" in str(exc.value)
    np.testing.assert_array_equal(remover.transform(X), expected)


@pytest.mark.parametrize("n_features", [1, 3])
@pytest.mark.parametrize("sensitive_feature_ids", [[], [0]])
@pytest.mark.parametrize("as_list", [False, True])
def test_rejected_transform_preserves_fitted_state(n_features, sensitive_feature_ids, as_list):
    X = np.array([[0.0, 1.0], [1.0, 2.0], [0.0, 3.0], [1.0, 4.0]])
    X = X.tolist() if as_list else X
    remover = CorrelationRemover(sensitive_feature_ids=sensitive_feature_ids).fit(X)
    expected = remover.transform(X)
    fitted_state = deepcopy(remover.__dict__)
    invalid = np.ones((4, n_features))
    invalid = invalid.tolist() if as_list else invalid

    with pytest.raises(ValueError, match=f"X has {n_features} features"):
        remover.transform(invalid)

    np.testing.assert_equal(remover.__dict__, fitted_state)
    np.testing.assert_array_equal(remover.transform(X), expected)


@pytest.mark.parametrize(
    "input_features, expected",
    [(None, ["x0", "x2", "x3"]), (["a", "s", "b", "c"], ["a", "b", "c"])],
)
def test_get_feature_names_out_array(input_features, expected):
    X = np.arange(12, dtype=float).reshape(3, 4)
    remover = CorrelationRemover(sensitive_feature_ids=[1]).fit(X)

    np.testing.assert_array_equal(remover.get_feature_names_out(input_features), expected)


def test_get_feature_names_out_rejects_wrong_length():
    X = np.arange(12, dtype=float).reshape(3, 4)
    remover = CorrelationRemover(sensitive_feature_ids=[1]).fit(X)

    with pytest.raises(ValueError, match="input_features should have length equal"):
        remover.get_feature_names_out(["a", "s"])


def test_get_feature_names_out_dataframe(constructor):
    X = constructor({"a": [1.0, 2.0, 4.0], "s": [0.0, 1.0, 1.0], "b": [3.0, 1.0, 0.0]})
    remover = CorrelationRemover(sensitive_feature_ids=["s"]).fit(X)

    names = remover.get_feature_names_out()
    np.testing.assert_array_equal(names, ["a", "b"])
    assert len(names) == remover.transform(X).shape[1]
    with pytest.raises(ValueError, match="not equal to the column names seen during fit"):
        remover.get_feature_names_out(["x", "s", "b"])


def test_set_output_pandas():
    pd = pytest.importorskip("pandas")
    X = pd.DataFrame({"a": [1.0, 2.0, 4.0], "s": [0.0, 1.0, 1.0], "b": [3.0, 1.0, 0.0]})
    remover = CorrelationRemover(sensitive_feature_ids=["s"]).set_output(transform="pandas")

    X_tfm = remover.fit_transform(X)

    assert isinstance(X_tfm, pd.DataFrame)
    assert list(X_tfm.columns) == ["a", "b"]
    np.testing.assert_array_equal(X_tfm.to_numpy(), remover.transform(X.to_numpy()))


def test_correlation_remover_single_use_iterable_sensitive_features(constructor) -> None:
    data = {"a": [0.0, 0.0, 1.0, 1.0], "b": [1.0, 1.0, 2.0, 2.0], "c": [0.1, 0.2, 1.2, 1.1]}
    X = constructor(data)
    expected = CorrelationRemover(sensitive_feature_ids=["a"]).fit_transform(X)

    remover = CorrelationRemover(sensitive_feature_ids=(c for c in ["a"]))
    X_tfm = remover.fit_transform(X)
    np.testing.assert_array_almost_equal(X_tfm, expected)
    np.testing.assert_array_almost_equal(remover.transform(X), expected)
    np.testing.assert_array_equal(remover.get_feature_names_out(), ["b", "c"])

    X_arr = np.array([[0.0, 1.0, 0.1], [0.0, 1.0, 0.2], [1.0, 2.0, 1.2], [1.0, 2.0, 1.1]])
    remover_arr = CorrelationRemover(sensitive_feature_ids=iter([0]))
    np.testing.assert_array_almost_equal(remover_arr.fit_transform(X_arr), expected)
    np.testing.assert_array_almost_equal(remover_arr.transform(X_arr), expected)
    np.testing.assert_array_equal(remover_arr.get_feature_names_out(), ["x1", "x2"])


def test_rejected_fit_preserves_fitted_state(constructor) -> None:
    data = {"sensitive": [0.0, 1.0, 0.0, 1.0], "feature": [10.0, 20.0, 30.0, 40.0]}
    X = constructor(data)
    remover = CorrelationRemover(sensitive_feature_ids=["sensitive"]).fit(X)
    expected = remover.transform(X)
    fitted_state = deepcopy(remover.__dict__)

    X_extra = constructor({**data, "extra": [1.0, 2.0, 3.0, 4.0]})
    with pytest.raises(ValueError, match="X has 3 features"):
        remover.fit(X_extra)

    np.testing.assert_equal(remover.__dict__, fitted_state)
    np.testing.assert_array_equal(remover.transform(X), expected)

    X_arr = np.array([[0.0, 10.0], [1.0, 20.0], [0.0, 30.0], [1.0, 40.0]])
    remover_arr = CorrelationRemover(sensitive_feature_ids=[0]).fit(X_arr)
    expected_arr = remover_arr.transform(X_arr)
    fitted_state_arr = deepcopy(remover_arr.__dict__)

    with pytest.raises(ValueError, match="X has 3 features"):
        remover_arr.fit(np.ones((4, 3)))

    np.testing.assert_equal(remover_arr.__dict__, fitted_state_arr)
    np.testing.assert_array_equal(remover_arr.transform(X_arr), expected_arr)
