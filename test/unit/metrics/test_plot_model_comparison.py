# Copyright (c) Fairlearn contributors.
# Licensed under the MIT License.

import numpy as np
import pytest
from sklearn.metrics import accuracy_score

from fairlearn.metrics import make_derived_metric, plot_model_comparison, selection_rate

from .data_for_test import g_1, y_p, y_t


def test_full():
    ax = plot_model_comparison(
        x_axis_metric=accuracy_score,
        y_axis_metric=make_derived_metric(metric=selection_rate, transform="difference"),
        y_true=y_t,
        y_preds=[y_t, y_p],
        sensitive_features=g_1,
        point_labels=True,
        show_plot=False,
    )

    assert ax.get_xlabel() == "accuracy score"
    assert ax.get_ylabel() == "selection rate, difference"


def test_dict():
    plot_model_comparison(
        x_axis_metric=accuracy_score,
        y_axis_metric=make_derived_metric(metric=selection_rate, transform="difference"),
        y_true=y_t,
        y_preds={"true": y_t, "false": y_p},
        sensitive_features=g_1,
        point_labels=True,
        show_plot=False,
    )


def test_reshape():
    plot_model_comparison(
        x_axis_metric=accuracy_score,
        y_axis_metric=make_derived_metric(metric=selection_rate, transform="difference"),
        y_true=y_t,
        y_preds=y_p,
        sensitive_features=g_1,
    )


def test_wrong_shape():
    with pytest.raises(IndexError):
        plot_model_comparison(
            x_axis_metric=accuracy_score,
            y_axis_metric=make_derived_metric(metric=selection_rate, transform="difference"),
            y_true=y_t,
            y_preds=y_p + [1],
            sensitive_features=g_1,
            point_labels=True,
            show_plot=False,
        )


def test_wrong_shape2():
    with pytest.raises(ValueError):
        plot_model_comparison(
            x_axis_metric=accuracy_score,
            y_axis_metric=make_derived_metric(metric=selection_rate, transform="difference"),
            y_true=y_t.reshape(-1).tolist() + [1],
            y_preds=[y_p, y_t],
            sensitive_features=g_1.reshape(-1).tolist() + [1],
            point_labels=True,
            show_plot=False,
        )


def test_kw_error_labels1():
    with pytest.raises(ValueError):
        plot_model_comparison(
            x_axis_metric=accuracy_score,
            y_axis_metric=make_derived_metric(metric=selection_rate, transform="difference"),
            y_true=y_t,
            y_preds=y_p,
            sensitive_features=g_1,
            axis_labels="true",
        )


def test_kw_error_labels2():
    with pytest.raises(ValueError):
        plot_model_comparison(
            x_axis_metric=accuracy_score,
            y_axis_metric=make_derived_metric(metric=selection_rate, transform="difference"),
            y_true=y_t,
            y_preds=y_p,
            sensitive_features=g_1,
            axis_labels=(1, 2, 3),
        )


def test_kw_error_bools():
    with pytest.raises(ValueError):
        plot_model_comparison(
            x_axis_metric=accuracy_score,
            y_axis_metric=make_derived_metric(metric=selection_rate, transform="difference"),
            y_true=y_t,
            y_preds=y_p,
            sensitive_features=g_1,
            show_plot="true",
            legend="true",
        )


def test_kw_error_point_labels1():
    with pytest.raises(ValueError):
        plot_model_comparison(
            x_axis_metric=accuracy_score,
            y_axis_metric=make_derived_metric(metric=selection_rate, transform="difference"),
            y_true=y_t,
            y_preds=y_p,
            sensitive_features=g_1,
            point_labels=[1, 2, 3],
        )


def test_kw_error_point_labels2():
    with pytest.raises(ValueError, match=r"point_labels.*of type str"):
        plot_model_comparison(
            x_axis_metric=accuracy_score,
            y_axis_metric=make_derived_metric(metric=selection_rate, transform="difference"),
            y_true=y_t,
            y_preds=y_p,
            sensitive_features=g_1,
            point_labels="label",
        )


def test_kw_error_point_label_position():
    with pytest.raises(ValueError):
        plot_model_comparison(
            x_axis_metric=accuracy_score,
            y_axis_metric=make_derived_metric(metric=selection_rate, transform="difference"),
            y_true=y_t,
            y_preds=y_p,
            sensitive_features=g_1,
            point_labels_position="okay",
        )


def test_kw_error_point_label_position2():
    with pytest.raises(ValueError):
        plot_model_comparison(
            x_axis_metric=accuracy_score,
            y_axis_metric=make_derived_metric(metric=selection_rate, transform="difference"),
            y_true=y_t,
            y_preds=y_p,
            sensitive_features=g_1,
            point_labels_position=(1, "okay"),
        )


def test_other_order():
    plot_model_comparison(
        y_axis_metric=accuracy_score,
        x_axis_metric=make_derived_metric(metric=selection_rate, transform="difference"),
        y_true=y_t,
        y_preds=y_p,
        sensitive_features=g_1,
    )


def random_metric1(yp, yt):
    return np.mean(yp == yt)


def random_metric2(yp, yt):
    return np.mean(yp == yt) ** 2


def test_named():
    ax = plot_model_comparison(
        x_axis_metric=random_metric1,
        y_axis_metric=random_metric2,
        y_true=y_t,
        y_preds=y_p,
        sensitive_features=g_1,
    )

    assert ax.get_xlabel() == "random metric1"
    assert ax.get_ylabel() == "random metric2"


def test_missing_names():
    def random_metric1(yp, yt):
        return np.mean(yp == yt)

    def random_metric2(yp, yt):
        return np.mean(yp == yt) ** 2

    random_metric1.__qualname__ = ""
    random_metric1.__name__ = "test1"

    random_metric2.__qualname__ = ""
    random_metric2.__name__ = ""

    ax = plot_model_comparison(
        x_axis_metric=random_metric1,
        y_axis_metric=random_metric2,
        y_true=y_t,
        y_preds=y_p,
        sensitive_features=g_1,
    )

    assert ax.get_xlabel() == "test1"
    assert ax.get_ylabel() != ""


def test_custom_name():
    def random_metric1(yp, yt):
        return np.mean(yp == yt)

    def random_metric2(yp, yt):
        return np.mean(yp == yt) ** 2

    ax = plot_model_comparison(
        x_axis_metric=random_metric1,
        y_axis_metric=random_metric2,
        y_true=y_t,
        y_preds=y_p,
        sensitive_features=g_1,
        axis_labels=("a", "b"),
    )

    assert ax.get_xlabel() == "a"
    assert ax.get_ylabel() == "b"


def test_multiple_calls():
    ax = plot_model_comparison(
        x_axis_metric=accuracy_score,
        y_axis_metric=make_derived_metric(metric=selection_rate, transform="difference"),
        y_true=y_t,
        y_preds=[y_t],
        sensitive_features=g_1,
        point_labels=False,
        show_plot=False,
        c="red",
        label="True",
    )

    plot_model_comparison(
        ax=ax,
        x_axis_metric=accuracy_score,
        y_axis_metric=make_derived_metric(metric=selection_rate, transform="difference"),
        y_true=y_t,
        y_preds=[y_p],
        sensitive_features=g_1,
        point_labels=False,
        show_plot=False,
        c="blue",
        label="Pred",
        legend=True,
    )

    assert ax.get_xlabel() == "accuracy score"
    assert ax.get_ylabel() == "selection rate, difference"
    assert ax.get_legend_handles_labels()[1] == ["True", "Pred"]


@pytest.mark.parametrize("labels", [("", ""), ("custom x", "custom y")])
def test_axis_labels_false_preserves_existing_labels(labels):
    import matplotlib.pyplot as plt

    _, ax = plt.subplots()
    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])
    try:
        plot_model_comparison(
            x_axis_metric=accuracy_score,
            y_axis_metric=selection_rate,
            y_true=y_t,
            y_preds=[y_t, y_p],
            sensitive_features=g_1,
            axis_labels=False,
            ax=ax,
        )
        assert ax.get_xlabel() == labels[0]
        assert ax.get_ylabel() == labels[1]
        assert len(ax.collections[0].get_offsets()) == 2
    finally:
        plt.close(ax.figure)


@pytest.mark.parametrize("as_dict", [False, True])
def test_without_sensitive_features(as_dict):
    import matplotlib.pyplot as plt

    predictions = {"first": y_t, "second": y_p} if as_dict else [y_t, y_p]
    _, ax = plt.subplots()
    try:
        result = plot_model_comparison(
            x_axis_metric=accuracy_score,
            y_axis_metric=selection_rate,
            y_true=y_t,
            y_preds=predictions,
            ax=ax,
        )
        assert result is ax
        np.testing.assert_allclose(
            ax.collections[0].get_offsets(),
            [[accuracy_score(y_t, pred), selection_rate(y_t, pred)] for pred in [y_t, y_p]],
        )
    finally:
        plt.close(ax.figure)


@pytest.mark.parametrize("metric_axis", ["x_axis_metric", "y_axis_metric"])
def test_fairness_metric_without_sensitive_features_has_clear_error(metric_axis):
    derived_metric = make_derived_metric(metric=selection_rate, transform="difference")
    metrics = {"x_axis_metric": accuracy_score, "y_axis_metric": accuracy_score}
    metrics[metric_axis] = derived_metric

    with pytest.raises(ValueError, match="sensitive_features must be provided"):
        plot_model_comparison(
            **metrics,
            y_true=y_t,
            y_preds=[y_t, y_p],
        )


@pytest.mark.parametrize("metric_axis", ["x_axis_metric", "y_axis_metric"])
def test_metric_type_error_does_not_retry_without_sensitive_features(metric_axis):
    import matplotlib.pyplot as plt

    calls = []

    def custom_metric(y_true, y_pred, *, sensitive_features=None):
        calls.append(sensitive_features is not None)
        if sensitive_features is None:
            return accuracy_score(y_true, y_pred)
        if not y_pred.any():
            raise TypeError("subgroup metric failed")
        return 0.25

    metrics = {"x_axis_metric": accuracy_score, "y_axis_metric": accuracy_score}
    metrics[metric_axis] = custom_metric
    _, ax = plt.subplots()
    try:
        with pytest.raises(TypeError, match="subgroup metric failed"):
            plot_model_comparison(
                **metrics,
                y_true=[1, 0, 1, 0],
                y_preds=[[1, 0, 1, 0], [0, 0, 0, 0]],
                sensitive_features=["a", "b", "a", "b"],
                ax=ax,
            )
        assert calls == [True, True]
        assert not ax.collections
    finally:
        plt.close(ax.figure)


def test_metric_dispatch_with_kwargs_and_unavailable_signature():
    import matplotlib.pyplot as plt

    def group_metric(y_true, y_pred, **kwargs):
        np.testing.assert_array_equal(kwargs["sensitive_features"], g_1)
        return 0.25

    class TwoArgumentMetric:
        @property
        def __signature__(self):
            raise ValueError("no signature available")

        def __call__(self, y_true, y_pred):
            return accuracy_score(y_true, y_pred)

    _, ax = plt.subplots()
    try:
        plot_model_comparison(
            x_axis_metric=TwoArgumentMetric(),
            y_axis_metric=group_metric,
            y_true=y_t,
            y_preds=[y_t, y_p],
            sensitive_features=g_1,
            ax=ax,
        )
        np.testing.assert_allclose(
            ax.collections[0].get_offsets(), [[1, 0.25], [accuracy_score(y_t, y_p), 0.25]]
        )
    finally:
        plt.close(ax.figure)
