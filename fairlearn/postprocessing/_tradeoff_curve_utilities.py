# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

from itertools import pairwise
from typing import Any, Literal

import narwhals.stable.v1 as nw
import numpy as np
from narwhals.typing import IntoDataFrameT
from numpy.typing import NDArray
from sklearn.utils import Bunch

from ._constants import LABEL_KEY, SCORE_KEY
from ._threshold_operation import ThresholdOperation

DEGENERATE_LABELS_ERROR_MESSAGE = "Degenerate labels for sensitive feature value {}"

# Dictionary of metrics based on confusion matrix. Their input must be a Bunch with the fields
# named n, positives, negatives, predicted_positives, predicted_negatives, true_positives,
# true_negatives, false_positives, false_negatives. The fields indicate the counts. They can all
# be numpy arrays of the same length. Metrics are expected to return NaN where undefined.
METRIC_DICT = {
    "selection_rate": lambda x: x.predicted_positives / x.n,
    "false_positive_rate": lambda x: x.false_positives / x.negatives,
    "false_negative_rate": lambda x: x.false_negatives / x.positives,
    "true_positive_rate": lambda x: x.true_positives / x.positives,
    "true_negative_rate": lambda x: x.true_negatives / x.negatives,
    "accuracy_score": lambda x: (x.true_positives + x.true_negatives) / x.n,
    "balanced_accuracy_score": (
        lambda x: 0.5 * x.true_positives / x.positives + 0.5 * x.true_negatives / x.negatives
    ),
}


def _extend_confusion_matrix(*, true_positives, false_positives, true_negatives, false_negatives):
    """Extend the provided confusion matrix counts with additional implied fields.

    Parameters
    ----------
    true_positives, false_positives, true_negatives, false_negatives : int or array-like
        The counts appearing in the confusion matrix.

    Returns
    -------
    result : sklearn.utils.Bunch
        Dictionary-like object, with attributes:

        true_positives, false_positives, true_negatives, false_negatives : int or array-like
            The provided counts.

        predicted_positives, predicted_negatives, positives, negatives, n : int or array-like
            Derived counts.
    """
    return Bunch(
        true_positives=true_positives,
        false_positives=false_positives,
        true_negatives=true_negatives,
        false_negatives=false_negatives,
        predicted_positives=(true_positives + false_positives),
        predicted_negatives=(true_negatives + false_negatives),
        positives=(true_positives + false_negatives),
        negatives=(true_negatives + false_positives),
        n=(true_positives + true_negatives + false_positives + false_negatives),
    )


def _tradeoff_curve(
    data: IntoDataFrameT,
    sensitive_feature_value,
    flip: bool = False,
    x_metric: Literal[
        "selection_rate",
        "true_positive_rate",
        "false_positive_rate",
        "true_negative_rate",
        "false_negative_rate",
    ] = "false_positive_rate",
    y_metric: Literal[
        "accuracy_score",
        "balanced_accuracy_score",
        "selection_rate",
        "true_positive_rate",
        "true_negative_rate",
    ] = "true_positive_rate",
) -> IntoDataFrameT:
    """Get a convex hull of achievable trade-offs between the two provided metrics.

    The metrics are based on considering all possible thresholds of 'score' column of `data` and
    evaluated with respect to 'label' column of `data`.

    Parameters
    ----------
    data : :class:`pandas:pandas.DataFrame`, :class:`polars:polars.DataFrame` or :class:`pyarrow:pyarrow.Table`
        Data frame with columns 'score' and 'label'.

    sensitive_feature_value : str or int
        The sensitive feature value of the samples providing in `data`. Only used
        to generate a description when an exception is thrown.

    flip : bool, default=False
        If True, also consider the flipped thresholding (points below the threshold
        classified as positive and above the threshold as negative).

    x_metric : str, default="false_positive_rate"
        The metric to use for the x-axis. Possible values are:
        "selection_rate", "true_positive_rate", "false_positive_rate",
        "true_negative_rate", "false_negative_rate".

    y_metric : str, default="true_positive_rate"
        The metric to use for the y-axis. Possible values are:
        "accuracy_score", "balanced_accuracy_score", "selection_rate",
        "true_positive_rate", "true_negative_rate".

    Returns
    -------
    result : :class:`pandas:pandas.DataFrame`, :class:`polars:polars.DataFrame` or :class:`pyarrow:pyarrow.Table`
        The convex hull over the achievable trade-off points with columns
        'x', 'y', and 'operation'.
    """
    points_sorted = _calculate_tradeoff_points(
        data, sensitive_feature_value, flip=flip, x_metric=x_metric, y_metric=y_metric
    )
    return _filter_points_to_get_convex_hull(points_sorted)


def _filter_points_to_get_convex_hull(points_sorted: IntoDataFrameT) -> IntoDataFrameT:
    """Find the upper convex hull.

    Parameters
    ----------
    points_sorted : :class:`pandas:pandas.DataFrame`, :class:`polars:polars.DataFrame` or :class:`pyarrow:pyarrow.Table`
        Points represented as rows with 'x' and 'y' columns, sorted lexicographically by 'x' and 'y'.

    Returns
    -------
    result : :class:`pandas:pandas.DataFrame`, :class:`polars:polars.DataFrame` or :class:`pyarrow:pyarrow.Table`
        Points that make the upper convex hull.

    Notes
    -----
    Uses Andrew's monotone chain convex hull algorithm :footcite:`wikibooks2010monotone`
    """
    selected_rows: list[dict[str, Any]] = []
    selected_indexes: list[int] = []
    output_cols = ("x", "y", "operation")
    nw_points_sorted = nw.from_native(points_sorted, eager_only=True).select(*output_cols)

    for _idx, r2 in enumerate(nw_points_sorted.iter_rows(named=True)):
        # For each set of three points, i.e. the last two points in selected
        # and the next point from the sorted list of base points, check
        # whether the middle point (r1) lies above the line between the
        # first point (r0) and the next base point (r2). If it is above,
        # it is indeed required for the convex hull. If it is below or
        # on the line, then it is part of the convex hull as defined with
        # just r0 and r2 and we can drop it from the list of selected points.
        while len(selected_rows) >= 2:
            r1 = selected_rows[-1]
            r0 = selected_rows[-2]
            # Compare slopes of lines between r0 and r1/r2 to determine
            # whether or not to drop r1. Instead of delta_y/delta_x we
            # multiplied both sides of the inequation by the delta_xs.
            if (r1["y"] - r0["y"]) * (r2["x"] - r0["x"]) <= (r2["y"] - r0["y"]) * (
                r1["x"] - r0["x"]
            ):
                # drop r1
                selected_rows.pop()
                selected_indexes.pop()
            else:
                break
        selected_rows.append(r2)
        selected_indexes.append(_idx)

    # The reason for this workaround is to be able to maintain the original dtype_backend
    # in case of pandas DataFrame's.
    return nw.maybe_reset_index(nw_points_sorted[selected_indexes, :]).to_native()


def _interpolate_curve(
    data: IntoDataFrameT, x_col: str, y_col: str, content_col: str, x_grid: NDArray
) -> IntoDataFrameT:
    """Interpolates the DataFrame in `data` along the values in `x_grid`.

    Assumes: (1) data[y_col] is concave in data[x_col]
             (2) min and max in x_grid are above and below min and max in data[x_col], respectively

    Parameters
    ----------
    data : :class:`pandas:pandas.DataFrame`, :class:`polars:polars.DataFrame` or :class:`pyarrow:pyarrow.Table`
        The convex hull data points.
    x_col : str
        Name of the x-column in `data`.
    y_col : str
        Name of the y-column in `data`.
    content_col : str
        Name of the column in `data` with a description of the data point.
    x_grid: :class:`numpy.ndarray`
        The grid of x-values for which the y-values need to be calculated.

    Returns
    -------
    result : :class:`pandas:pandas.DataFrame`, :class:`polars:polars.DataFrame` or :class:`pyarrow:pyarrow.Table`
        DataFrame with the points of the interpolated curve.
    """
    nw_data = nw.from_native(data, eager_only=True, pass_through=False)
    x_values = nw_data.get_column(x_col).to_numpy()
    y_values = nw_data.get_column(y_col).to_numpy()
    content_values = nw_data.get_column(content_col).to_numpy()

    content_col_0 = content_col + "0"
    content_col_1 = content_col + "1"

    interpolation_indices = _get_interpolation_indices(x_grid, x_values)

    x_distance_from_next_data_point = x_values[interpolation_indices + 1] - x_grid
    x_distance_between_data_points = (
        x_values[interpolation_indices + 1] - x_values[interpolation_indices]
    )
    p0 = x_distance_from_next_data_point / x_distance_between_data_points
    p1 = 1 - p0
    y = p0 * y_values[interpolation_indices] + p1 * y_values[interpolation_indices + 1]

    return nw.from_dict(
        {
            x_col: x_grid,
            y_col: y,
            "p0": p0,
            content_col_0: content_values[interpolation_indices],
            "p1": p1,
            content_col_1: content_values[interpolation_indices + 1],
        },
        native_namespace=nw.get_native_namespace(nw_data),
    ).to_native()


def _get_interpolation_indices(x_grid: NDArray, x_values: NDArray) -> NDArray:
    """Find the indices of `x_values` that are just to the left of each value in `x_grid`.

    The returned indices are such that:
    `x_values[indices[i]] < x_grid[i] <= x_values[indices[i] + 1]`.

    Parameters
    ----------
    x_grid : array-like
        The grid of x values where interpolation is desired.
    x_values : array-like
        The sorted array of x values from which to interpolate.

    Returns
    -------
    indices : ndarray
        The array of indices in `x_values` that are just to the left of each value in `x_grid`.
    """
    # Use 'right' to get the index of the first element in x_values greater than x_grid
    # Subtract 1 to get the index to the left
    # This yields indices that verify x_values[indices[i]] <= x_grid[i] < x_values[indices[i] + 1]
    # The edge case for the last element is handled by the second line.
    indices = np.searchsorted(x_values, x_grid, side="right") - 1

    # The convention is that in case a point in x_grid is equal to a point in x_values,
    # the index is the one to the left of the point in x_values.
    # i.e., x_values[indices[i]] < x_grid[i] <= x_values[indices[i] + 1]
    # This is achieved by decrementing the index if the point in x_values is equal to the point in x_grid.
    # This also keeps the last index in bounds.
    # The first element is left unchanged to keep the indices in bounds.
    indices[1:] = np.where(x_grid[1:] == x_values[indices[1:]], indices[1:] - 1, indices[1:])

    return indices


def _calculate_tradeoff_points(
    data: IntoDataFrameT,
    sensitive_feature_value,
    flip: bool = False,
    x_metric: Literal[
        "selection_rate",
        "true_positive_rate",
        "false_positive_rate",
        "true_negative_rate",
        "false_negative_rate",
    ] = "false_positive_rate",
    y_metric: Literal[
        "accuracy_score",
        "balanced_accuracy_score",
        "selection_rate",
        "true_positive_rate",
        "true_negative_rate",
    ] = "true_positive_rate",
) -> IntoDataFrameT:
    """Calculate the ROC points from the scores and labels.

    Compute confusion counts at the boundaries between distinct scores.

    Parameters
    ----------
    data : :class:`pandas:pandas.DataFrame`, :class:`polars:polars.DataFrame` or :class:`pyarrow:pyarrow.Table`
        The DataFrame containing scores and labels.
    sensitive_feature_value : str, int
        The sensitive feature value of the samples provided in `data`.
    flip : bool, default=False
        If True, also include the points obtained by predicting positive below
        each threshold.
    x_metric : str, default="false_positive_rate"
        The metric to use for the x-axis. Possible values are:
        "selection_rate", "true_positive_rate", "false_positive_rate",
        "true_negative_rate", "false_negative_rate".
    y_metric : str, default="true_positive_rate"
        The metric to use for the y-axis. Possible values are:
        "accuracy_score", "balanced_accuracy_score", "selection_rate",
        "true_positive_rate", "true_negative_rate".

    Returns
    -------
    result : :class:`pandas:pandas.DataFrame`, :class:`polars:polars.DataFrame` or :class:`pyarrow:pyarrow.Table`
        The ROC curve points with their corresponding threshold operations.
    """
    nw_data = nw.from_native(data, eager_only=True, pass_through=False)
    n_positive = nw_data.get_column(LABEL_KEY).to_numpy().sum(dtype=np.int64)
    n_negative = len(nw_data) - n_positive
    if n_positive == 0 or n_negative == 0:
        raise ValueError(DEGENERATE_LABELS_ERROR_MESSAGE.format(sensitive_feature_value))

    sorted_data = nw_data.sort(by=SCORE_KEY, descending=True)
    scores = sorted_data.get_column(SCORE_KEY).to_numpy()
    labels = sorted_data.get_column(LABEL_KEY).to_numpy()

    # A threshold can only include a whole block of equal scores. At a block
    # boundary, its position is the number of samples predicted positive.
    boundaries = np.flatnonzero(scores[1:] != scores[:-1]) + 1
    predicted_positive = np.r_[0, boundaries, len(labels)]
    positive_at_boundaries = np.cumsum(labels, dtype=np.int64)[predicted_positive[1:] - 1]
    true_positive = np.r_[0, positive_at_boundaries]
    false_positive = predicted_positive - true_positive

    # Use Python scalars for the midpoint: integer addition must not overflow,
    # and narrowing scores to float before finding their sum can change the threshold.
    distinct_scores = scores[predicted_positive[:-1]].tolist()
    distinct_scores.append(-np.inf)
    thresholds = [np.inf]
    thresholds.extend((high + low) / 2 for high, low in pairwise(distinct_scores))

    operators = (">", "<") if flip else (">",)
    if flip:
        # For each threshold, keep its two operations adjacent. This gives
        # identical metric pairs their original ordering when sorted below.
        true_positive = np.column_stack((true_positive, n_positive - true_positive)).ravel()
        false_positive = np.column_stack((false_positive, n_negative - false_positive)).ravel()

    counts = _extend_confusion_matrix(
        true_positives=true_positive,
        false_positives=false_positive,
        true_negatives=n_negative - false_positive,
        false_negatives=n_positive - true_positive,
    )
    operations = [
        ThresholdOperation(op, threshold) for threshold in thresholds for op in operators
    ]
    return nw.maybe_reset_index(
        nw.from_dict(
            {
                "x": METRIC_DICT[x_metric](counts),
                "y": METRIC_DICT[y_metric](counts),
                "operation": operations,
            },
            native_namespace=nw.get_native_namespace(nw_data),
        ).sort(by=["x", "y"])
    ).to_native()
