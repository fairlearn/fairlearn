# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

"""A variety of base metrics useful for assessing fairness.

These are metrics which are not part of `scikit-learn`.
"""

from typing import Any

import numpy as np
import sklearn.metrics as skm

from fairlearn.utils._input_manipulations import _convert_to_ndarray_and_squeeze

from ._metric_frame import check_consistent_length

_EMPTY_INPUT_PREDICTIONS_ERROR_MESSAGE = "Empty y_pred passed to selection_rate function."
_TOO_MANY_UNIQUE_Y_VALS = "Must have no more than two unique y values"
_RESTRICTED_VALS_IF_POS_LABEL_NONE = (
    "If pos_label is not specified, values must be from {0, 1} or {-1, 1}"
)
_NEED_POS_LABEL_IN_Y_VALS = "Must have pos_label in y values"


def _rescale_sample_weight(sample_weight):
    """Rescale weights only when weighted sums could overflow.

    Weighted rates are invariant to multiplying every weight by a
    constant, so dividing by the largest absolute weight keeps the
    result unchanged while bounding each weight by 1 in magnitude.
    Without this, finite weights such as ``[1e308, 1e308]`` overflow
    when summed, and large integer weights overflow in integer
    arithmetic. Narrow dtypes can also overflow while accumulating
    small weights, for example ``int8`` weights in a dot product, so
    integer and narrow floating weights are promoted to ``float64``.
    Ordinary ``float64`` weights and non-finite weights are returned
    unchanged, so existing behaviour is preserved for those.
    """
    if sample_weight is None:
        return None
    weights = _convert_to_ndarray_and_squeeze(sample_weight)
    if weights.size == 0:
        return weights
    if weights.dtype == object:
        try:
            weights = weights.astype(float)
        except (OverflowError, ValueError, TypeError):
            # Integers beyond float range: divide in Python arithmetic,
            # which handles arbitrary precision, to get ratios in [-1, 1].
            try:
                max_abs = max(abs(w) for w in weights)
                if max_abs == 0:
                    return weights
                return np.array([w / max_abs for w in weights], dtype=float)
            except (ValueError, TypeError):
                return weights
    max_abs = np.max(np.abs(weights.astype(float)))
    if max_abs == 0 or not np.isfinite(max_abs):
        return weights
    if np.issubdtype(weights.dtype, np.integer):
        # Accumulation can happen in the weight dtype itself, so the
        # aggregate must fit that dtype as well as float64 exactly.
        limit = min(float(np.iinfo(weights.dtype).max), 2.0**53)
    elif np.issubdtype(weights.dtype, np.floating):
        # float16 and float32 sums overflow far below the float64 range.
        limit = min(float(np.finfo(weights.dtype).max), 1e250)
    else:
        limit = 1e250
    if max_abs <= limit / weights.size:
        if weights.dtype.kind in "iub" or (
            weights.dtype.kind == "f" and weights.dtype.itemsize < 8
        ):
            return weights.astype(float)
        return weights
    return weights.astype(float) / max_abs


def _get_labels_for_confusion_matrix(labels, pos_label):
    r"""Figure out the labels argument for skm.confusion_matrix.

    This is an internal method used by the true/false positive/negative
    rate metrics (and hence are restricted to binary data). We compute
    these using the confusion matrix.
    This method prepares the `labels` argument of
    :py:func:`sklearn.metrics.confusion_matrix` based on the
    user's specifications.

    Parameters
    ----------
    labels : array-like
        Labels provided by the user

    pos_label : scalar
        The value in the true and predicted arrays to treat as positive.
        If this is not set, then the unique_labels must be a subset of
        {0, 1} or {-1, 1}, and it will then be set to 1

    Returns
    -------
    list
        A two element list, consisting of the unique labels
        with the positive label listed last. This array will
        always be two elements, even if the unique_labels array
        only has one element.
    """
    unique_labels = list(np.unique(labels))

    # Set pos_label if needed
    if pos_label is None:
        labels01 = frozenset([0, 1])
        labels11 = frozenset([-1, 1])
        if labels01.issuperset(unique_labels) or labels11.issuperset(unique_labels):
            pos_label = 1
        else:
            raise ValueError(_RESTRICTED_VALS_IF_POS_LABEL_NONE)

    # Ensure unique_labels has two elements
    if len(unique_labels) == 1:
        if unique_labels[0] == pos_label:
            unique_labels = [np.iinfo(np.int64).min, pos_label]
        else:
            unique_labels.append(pos_label)
    elif len(unique_labels) == 2:
        if pos_label == unique_labels[0]:
            unique_labels = list(reversed(unique_labels))
        elif pos_label == unique_labels[1]:
            pass
        else:
            raise ValueError(_NEED_POS_LABEL_IN_Y_VALS)
    else:
        raise ValueError(_TOO_MANY_UNIQUE_Y_VALS)

    return unique_labels


def true_positive_rate(y_true, y_pred, sample_weight=None, pos_label=None) -> float:
    r"""Calculate the true positive rate (also called sensitivity, recall, or hit rate).

    Read more in the :ref:`User Guide <custom_fairness_metrics>`.

    .. versionadded:: 0.4.6

    Parameters
    ----------
    y_true : array-like
        The list of true values

    y_pred : array-like
        The list of predicted values

    sample_weight : array-like, optional
        A list of weights to apply to each sample. By default all samples are weighted
        equally

    pos_label : scalar, optional
        The value to treat as the 'positive' label in the samples. If ``None`` (the default),
        the labels must be drawn from ``{0, 1}`` or ``{-1, 1}``, and ``1`` is used as the
        positive label. For other binary labels, specify ``pos_label`` explicitly.

    Returns
    -------
    float
        The true positive rate for the data

    Examples
    --------
    The default positive label remains ``1`` for an all-zero group:

    >>> from fairlearn.metrics import true_positive_rate
    >>> float(true_positive_rate([0, 0], [0, 0]))
    0.0

    Other binary labels need an explicit positive label:

    >>> float(true_positive_rate(["no", "yes"], ["no", "yes"], pos_label="yes"))
    1.0
    """
    unique_labels = _get_labels_for_confusion_matrix(np.vstack((y_true, y_pred)), pos_label)
    tnr, fpr, fnr, tpr = skm.confusion_matrix(
        y_true,
        y_pred,
        sample_weight=_rescale_sample_weight(sample_weight),
        labels=unique_labels,
        normalize="true",
    ).ravel()
    return tpr


def true_negative_rate(y_true, y_pred, sample_weight=None, pos_label=None) -> float:
    r"""Calculate the true negative rate (also called specificity or selectivity).

    Read more in the :ref:`User Guide <custom_fairness_metrics>`.

    .. versionadded:: 0.4.6

    Parameters
    ----------
    y_true : array-like
        The list of true values

    y_pred : array-like
        The list of predicted values

    sample_weight : array-like, optional
        A list of weights to apply to each sample. By default all samples are weighted
        equally

    pos_label : scalar, optional
        The value to treat as the 'positive' label in the samples. If ``None`` (the default),
        the labels must be drawn from ``{0, 1}`` or ``{-1, 1}``, and ``1`` is used as the
        positive label. For other binary labels, specify ``pos_label`` explicitly.

    Returns
    -------
    float
        The true negative rate for the data
    """
    unique_labels = _get_labels_for_confusion_matrix(np.vstack((y_true, y_pred)), pos_label)
    tnr, fpr, fnr, tpr = skm.confusion_matrix(
        y_true,
        y_pred,
        sample_weight=_rescale_sample_weight(sample_weight),
        labels=unique_labels,
        normalize="true",
    ).ravel()
    return tnr


def false_positive_rate(y_true, y_pred, sample_weight=None, pos_label=None) -> float:
    r"""Calculate the false positive rate (also called fall-out).

    Read more in the :ref:`User Guide <custom_fairness_metrics>`.

    .. versionadded:: 0.4.6

    Parameters
    ----------
    y_true : array-like
        The list of true values

    y_pred : array-like
        The list of predicted values

    sample_weight : array-like, optional
        A list of weights to apply to each sample. By default all samples are weighted
        equally

    pos_label : scalar, optional
        The value to treat as the 'positive' label in the samples. If ``None`` (the default),
        the labels must be drawn from ``{0, 1}`` or ``{-1, 1}``, and ``1`` is used as the
        positive label. For other binary labels, specify ``pos_label`` explicitly.

    Returns
    -------
    float
        The false positive rate for the data
    """
    unique_labels = _get_labels_for_confusion_matrix(np.vstack((y_true, y_pred)), pos_label)
    tnr, fpr, fnr, tpr = skm.confusion_matrix(
        y_true,
        y_pred,
        sample_weight=_rescale_sample_weight(sample_weight),
        labels=unique_labels,
        normalize="true",
    ).ravel()
    return fpr


def false_negative_rate(y_true, y_pred, sample_weight=None, pos_label=None) -> float:
    r"""Calculate the false negative rate (also called miss rate).

    Read more in the :ref:`User Guide <custom_fairness_metrics>`.

    .. versionadded:: 0.4.6

    Parameters
    ----------
    y_true : array-like
        The list of true values

    y_pred : array-like
        The list of predicted values

    sample_weight : array-like, optional
        A list of weights to apply to each sample. By default all samples are weighted
        equally

    pos_label : scalar, optional
        The value to treat as the 'positive' label in the samples. If ``None`` (the default),
        the labels must be drawn from ``{0, 1}`` or ``{-1, 1}``, and ``1`` is used as the
        positive label. For other binary labels, specify ``pos_label`` explicitly.

    Returns
    -------
    float
        The false negative rate for the data
    """
    unique_labels = _get_labels_for_confusion_matrix(np.vstack((y_true, y_pred)), pos_label)
    tnr, fpr, fnr, tpr = skm.confusion_matrix(
        y_true,
        y_pred,
        sample_weight=_rescale_sample_weight(sample_weight),
        labels=unique_labels,
        normalize="true",
    ).ravel()
    return fnr


def count(y_true, y_pred) -> int:
    r"""Calculate the number of data points in each group when working with `MetricFrame`.

    The ``y_true`` argument is used to make this calculation. For consistency with
    other metric functions, the ``y_pred`` argument is required, but ignored.

    Read more in the :ref:`User Guide <assessment>`.

    .. versionadded:: 0.7.0

    Parameters
    ----------
    y_true : array_like
        The list of true labels

    y_pred : array_like
        The predicted labels (ignored)

    Returns
    -------
    int
        The number of data points in each group.
    """
    check_consistent_length(y_true, y_pred)
    return len(y_true)


def mean_prediction(y_true, y_pred, sample_weight=None) -> float:
    r"""Calculate the (weighted) mean prediction.

    The true values are ignored, but required as an argument in order
    to maintain a consistent interface

    .. versionadded:: 0.3.0

    Parameters
    ----------
    y_true : array_like
        The true labels (ignored)

    y_pred : array_like
        The predicted labels

    sample_weight : array_like
        Optional array of sample weights

    Returns
    -------
    float
        The (weighted) mean prediction
    """
    y_p = _convert_to_ndarray_and_squeeze(y_pred)
    s_w = np.ones(len(y_p))
    if sample_weight is not None:
        s_w = _rescale_sample_weight(sample_weight)

    # Scale predictions the same way when their weighted sum could
    # overflow, then scale the mean back.
    if y_p.size and y_p.dtype != object:
        max_abs = np.max(np.abs(y_p.astype(float)))
        if np.isfinite(max_abs) and max_abs > 1e250 / y_p.size:
            return max_abs * (np.dot(y_p.astype(float) / max_abs, s_w) / s_w.sum())
    return np.dot(y_p, s_w) / s_w.sum()


def selection_rate(y_true, y_pred, *, pos_label: Any = 1, sample_weight=None) -> float:
    """Calculate the fraction of predicted labels matching the 'good' outcome.

    The argument `pos_label` specifies the 'good' outcome. For consistency with
    other metric functions, the ``y_true`` argument is required, but ignored.

    Read more in the :ref:`User Guide <custom_fairness_metrics>`.

    .. versionadded:: 0.3.0

    Parameters
    ----------
    y_true : array_like
        The true labels (ignored)

    y_pred : array_like
        The predicted labels

    pos_label : Scalar
        The label to treat as the 'good' outcome

    sample_weight : array_like
        Optional array of sample weights

    Returns
    -------
    float
        The selection rate

    Raises
    ------
    ValueError
        If `y_pred` is empty.
    """
    selected = _convert_to_ndarray_and_squeeze(y_pred) == pos_label
    if len(selected) == 0:
        raise ValueError(_EMPTY_INPUT_PREDICTIONS_ERROR_MESSAGE)

    s_w = np.ones(len(selected))
    if sample_weight is not None:
        s_w = _rescale_sample_weight(sample_weight)

    return np.dot(selected, s_w) / s_w.sum()
