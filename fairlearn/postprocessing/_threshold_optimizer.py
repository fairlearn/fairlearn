# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

"""Threshold Optimization Post Processing algorithm.

This is based on M. Hardt, E. Price, N. Srebro's paper
"Equality of Opportunity in Supervised Learning" :footcite:`hardt2016equality`
for binary classification with one categorical sensitive feature.
"""

from __future__ import annotations

import logging
import math
from numbers import Integral, Real
from typing import Literal
from warnings import warn

import numpy as np
import pandas as pd
from sklearn import clone
from sklearn.base import BaseEstimator, MetaEstimatorMixin
from sklearn.exceptions import NotFittedError
from sklearn.utils import Bunch
from sklearn.utils.validation import check_is_fitted

from ..utils._common import _get_soft_predictions
from ..utils._input_validation import _KW_CONTROL_FEATURES, _validate_and_reformat_input
from ._constants import (
    BASE_ESTIMATOR_NONE_ERROR_MESSAGE,
    BASE_ESTIMATOR_NOT_FITTED_WARNING,
    LABEL_KEY,
    OUTPUT_SEPARATOR,
    SCORE_KEY,
    SENSITIVE_FEATURE_KEY,
)
from ._interpolated_thresholder import InterpolatedThresholder
from ._relaxed_constraints import maximize_objective_with_tolerance
from ._tradeoff_curve_utilities import (
    METRIC_DICT,
    _extend_confusion_matrix,
    _interpolate_curve,
    _tradeoff_curve,
)

# various error messages
DIFFERENT_INPUT_LENGTH_ERROR_MESSAGE = "{} need to be of equal length."
NON_BINARY_LABELS_ERROR_MESSAGE = "Labels other than 0/1 were provided."
MULTIPLE_DATA_COLUMNS_ERROR_MESSAGE = (
    "Post processing currently only supports a single column in {}."
)
EMPTY_DATA_COLUMNS_ERROR_MESSAGE = "Post processing requires at least one column in {}."
SENSITIVE_FEATURE_NAME_CONFLICT_DETECTED_ERROR_MESSAGE = (
    f"A sensitive feature named {SCORE_KEY} or {LABEL_KEY} "
    "was detected. Please rename your column and try again."
)
SENSITIVE_FEATURE_NAMES_NOT_UNIQUE_ERROR_MESSAGE = (
    "Sensitive feature column names need to be unique."
)
SCORES_DATA_TOO_MANY_COLUMNS_ERROR_MESSAGE = "The provided scores data contains multiple columns."
UNEXPECTED_DATA_TYPE_ERROR_MESSAGE = "Unexpected data type {} encountered."

logger = logging.getLogger(__name__)


# Simple constraints are described by metrics with values between 0 and 1,
# which attain both extremes as the threshold goes from -Inf to Inf.
# These metrics are also required to be "moments" in the same sense as
# required by fairlearn.reductions, so that the interpolation is possible.
SIMPLE_CONSTRAINTS = {
    "selection_rate_parity": "selection_rate",
    "demographic_parity": "selection_rate",
    "false_positive_rate_parity": "false_positive_rate",
    "false_negative_rate_parity": "false_negative_rate",
    "true_positive_rate_parity": "true_positive_rate",
    "true_negative_rate_parity": "true_negative_rate",
}

ALL_CONSTRAINTS = list(SIMPLE_CONSTRAINTS.keys()) + ["equalized_odds"]

# Any "moment" is allowed as a performance metric for simple constraints.
OBJECTIVES_FOR_SIMPLE_CONSTRAINTS = {
    "selection_rate",
    "true_positive_rate",
    "true_negative_rate",
    "accuracy_score",
    "balanced_accuracy_score",
}

# Besides simple constraints we also allow 'equalized_odds' as a constraint.

# For equalized odds, we only allow objectives that are non-decreasing in true_positives,
# when holding n, positives, negatives, true_negatives, and false_positives fixed.
OBJECTIVES_FOR_EQUALIZED_ODDS = {
    "accuracy_score",
    "balanced_accuracy_score",
}

NO_CONTROL_FEATURES = "Control features are not supported by ThresholdOptimizer"
NOT_SUPPORTED_CONSTRAINTS_ERROR_MESSAGE = (
    "Currently only the following constraints are supported: {}.".format(
        ", ".join(sorted(ALL_CONSTRAINTS))
    )
)
NOT_SUPPORTED_OBJECTIVES_FOR_SIMPLE_CONSTRAINTS_ERROR_MESSAGE = (
    "For {{}} only the following objectives are supported: {}.".format(
        ", ".join(sorted(OBJECTIVES_FOR_SIMPLE_CONSTRAINTS))
    )
)
NOT_SUPPORTED_OBJECTIVES_FOR_EQUALIZED_ODDS_ERROR_MESSAGE = (
    "For equalized_odds only the following objectives are supported: {}.".format(
        ", ".join(sorted(OBJECTIVES_FOR_EQUALIZED_ODDS))
    )
)


class ThresholdOptimizer(MetaEstimatorMixin, BaseEstimator):
    """A classifier based on the threshold optimization approach.

     .. versionadded:: 0.3.0

    The classifier is obtained by applying group-specific thresholds to the
    provided estimator. The thresholds are chosen to optimize the provided
    performance objective subject to the provided fairness constraints.

    Read more in the :ref:`User Guide <postprocessing>`.

    Parameters
    ----------
    estimator : object
        A `scikit-learn compatible estimator
        <https://scikit-learn.org/stable/developers/develop.html#estimators>`_
        whose output is postprocessed.

    constraints : str, default='demographic_parity'
        Fairness constraints under which threshold optimization is performed.
        Possible inputs are:

            'demographic_parity', 'selection_rate_parity' (synonymous)
                match the selection rate across groups

            '{false,true}_{positive,negative}_rate_parity'
                match the named metric across groups

            'equalized_odds'
                match true positive and false positive rates across groups

    objective : str, default='accuracy_score'
        Performance objective under which threshold optimization is performed.
        Not all objectives are allowed for all types of constraints.
        Possible inputs are:

            'accuracy_score', 'balanced_accuracy_score'
                allowed for all constraint types

            'selection_rate', 'true_positive_rate', 'true_negative_rate',
                allowed for all constraint types except 'equalized_odds'

    grid_size : int, default=1000
        The values of the constraint metric are discretized according to the
        grid of the specified size over the interval [0,1] and the optimization
        is performed with respect to the constraints achieving those values. In
        case of 'equalized_odds' the constraint metric is the false positive
        rate.

    flip : bool, default=False
        If True, then allow flipping the decision if it improves the resulting

    prefit : bool, default=False
        If True, avoid refitting the given estimator. Note that when used with
        :func:`sklearn.model_selection.cross_val_score`,
        :class:`sklearn.model_selection.GridSearchCV`, this will result in an
        error. In that case, please use ``prefit=False``.

    predict_method : {'auto', 'predict_proba', 'decision_function', 'predict'\
            }, default='auto'

        Defines which method of the ``estimator`` is used to get the output
        values.

            'auto'
                use one of :code:`predict_proba`, :code:`decision_function`, or
                :code:`predict`, in that order.

            'predict_proba'
                use the second column from the output of :code:`predict_proba`.
                It is assumed that the second column represents the positive
                outcome.

            'decision_function'
                use the raw values given by the :code:`decision_function`.

            'predict'
                use the hard values reported by the :code:`predict` method if
                estimator is a classifier, and the regression values if
                estimator is a regressor. This is equivalent to what
                is done in :footcite:`hardt2016equality`.

        .. versionadded:: 0.7
            In previous versions only the ``predict`` method was used
            implicitly.

        .. versionchanged:: 0.10
            The default value changed from ``'predict'`` to ``'auto'``.

    tol : float | None, default=None
        The tolerance for the constraint metric. The range of the constraint metric's values across
        all the sensitive groups is at most `tol`. If `None`, the constraint is not relaxed.
        Relaxation is not supported for `equalized_odds`.

        .. versionadded:: 0.13.0


    Notes
    -----
    The procedure is based on the algorithm of
    Hardt et al. :footcite:`hardt2016equality`.

    Examples
    --------
    >>> from fairlearn.postprocessing import ThresholdOptimizer
    >>> from sklearn.linear_model import LogisticRegression
    >>> X                  = [[0], [1], [2], [3], [4], [5], [6], [7], [8], [9]]
    >>> y                  = [ 1 ,  1 ,  1 ,  1 ,  0,   0 ,  1 ,  0 ,  0 ,  0 ]
    >>> sensitive_features = ["a", "b", "a", "a", "b", "a", "b", "b", "a", "b"]
    >>> unmitigated_lr = LogisticRegression().fit(X, y)
    >>> postprocess_est = ThresholdOptimizer(
    ...                    estimator=unmitigated_lr,
    ...                    constraints="false_negative_rate_parity",
    ...                    objective="balanced_accuracy_score",
    ...                    prefit=True,
    ...                    predict_method='predict_proba')
    >>> postprocess_est.fit(X, y, sensitive_features=sensitive_features)
    ThresholdOptimizer(constraints='false_negative_rate_parity',
                       estimator=LogisticRegression(),
                       objective='balanced_accuracy_score',
                       predict_method='predict_proba', prefit=True)
    """

    def __init__(
        self,
        *,
        estimator=None,
        constraints: Literal[
            "demographic_parity",
            "equalized_odds",
            "false_negative_rate_parity",
            "false_positive_rate_parity",
            "selection_rate_parity",
            "true_negative_rate_parity",
            "true_positive_rate_parity",
        ] = "demographic_parity",
        objective: Literal[
            "accuracy_score",
            "balanced_accuracy_score",
            "selection_rate",
            "true_positive_rate",
            "true_negative_rate",
        ] = "accuracy_score",
        grid_size: int = 1000,
        flip: bool = False,
        prefit: bool = False,
        predict_method: Literal["auto", "predict_proba", "decision_function", "predict"] = "auto",
        tol: float | None = None,
    ):
        self.estimator = estimator
        self.constraints = constraints
        self.objective = objective
        self.grid_size = grid_size
        self.flip = flip
        self.prefit = prefit
        self.predict_method = predict_method
        self.tol = tol

    def fit(self, X, y, *, sensitive_features, **kwargs):
        """Fit the model.

        The fit is based on training features and labels, sensitive features,
        as well as the fairness-unaware predictor or estimator. If an estimator was passed
        in the constructor this fit method will call `fit(X, y, **kwargs)` on said estimator.

        Parameters
        ----------
        X : numpy.ndarray or pandas.DataFrame
            The feature matrix
        y : numpy.ndarray, pandas.DataFrame, pandas.Series, or list
            The label vector. This must only contain binary labels (0 and 1).
        sensitive_features : numpy.ndarray, list, pandas.DataFrame, or pandas.Series
            sensitive features to identify groups by

        Raises
        ------
        ValueError
            If `estimator` is `None`, if `constraints` or `objective` is not
            supported, if `tol` is not `None` or a non-negative number, if `tol` is
            set together with ``constraints="equalized_odds"``, or if
            `control_features` is passed in `kwargs`.
        """
        if self.estimator is None:
            raise ValueError(BASE_ESTIMATOR_NONE_ERROR_MESSAGE)

        if self.tol is not None and (
            isinstance(self.tol, bool)
            or not isinstance(self.tol, Real)
            # integers are always finite, and math.isfinite overflows on very large ones
            or (not isinstance(self.tol, Integral) and not math.isfinite(self.tol))
            or self.tol < 0
        ):
            raise ValueError(f"tol must be None or a non-negative number, got {self.tol!r}.")

        if self.constraints in SIMPLE_CONSTRAINTS:
            if self.objective not in OBJECTIVES_FOR_SIMPLE_CONSTRAINTS:
                raise ValueError(
                    NOT_SUPPORTED_OBJECTIVES_FOR_SIMPLE_CONSTRAINTS_ERROR_MESSAGE.format(
                        self.constraints
                    )
                )

        elif self.constraints == "equalized_odds":
            if self.objective not in OBJECTIVES_FOR_EQUALIZED_ODDS:
                raise ValueError(NOT_SUPPORTED_OBJECTIVES_FOR_EQUALIZED_ODDS_ERROR_MESSAGE)
            if self.tol is not None:
                raise ValueError("Relaxed constraints are not supported for equalized odds.")
        else:
            raise ValueError(NOT_SUPPORTED_CONSTRAINTS_ERROR_MESSAGE)

        self._predict_method = self.predict_method

        if kwargs.get(_KW_CONTROL_FEATURES) is not None:
            raise ValueError(NO_CONTROL_FEATURES)

        _, _, sensitive_feature_vector, _ = _validate_and_reformat_input(
            X,
            y,
            sensitive_features=sensitive_features,
            enforce_binary_labels=True,
        )

        # postprocessing can't handle 0/1 as floating point numbers, so this
        # converts it to int
        if type(y) in [np.ndarray, pd.DataFrame, pd.Series]:
            y = y.astype(int)
        else:
            y = [int(y_val) for y_val in y]

        if not self.prefit:
            # Following is on two lines due to issue when estimator comes from
            # TensorFlow
            self.estimator_ = clone(self.estimator)
            self.estimator_.fit(X, y, **kwargs)
        else:
            try:
                check_is_fitted(self.estimator)
            except NotFittedError:
                warn(BASE_ESTIMATOR_NOT_FITTED_WARNING.format(type(self).__name__), stacklevel=2)
            self.estimator_ = self.estimator

        scores = _get_soft_predictions(self.estimator_, X, self._predict_method)
        if self.constraints == "equalized_odds":
            self.x_metric_ = "false_positive_rate"
            self.y_metric_ = "true_positive_rate"
            threshold_optimization_method = self._threshold_optimization_for_equalized_odds
        else:
            self.x_metric_ = SIMPLE_CONSTRAINTS[self.constraints]
            self.y_metric_ = self.objective
            threshold_optimization_method = self._threshold_optimization_for_simple_constraints

        self.interpolated_thresholder_ = threshold_optimization_method(
            sensitive_feature_vector, y, scores
        )
        return self

    def predict(self, X, *, sensitive_features, random_state=None):
        """Predict label for each sample in X while taking into account sensitive features.

        Parameters
        ----------
        X : numpy.ndarray or pandas.DataFrame
            feature matrix
        sensitive_features : numpy.ndarray, list, pandas.DataFrame, pandas.Series
            sensitive features to identify groups by
        random_state : int or :class:`numpy.random.RandomState` instance, default=None
            Controls random numbers used for randomized predictions. Pass an
            int for reproducible output across multiple function calls.

        Returns
        -------
        numpy.ndarray
            The prediction in the form of a scalar or vector.
            If `X` represents the data for a single example the result will be
            a scalar. Otherwise the result will be a vector.
        """
        check_is_fitted(self)
        return self.interpolated_thresholder_.predict(
            X, sensitive_features=sensitive_features, random_state=random_state
        )

    def _pmf_predict(self, X, *, sensitive_features):
        """Probabilistic mass function.

        Parameters
        ----------
        X : numpy.ndarray or pandas.DataFrame
            Feature matrix
        sensitive_features : numpy.ndarray, list, pandas.DataFrame, pandas.Series
            Sensitive features to identify groups by

        Returns
        -------
        numpy.ndarray
            array of tuples with probabilities for predicting 0 or 1,
            respectively. The sum of the two numbers in each tuple needs to
            add up to 1.
        """
        check_is_fitted(self)
        return self.interpolated_thresholder_._pmf_predict(
            X, sensitive_features=sensitive_features
        )

    def _threshold_optimization_for_simple_constraints(
        self, sensitive_features, labels, scores
    ) -> InterpolatedThresholder:
        """Calculate the objective value across all values of constraints.

        These calculations are made at different thresholds over the scores. Subsequently sums
        each sensitive feature value's contribution to the objective on the whole dataset.
        The maximum objective point is the
        selected solution, which is recreated by interpolating between two points on the convex
        hull of all solutions. Each sensitive feature value has its own predictor in the resulting
        postprocessed predictor, which requires the sensitive feature value as an input.

        This method assumes that sensitive_features, labels, and scores are non-empty data
        structures of equal length, and labels contains only binary labels 0 and 1.

        Parameters
        ----------
        sensitive_features : list, numpy.ndarray, pandas.DataFrame, or pandas.Series
            Sensitive features to identify groups by
        labels : list, numpy.ndarray, pandas.DataFrame, or pandas.Series
            the labels of the dataset
        scores : list, numpy.ndarray, pandas.DataFrame, or pandas.Series
            the scores produced by a predictor's prediction

        Returns
        -------
        InterpolatedThresholder
            the postprocessed predictor.
        """
        self._tradeoff_curve = {}
        self._x_grid = np.linspace(0, 1, self.grid_size + 1)

        data_grouped_by_sensitive_feature = _reformat_and_group_data(
            sensitive_features, labels, scores
        )
        n_positive = sum(group[LABEL_KEY].sum() for _, group in data_grouped_by_sensitive_feature)
        overall_counts = (len(labels), n_positive, len(labels) - n_positive)

        # Each group's additive contribution to the objective on the whole dataset.
        objective_contributions = {}

        for sensitive_feature_value, group in data_grouped_by_sensitive_feature:
            metrics_curve_convex_hull = _tradeoff_curve(
                group,
                sensitive_feature_value,
                flip=self.flip,
                x_metric=self.x_metric_,
                y_metric=self.y_metric_,
            )

            self._tradeoff_curve[sensitive_feature_value] = _interpolate_curve(
                metrics_curve_convex_hull, "x", "y", "operation", self._x_grid
            )
            group_positive = group[LABEL_KEY].sum()
            objective_contributions[sensitive_feature_value] = _objective_contribution(
                self._tradeoff_curve[sensitive_feature_value],
                x_metric=self.x_metric_,
                objective=self.y_metric_,
                group_counts=(len(group), group_positive, len(group) - group_positive),
                overall_counts=overall_counts,
            )

            logger.debug(OUTPUT_SEPARATOR)
            logger.debug("Processing %s", str(sensitive_feature_value))
            logger.debug(OUTPUT_SEPARATOR)
            logger.debug("DATA")
            logger.debug(group)
            logger.debug("Tradeoff curve")
            logger.debug(metrics_curve_convex_hull)

        if not self.tol:
            overall_tradeoff_curve = pd.Series(
                np.sum(list(objective_contributions.values()), axis=0)
            )

            self._overall_tradeoff_curve = pd.DataFrame(
                {"x": self._x_grid, "y": overall_tradeoff_curve}
            )

            # Find maximum objective point given that at each point the constraint value for each
            # sensitive feature value is identical by design.
            i_best = overall_tradeoff_curve.idxmax()
            self._x_best = self._x_grid[i_best]
            self._x_best_per_group = dict.fromkeys(objective_contributions.keys(), self._x_best)
            self._y_best = overall_tradeoff_curve[i_best]
            optimal_indices = [i_best] * len(objective_contributions)

            logger.debug(OUTPUT_SEPARATOR)
            logger.debug("From tradeoff curves")
            logger.debug(
                "Best point (simple constraints): %s=%.3f, %s=%.3f",
                self.y_metric_,
                self._y_best,
                self.x_metric_,
                self._x_best,
            )
            logger.debug(OUTPUT_SEPARATOR)

        else:
            optimal_indices, self._y_best = maximize_objective_with_tolerance(
                dataframes=[
                    pd.DataFrame({"x": self._x_grid, "y": contribution})
                    for contribution in objective_contributions.values()
                ],
                weights=[1.0] * len(objective_contributions),
                tol=self.tol,
            )

            self._x_best_per_group = {
                group: self._x_grid[idx]
                for group, idx in zip(self._tradeoff_curve.keys(), optimal_indices, strict=False)
            }

        max_x = max(self._x_best_per_group.values())
        min_x = min(self._x_best_per_group.values())
        self._between_groups = max_x - min_x

        # Create the solution as interpolation of multiple points with a separate
        # interpolation per sensitive feature value.
        interpolation_dict = {}

        for sensitive_feature_value, idx_best in zip(
            self._tradeoff_curve, optimal_indices, strict=False
        ):
            best_interpolation = self._tradeoff_curve[sensitive_feature_value].iloc[idx_best]
            interpolation_dict[sensitive_feature_value] = Bunch(
                p0=best_interpolation.p0,
                operation0=best_interpolation.operation0,
                p1=best_interpolation.p1,
                operation1=best_interpolation.operation1,
            )

        return InterpolatedThresholder(
            self.estimator_,
            interpolation_dict,
            prefit=True,
            predict_method=self._predict_method,
        ).fit(None, None)

    def _threshold_optimization_for_equalized_odds(self, sensitive_features, labels, scores):
        """Calculate the ROC curve of every sensitive feature value at different thresholds.

        Subsequently takes the overlapping region of the ROC curves, and finds the best
        solution by selecting the point on the curve with maximum objective value.

        This method assumes that sensitive_features, labels, and scores are non-empty data
        structures of equal length, and labels contains only binary labels 0 and 1.

        Parameters
        ----------
        sensitive_features : list, numpy.ndarray, pandas.DataFrame, or pandas.Series
            Sensitive features to identify groups by
        labels : list, numpy.ndarray, pandas.DataFrame, or pandas.Series
            the labels of the dataset
        scores : list, numpy.ndarray, pandas.DataFrame, or pandas.Series
            the scores produced by a predictor's prediction

        Returns
        -------
        InterpolatedThresholder
            the postprocessed predictor.
        """
        data_grouped_by_sensitive_feature = _reformat_and_group_data(
            sensitive_features, labels, scores
        )

        n = len(labels)

        n_positive = labels.sum().loc[0] if isinstance(labels, pd.DataFrame) else sum(labels)
        n_negative = n - n_positive
        self._tradeoff_curve = {}
        self._x_grid = np.linspace(0, 1, self.grid_size + 1)
        y_values = pd.DataFrame()

        for (
            sensitive_feature_value,
            group,
        ) in data_grouped_by_sensitive_feature:
            roc_convex_hull = _tradeoff_curve(group, sensitive_feature_value, flip=self.flip)
            self._tradeoff_curve[sensitive_feature_value] = _interpolate_curve(
                roc_convex_hull, "x", "y", "operation", self._x_grid
            )
            y_values[sensitive_feature_value] = self._tradeoff_curve[sensitive_feature_value]["y"]

            logger.debug(OUTPUT_SEPARATOR)
            logger.debug("Processing %s", str(sensitive_feature_value))
            logger.debug(OUTPUT_SEPARATOR)
            logger.debug("DATA")
            logger.debug(group)
            logger.debug("ROC curve: convex")
            logger.debug(roc_convex_hull)

        # Calculate the overlap of the ROC curves by taking the lowest y value
        # at every given x.
        self._y_min = np.amin(y_values, axis=1)
        # Calculate the confusion matrix counts based on the false positive rate
        # (along the x axis) and the true positive rate (along the y axis).
        counts = _extend_confusion_matrix(
            false_positives=(n_negative * self._x_grid),
            true_negatives=(n_negative * (1.0 - self._x_grid)),
            true_positives=(n_positive * self._y_min),
            false_negatives=(n_positive * (1.0 - self._y_min)),
        )
        objective_values = np.around(METRIC_DICT[self.objective](counts), 15)
        # Calculate the error at any given x as the sum of
        # a) the proportion of negative labels multiplied by x which represents
        #    the conditional probability P[Y_hat=1 | Y=0], i.e. the probability
        #    of a positive prediction given a negative label.
        # b) the proportion of positive labels multiplied by 1-y_min, where y_min
        #    represents the conditional probability P[Y_hat=1 | Y=1], i.e. the
        #    probability of a correct prediction of a positive label, so 1-y_min
        #    represents a negative prediction given a positive label.
        i_best_EO = objective_values.idxmax()

        self._x_best = self._x_grid[i_best_EO]
        self._y_best = self._y_min[i_best_EO]

        # create the solution as interpolation of multiple points with a separate
        # interpolation per sensitive feature
        interpolation_dict = {}
        for sensitive_feature_value in self._tradeoff_curve:
            roc_result = self._tradeoff_curve[sensitive_feature_value].transpose()[i_best_EO]
            # p_ignore * x_best represent the diagonal of the ROC plot.
            if roc_result.y == roc_result.x:
                # result is on the diagonal of the ROC plot, i.e. p_ignore is not required
                p_ignore = 0
            else:
                # Calculate p_ignore to change prediction P to y_best
                # p_ignore * x_best + (1 - p_ignore) * P
                difference_from_best_predictor_for_sensitive_feature = roc_result.y - self._y_best
                vertical_distance_from_diagonal = roc_result.y - roc_result.x
                p_ignore = (
                    difference_from_best_predictor_for_sensitive_feature
                    / vertical_distance_from_diagonal
                )

            interpolation_dict[sensitive_feature_value] = Bunch(
                p_ignore=p_ignore,
                prediction_constant=self._x_best,
                p0=roc_result.p0,
                operation0=roc_result.operation0,
                p1=roc_result.p1,
                operation1=roc_result.operation1,
            )

        logger.debug(OUTPUT_SEPARATOR)
        logger.debug("From ROC curves")
        logger.debug(
            "Best point (EO): %s=%.3f, FP rate=%.3f, TP rate=%.3f",
            self.objective,
            objective_values[i_best_EO],
            self._x_best,
            self._y_best,
        )
        logger.debug(OUTPUT_SEPARATOR)

        return InterpolatedThresholder(
            self.estimator_,
            interpolation_dict,
            prefit=True,
            predict_method=self._predict_method,
        ).fit(None, None)


def _objective_contribution(curve, *, x_metric, objective, group_counts, overall_counts):
    """Compute a group's additive contribution to the objective on the whole dataset.

    The objectives are rates over all samples, positives or negatives, so each group
    contributes its count of correct or selected samples divided by the overall count.
    The objective on the whole dataset is the sum of the contributions over the groups.

    Parameters
    ----------
    curve : pandas.DataFrame
        The group's interpolated tradeoff curve with the constraint value in column 'x'
        and the group's objective value in column 'y'.
    x_metric : str
        The metric of the constraint.
    objective : str
        The objective.
    group_counts, overall_counts : tuple of int
        The number of samples, positives and negatives in the group and overall.

    Returns
    -------
    numpy.ndarray
        The contribution at every point of the curve.
    """
    n_group, positive_group, negative_group = group_counts
    n, positive, negative = overall_counts
    x = curve["x"].to_numpy(dtype=float)
    y = curve["y"].to_numpy(dtype=float)
    if objective in ("selection_rate", "accuracy_score"):
        return n_group / n * y
    if objective == "true_positive_rate":
        return positive_group / positive * y
    if objective == "true_negative_rate":
        return negative_group / negative * y

    # The balanced accuracy y is the mean of the true positive and true negative rates,
    # and the constraint value x gives a second equation for the two rates.
    if x_metric == "true_positive_rate":
        tpr = x
    elif x_metric == "false_negative_rate":
        tpr = 1 - x
    elif x_metric == "true_negative_rate":
        tpr = 2 * y - x
    elif x_metric == "false_positive_rate":
        tpr = 2 * y - (1 - x)
    else:
        # selection_rate * n = tpr * positives + (1 - tnr) * negatives
        tpr = (n_group * x - negative_group + 2 * y * negative_group) / n_group
    tnr = 2 * y - tpr
    return 0.5 * tpr * positive_group / positive + 0.5 * tnr * negative_group / negative


def _reformat_and_group_data(sensitive_features, labels, scores, sensitive_feature_names=None):
    """Reformats the data into a new pandas.DataFrame and group by sensitive feature values.

    The data are provided as three arguments (`sensitive_features`, `labels`, `scores`) and
    the new  DataFrame is grouped by sensitive feature values so that subsequently each group
    can be handled separately.

    Parameters
    ----------
    sensitive_features : list, numpy.ndarray, pandas.DataFrame, or pandas.Series
        Sensitive features to identify groups by
    labels : list, numpy.ndarray, pandas.DataFrame, or pandas.Series
        the labels of the dataset
    scores : list, numpy.ndarray, pandas.DataFrame, or pandas.Series
        the scores produced by a predictor's prediction
    sensitive_feature_names : list of hashable values
        list of names for the sensitive features in case they were not
        implicitly provided (e.g. if `sensitive_features` is of type
        pandas.DataFrame); default None

    Returns
    -------
    pandas.DataFrameGroupBy
        the training data for the mitigator, grouped by sensitive feature value
    """
    data_dict = {}

    sensitive_feature_names = _reformat_data_into_dict(
        SENSITIVE_FEATURE_KEY,
        data_dict,
        sensitive_features,
        column_names=sensitive_feature_names,
        allow_multiple_columns=True,
    )
    _reformat_data_into_dict(SCORE_KEY, data_dict, scores)
    _reformat_data_into_dict(LABEL_KEY, data_dict, labels)

    data = pd.DataFrame(data_dict)
    sensitive_feature_columns = [
        data.iloc[:, column_index] for column_index in range(len(sensitive_feature_names))
    ]
    if len(sensitive_feature_columns) == 1:
        return data.groupby(sensitive_feature_columns[0])
    return data.groupby(sensitive_feature_columns)


def _reformat_data_into_dict(
    key,
    data_dict,
    additional_data,
    *,
    column_names=None,
    allow_multiple_columns=False,
):
    """Add `additional_data` to `data_dict` with key `key`.

    Before `additional_data` is added to `data_dict` it is first
    reformatted into a numpy.ndarray or list.

    Parameters
    ----------
    key : str
        the key in `data_dict` at which `additional_data` should be stored;
        `key` should describe the purpose of `additional_data` in `data_dict`
    data_dict : dict
        the dictionary containing all the relevant data; `additional_data`
        will be inserted at the key `key`.
    additional_data : numpy.ndarray, pandas.DataFrame, pandas.Series, or list
        the data to be added to `data_dict` at the specified `key`
    column_names : list of hashable values, default=None
        the names to use for the columns in `additional_data`
    allow_multiple_columns : bool, default=False
        whether `additional_data` may contain more than one column

    Returns
    -------
    list of hashable values
        The columns added to `data_dict`
    """

    def _validate_column_names(names, column_count):
        if column_count == 0:
            raise ValueError(EMPTY_DATA_COLUMNS_ERROR_MESSAGE.format(key))
        if names is not None:
            if len(names) != column_count:
                raise ValueError(DIFFERENT_INPUT_LENGTH_ERROR_MESSAGE.format("column names"))
            missing_name_count = sum(
                pd.api.types.is_scalar(name) and bool(pd.isna(name)) for name in names
            )
            if not pd.Index(names).is_unique or missing_name_count > 1:
                raise ValueError(SENSITIVE_FEATURE_NAMES_NOT_UNIQUE_ERROR_MESSAGE)
            for name in names:
                if name in {SCORE_KEY, LABEL_KEY}:
                    raise ValueError(SENSITIVE_FEATURE_NAME_CONFLICT_DETECTED_ERROR_MESSAGE)
            return names

        if column_count == 1:
            return [key]
        return [f"{key}_{i}" for i in range(column_count)]

    def _add_columns(columns, names):
        if len(names) > 1 and not allow_multiple_columns:
            raise ValueError(MULTIPLE_DATA_COLUMNS_ERROR_MESSAGE.format(key))

        for name, values in zip(names, columns, strict=False):
            data_dict[name] = values
        return names

    if isinstance(additional_data, np.ndarray):
        if additional_data.ndim == 0:
            raise ValueError(EMPTY_DATA_COLUMNS_ERROR_MESSAGE.format(key))
        if len(additional_data.shape) > 2:
            raise ValueError(MULTIPLE_DATA_COLUMNS_ERROR_MESSAGE.format(key))

        if len(additional_data.shape) == 1:
            values = additional_data.reshape(-1, 1)
        else:
            values = additional_data

        names = _validate_column_names(column_names, values.shape[1])
        return _add_columns([values[:, i] for i in range(values.shape[1])], names)

    elif isinstance(additional_data, pd.DataFrame):
        if allow_multiple_columns:
            names = list(additional_data.columns) if column_names is None else column_names
        else:
            names = column_names
        names = _validate_column_names(names, len(additional_data.columns))
        columns = [additional_data.iloc[:, i].to_numpy() for i in range(len(names))]
        return _add_columns(columns, names)

    elif isinstance(additional_data, pd.Series):
        names = _validate_column_names(column_names, 1)
        data_dict[names[0]] = additional_data.values
        return names

    elif isinstance(additional_data, list):
        values = np.asarray(additional_data, dtype=object)
        if values.ndim > 2 or (
            values.ndim == 1
            and any(isinstance(row, (list, tuple, np.ndarray)) for row in additional_data)
        ):
            raise ValueError(MULTIPLE_DATA_COLUMNS_ERROR_MESSAGE.format(key))
        if values.ndim == 1:
            values = values.reshape(-1, 1)

        names = _validate_column_names(column_names, values.shape[1])
        return _add_columns([values[:, i] for i in range(values.shape[1])], names)

    else:
        raise TypeError(UNEXPECTED_DATA_TYPE_ERROR_MESSAGE.format(type(additional_data)))
