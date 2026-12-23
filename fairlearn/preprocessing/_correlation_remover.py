# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

from collections.abc import Iterable

import narwhals.stable.v1 as nw
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_array, check_is_fitted, validate_data


class CorrelationRemover(TransformerMixin, BaseEstimator):
    r"""
    A component that filters out sensitive correlations in a dataset.

    CorrelationRemover applies a linear transformation to the non-sensitive feature columns
    in order to remove their correlation with the sensitive feature columns while retaining
    as much information as possible (as measured by the least-squares error).

    Read more in the :ref:`User Guide <preprocessing>`.

    .. versionadded:: 0.6.0

    .. versionchanged:: 0.8.0
        Added the :attr:`n_features_in_` and :attr:`feature_names_in_` attributes.

    .. versionchanged:: 0.12.0
        The estimator became fully :code:`scikit-learn` compatible.

    Parameters
    ----------
    sensitive_feature_ids : list, default=()
        List of columns to filter out. This can be a sequence of
        either int, in the case of numpy, or string, in the case of pandas.
    alpha : float, default=1
        Parameter to control how much to filter. For alpha=1.0 we filter out
        all information, while for alpha=0.0 we don't apply any.

    Notes
    -----
    This method will change the original dataset by removing all correlation with sensitive
    values. In mathematical terms, assume we have the original dataset :math:`\mathbf{X}`, which
    contains a set of **sensitive features** denoted by :math:`\mathbf{S}` and a set of
    **non-sensitive features** denoted by :math:`\mathbf{Z}`. The goal is to remove
    correlations between the sensitive features and the non-sensitive features.

    Let :math:`m_s` and :math:`m_{ns}` denote the number of sensitive and non-sensitive
    features, respectively.
    Let :math:`\bar{\mathbf{s}}` represent the mean of the sensitive features, *i.e.*,
    :math:`\bar{\mathbf{s}} = [\bar{s}_1, \dots, \bar{s}_{m_s}]^\top`, where
    :math:`\bar{s}_j` is the mean of the :math:`j\text{-th}` sensitive feature.

    For each non-sensitive feature :math:`\mathbf{z}_j\in\mathbb{R}^n`, where
    :math:`j=1,\dotsc,m_{ns}`, we compute an optimal weight vector
    :math:`\mathbf{w}_j^* \in \mathbb{R}^{m_s}` that minimizes the following least squares
    objective:

    .. math::

        \min _{\mathbf{w}} \| \mathbf{z}_j - (\mathbf{S}-\mathbf{1}_n\times\bar{\mathbf{s}}^\top) \mathbf{w} \|_2^2

    where :math:`\mathbf{1}_n` is the all-one vector in :math:`\mathbb{R}^n`.

    In other words, :math:`\mathbf{w}_j^*` is the solution to a linear regression problem where
    we project :math:`\mathbf{z}_j` onto the centered sensitive features. The weight matrix
    :math:`\mathbf{W}^* = (\mathbf{w}_1^*, \dots, \mathbf{w}_{m_{ns}}^*)` is thus obtained by
    solving this regression for each non-sensitive feature.

    Once we have the optimal weight matrix :math:`\mathbf{W}^*`, we compute the **residual
    non-sensitive features** :math:`\mathbf{Z}^*` as follows:

    .. math::

        \mathbf{Z}^* = \mathbf{Z} - (\mathbf{S}-\mathbf{1}_n\times\bar{\mathbf{s}}^\top) \mathbf{W}^*

    The columns in :math:`\mathbf{S}` will be dropped from the dataset :math:`\mathbf{X}`, and
    :math:`\mathbf{Z}^*` will replace the original non-sensitive features :math:`\mathbf{Z}`, but
    the hyper parameter :math:`\alpha` does allow you to tweak the amount of filtering that gets
    applied:

    .. math::

        \mathbf{X}_{\text{tfm}} = \alpha \mathbf{X}_{\text{filtered}} + (1-\alpha) \mathbf{X}_{\text{orig}}

    Note that the lack of correlation does not imply anything about statistical dependence.
    Therefore, we expect this to be most appropriate as a preprocessing step for
    (generalized) linear models.

    """

    def __init__(self, *, sensitive_feature_ids: Iterable = (), alpha: float = 1):
        self.sensitive_feature_ids = sensitive_feature_ids
        self.alpha = alpha

    def _split_X(self, X):
        """Split up X into a sensitive and non-sensitive group."""
        sensitive = [self.lookup_[i] for i in self._sensitive_feature_ids_]
        non_sensitive = [i for i in range(X.shape[1]) if i not in sensitive]
        return X[:, non_sensitive], X[:, sensitive]

    def _build_lookup(self, X):
        """Build column lookup metadata without mutating estimator state."""
        X = nw.from_native(X, pass_through=True, eager_only=True)
        if isinstance(X, nw.DataFrame):
            lookup = {c: i for i, c in enumerate(X.columns)}
            columns_in = list(X.columns)
            return X.to_numpy(), lookup, columns_in
        columns_in = None
        # correctly handle a 1d input
        X = check_array(X, ensure_2d=False, ensure_min_samples=0)
        if len(X.shape) == 1:
            return X, {0: 0}, columns_in
        return X, {i: i for i in range(X.shape[1])}, columns_in

    def _create_lookup(self, X):
        """Create a lookup to handle column names correctly."""
        X, self.lookup_, self._columns_in_ = self._build_lookup(X)
        return X

    def fit(self, X, y=None):
        """Learn the projection required to make the dataset uncorrelated with sensitive columns.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The feature matrix. pandas DataFrame, Polars DataFrame, and PyArrow
            Table inputs are supported. Sensitive feature columns identified by
            ``sensitive_feature_ids`` must be present in ``X``.
        y : Ignored
            Not used; present for API compatibility with scikit-learn.

        Returns
        -------
        self : object
            Fitted CorrelationRemover instance.

        Raises
        ------
        ValueError
            If the number of features in ``X`` differs from the number seen
            during a previous call to ``fit``.
        """
        first_call = not hasattr(self, "_n_features_in_")
        sensitive_feature_ids = (
            () if self.sensitive_feature_ids is None else tuple(self.sensitive_feature_ids)
        )

        self._check_sensitive_features_in_X(X, sensitive_feature_ids=sensitive_feature_ids)
        X, lookup, columns_in = self._build_lookup(X)
        X = validate_data(self, X, reset=first_call)

        if not first_call and self._n_features_in_ != X.shape[1]:
            raise ValueError(
                f"X has {X.shape[1]} features, but {self.__class__.__name__} "
                f"is expecting {self._n_features_in_} features as input"
            )

        self.lookup_ = lookup
        self._columns_in_ = columns_in
        self._sensitive_feature_ids_ = sensitive_feature_ids

        X_use, X_sensitive = self._split_X(X)

        # correctly handle zero provided sensitive features
        self.sensitive_mean_ = (
            np.array([]) if X_sensitive.shape[1] == 0 else X_sensitive.mean(axis=0)
        )

        X_s_center = X_sensitive - self.sensitive_mean_
        self.beta_, _, _, _ = np.linalg.lstsq(X_s_center, X_use, rcond=None)

        self._n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        """Transform X by applying the correlation remover.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The feature matrix to transform. pandas DataFrame, Polars DataFrame,
            and PyArrow Table inputs are supported. Must have the same number of
            features as the ``X`` passed to ``fit``.

        Returns
        -------
        numpy.ndarray
            The transformed feature matrix with sensitive correlations removed.
            The sensitive feature columns are dropped; non-sensitive columns
            are replaced by their residuals after projecting out the sensitive
            features, blended with the originals according to ``alpha``.

        Raises
        ------
        NotFittedError
            If the estimator has not been fitted yet.
        ValueError
            If the number of features in ``X`` differs from the number seen
            during ``fit``, or named columns do not match the fitted column order.
        """
        check_is_fitted(
            self,
            ["beta_", "_n_features_in_", "lookup_", "sensitive_mean_", "_sensitive_feature_ids_"],
        )

        X = nw.from_native(X, pass_through=True, eager_only=True)
        if isinstance(X, nw.DataFrame):
            if self._columns_in_ is not None and list(X.columns) != self._columns_in_:
                raise ValueError(
                    "Named columns must match the columns and order seen during fit. "
                    f"Expected columns: {self._columns_in_}; got: {list(X.columns)}."
                )
            X = X.to_numpy()

        X = validate_data(self, X, reset=False)
        if self._n_features_in_ != X.shape[1]:
            raise ValueError(
                f"X has {X.shape[1]} features, but {self.__class__.__name__} "
                f"is expecting {self._n_features_in_} features as input"
            )

        X_use, X_sensitive = self._split_X(X)
        X_s_center = X_sensitive - self.sensitive_mean_
        X_filtered = X_use - X_s_center.dot(self.beta_)
        X_use = np.atleast_2d(X_use)
        X_filtered = np.atleast_2d(X_filtered)
        return self.alpha * X_filtered + (1 - self.alpha) * X_use

    def get_feature_names_out(self, input_features=None):
        """Get output feature names for transformation.

        The sensitive feature columns are dropped, so the output contains the
        non-sensitive features in their input order.

        Parameters
        ----------
        input_features : array-like of str or None, default=None
            Input feature names. If ``None``, the column names seen during
            ``fit`` are used, or ``["x0", "x1", ...]`` if ``X`` had no column
            names. If given, it must match the column names seen during ``fit``.

        Returns
        -------
        numpy.ndarray of str
            The names of the transformed features.

        Raises
        ------
        NotFittedError
            If the estimator has not been fitted yet.
        ValueError
            If ``input_features`` does not match the features seen during ``fit``.
        """
        check_is_fitted(self, ["beta_", "_n_features_in_", "lookup_", "_sensitive_feature_ids_"])

        if input_features is None:
            if self._columns_in_ is not None:
                input_features = self._columns_in_
            else:
                input_features = [f"x{i}" for i in range(self._n_features_in_)]
        elif len(input_features) != self._n_features_in_:
            raise ValueError(
                f"input_features should have length equal to number of features "
                f"({self._n_features_in_}), got {len(input_features)}"
            )
        elif self._columns_in_ is not None and list(input_features) != self._columns_in_:
            raise ValueError("input_features is not equal to the column names seen during fit")

        sensitive = {self.lookup_[i] for i in self._sensitive_feature_ids_}
        return np.asarray(
            [name for i, name in enumerate(input_features) if i not in sensitive], dtype=object
        )

    def _check_sensitive_features_in_X(self, X, sensitive_feature_ids=None) -> None:
        """Check if the sensitive features are in X."""
        if sensitive_feature_ids is None:
            sensitive_feature_ids = self.sensitive_feature_ids
        X = nw.from_native(X, pass_through=True, eager_only=True)
        if isinstance(X, nw.DataFrame):
            missing_columns = [c for c in sensitive_feature_ids if c not in X.columns]
        else:
            X = check_array(X, ensure_2d=False, ensure_min_samples=0)
            if X.ndim == 1:
                return
            missing_columns = [i for i in sensitive_feature_ids if i not in range(X.shape[1])]

        if len(missing_columns) > 0:
            raise ValueError(
                f"0 feature(s) (shape=({len(missing_columns)}, 0)) while a minimum of "
                f"{len(missing_columns)} is required. "
                f"Columns {missing_columns} not found in the input data."
            )
