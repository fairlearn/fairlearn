# Copyright (c) Fairlearn contributors.
# Licensed under the MIT License.

"""Uncertainty-based sample selection."""

from __future__ import annotations

import warnings
from numbers import Integral, Real

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.utils import _safe_indexing
from sklearn.utils.validation import check_consistent_length, has_fit_parameter

from fairlearn.utils._input_validation import _check_no_missing_values, _merge_columns

__all__ = ["select_uncertain_samples"]

_CONSTRAINTS = ("demographic_parity", "equal_opportunity", "equalized_odds")


def _process_sensitive_features(sensitive_features, n_samples: int) -> np.ndarray:
    """Return the sensitive features as a 1-D array, merging multiple columns."""
    if sensitive_features is None:
        raise ValueError("Must specify `sensitive_features`.")
    _check_no_missing_values(sensitive_features, "sensitive_features")
    sf = np.asarray(sensitive_features)
    if sf.ndim == 2:
        sf = sf[:, 0] if sf.shape[1] == 1 else _merge_columns(sf)
    elif sf.ndim != 1:
        raise ValueError(
            "`sensitive_features` must be one- or two-dimensional, "
            f"got an array with {sf.ndim} dimensions."
        )
    if sf.shape[0] != n_samples:
        raise ValueError("X and the sensitive features must have same number of rows.")
    return sf


def _stratify_labels(sf: np.ndarray, y, n_splits: int):
    """Return the labels to stratify the folds on.

    Joint (sensitive feature, target) labels, or the sensitive feature alone
    when a joint group has fewer than :code:`n_splits` members.
    """
    if y is not None:
        joint = _merge_columns(np.column_stack([sf, y]).astype(str))
        if np.unique(joint, return_counts=True)[1].min() >= n_splits:
            return joint
    return sf


def _append_target(X, y):
    """Return X with the target appended as its last column."""
    if hasattr(X, "columns") and hasattr(X, "assign"):
        columns = list(X.columns)
        if all(isinstance(c, str) for c in columns):
            name = "target"
            while name in columns:
                name = f"_{name}"
        else:
            name = max((c for c in columns if isinstance(c, Integral)), default=-1) + 1
        X = X.copy()
        X[name] = y
        return X
    return np.column_stack([np.asarray(X), y])


def _balanced_weights(groups: np.ndarray) -> np.ndarray:
    """Weights giving every group the same total weight."""
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return len(groups) / (len(counts) * counts[inverse])


def _fit_weighted(estimator, X, s, sample_weight):
    if isinstance(estimator, Pipeline):
        name, final = estimator.steps[-1]
        key = f"{name}__sample_weight"
    else:
        final, key = estimator, "sample_weight"
    if not has_fit_parameter(final, "sample_weight"):
        raise ValueError(
            f"`estimator` must accept `sample_weight` in `fit`; {type(final).__name__} does not."
        )
    return estimator.fit(X, s, **{key: sample_weight})


def select_uncertain_samples(
    X,
    y=None,
    *,
    sensitive_features,
    beta: float = 0.1,
    constraint: str = "demographic_parity",
    estimator=None,
    n_splits: int = 5,
    random_state=None,
    return_scores: bool = False,
):
    r"""Select training samples whose sensitive feature is hard to predict.

    A classifier :math:`\hat{h}(x) \approx P(S = 1 \mid x)` is trained to
    predict the binary sensitive feature :math:`S`, with class-balanced sample
    weights so that :math:`\hat{h}(x) = 1/2` means that :math:`x` carries no
    information about :math:`S`. The samples in the band
    :math:`|\hat{h}(x) - 1/2| \le \beta` are returned
    :footcite:p:`kenfack2024fairdsr,kenfack2025fairicl`. Training a model on
    them, without fairness constraints, reduces its reliance on the sensitive
    feature.

    :math:`\hat{h}` is cross-fitted: the data is split into :code:`n_splits`
    folds, stratified on the sensitive feature and the target, and each fold is
    scored by a classifier trained on the other folds. Every sample can
    therefore be selected.

    Read more in the :ref:`User Guide <uncertainty_selection>`.

    .. versionadded:: 0.16.0

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Non-sensitive features. The type is preserved in the output.

    y : array-like of shape (n_samples,), default=None
        Target labels, used to stratify the folds and, depending on
        :code:`constraint`, by the sensitive attribute classifier.

    sensitive_features : array-like of shape (n_samples,) or (n_samples, n_sensitive)
        Binary sensitive feature. Multiple columns are merged into one, which
        must also be binary.

    beta : float, default=0.1
        Half-width :math:`\beta \in (0, 0.5]` of the band around 1/2. The smaller
        :math:`\beta`, the fewer samples are kept and the stronger the
        intervention; :math:`\beta = 0.5` keeps every sample.

    constraint : {"demographic_parity", "equal_opportunity", "equalized_odds"}, \
            default="demographic_parity"
        Fairness criterion the selection targets:

        - :code:`"demographic_parity"`: :math:`S` is predicted from :code:`X`.
        - :code:`"equal_opportunity"` and :code:`"equalized_odds"`: :math:`S`
          is predicted from :code:`X` and :code:`y`, which is appended to
          :code:`X` as the last feature, and the sample weights balance
          :math:`S` within each label, so that 1/2 means uninformative given
          the label. :code:`y` is required.

    estimator : estimator object, default=None
        Classifier implementing :code:`predict_proba` and accepting
        :code:`sample_weight` in :code:`fit` (for a
        :class:`~sklearn.pipeline.Pipeline`, its last step). It is cloned for
        each fold. Defaults to a
        :class:`~sklearn.ensemble.HistGradientBoostingClassifier`, which
        handles pandas categorical columns natively.

    n_splits : int, default=5
        Number of folds :math:`k` used to cross-fit :math:`\hat{h}`. Each
        classifier is trained on a fraction :math:`(k - 1) / k` of the data.
        A poorly fitted :math:`\hat{h}` scores some samples closer to 1/2 than
        they are, which lets samples whose sensitive feature is predictable into
        the selection; more folds reduce this, at the cost of fitting more
        classifiers.

    random_state : int, RandomState instance or None, default=None
        Controls the shuffling of the folds, and the randomness of the default
        estimator.

    return_scores : bool, default=False
        Whether to also return the cross-fitted :math:`\hat{h}(x)` of every
        sample.

    Returns
    -------
    X_selected : array-like of shape (n_selected, n_features)
        Selected rows of :code:`X`.

    y_selected : array-like of shape (n_selected,) or None
        Selected rows of :code:`y`.

    sensitive_features_selected : array-like
        Selected rows of :code:`sensitive_features`.

    scores : ndarray of shape (n_samples,)
        Cross-fitted probability of the second sorted sensitive value, for all
        samples. Only returned if :code:`return_scores=True`.

    References
    ----------
    .. footbibliography::

    Examples
    --------
    >>> import numpy as np
    >>> from fairlearn.preprocessing import select_uncertain_samples
    >>> rng = np.random.default_rng(0)
    >>> s = rng.integers(0, 2, size=1000)
    >>> X = np.c_[s + rng.normal(size=1000), rng.normal(size=1000)]
    >>> y = (X[:, 1] > 0).astype(int)
    >>> X_unc, y_unc, s_unc = select_uncertain_samples(
    ...     X, y, sensitive_features=s, beta=0.1, random_state=0
    ... )
    >>> 0 < X_unc.shape[0] < 1000
    True

    Train a model on the selected samples only, then use it on every sample:

    >>> from sklearn.linear_model import LogisticRegression
    >>> model = LogisticRegression().fit(X_unc, y_unc)
    >>> y_pred = model.predict(X)
    >>> print(model.score(X, y) > 0.9)
    True
    """
    if isinstance(beta, bool) or not isinstance(beta, Real) or not (0.0 < beta <= 0.5):
        raise ValueError(f"`beta` must be a float in (0, 0.5], got {beta!r}.")
    if isinstance(n_splits, bool) or not isinstance(n_splits, Integral) or n_splits < 2:
        raise ValueError(f"`n_splits` must be an integer of at least 2, got {n_splits!r}.")
    if constraint not in _CONSTRAINTS:
        raise ValueError(f"`constraint` must be one of {_CONSTRAINTS}, got {constraint!r}.")
    if constraint != "demographic_parity" and y is None:
        raise ValueError(f"`y` is required with constraint={constraint!r}.")

    n_samples = len(sensitive_features)
    check_consistent_length(X, sensitive_features)
    if y is not None:
        check_consistent_length(X, y)
    sf = _process_sensitive_features(sensitive_features, n_samples)
    classes = np.unique(sf)
    if classes.shape[0] != 2:
        raise ValueError(
            f"`sensitive_features` must be binary, got {classes.shape[0]} distinct values."
        )
    s = (sf == classes[1]).astype(int)
    y_arr = None if y is None else np.asarray(y).reshape(-1)

    if estimator is None:
        estimator = HistGradientBoostingClassifier(random_state=random_state)
    if not hasattr(estimator, "predict_proba"):
        raise ValueError(
            f"`estimator` must implement `predict_proba`; {type(estimator).__name__} does not."
        )

    # Features of the classifier, and groups whose weights are balanced.
    X_sa, groups = X, s
    if constraint != "demographic_parity":
        X_sa = _append_target(X, y_arr)
        groups = _merge_columns(np.column_stack([s, y_arr]).astype(str))

    scores = np.full(n_samples, np.nan)
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for train_idx, test_idx in folds.split(
        np.zeros(n_samples), _stratify_labels(sf, y_arr, n_splits)
    ):
        if np.unique(s[train_idx]).shape[0] < 2:
            raise ValueError("Every fold must contain both values of the sensitive feature.")
        model = _fit_weighted(
            clone(estimator),
            _safe_indexing(X_sa, train_idx),
            s[train_idx],
            _balanced_weights(groups[train_idx]),
        )
        proba = model.predict_proba(_safe_indexing(X_sa, test_idx))
        scores[test_idx] = proba[:, list(model.classes_).index(1)]

    mask = np.abs(scores - 0.5) <= beta
    if not mask.any():
        warnings.warn(
            f"No uncertain samples were found with beta={beta}; an empty selection is returned.",
            UserWarning,
            stacklevel=2,
        )

    selected = np.flatnonzero(mask)
    X_sel = _safe_indexing(X, selected)
    y_sel = None if y is None else _safe_indexing(y, selected)
    sf_sel = _safe_indexing(sensitive_features, selected)
    if return_scores:
        return X_sel, y_sel, sf_sel, scores
    return X_sel, y_sel, sf_sel
