# Copyright (c) Fairlearn contributors.
# Licensed under the MIT License.

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fairlearn.preprocessing import _uncertainty_selection as us
from fairlearn.preprocessing import select_uncertain_samples


def _make_data(n=3000, separation=1.0, seed=0, p_s=0.5):
    """Features where the first column is a noisy proxy of the sensitive feature."""
    rng = np.random.default_rng(seed)
    s = (rng.random(n) < p_s).astype(int)
    X = np.c_[separation * s + rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)]
    y = ((X[:, 0] + X[:, 1] + rng.normal(scale=0.5, size=n)) > 0.5).astype(int)
    return X, y, s


class _NoProba(ClassifierMixin, BaseEstimator):
    def fit(self, X, y, sample_weight=None):
        return self

    def predict(self, X):
        return np.zeros(len(X))


def _lr():
    return LogisticRegression()


def test_selection_is_the_band_around_one_half():
    X, y, s = _make_data()
    X_unc, y_unc, s_unc, scores = select_uncertain_samples(
        X, y, sensitive_features=s, beta=0.1, estimator=_lr(), random_state=0, return_scores=True
    )
    mask = np.abs(scores - 0.5) <= 0.1
    assert not np.isnan(scores).any()
    np.testing.assert_array_equal(X_unc, X[mask])
    np.testing.assert_array_equal(y_unc, y[mask])
    np.testing.assert_array_equal(s_unc, s[mask])


def test_every_sample_is_scored_out_of_fold():
    # A random forest memorises its training samples: in-sample scores of a
    # pure-noise feature would be close to 0 or 1. Out-of-fold scores are not.
    rng = np.random.default_rng(1)
    X = rng.normal(size=(1000, 2))
    s = rng.integers(0, 2, 1000)
    rf = RandomForestClassifier(n_estimators=50, random_state=0)
    _, _, _, scores = select_uncertain_samples(
        X, sensitive_features=s, estimator=rf, random_state=0, return_scores=True
    )
    assert np.median(np.abs(scores - 0.5)) < 0.25


def test_estimator_must_accept_sample_weight():
    X, _, s = _make_data(n=300)
    with pytest.raises(ValueError, match="sample_weight"):
        select_uncertain_samples(X, sensitive_features=s, estimator=KNeighborsClassifier())


def test_balanced_weights_make_one_half_uninformative():
    # Imbalanced S, features independent of S: with balanced weights the
    # scores stay around 1/2, so the band keeps (almost) everything.
    rng = np.random.default_rng(2)
    X = rng.normal(size=(4000, 3))
    s = (rng.random(4000) < 0.15).astype(int)
    _, _, _, scores = select_uncertain_samples(
        X, sensitive_features=s, estimator=_lr(), random_state=0, return_scores=True
    )
    assert abs(np.median(scores) - 0.5) < 0.05
    X_unc, _, _ = select_uncertain_samples(
        X, sensitive_features=s, estimator=_lr(), beta=0.1, random_state=0
    )
    assert len(X_unc) > 0.95 * len(X)


def test_smaller_beta_is_a_stronger_intervention():
    X, y, s = _make_data(seed=3)
    sizes = []
    for beta in [0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.01]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            sizes.append(
                len(
                    select_uncertain_samples(
                        X, y, sensitive_features=s, beta=beta, estimator=_lr(), random_state=0
                    )[0]
                )
            )
    assert sizes[0] == len(X)
    assert all(a >= b for a, b in zip(sizes, sizes[1:], strict=False))
    assert sizes[-1] < sizes[0] / 10


def test_uncertain_samples_hide_the_sensitive_feature():
    X, y, s = _make_data(n=4000, separation=1.5, seed=4)
    X_unc, _, s_unc = select_uncertain_samples(
        X, y, sensitive_features=s, beta=0.1, estimator=_lr(), random_state=0
    )

    # The proxy barely separates the groups within the selection.
    def gap(X, s):
        return abs(X[s == 1, 0].mean() - X[s == 0, 0].mean())

    assert gap(X_unc, np.asarray(s_unc)) < gap(X, s) / 5


def test_folds_are_stratified_on_sensitive_feature_and_target():
    rng = np.random.default_rng(5)
    s = rng.choice([0, 1], size=2000, p=[0.8, 0.2])
    y = (rng.random(2000) < np.where(s == 1, 0.6, 0.15)).astype(int)
    labels = us._stratify_labels(s, y, 5)
    np.testing.assert_array_equal(labels, us._merge_columns(np.column_stack([s, y]).astype(str)))
    # Fallback to the sensitive feature when a joint group is too small.
    y_rare = np.zeros(2000, dtype=int)
    y_rare[:3] = 1
    np.testing.assert_array_equal(us._stratify_labels(s, y_rare, 5), s)


def test_pandas_types_are_preserved_and_categoricals_work():
    X, y, s = _make_data(n=1500, seed=6)
    X = pd.DataFrame(X, columns=["proxy", "f1", "f2"], index=np.arange(1500) * 2)
    X["cat"] = pd.Categorical(np.where(s == 1, "a", "b"))
    X.loc[X.index[::3], "cat"] = "b"  # noisy categorical proxy
    y = pd.Series(y, index=X.index)
    s = pd.Series(np.where(s == 1, "f", "m"), index=X.index)
    X_unc, y_unc, s_unc = select_uncertain_samples(X, y, sensitive_features=s, random_state=0)
    assert isinstance(X_unc, pd.DataFrame) and isinstance(y_unc, pd.Series)
    assert isinstance(s_unc, pd.Series)
    assert X_unc.index.equals(y_unc.index) and X_unc.index.equals(s_unc.index)
    assert set(s_unc) <= {"f", "m"}


def test_numpy_without_y_and_list_sensitive_features():
    X, _, s = _make_data(n=1000)
    X_unc, y_unc, s_unc = select_uncertain_samples(
        X, sensitive_features=list(s), estimator=_lr(), random_state=0
    )
    assert isinstance(X_unc, np.ndarray) and y_unc is None and isinstance(s_unc, list)


def test_pipeline_estimator_receives_sample_weight():
    X, y, s = _make_data(n=1000)
    pipe = make_pipeline(StandardScaler(), LogisticRegression())
    X_unc, _, _ = select_uncertain_samples(
        X, y, sensitive_features=s, estimator=pipe, random_state=0
    )
    assert 0 < len(X_unc) < len(X)
    assert not hasattr(pipe, "classes_")  # the estimator is cloned


def test_default_estimator_and_reproducibility():
    # More than 10,000 samples per fold: the default estimator uses early stopping on a
    # random validation split, which must follow random_state too.
    X, y, s = _make_data(n=15000)
    a = select_uncertain_samples(X, y, sensitive_features=s, random_state=7, return_scores=True)
    b = select_uncertain_samples(X, y, sensitive_features=s, random_state=7, return_scores=True)
    np.testing.assert_array_equal(a[3], b[3])
    est = us.HistGradientBoostingClassifier()
    assert isinstance(est, HistGradientBoostingClassifier)


def test_equal_opportunity_uses_the_equalized_odds_procedure():
    X, y, s = _make_data(n=3000, seed=7)
    kwargs = {"sensitive_features": s, "estimator": _lr(), "random_state": 0}
    eop = select_uncertain_samples(X, y, constraint="equal_opportunity", **kwargs)
    eod = select_uncertain_samples(X, y, constraint="equalized_odds", **kwargs)
    np.testing.assert_array_equal(eop[0], eod[0])
    dp = select_uncertain_samples(X, y, constraint="demographic_parity", **kwargs)
    assert len(dp[0]) != len(eod[0])


def test_default_is_five_folds():
    # With 5 folds, each model is trained on four fifths of the data.
    X, y, s = _make_data(n=1000)

    class _Recorder(LogisticRegression):
        sizes = []

        def fit(self, X, y, sample_weight=None):
            _Recorder.sizes.append(len(X))
            return super().fit(X, y, sample_weight=sample_weight)

    select_uncertain_samples(X, y, sensitive_features=s, estimator=_Recorder(), random_state=0)
    assert _Recorder.sizes == [800] * 5


@pytest.mark.parametrize("as_frame", [True, False])
def test_equalized_odds_uses_target_as_feature(as_frame):
    X, y, s = _make_data(n=3000, seed=8)
    if as_frame:
        X = pd.DataFrame(X, columns=["proxy", "f1", "target"])
        X_sa = us._append_target(X, y)
        assert list(X_sa.columns) == ["proxy", "f1", "target", "_target"]
    else:
        assert us._append_target(X, y).shape == (3000, 4)

    class _Recorder(LogisticRegression):
        def fit(self, X, y, sample_weight=None):
            self.n_seen_ = np.asarray(X).shape[1]
            assert sample_weight is not None
            return super().fit(X, y, sample_weight=sample_weight)

    X_unc, _, _ = select_uncertain_samples(
        X,
        y,
        sensitive_features=s,
        constraint="equalized_odds",
        estimator=_Recorder(),
        random_state=0,
    )
    assert 0 < len(X_unc) < len(X)


def test_balanced_weights():
    groups = np.array([0, 0, 0, 1])
    w = us._balanced_weights(groups)
    assert w[groups == 0].sum() == pytest.approx(w[groups == 1].sum())


def test_empty_selection_warns():
    X, y, s = _make_data(separation=8.0, seed=9)
    with pytest.warns(UserWarning, match="No uncertain samples"):
        X_unc, y_unc, s_unc = select_uncertain_samples(
            X, y, sensitive_features=s, beta=0.01, estimator=_lr(), random_state=0
        )
    assert X_unc.shape == (0, X.shape[1])


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"beta": 0}, "beta"),
        ({"beta": 0.6}, "beta"),
        ({"beta": True}, "beta"),
        ({"n_splits": 1}, "n_splits"),
        ({"n_splits": 2.5}, "n_splits"),
        ({"constraint": "parity"}, "`constraint` must be one of"),
        ({"estimator": _NoProba()}, "predict_proba"),
    ],
)
def test_invalid_parameters(kwargs, match):
    X, y, s = _make_data(n=300)
    with pytest.raises(ValueError, match=match):
        select_uncertain_samples(X, y, sensitive_features=s, **kwargs)


def test_input_errors():
    X, y, s = _make_data(n=300)
    for constraint in ["equal_opportunity", "equalized_odds"]:
        with pytest.raises(ValueError, match="`y` is required"):
            select_uncertain_samples(X, sensitive_features=s, constraint=constraint)
    with pytest.raises(ValueError, match="binary"):
        select_uncertain_samples(X, sensitive_features=np.arange(300) % 3)
    with pytest.raises(ValueError, match="missing values"):
        select_uncertain_samples(X, sensitive_features=np.where(s == 1, np.nan, 0.0))
    with pytest.raises(ValueError):
        select_uncertain_samples(X, y[:-1], sensitive_features=s)
