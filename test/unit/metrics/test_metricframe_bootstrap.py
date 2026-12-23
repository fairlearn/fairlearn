# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.
from contextlib import AbstractContextManager
from contextlib import nullcontext as does_not_raise

import numpy as np
import pytest
import sklearn.metrics as skm

from fairlearn.metrics import MetricFrame, count

from .data_for_test import g_1, g_2, y_p, y_t

# Have fixtures so that tests can be specific without
# constantly recomputing the same bootstrapping

# Use regression metrics since they are a little better behaved
# when testing that median \approx nominal
# The ratios in many metrics can wreak havoc with bootstrapping
# due to skewed distributions

N_BOOTSTRAP = 20
QUANTILES = [0.05, 0.5, 0.95]

ABS_TOL = 0.15


@pytest.fixture(scope="session")
def mf_1m_0cf():
    target_boot = MetricFrame(
        metrics=skm.mean_squared_error,
        y_true=y_t,
        y_pred=y_p,
        sensitive_features=g_1,
        n_boot=N_BOOTSTRAP,
        ci_quantiles=QUANTILES,
        random_state=13489623,
    )
    return target_boot


@pytest.fixture(scope="session")
def mf_1mdict_0cf():
    target_boot = MetricFrame(
        metrics={"mse": skm.mean_squared_error},
        y_true=y_t,
        y_pred=y_p,
        sensitive_features=g_1,
        n_boot=N_BOOTSTRAP,
        ci_quantiles=QUANTILES,
        random_state=13489623,
    )
    return target_boot


@pytest.fixture(scope="session")
def mf_1m_1cf():
    target_boot = MetricFrame(
        metrics=skm.mean_squared_error,
        y_true=y_t,
        y_pred=y_p,
        sensitive_features=g_1,
        control_features=g_2,
        n_boot=N_BOOTSTRAP,
        ci_quantiles=QUANTILES,
        random_state=13489623,
    )
    return target_boot


@pytest.fixture(scope="session")
def mf_2m_1cf():
    metric_dict = {
        "mse": skm.mean_squared_error,
        "group_frac": lambda y_true, y_pred: count(y_true, y_pred) / len(y_t),
    }
    target_boot = MetricFrame(
        metrics=metric_dict,
        y_true=y_t,
        y_pred=y_p,
        sensitive_features=g_1,
        control_features=g_2,
        n_boot=N_BOOTSTRAP,
        ci_quantiles=QUANTILES,
        random_state=13489623,
    )
    return target_boot


class TestOverallQuantiles:
    def test_1m_0cf(self, mf_1m_0cf: MetricFrame):
        assert isinstance(mf_1m_0cf.overall_ci, list)
        for item in mf_1m_0cf.overall_ci:
            assert isinstance(item, type(mf_1m_0cf.overall))
        assert len(mf_1m_0cf.overall_ci) == len(QUANTILES)
        assert mf_1m_0cf.ci_quantiles == QUANTILES
        # Overall value should be close to quantile 0.5
        assert mf_1m_0cf.overall_ci[1] == pytest.approx(mf_1m_0cf.overall, abs=ABS_TOL)

    def test_1m_0cf_dict(self, mf_1mdict_0cf):
        assert isinstance(mf_1mdict_0cf.overall_ci, list)
        for item in mf_1mdict_0cf.overall_ci:
            assert isinstance(item, type(mf_1mdict_0cf.overall))
        assert len(mf_1mdict_0cf.overall_ci) == len(QUANTILES)
        assert mf_1mdict_0cf.ci_quantiles == QUANTILES
        # Overall value should be close to quantile 0.5
        assert mf_1mdict_0cf.overall_ci[1]["mse"] == pytest.approx(
            mf_1mdict_0cf.overall["mse"], abs=ABS_TOL
        )

    def test_1m_1cf(self, mf_1m_1cf):
        assert isinstance(mf_1m_1cf.overall_ci, list)
        for item in mf_1m_1cf.overall_ci:
            assert isinstance(item, type(mf_1m_1cf.overall))
        assert len(mf_1m_1cf.overall_ci) == len(QUANTILES)
        assert mf_1m_1cf.ci_quantiles == QUANTILES

        # Overall value should be close to quantile 0.5
        assert mf_1m_1cf.overall_ci[1]["f"] == pytest.approx(mf_1m_1cf.overall["f"], abs=ABS_TOL)
        assert mf_1m_1cf.overall_ci[1]["g"] == pytest.approx(mf_1m_1cf.overall["g"], abs=ABS_TOL)

    def test_2m_1cf(self, mf_2m_1cf):
        assert isinstance(mf_2m_1cf.overall_ci, list)
        for item in mf_2m_1cf.overall_ci:
            assert isinstance(item, type(mf_2m_1cf.overall))
        assert len(mf_2m_1cf.overall_ci) == len(QUANTILES)
        assert mf_2m_1cf.ci_quantiles == QUANTILES

        # Overall value should be close to quantile 0.5
        for m in ["mse", "group_frac"]:
            for cf in np.unique(g_2):
                assert mf_2m_1cf.overall_ci[1][m][cf] == pytest.approx(
                    mf_2m_1cf.overall[m][cf], abs=ABS_TOL
                )


class TestByGroupQuantiles:
    def test_1m_0cf(self, mf_1m_0cf: MetricFrame):
        assert isinstance(mf_1m_0cf.by_group_ci, list)
        assert len(mf_1m_0cf.by_group_ci) == len(QUANTILES)
        assert mf_1m_0cf.ci_quantiles == QUANTILES
        for g in np.unique(g_1):
            # Check median close to nominal
            assert mf_1m_0cf.by_group_ci[1][g] == pytest.approx(mf_1m_0cf.by_group[g], abs=ABS_TOL)

    def test_1m_0cf_dict(self, mf_1mdict_0cf: MetricFrame):
        assert isinstance(mf_1mdict_0cf.by_group_ci, list)
        assert len(mf_1mdict_0cf.by_group_ci) == len(QUANTILES)
        assert mf_1mdict_0cf.ci_quantiles == QUANTILES
        for g in np.unique(g_1):
            # Check median close to nominal
            assert mf_1mdict_0cf.by_group_ci[1]["mse"][g] == pytest.approx(
                mf_1mdict_0cf.by_group["mse"][g], abs=ABS_TOL
            )

    def test_1m_1cf(self, mf_1m_1cf: MetricFrame):
        assert isinstance(mf_1m_1cf.by_group_ci, list)
        assert len(mf_1m_1cf.by_group_ci) == len(QUANTILES)
        assert mf_1m_1cf.ci_quantiles == QUANTILES
        for cf in np.unique(g_2):
            for g in np.unique(g_1):
                # Check median close to nominal
                assert mf_1m_1cf.by_group_ci[1][cf][g] == pytest.approx(
                    mf_1m_1cf.by_group[cf][g], abs=ABS_TOL
                )

    def test_2m_1cf(self, mf_2m_1cf: MetricFrame):
        assert isinstance(mf_2m_1cf.by_group_ci, list)
        assert len(mf_2m_1cf.by_group_ci) == len(QUANTILES)
        assert mf_2m_1cf.ci_quantiles == QUANTILES

        for m in ["mse", "group_frac"]:
            for cf in np.unique(g_2):
                for g in np.unique(g_1):
                    # Check median close to nominal
                    assert mf_2m_1cf.by_group_ci[1][m][cf][g] == pytest.approx(
                        mf_2m_1cf.by_group[m][cf][g], abs=ABS_TOL
                    )


class TestGroupExtremes:
    def _get_comparators(self, mf: MetricFrame, aggregation: str):
        if aggregation == "min":
            actual = mf.group_min_ci()
            nominal = mf.group_min()
        elif aggregation == "max":
            actual = mf.group_max_ci()
            nominal = mf.group_max()
        else:
            raise ValueError(f"Unrecognised option: {aggregation}")

        return actual, nominal

    @pytest.mark.parametrize("aggregation", ["min", "max"])
    def test_1m_0cf(self, mf_1m_0cf: MetricFrame, aggregation: str):
        result, nominal = self._get_comparators(mf_1m_0cf, aggregation)
        assert isinstance(result, list)
        assert len(result) == len(QUANTILES)
        assert mf_1m_0cf.ci_quantiles == QUANTILES
        # Check median close to nominal
        assert result[1] == pytest.approx(nominal, abs=ABS_TOL)

    @pytest.mark.parametrize("aggregation", ["min", "max"])
    def test_1m_0cf_dict(self, mf_1mdict_0cf: MetricFrame, aggregation: str):
        result, nominal = self._get_comparators(mf_1mdict_0cf, aggregation)
        assert isinstance(result, list)
        assert len(result) == len(QUANTILES)
        assert mf_1mdict_0cf.ci_quantiles == QUANTILES
        # Check median close to nominal
        assert result[1]["mse"] == pytest.approx(nominal["mse"], abs=ABS_TOL)

    @pytest.mark.parametrize("aggregation", ["min", "max"])
    def test_1m_1cf(self, mf_1m_1cf: MetricFrame, aggregation: str):
        result, nominal = self._get_comparators(mf_1m_1cf, aggregation)
        assert isinstance(result, list)
        assert len(result) == len(QUANTILES)
        assert mf_1m_1cf.ci_quantiles == QUANTILES
        for cf in np.unique(g_2):
            # Check median close to nominal
            assert result[1][cf] == pytest.approx(nominal[cf], abs=ABS_TOL)

    @pytest.mark.parametrize("aggregation", ["min", "max"])
    def test_2m_1cf(self, mf_2m_1cf: MetricFrame, aggregation: str):
        result, nominal = self._get_comparators(mf_2m_1cf, aggregation)
        assert isinstance(result, list)
        assert len(result) == len(QUANTILES)
        assert mf_2m_1cf.ci_quantiles == QUANTILES

        for m in ["mse", "group_frac"]:
            for cf in np.unique(g_2):
                # Check median close to nominal
                assert result[1][m][cf] == pytest.approx(nominal[m][cf], abs=ABS_TOL)


class TestGroupComparisons:
    def _get_comparators(self, mf: MetricFrame, comparator: str, method: str):
        if comparator == "difference":
            actual = mf.difference_ci(method=method)
            nominal = mf.difference(method=method)
            tol = ABS_TOL
        elif comparator == "ratio":
            actual = mf.ratio_ci(method=method)
            nominal = mf.ratio(method=method)
            tol = 2 * ABS_TOL  # Ratios tend to be poorly behaved
        else:
            raise ValueError(f"Unrecognised option: {comparator}")

        return actual, nominal, tol

    @pytest.mark.parametrize("comparator", ["difference", "ratio"])
    @pytest.mark.parametrize("method", ["between_groups", "to_overall"])
    def test_1m_0cf(self, mf_1m_0cf: MetricFrame, comparator: str, method: str):
        result, nominal, _ = self._get_comparators(mf_1m_0cf, comparator, method)
        assert isinstance(result, list)
        assert len(result) == len(QUANTILES)
        assert mf_1m_0cf.ci_quantiles == QUANTILES
        # Check median close to nominal
        print(f"result={result}")
        assert result[1] == pytest.approx(nominal, abs=ABS_TOL)

    @pytest.mark.parametrize("comparator", ["difference", "ratio"])
    @pytest.mark.parametrize("method", ["between_groups", "to_overall"])
    def test_1m_0cf_dict(
        self,
        mf_1mdict_0cf: MetricFrame,
        comparator: str,
        method: str,
    ):
        result, nominal, _ = self._get_comparators(mf_1mdict_0cf, comparator, method)
        assert isinstance(result, list)
        assert len(result) == len(QUANTILES)
        assert mf_1mdict_0cf.ci_quantiles == QUANTILES
        # Check median close to nominal
        assert result[1]["mse"] == pytest.approx(nominal["mse"], abs=ABS_TOL)

    @pytest.mark.parametrize("comparator", ["difference", "ratio"])
    @pytest.mark.parametrize("method", ["between_groups", "to_overall"])
    def test_1m_1cf(
        self,
        mf_1m_1cf: MetricFrame,
        comparator: str,
        method: str,
    ):
        result, nominal, tol = self._get_comparators(mf_1m_1cf, comparator, method)
        assert isinstance(result, list)
        assert len(result) == len(QUANTILES)
        assert mf_1m_1cf.ci_quantiles == QUANTILES
        for cf in np.unique(g_2):
            # Check median close to nominal
            assert result[1][cf] == pytest.approx(nominal[cf], abs=tol)

    @pytest.mark.parametrize("comparator", ["difference", "ratio"])
    @pytest.mark.parametrize("method", ["between_groups", "to_overall"])
    def test_2m_1cf(
        self,
        mf_2m_1cf: MetricFrame,
        comparator: str,
        method: str,
    ):
        result, nominal, tol = self._get_comparators(mf_2m_1cf, comparator, method)
        assert isinstance(result, list)
        assert len(result) == len(QUANTILES)
        assert mf_2m_1cf.ci_quantiles == QUANTILES

        for m in ["mse", "group_frac"]:
            for cf in np.unique(g_2):
                # Check median close to nominal
                assert result[1][m][cf] == pytest.approx(nominal[m][cf], abs=tol)


class TestIntegerTypes:
    @pytest.mark.parametrize("seed", [13489623, np.int64(13489623)])
    @pytest.mark.parametrize("n_boot", [N_BOOTSTRAP, np.int64(N_BOOTSTRAP)])
    def test_numpy_integers_accepted(self, seed, n_boot):
        mf = MetricFrame(
            metrics=skm.mean_squared_error,
            y_true=y_t,
            y_pred=y_p,
            sensitive_features=g_1,
            n_boot=n_boot,
            ci_quantiles=QUANTILES,
            random_state=seed,
        )
        reference = MetricFrame(
            metrics=skm.mean_squared_error,
            y_true=y_t,
            y_pred=y_p,
            sensitive_features=g_1,
            n_boot=N_BOOTSTRAP,
            ci_quantiles=QUANTILES,
            random_state=13489623,
        )
        for actual, expected in zip(mf.overall_ci, reference.overall_ci, strict=True):
            assert actual == expected


class TestErrors:
    def test_n_boot_none(self):
        msg = "Must specify both n_boot and ci_quantiles"
        with pytest.raises(ValueError) as execInfo:
            _ = MetricFrame(
                metrics={"mse": skm.mean_squared_error},
                y_true=y_t,
                y_pred=y_p,
                sensitive_features=g_1,
                n_boot=None,
                ci_quantiles=[0.1, 0.5, 0.9],
                random_state=13489623,
            )
        assert execInfo.value.args[0] == msg

    def test_ci_quantiles_none(self):
        msg = "Must specify both n_boot and ci_quantiles"
        with pytest.raises(ValueError) as execInfo:
            _ = MetricFrame(
                metrics={"mse": skm.mean_squared_error},
                y_true=y_t,
                y_pred=y_p,
                sensitive_features=g_1,
                n_boot=N_BOOTSTRAP,
                ci_quantiles=None,
                random_state=13489623,
            )
        assert execInfo.value.args[0] == msg

    def test_ci_quantiles_empty(self):
        msg = "Must specify both n_boot and ci_quantiles"
        with pytest.raises(ValueError) as execInfo:
            _ = MetricFrame(
                metrics={"mse": skm.mean_squared_error},
                y_true=y_t,
                y_pred=y_p,
                sensitive_features=g_1,
                n_boot=N_BOOTSTRAP,
                ci_quantiles=[],
                random_state=13489623,
            )
        assert execInfo.value.args[0] == msg

    def test_n_boot_not_int(self):
        msg = "Must have n_boot be a positive integer"
        with pytest.raises(ValueError) as execInfo:
            _ = MetricFrame(
                metrics={"mse": skm.mean_squared_error},
                y_true=y_t,
                y_pred=y_p,
                sensitive_features=g_1,
                n_boot=0.1,
                ci_quantiles=[0.1, 0.5, 0.9],
                random_state=13489623,
            )
        assert execInfo.value.args[0] == msg

    def test_n_boot_not_positive(self):
        msg = "Must have n_boot be a positive integer"
        with pytest.raises(ValueError) as execInfo:
            _ = MetricFrame(
                metrics={"mse": skm.mean_squared_error},
                y_true=y_t,
                y_pred=y_p,
                sensitive_features=g_1,
                n_boot=0,
                ci_quantiles=[0.1, 0.5, 0.9],
                random_state=13489623,
            )
        assert execInfo.value.args[0] == msg

    def test_ci_not_float(self):
        msg = "Must have all ci_quantiles be floats in (0, 1)"
        with pytest.raises(ValueError) as execInfo:
            _ = MetricFrame(
                metrics={"mse": skm.mean_squared_error},
                y_true=y_t,
                y_pred=y_p,
                sensitive_features=g_1,
                n_boot=N_BOOTSTRAP,
                ci_quantiles=["a"],
                random_state=13489623,
            )
        assert execInfo.value.args[0] == msg

    def test_ci_zero(self):
        msg = "Must have all ci_quantiles be floats in (0, 1)"
        with pytest.raises(ValueError) as execInfo:
            _ = MetricFrame(
                metrics={"mse": skm.mean_squared_error},
                y_true=y_t,
                y_pred=y_p,
                sensitive_features=g_1,
                n_boot=N_BOOTSTRAP,
                ci_quantiles=[0.0],
                random_state=13489623,
            )
        assert execInfo.value.args[0] == msg

    def test_ci_one(self):
        msg = "Must have all ci_quantiles be floats in (0, 1)"
        with pytest.raises(ValueError) as execInfo:
            _ = MetricFrame(
                metrics={"mse": skm.mean_squared_error},
                y_true=y_t,
                y_pred=y_p,
                sensitive_features=g_1,
                n_boot=N_BOOTSTRAP,
                ci_quantiles=[1.0],
                random_state=13489623,
            )
        assert execInfo.value.args[0] == msg

    def test_bad_random_state(self):
        msg = "Unsupported random_state: abd"
        with pytest.raises(ValueError) as execInfo:
            _ = MetricFrame(
                metrics={"mse": skm.mean_squared_error},
                y_true=y_t,
                y_pred=y_p,
                sensitive_features=g_1,
                n_boot=N_BOOTSTRAP,
                ci_quantiles=[0.5],
                random_state="abd",
            )
        assert execInfo.value.args[0] == msg

    def test_nonscalar_metric(self):
        msg = (
            "Error calling numpy.quantiles. Most likely due to a metric returning a"
            " non-scalar result"
        )
        with pytest.raises(ValueError) as execInfo:
            _ = MetricFrame(
                metrics=skm.confusion_matrix,
                y_true=y_t,
                y_pred=y_p,
                sensitive_features=g_1,
                n_boot=N_BOOTSTRAP,
                ci_quantiles=[0.5],
                random_state=20231020,
            )
        assert execInfo.value.args[0] == msg
        assert (
            execInfo.value.__cause__.args[0]
            == "The truth value of an array with more than one element is ambiguous."
            " Use a.any() or a.all()"
        )

    def test_bad_difference_method(
        self,
        mf_1mdict_0cf: MetricFrame,
    ):
        msg = "Unrecognised comparison method: Random String"
        with pytest.raises(ValueError) as execInfo:
            _ = mf_1mdict_0cf.difference_ci(method="Random String")
        assert execInfo.value.args[0] == msg

    def test_bad_ratio_method(
        self,
        mf_1mdict_0cf: MetricFrame,
    ):
        msg = "Unrecognised comparison method: Another Random String"
        with pytest.raises(ValueError) as execInfo:
            _ = mf_1mdict_0cf.ratio_ci(method="Another Random String")
        assert execInfo.value.args[0] == msg


@pytest.mark.parametrize(
    ["n_boot", "ci_quantiles", "expectation"],
    [
        (3, [0.05, 0.5, 0.95], does_not_raise()),
        (
            None,
            None,
            pytest.raises(
                ValueError,
                match=(
                    "Could not compute confidence intervals: "
                    "Bootstrapping parameters n_boot and ci_quantiles were not specified "
                    "in the MetricFrame constructor."
                ),
            ),
        ),
        (
            None,
            [],
            pytest.raises(
                ValueError,
                match=(
                    "Could not compute confidence intervals: "
                    "Bootstrapping parameters n_boot and ci_quantiles were not specified "
                    "in the MetricFrame constructor."
                ),
            ),
        ),
    ],
)
@pytest.mark.parametrize(
    "method",
    ["group_min_ci", "group_max_ci", "difference_ci", "ratio_ci"],
)
def test_ci_methods_raise_on_uninitialized_bootstrap_params(
    method, n_boot, ci_quantiles, expectation: AbstractContextManager
) -> None:
    mf = MetricFrame(
        metrics={"mse": skm.mean_squared_error},
        y_true=[0, 0, 1],
        y_pred=[0, 1, 1],
        sensitive_features=["a", "a", "b"],
        n_boot=n_boot,
        ci_quantiles=ci_quantiles,
        random_state=13489623,
    )

    with expectation:
        getattr(mf, method)()


@pytest.mark.parametrize(
    ["n_boot", "ci_quantiles", "expectation"],
    [
        (3, [0.05, 0.5, 0.95], does_not_raise()),
        (
            None,
            None,
            pytest.raises(
                ValueError,
                match=(
                    "Could not compute confidence intervals: "
                    "Bootstrapping parameters n_boot and ci_quantiles were not specified "
                    "in the MetricFrame constructor."
                ),
            ),
        ),
        (
            None,
            [],
            pytest.raises(
                ValueError,
                match=(
                    "Could not compute confidence intervals: "
                    "Bootstrapping parameters n_boot and ci_quantiles were not specified "
                    "in the MetricFrame constructor."
                ),
            ),
        ),
    ],
)
@pytest.mark.parametrize(
    "method",
    ["overall_ci", "by_group_ci"],
)
def test_ci_properties_raise_on_uninitialized_bootstrap_params(
    method, n_boot, ci_quantiles, expectation: AbstractContextManager
) -> None:
    mf = MetricFrame(
        metrics={"mse": skm.mean_squared_error},
        y_true=[0, 0, 1],
        y_pred=[0, 1, 1],
        sensitive_features=["a", "a", "b"],
        n_boot=n_boot,
        ci_quantiles=ci_quantiles,
        random_state=13489623,
    )

    with expectation:
        getattr(mf, method)


def test_bootstrapping_can_handle_missing_sensitive_feature_values_in_samples() -> None:
    sensitive_features = ["a"] * 99 + ["b"]
    y_true = np.ones(100)
    y_pred = np.ones(100)

    # using this random state yields a sample with a missing value, "b", for the sensitive feature
    random_state = np.random.RandomState(1234)

    with does_not_raise():
        MetricFrame(
            metrics=count,
            y_true=y_true,
            y_pred=y_pred,
            sensitive_features=sensitive_features,
            ci_quantiles=[0.1, 0.5, 0.9],
            n_boot=3,
            random_state=random_state,
        )


def test_ratio_ci_consistent_with_and_without_constant_control_feature() -> None:
    # Regression test for #1862: when some bootstrap samples produce NaN ratios
    # (e.g., zero max group rate), Series quantiles without control_features must
    # ignore NaNs just like DataFrame quantiles with control_features.
    y_true = np.array([0, 0, 0, 1, 0, 0, 0, 1])
    y_pred = y_true.copy()
    sf = ["a", "a", "a", "a", "b", "b", "b", "b"]
    ctrl = ["c"] * len(y_true)

    def pos_rate(yt, yp):
        return float(np.mean(yp))

    mf_no_ctrl = MetricFrame(
        metrics=pos_rate,
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sf,
        n_boot=20,
        ci_quantiles=[0.025, 0.975],
        random_state=0,
    )
    mf_const_ctrl = MetricFrame(
        metrics=pos_rate,
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sf,
        control_features=ctrl,
        n_boot=20,
        ci_quantiles=[0.025, 0.975],
        random_state=0,
    )

    ci_no_ctrl = mf_no_ctrl.ratio_ci()
    ci_const_ctrl = [float(s["c"]) for s in mf_const_ctrl.ratio_ci()]
    np.testing.assert_allclose(ci_no_ctrl, ci_const_ctrl)
    assert np.all(np.isfinite(ci_no_ctrl))


@pytest.mark.parametrize("with_control", [False, True])
def test_ratio_ci_all_nan_bootstrap_samples_no_warning(with_control: bool) -> None:
    y_true = np.zeros(6)
    y_pred = np.zeros(6)
    sf = ["a", "a", "a", "b", "b", "b"]
    ctrl = ["c"] * 6 if with_control else None

    def always_zero(yt, yp):
        return 0.0

    mf = MetricFrame(
        metrics=always_zero,
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sf,
        control_features=ctrl,
        n_boot=5,
        ci_quantiles=[0.025, 0.975],
        random_state=0,
    )

    ci = mf.ratio_ci()
    values = [float(s["c"]) for s in ci] if with_control else ci
    assert np.all(np.isnan(values))
