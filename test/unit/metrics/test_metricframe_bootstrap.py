# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.
from contextlib import AbstractContextManager
from contextlib import nullcontext as does_not_raise

import numpy as np
import pandas as pd
import pytest
import sklearn.metrics as skm

from fairlearn.metrics import MetricFrame, count, mean_prediction, selection_rate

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


class TestStratifiedBootstrap:
    @pytest.mark.filterwarnings("ignore:All-NaN slice encountered:RuntimeWarning")
    def test_joint_sensitive_and_control_strata(self):
        # All marginal levels occur. Some four-way combinations are absent and
        # some contain only one row, so preserving marginal counts is insufficient.
        sensitive = {
            "language": ["x", "x", "y", "y", "x", "x", "y"],
            "channel": [0, 1, 0, 1, 0, 1, 1],
        }
        control = {"site": ["a", "a", "b", "b", "b", "a", "b"], "period": [1, 2, 1, 2, 2, 2, 2]}
        frame = MetricFrame(
            metrics={"n": count, "rate": selection_rate},
            y_true=[1] * 7,
            y_pred=[1, 1, 0, 1, 0, 0, 0],
            sensitive_features=sensitive,
            control_features=control,
            n_boot=9,
            ci_quantiles=QUANTILES,
            random_state=9,
            bootstrap_stratify=True,
        )
        for interval in frame.by_group_ci:
            pd.testing.assert_series_equal(interval["n"], frame.by_group["n"], check_dtype=False)
            assert np.isnan(interval.loc[("a", 1, "y", 0), "rate"])
            assert interval.loc[("a", 1, "x", 0), "rate"] == 1
        for interval in frame.overall_ci:
            pd.testing.assert_series_equal(interval["n"], frame.overall["n"], check_dtype=False)
        for interval in frame.difference_ci():
            pd.testing.assert_series_equal(
                interval["n"], frame.difference()["n"], check_dtype=False
            )

    def test_rows_and_sample_parameters_are_drawn_together(self):
        row_ids = np.arange(10)
        groups = np.array(["x", "y"] * 5)
        samples = []

        def record_sample(y_true, y_pred, *, sample_weight):
            np.testing.assert_array_equal(y_pred, y_true + 1)
            np.testing.assert_array_equal(sample_weight, 2 * y_true)
            if len(y_true) == len(row_ids):
                samples.append(y_true.copy())
            return len(y_true)

        MetricFrame(
            metrics=record_sample,
            y_true=row_ids,
            y_pred=row_ids + 1,
            sensitive_features=groups,
            sample_params={"sample_weight": 2 * row_ids},
            n_boot=5,
            ci_quantiles=[0.5],
            random_state=42,
            bootstrap_stratify=True,
        )
        original, *replicates = samples
        np.testing.assert_array_equal(original, row_ids)
        assert len(replicates) == 5
        for sampled in replicates:
            np.testing.assert_array_equal(groups[sampled], groups)
        assert any(len(np.unique(sampled)) < len(row_ids) for sampled in replicates)
        assert len({tuple(sampled) for sampled in replicates}) > 1
        # Reusing a seed for each equal-sized stratum would pair their draws.
        assert any(
            not np.array_equal(sampled[::2] // 2, sampled[1::2] // 2) for sampled in replicates
        )

    @pytest.mark.parametrize("seed_factory", [int, np.int64, np.random.RandomState])
    def test_reproducible_seed(self, seed_factory):
        kwargs = {
            "metrics": mean_prediction,
            "y_true": [0] * 6,
            "y_pred": [0, 1, 4, 3, 8, 1],
            "sensitive_features": ["a", "b"] * 3,
            "n_boot": 7,
            "ci_quantiles": QUANTILES,
            "bootstrap_stratify": np.bool_(True),
        }
        first = MetricFrame(**kwargs, random_state=seed_factory(123))
        second = MetricFrame(**kwargs, random_state=seed_factory(123))
        assert first.overall_ci == second.overall_ci
        for left, right in zip(first.by_group_ci, second.by_group_ci, strict=True):
            pd.testing.assert_series_equal(left, right)
        assert first.overall_ci[0] < first.overall_ci[-1]

    @pytest.mark.parametrize("options", [{}, {"bootstrap_stratify": False}])
    def test_default_draws_from_entire_dataset(self, options):
        y_pred = [0, 0, 1, 1, 1, 1]
        n_boot = 10
        frame = MetricFrame(
            metrics=selection_rate,
            y_true=y_pred,
            y_pred=y_pred,
            sensitive_features=y_pred,
            n_boot=n_boot,
            ci_quantiles=QUANTILES,
            random_state=0,
            **options,
        )
        seeds = np.random.default_rng(0).integers(
            np.iinfo(np.uint32).max, size=n_boot, dtype=np.uint32
        )
        population = pd.Series(y_pred)
        rates = [population.sample(frac=1, replace=True, random_state=s).mean() for s in seeds]
        np.testing.assert_allclose(frame.overall_ci, np.quantile(rates, QUANTILES))

    def test_single_observation(self):
        frame = MetricFrame(
            metrics=count,
            y_true=[0],
            y_pred=[1],
            sensitive_features=["a"],
            n_boot=3,
            ci_quantiles=QUANTILES,
            random_state=0,
            bootstrap_stratify=True,
        )
        assert frame.overall_ci == [1.0] * len(QUANTILES)
        assert all(interval.loc["a"] == 1 for interval in frame.by_group_ci)

    @pytest.mark.filterwarnings("ignore:All-NaN slice encountered:RuntimeWarning")
    def test_zero_weight_stratum(self):
        def weighted_rate(y_true, y_pred, *, sample_weight):
            if not sample_weight.any():
                return np.nan
            return np.average(y_pred, weights=sample_weight)

        frame = MetricFrame(
            metrics=weighted_rate,
            y_true=[0, 0, 1],
            y_pred=[0, 0, 1],
            sensitive_features=["a", "a", "b"],
            sample_params={"sample_weight": [0, 0, 2]},
            n_boot=3,
            ci_quantiles=[0.5],
            random_state=0,
            bootstrap_stratify=True,
        )
        assert frame.overall_ci == [1.0]
        assert np.isnan(frame.by_group_ci[0]["a"])

    @pytest.mark.parametrize("value", [None, 0, 1, "False", [True]])
    def test_stratify_requires_boolean(self, value):
        with pytest.raises(ValueError, match="bootstrap_stratify must be a boolean"):
            MetricFrame(
                metrics=count,
                y_true=[1],
                y_pred=[1],
                sensitive_features=["a"],
                bootstrap_stratify=value,
            )

    def test_stratify_alone_does_not_enable_bootstrap(self):
        frame = MetricFrame(
            metrics=count,
            y_true=[1],
            y_pred=[1],
            sensitive_features=["a"],
            bootstrap_stratify=True,
        )
        assert frame.overall == 1
        with pytest.raises(ValueError, match="Could not compute confidence intervals"):
            _ = frame.overall_ci

    @pytest.mark.parametrize("key", ["sensitive_features", "control_features"])
    def test_missing_group_key(self, key):
        features = {"sensitive_features": ["a", "b"]}
        features[key] = [1, np.nan]
        with pytest.raises(ValueError, match="contains missing values"):
            MetricFrame(
                metrics=count,
                y_true=[1, 0],
                y_pred=[1, 0],
                n_boot=3,
                ci_quantiles=[0.5],
                bootstrap_stratify=True,
                **features,
            )
