"""Tests for alphalytics.factors — forward returns, IC, quantiles, turnover."""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binomtest, ttest_1samp, wilcoxon

from alphalytics.factors import (
    forward_returns,
    information_coefficient, time_series_ic, ic_summary, ic_decay,
    to_quantiles, quantile_members, quantile_returns,
    quantile_forward_returns, quantile_forward_table,
    factor_autocorrelation, factor_autocorrelation_decay, factor_rank_autocorrelation,
    quantile_turnover, quantile_weights, portfolio_returns, long_short_returns,
)
from alphalytics.factors.ic import _ic_stats


@pytest.fixture
def predictive(asset_returns):
    """A factor that knows next period's return, plus noise."""
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.02, asset_returns.shape)
    return asset_returns.shift(-1) + noise, asset_returns


class TestForwardReturns:
    def test_compounds_the_next_rows(self):
        idx = pd.date_range("2020-01-31", periods=5, freq="ME")
        r = pd.Series([0.10, 0.20, -0.10, 0.05, 0.03], index=idx)
        fwd = forward_returns(r, 2)
        assert fwd.iloc[0] == pytest.approx(1.20 * 0.90 - 1)
        assert fwd.iloc[2] == pytest.approx(1.05 * 1.03 - 1)
        assert fwd.iloc[3:].isna().all()

    def test_one_period_is_the_next_return(self, asset_returns):
        pd.testing.assert_frame_equal(forward_returns(asset_returns, 1), asset_returns.shift(-1))

    def test_gap_is_not_compounded_as_zero(self):
        idx = pd.date_range("2020-01-31", periods=5, freq="ME")
        r = pd.Series([0.01, 0.02, np.nan, 0.03, 0.04], index=idx)
        fwd = forward_returns(r, 2)
        # Both windows that contain the missing month are NaN, not 2% or 3%.
        assert np.isnan(fwd.iloc[0]) and np.isnan(fwd.iloc[1])
        # The window after the gap is complete again.
        assert fwd.iloc[2] == pytest.approx(1.03 * 1.04 - 1)

    def test_total_loss(self):
        idx = pd.date_range("2020-01-31", periods=5, freq="ME")
        r = pd.Series([0.01, -1.0, 0.50, 0.20, 0.10], index=idx)
        fwd = forward_returns(r, 2)
        assert fwd.iloc[0] == -1.0
        # The wiped-out period has left the window.
        assert fwd.iloc[1] == pytest.approx(1.50 * 1.20 - 1)

    def test_bad_periods(self, asset_returns):
        for bad in (0, -1, 1.5, True):
            with pytest.raises(ValueError):
                forward_returns(asset_returns, bad)

    def test_unsorted_or_repeated_dates_raise(self, asset_returns):
        with pytest.raises(ValueError, match="out of order"):
            forward_returns(asset_returns.iloc[::-1])
        with pytest.raises(ValueError, match="more than one row"):
            forward_returns(asset_returns.iloc[[0, 1, 1, 2]])


class TestDateOrder:
    """Every factor function refuses unsorted or repeated dates."""

    def test_factor_functions(self, factor_df, asset_returns):
        shuffled = factor_df.index[np.r_[1, 0, 2:len(factor_df)]]
        bad_factor = factor_df.set_axis(shuffled)
        bad_returns = asset_returns.set_axis(shuffled)
        with pytest.raises(ValueError, match="factor has dates out of order"):
            information_coefficient(bad_factor, bad_returns)
        with pytest.raises(ValueError, match="factor has dates out of order"):
            to_quantiles(bad_factor, 3)
        with pytest.raises(ValueError, match="out of order"):
            factor_rank_autocorrelation(bad_factor)
        quantiles = to_quantiles(factor_df, 3).set_axis(shuffled)
        with pytest.raises(ValueError, match="quantiles has dates out of order"):
            quantile_returns(quantiles, bad_returns)
        with pytest.raises(ValueError, match="quantiles has dates out of order"):
            quantile_turnover(quantiles, 1)


class TestInfiniteValues:
    """An infinite value raises everywhere, instead of ranking as the best or worst asset."""

    CALLS = {
        "factor": [
            lambda d: information_coefficient(d["factor"], d["returns"]),
            lambda d: time_series_ic(d["factor"], d["returns"]),
            lambda d: ic_summary(d["factor"], d["returns"]),
            lambda d: ic_decay(d["factor"], d["returns"], 2),
            lambda d: to_quantiles(d["factor"], 3),
            lambda d: to_quantiles(d["factor"], 3, axis=0),
            lambda d: factor_autocorrelation(d["factor"]),
            lambda d: factor_autocorrelation_decay(d["factor"], 2),
            lambda d: factor_rank_autocorrelation(d["factor"]),
        ],
        "returns": [
            lambda d: forward_returns(d["returns"]),
            lambda d: forward_returns(d["returns"], 3),
            lambda d: information_coefficient(d["factor"], d["returns"]),
            lambda d: quantile_returns(d["quantiles"], d["returns"]),
            lambda d: quantile_forward_returns(d["quantiles"], d["returns"]),
            lambda d: quantile_forward_table(d["quantiles"], d["returns"]),
            lambda d: portfolio_returns(d["weights"], d["returns"]),
            lambda d: long_short_returns(d["quantiles"], d["returns"]),
        ],
        "weight_by": [
            lambda d: quantile_returns(d["quantiles"], d["returns"], d["weight_by"]),
            lambda d: quantile_weights(d["quantiles"], 1, d["weight_by"]),
            lambda d: long_short_returns(d["quantiles"], d["returns"], weight_by=d["weight_by"]),
        ],
        "weights": [lambda d: portfolio_returns(d["weights"], d["returns"])],
        "quantiles": [
            lambda d: quantile_members(d["quantiles"], 1),
            lambda d: quantile_turnover(d["quantiles"]),
        ],
    }

    @pytest.mark.parametrize("bad", [np.inf, -np.inf])
    @pytest.mark.parametrize("name, call", [(name, call) for name, calls in CALLS.items() for call in calls])
    def test_every_function_raises(self, factor_df, asset_returns, name, call, bad):
        quantiles = to_quantiles(factor_df, 3)
        data = {"factor": factor_df, "returns": asset_returns, "quantiles": quantiles,
                "weights": quantile_weights(quantiles, 1), "weight_by": asset_returns.abs() + 0.01}
        call(data)   # fine as it is
        data[name] = data[name].copy()
        data[name].iloc[4, 2] = bad
        with pytest.raises(ValueError, match=f"^{name} has an infinite value on {factor_df.index[4].date()} "
                                             f"for {factor_df.columns[2]}, usually"):
            call(data)

    def test_division_by_zero_is_caught_but_missing_is_not(self, factor_df):
        price, earnings = factor_df.abs() + 1, factor_df.copy()
        earnings.iloc[3, :2] = 0.0
        with pytest.raises(ValueError, match=r"for Asset0 \(and 1 more\)"):
            to_quantiles(price / earnings, 3)
        # Set to NaN, as the message says, the two cells are simply not labelled.
        labels = to_quantiles((price / earnings).replace([np.inf, -np.inf], np.nan), 3)
        assert labels.iloc[3].isna().sum() == 2 and labels.drop(labels.index[3]).notna().all(axis=None)

    def test_series_and_text_groups(self, factor_df, asset_returns):
        returns = asset_returns.iloc[:, 0].copy()
        returns.iloc[2] = np.inf
        with pytest.raises(ValueError, match=f"^returns has an infinite value on {returns.index[2].date()}, usually"):
            forward_returns(returns)
        groups = pd.DataFrame("tech", index=factor_df.index, columns=factor_df.columns)
        assert information_coefficient(factor_df, asset_returns, groups=groups).notna().any()


class TestInformationCoefficient:
    def test_scores_the_next_return_without_shifting(self, asset_returns):
        # The factor at t equals the return at t+1: a perfect one-period IC.
        ic = information_coefficient(asset_returns.shift(-1), asset_returns)
        assert ic.dropna().to_numpy() == pytest.approx(1.0)
        assert ic.name == "IC"

    def test_same_period_return_is_not_scored(self, asset_returns):
        # A factor equal to the return already earned at t has no edge.
        ic = information_coefficient(asset_returns, asset_returns).dropna()
        assert abs(ic.mean()) < 0.5

    def test_range_and_index(self, factor_df, asset_returns):
        ic = information_coefficient(factor_df, asset_returns)
        assert ic.index.equals(factor_df.index)
        assert ic.dropna().between(-1, 1).all()
        assert np.isnan(ic.iloc[-1])

    def test_index_must_match(self, factor_df, asset_returns):
        with pytest.raises(ValueError):
            information_coefficient(factor_df.iloc[1:], asset_returns)

    def test_columns_must_match(self, factor_df, asset_returns):
        # An asset missing from one input must not drop out silently.
        with pytest.raises(ValueError):
            information_coefficient(factor_df.iloc[:, 1:], asset_returns)
        with pytest.raises(ValueError):
            time_series_ic(factor_df, asset_returns.iloc[:, 1:])

    def test_bad_method(self, factor_df, asset_returns):
        with pytest.raises(ValueError):
            information_coefficient(factor_df, asset_returns, method="rank")

    @pytest.mark.parametrize("value", [0.1, 0.3, 1.0, 1.1])
    def test_constant_side_is_nan(self, factor_df, asset_returns, value):
        # Rounding leaves a constant like 0.1 with tiny deviations from its mean.
        for method in ("pearson", "spearman"):
            factor = factor_df.copy()
            factor.iloc[4] = value
            ic = information_coefficient(factor, asset_returns, method=method)
            assert np.isnan(ic.iloc[4]) and ic.count() == len(ic) - 2
        factor = factor_df.assign(Asset3=value)
        by_asset = time_series_ic(factor, asset_returns, method="pearson")
        assert np.isnan(by_asset["Asset3"]) and by_asset.count() == 9

    def test_pearson_is_pairwise_complete(self, factor_df, asset_returns):
        factor, returns = factor_df.copy(), asset_returns.copy()
        factor.iloc[3, :2] = np.nan
        returns.iloc[4, 5] = np.nan
        ic = information_coefficient(factor, returns, method="pearson")
        pair = pd.concat([factor.iloc[3], returns.iloc[4]], axis=1).dropna()
        assert len(pair) == 7
        assert ic.iloc[3] == pytest.approx(np.corrcoef(pair.to_numpy().T)[0, 1])
        by_asset = time_series_ic(factor, returns, method="pearson")
        pair = pd.concat([factor["Asset5"], returns["Asset5"].shift(-1)], axis=1).dropna()
        assert by_asset["Asset5"] == pytest.approx(np.corrcoef(pair.to_numpy().T)[0, 1])

    def test_time_series_ic(self, factor_df, asset_returns):
        result = time_series_ic(factor_df, asset_returns)
        assert isinstance(result, pd.Series)
        assert result.index.equals(factor_df.columns)


class TestGroupedIC:
    @pytest.fixture
    def two_groups(self):
        """Within each group the factor orders the next returns perfectly, but the group
        with the lower factor values earns more, so the pooled IC is negative."""
        idx = pd.date_range("2020-01-31", periods=6, freq="ME")
        cols = list("ABCDEF")
        factor = pd.DataFrame([[1.0, 2.0, 3.0, 11.0, 12.0, 13.0]] * len(idx), index=idx, columns=cols)
        returns = pd.DataFrame([[0.11, 0.12, 0.13, 0.01, 0.02, 0.03]] * len(idx), index=idx, columns=cols)
        groups = pd.Series(["x", "x", "x", "y", "y", "y"], index=cols)
        return factor, returns, groups

    def test_compares_only_within_groups(self, two_groups):
        factor, returns, groups = two_groups
        assert (information_coefficient(factor, returns).dropna() < 0).all()
        for method in ("spearman", "pearson"):
            ic = information_coefficient(factor, returns, method=method, groups=groups)
            assert ic.dropna().to_numpy() == pytest.approx(1.0)
            assert np.isnan(ic.iloc[-1])

    def test_series_and_frame_groups_agree(self, predictive):
        factor, returns = predictive
        groups = pd.Series(["x", "y"] * 5, index=factor.columns)
        frame = pd.DataFrame([groups.to_numpy()] * len(factor), index=factor.index, columns=factor.columns)
        pd.testing.assert_series_equal(information_coefficient(factor, returns, groups=groups),
                                       information_coefficient(factor, returns, groups=frame))

    def test_close_to_size_weighted_within_group_ic(self, predictive):
        factor, returns = predictive
        groups = pd.Series(["x"] * 6 + ["y"] * 4, index=factor.columns)
        pooled = information_coefficient(factor, returns, groups=groups).dropna()
        within = sum(len(cols) * information_coefficient(factor[cols], returns[cols]).dropna()
                     for cols in (factor.columns[:6], factor.columns[6:])) / 10
        assert pooled.mean() == pytest.approx(within.mean(), abs=0.02)

    def test_single_asset_groups_are_left_out(self, two_groups):
        factor, returns, groups = two_groups
        groups = groups.where(groups.index != "F", "z")
        assert information_coefficient(factor, returns, groups=groups).dropna().to_numpy() == pytest.approx(1.0)
        alone = pd.Series(list("uvwxyz"), index=factor.columns)
        assert information_coefficient(factor, returns, groups=alone).isna().all()

    def test_assets_without_a_group_are_left_out(self, two_groups):
        factor, returns, groups = two_groups
        ic = information_coefficient(factor, returns, groups=groups.drop("A"))
        assert ic.dropna().to_numpy() == pytest.approx(1.0)

    def test_kendall_and_bad_groups(self, two_groups):
        factor, returns, groups = two_groups
        with pytest.raises(ValueError):
            information_coefficient(factor, returns, method="kendall", groups=groups)
        with pytest.raises(TypeError):
            information_coefficient(factor, returns, groups=["x"] * 6)
        with pytest.raises(ValueError):
            information_coefficient(factor, returns, groups=pd.DataFrame("x", index=factor.index[1:],
                                                                         columns=factor.columns))

    def test_summary_and_marginal_decay_take_groups(self, predictive):
        factor, returns = predictive
        rng = np.random.default_rng(3)
        groups = pd.DataFrame(rng.choice(["x", "y"], factor.shape), index=factor.index, columns=factor.columns)
        ic = information_coefficient(factor, returns, groups=groups).dropna()
        assert ic_summary(factor, returns, groups=groups).iloc[0]["Mean"] == pytest.approx(ic.mean())
        # A single-period lag keeps the groups of the factor's own date.
        decay = ic_decay(factor, returns, max_periods=3, cumulative=False, groups=groups)
        lag3 = information_coefficient(factor.shift(2), returns, groups=groups.shift(2)).dropna()
        assert decay.loc[3, "Mean"] == pytest.approx(lag3.mean())


class TestICSummary:
    def test_columns_and_values(self, predictive):
        factor, returns = predictive
        table = ic_summary(factor, returns, alternative="two-sided")
        assert list(table.columns) == [
            "Mean", "Std", "ICIR", "Skew", "Kurtosis", "T P-Value",
            "Wilcoxon P-Value", "IC > 0", "Sign P-Value", "Observations",
        ]
        assert table.index.tolist() == [1] and table.index.name == "Periods"
        ic = information_coefficient(factor, returns).dropna()
        row = table.iloc[0]
        assert row["Mean"] == pytest.approx(ic.mean())
        assert row["ICIR"] == pytest.approx(ic.mean() / ic.std())
        assert row["T P-Value"] == pytest.approx(ttest_1samp(ic, 0).pvalue)
        assert row["IC > 0"] == pytest.approx((ic > 0).mean())
        assert row["Observations"] == len(ic)

    def test_overlapping_horizon_tests_non_overlapping_ics(self, predictive):
        factor, returns = predictive
        periods = 4
        row = ic_summary(factor, returns, periods, alternative="two-sided").iloc[0]
        ic = information_coefficient(factor, returns, periods).dropna()

        # Every test runs on the ICs whose forward windows do not overlap.
        sample = ic.iloc[::periods]
        assert row["T P-Value"] == pytest.approx(ttest_1samp(sample, 0).pvalue)
        assert row["T P-Value"] != pytest.approx(ttest_1samp(ic, 0).pvalue)
        assert row["Wilcoxon P-Value"] == pytest.approx(wilcoxon(sample).pvalue)
        assert row["Sign P-Value"] == pytest.approx(binomtest(int((sample > 0).sum()), len(sample)).pvalue)
        # Descriptive columns still use every IC.
        assert row["Observations"] == len(ic)
        assert row["IC > 0"] == pytest.approx((ic > 0).mean())

    def test_overlap_is_counted_in_dates_across_a_gap(self, predictive):
        factor, returns = predictive
        periods = 3
        factor = factor.copy()
        factor.iloc[9:11] = np.nan           # no IC on dates 9 and 10
        row = ic_summary(factor, returns, periods).iloc[0]
        ic = information_coefficient(factor, returns, periods)
        assert ic.iloc[9:11].isna().all() and ic.iloc[-periods:].isna().all() and ic.count() == len(ic) - 5

        # The tests use ICs at least 3 dates apart, in order from the first. After
        # date 6 the next IC is on date 11, not on date 12 (every third IC).
        sample = ic.iloc[[0, 3, 6, *range(11, len(ic) - periods, periods)]]
        assert sample.notna().all()
        assert row["T P-Value"] == pytest.approx(ttest_1samp(sample, 0).pvalue)
        assert row["Wilcoxon P-Value"] == pytest.approx(wilcoxon(sample).pvalue)
        assert row["Sign P-Value"] == pytest.approx(binomtest(int((sample > 0).sum()), len(sample)).pvalue)
        assert row["Observations"] == ic.count()

    @pytest.mark.parametrize("dates, periods", [(60, 12), (120, 24), (120, 50)])
    def test_no_false_positives_at_long_horizons(self, dates, periods):
        # ICs of a factor with no edge: each averages the noise of the next
        # `periods` dates, so neighbours share nearly all of it.
        rng = np.random.default_rng(0)
        noise = rng.normal(0, 0.1, (400, dates))
        window = np.ones(periods) / periods
        ics = [np.convolve(row, window, mode="valid") for row in noise]
        p_values = np.array([_ic_stats(pd.Series(ic), "two-sided", overlap=periods)["T P-Value"] for ic in ics])
        assert (p_values < 0.05).mean() < 0.09
        assert (p_values < 1e-6).mean() == 0

    def test_too_few_non_overlapping_ics_have_no_p_value(self, predictive):
        factor, returns = predictive
        row = ic_summary(factor, returns, periods=20).iloc[0]    # 16 ICs, all within 20 dates
        assert row["Observations"] == 16 and np.isfinite(row["Mean"])
        assert np.isnan(row["T P-Value"]) and np.isnan(row["Wilcoxon P-Value"])

    def test_equal_non_overlapping_ics_have_no_t_test(self):
        ic = pd.Series([0.5, -0.5, 0.5, -0.5, 0.5])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            stats = _ic_stats(ic, "two-sided", overlap=2)
        assert np.isnan(stats["T P-Value"])

    def test_constant_ic(self, asset_returns):
        row = ic_summary(asset_returns.shift(-1), asset_returns).iloc[0]
        assert row["Mean"] == pytest.approx(1.0)
        assert row["T P-Value"] == 0.0
        assert np.isnan(row["ICIR"])

    def test_bad_alternative(self, factor_df, asset_returns):
        with pytest.raises(ValueError):
            ic_summary(factor_df, asset_returns, alternative="bigger")

    def test_no_ic_raises(self, monthly_index):
        frame = pd.DataFrame({"A": 1.0}, index=monthly_index)
        with pytest.raises(ValueError):
            ic_summary(frame, frame)


class TestICDecay:
    def test_rows_match_ic_summary(self, predictive):
        factor, returns = predictive
        decay = ic_decay(factor, returns, max_periods=3)
        assert decay.index.tolist() == [1, 2, 3]
        for periods in (1, 3):
            pd.testing.assert_series_equal(
                decay.loc[periods], ic_summary(factor, returns, periods).iloc[0], check_names=False)

    def test_marginal_uses_the_single_return_at_each_lag(self, predictive):
        factor, returns = predictive
        decay = ic_decay(factor, returns, max_periods=3, cumulative=False)
        lag3 = information_coefficient(factor.shift(2), returns).dropna()
        assert decay.loc[3, "Mean"] == pytest.approx(lag3.mean())
        assert decay.loc[3, "T P-Value"] == pytest.approx(ttest_1samp(lag3, 0).pvalue)
        # Lag 1 is the same either way.
        pd.testing.assert_series_equal(decay.loc[1], ic_decay(factor, returns, 1).loc[1])
        # The factor only knows next period's return: later single periods have no edge.
        assert decay.loc[1, "Mean"] > 0.5 > abs(decay.loc[3, "Mean"])

    def test_is_forward(self):
        idx = pd.date_range("2020-01-31", periods=24, freq="ME")
        rng = np.random.default_rng(0)
        returns = pd.DataFrame(rng.normal(0, 0.05, (len(idx), 6)), index=idx, columns=list("ABCDEF"))
        decay = ic_decay(returns.shift(-1), returns, max_periods=1)
        assert decay.loc[1, "Mean"] == pytest.approx(1.0)


class TestToQuantiles:
    def test_basic(self, factor_df):
        result = to_quantiles(factor_df, n_quantiles=5, axis=1)
        assert result.shape == factor_df.shape
        assert set(result.stack().dropna().unique()).issubset({1, 2, 3, 4, 5})

    def test_wrong_type(self):
        with pytest.raises(TypeError):
            to_quantiles("not a df", n_quantiles=3)

    def test_bad_n(self, factor_df):
        for bad in (-1, 0, 2.0, True):
            with pytest.raises(ValueError):
                to_quantiles(factor_df, n_quantiles=bad)

    def test_numpy_integer_n(self, factor_df):
        assert to_quantiles(factor_df, np.int64(5)).equals(to_quantiles(factor_df, 5))

    def test_bad_axis(self, factor_df):
        with pytest.raises(ValueError):
            to_quantiles(factor_df, n_quantiles=3, axis=2)

    def test_default_axis_is_cross_sectional(self):
        idx = pd.date_range("2020-01-31", periods=3, freq="ME")
        factor = pd.DataFrame({"A": [1.0, 3.0, 5.0], "B": [2.0, 4.0, 6.0]}, index=idx)
        assert to_quantiles(factor, n_quantiles=2).equals(to_quantiles(factor, n_quantiles=2, axis=1))

    @staticmethod
    def _rows(*rows):
        idx = pd.date_range("2020-01-31", periods=len(rows), freq="ME")
        return pd.DataFrame(rows, index=idx, dtype=float)

    def test_same_buckets_as_qcut(self):
        rng = np.random.default_rng(7)
        # 23 assets in 5 buckets: no value sits on a bucket boundary.
        factor = pd.DataFrame(rng.normal(size=(6, 23)))
        expected = factor.apply(lambda row: pd.qcut(row, 5, labels=False) + 1, axis=1).astype(float)
        pd.testing.assert_frame_equal(to_quantiles(factor, 5), expected)

    def test_value_on_a_boundary_goes_to_the_lower_bucket(self):
        # The 1/3 and 2/3 quantiles of 0 .. 6 are exactly 2 and 4.
        result = to_quantiles(self._rows([10, 20, 30, 40], [0, 1, 2, 3, 4, 5, 6]), 3)
        assert result.iloc[0, :4].tolist() == [1, 1, 2, 3]
        assert result.iloc[1].tolist() == [1, 1, 1, 2, 2, 3, 3]

    def test_ties_share_the_label_of_their_average_position(self):
        result = to_quantiles(self._rows([0, 0, 0, 0, 0, 0, 1, 2, 3, 4], [0] * 5 + [1] * 5), 5)
        # Six zeros sit at positions 0-5, on average 2.5 of 9: bucket 2. Q1
        # and Q3 are empty that date, but no date is dropped.
        assert result.iloc[0].tolist() == [2, 2, 2, 2, 2, 2, 4, 4, 5, 5]
        assert result.iloc[1].tolist() == [2] * 5 + [4] * 5

    def test_constant_or_short_slice_is_nan(self):
        result = to_quantiles(self._rows([1, 1, 1, 1], [1, 2, 3, np.nan]), 4)
        assert result.isna().all().all()
        assert to_quantiles(self._rows([5, 6, np.nan, 7]), 3).iloc[0].tolist()[:2] == [1, 2]

    def test_axis_0_ranks_each_column(self, factor_df):
        pd.testing.assert_frame_equal(to_quantiles(factor_df, 4, axis=0), to_quantiles(factor_df.T, 4).T)


class TestGroupedQuantiles:
    @pytest.fixture
    def factor(self):
        idx = pd.date_range("2020-01-31", periods=3, freq="ME")
        # Group x holds the four lowest values, group y the four highest.
        return pd.DataFrame([[1.0, 2.0, 3.0, 4.0, 11.0, 12.0, 13.0, 14.0]] * 3, index=idx, columns=list("ABCDEFGH"))

    def test_each_group_is_bucketed_on_its_own(self, factor):
        groups = pd.Series(list("xxxxyyyy"), index=factor.columns)
        result = to_quantiles(factor, 2, groups=groups)
        assert result.iloc[0].tolist() == [1, 1, 2, 2, 1, 1, 2, 2]
        # Without groups, group x fills the bottom half.
        assert to_quantiles(factor, 2).iloc[0].tolist() == [1, 1, 1, 1, 2, 2, 2, 2]

    def test_groups_can_change_through_time(self, factor):
        groups = pd.DataFrame([list("xxxxyyyy"), list("xyxyxyxy"), list("xxxxyyyy")],
                              index=factor.index, columns=factor.columns)
        result = to_quantiles(factor, 2, groups=groups)
        assert result.iloc[1].tolist() == [1, 1, 1, 1, 2, 2, 2, 2]
        assert result.iloc[2].tolist() == [1, 1, 2, 2, 1, 1, 2, 2]

    def test_small_group_and_missing_group_are_nan(self, factor):
        groups = pd.Series(list("xxxxyyyz"), index=factor.columns).drop("A")
        result = to_quantiles(factor, 2, groups=groups)
        # A has no group, and z has one asset: too few for two bins.
        assert result[["A", "H"]].isna().all().all()
        assert result.iloc[0, 1:7].tolist() == [1, 1, 2, 1, 1, 2]

    def test_one_group_is_the_whole_cross_section(self, factor_df):
        factor = factor_df.round(0)  # plenty of ties
        factor.iloc[3] = 1.0         # a constant date
        factor.iloc[5, :8] = np.nan  # a date too short to bucket
        groups = pd.Series("all", index=factor.columns)
        pd.testing.assert_frame_equal(to_quantiles(factor, 3, groups=groups), to_quantiles(factor, 3))

    def test_groups_need_axis_1(self, factor):
        with pytest.raises(ValueError):
            to_quantiles(factor, 2, axis=0, groups=pd.Series("x", index=factor.columns))


class TestQuantileMembers:
    def test_mask(self):
        q = pd.DataFrame({"A": [1, 2], "B": [1, np.nan]})
        members = quantile_members(q, 1)
        assert members.to_numpy().tolist() == [[True, True], [False, False]]


class TestQuantileReturns:
    def test_basic(self, factor_df, asset_returns):
        quantiles = to_quantiles(factor_df, n_quantiles=3, axis=1)
        result = quantile_returns(quantiles, asset_returns)
        assert list(result.columns) == ["Q1", "Q2", "Q3"]

    def test_assignments_are_lagged_one_period(self):
        idx = pd.date_range("2020-01-31", periods=3, freq="ME")
        quantiles = pd.DataFrame({"A": [1, 2, 1], "B": [2, 1, 2]}, index=idx)
        returns = pd.DataFrame({"A": [100.0, 1.0, 2.0], "B": [100.0, 2.0, 1.0]}, index=idx)
        result = quantile_returns(quantiles, returns)
        # Quantiles from t0 earn the returns at t1: Q1 -> A -> 1, Q2 -> B -> 2.
        assert result.loc[idx[1], "Q1"] == pytest.approx(1.0)
        assert result.loc[idx[1], "Q2"] == pytest.approx(2.0)
        assert idx[0] not in result.index

    def test_mismatched_shape_raises(self, factor_df, monthly_index):
        quantiles = to_quantiles(factor_df, n_quantiles=3, axis=1)
        bad = pd.DataFrame({"X": np.zeros(len(monthly_index))}, index=monthly_index)
        with pytest.raises(ValueError):
            quantile_returns(quantiles, bad)

    def test_weighted_by_the_weights_known_at_formation(self):
        idx = pd.date_range("2020-01-31", periods=2, freq="ME")
        quantiles = pd.DataFrame({"A": [1, 1], "B": [1, 1], "C": [2, 2]}, index=idx)
        returns = pd.DataFrame({"A": [0.0, 0.10], "B": [0.0, 0.02], "C": [0.0, 0.05]}, index=idx)
        # Weights at t0 size the book that earns t1; the t1 weights come too late.
        weight_by = pd.DataFrame({"A": [1.0, 3.0], "B": [3.0, 1.0], "C": [2.0, np.nan]}, index=idx)
        result = quantile_returns(quantiles, returns, weight_by=weight_by)
        assert result.loc[idx[1], "Q1"] == pytest.approx((1 * 0.10 + 3 * 0.02) / 4)
        assert result.loc[idx[1], "Q2"] == pytest.approx(0.05)

    def test_members_without_weight_are_left_out(self):
        idx = pd.date_range("2020-01-31", periods=2, freq="ME")
        quantiles = pd.DataFrame({"A": [1, 1], "B": [1, 1], "C": [1, 1]}, index=idx)
        returns = pd.DataFrame({"A": [0.0, 0.10], "B": [0.0, 0.02], "C": [0.0, 0.50]}, index=idx)
        weight_by = pd.DataFrame({"A": [1.0, 1.0], "B": [1.0, 1.0], "C": [0.0, 0.0]}, index=idx)
        assert quantile_returns(quantiles, returns, weight_by).loc[idx[1], "Q1"] == pytest.approx(0.06)
        weight_by["C"] = np.nan
        assert quantile_returns(quantiles, returns, weight_by).loc[idx[1], "Q1"] == pytest.approx(0.06)

    def test_bad_weights(self, factor_df, asset_returns):
        quantiles = to_quantiles(factor_df, n_quantiles=3)
        with pytest.raises(ValueError):
            quantile_returns(quantiles, asset_returns, weight_by=-asset_returns.abs())
        with pytest.raises(ValueError):
            quantile_returns(quantiles, asset_returns, weight_by=asset_returns.abs().iloc[1:])

    def test_internal_blank_row_raises(self, factor_df, asset_returns):
        quantiles = to_quantiles(factor_df, n_quantiles=3)
        blank = asset_returns.copy()
        blank.iloc[[0, 4, -1]] = np.nan
        with pytest.raises(ValueError, match=f"no values on {blank.index[4].date()}, between"):
            quantile_returns(quantiles, blank)
        # Blank rows at the ends are allowed.
        blank.iloc[4] = asset_returns.iloc[4]
        result = quantile_returns(quantiles, blank)
        assert result.index.equals(blank.index[1:-1])


class TestQuantileForwardReturns:
    def test_one_period_is_quantile_returns_on_the_formation_date(self, factor_df, asset_returns):
        quantiles = to_quantiles(factor_df, n_quantiles=3)
        earned = quantile_returns(quantiles, asset_returns)
        formed = quantile_forward_returns(quantiles, asset_returns, 1)
        formed.index = asset_returns.index[asset_returns.index.get_indexer(formed.index) + 1]
        pd.testing.assert_frame_equal(formed, earned, check_freq=False)

    def test_asset_with_a_gap_is_left_out(self):
        idx = pd.date_range("2020-01-31", periods=4, freq="ME")
        quantiles = pd.DataFrame({"A": [1.0] * 4, "B": [1.0] * 4}, index=idx)
        returns = pd.DataFrame({"A": [0.0, 0.10, 0.10, 0.0], "B": [0.0, 0.20, np.nan, 0.0]}, index=idx)
        result = quantile_forward_returns(quantiles, returns, 2)
        assert result.loc[idx[0], "Q1"] == pytest.approx(1.10 * 1.10 - 1)

    def test_table(self, factor_df, asset_returns):
        quantiles = to_quantiles(factor_df, n_quantiles=3)
        table = quantile_forward_table(quantiles, asset_returns, 2)
        by_date = quantile_forward_returns(quantiles, asset_returns, 2)
        assert list(table.columns) == ["Return", "Risk-Adjusted Return"]
        assert table.index.tolist() == ["Q1", "Q2", "Q3"]
        assert table["Return"].to_numpy() == pytest.approx(by_date.mean().to_numpy())

    def test_zero_std_gives_nan_not_inf(self, monthly_index):
        cols = ["A", "B", "C"]
        returns = pd.DataFrame(0.01, index=monthly_index, columns=cols)
        quantiles = pd.DataFrame(np.tile([1, 2, 3], (len(monthly_index), 1)), index=monthly_index, columns=cols)
        risk_adj = quantile_forward_table(quantiles, returns, 1)["Risk-Adjusted Return"]
        assert not np.isinf(risk_adj.dropna()).any()


class TestFactorAutocorrelation:
    def test_basic(self, factor_df):
        result = factor_autocorrelation(factor_df, lag=1)
        assert isinstance(result, pd.Series)
        assert len(result) == factor_df.shape[1]

    def test_insufficient_data(self, monthly_index):
        short = pd.DataFrame({"A": [1.0, 2.0]}, index=monthly_index[:2])
        assert factor_autocorrelation(short, lag=1).isna().all()

    def test_lag_keeps_calendar_gaps(self, monthly_index):
        frame = pd.DataFrame({"A": [1.0, 2.0, np.nan, 4.0, 5.0]}, index=monthly_index[:5])
        result = factor_autocorrelation(frame, lag=1)
        assert result["A"] == pytest.approx(frame["A"].autocorr(lag=1))
        assert result["A"] != pytest.approx(frame["A"].dropna().autocorr(lag=1))

    @pytest.mark.parametrize("value", [0.1, 0.7, 1.0, 1.1])
    def test_constant_asset_is_nan_without_warning(self, monthly_index, value):
        frame = pd.DataFrame({"Flat": value, "Trend": np.arange(36.0)}, index=monthly_index)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = factor_autocorrelation(frame)
        assert np.isnan(result["Flat"])
        assert result["Trend"] == pytest.approx(1.0)

    def test_decay_includes_max_lag(self, factor_df):
        result = factor_autocorrelation_decay(factor_df, max_lag=5)
        assert result.index.tolist() == [1, 2, 3, 4, 5]
        assert result[3] == pytest.approx(factor_autocorrelation(factor_df, 3).mean())

    def test_rank_autocorrelation(self, monthly_index):
        steady = pd.DataFrame({"A": 1.0, "B": 2.0, "C": 3.0}, index=monthly_index[:4])
        steady = steady.mul(np.arange(1, 5), axis=0)  # values change, ranks do not
        result = factor_rank_autocorrelation(steady)
        assert np.isnan(result.iloc[0])
        assert result.iloc[1:].to_numpy() == pytest.approx(1.0)


class TestQuantileTurnover:
    def test_basic(self, factor_df):
        quantiles = to_quantiles(factor_df, n_quantiles=3, axis=1)
        result = quantile_turnover(quantiles, quantile=1)
        assert isinstance(result, pd.Series)
        assert result.dropna().between(0, 1).all()

    def test_entries_count(self):
        book = pd.DataFrame({"A": [1, 1], "B": [2, 1], "C": [2, 1]})
        result = quantile_turnover(book, quantile=1)
        assert pd.isna(result.iloc[0])
        assert result.iloc[1] == pytest.approx(2 / 3)

    def test_one_sided(self):
        # One of four names replaced: a quarter of the book, not 1 - 3/5.
        book = pd.DataFrame({"A": [1, 1], "B": [1, 1], "C": [1, 1], "D": [1, 2], "E": [2, 1]})
        assert quantile_turnover(book, quantile=1).iloc[1] == pytest.approx(0.25)
        assert quantile_turnover(book, quantile=2).iloc[1] == pytest.approx(1.0)

    def test_zero_holdings_gives_nan(self, monthly_index):
        data = pd.DataFrame(2, index=monthly_index[:5], columns=["A", "B", "C"])
        assert quantile_turnover(data, quantile=1).isna().all()

    def test_a_blank_date_is_a_gap(self, monthly_index):
        book = pd.DataFrame([[1, 2], [np.nan, np.nan], [2, 1], [1, 2], [1, 2]], index=monthly_index[:5],
                            columns=["A", "B"], dtype=float)
        result = quantile_turnover(book, quantile=1)
        # Nothing is labelled on date 1, so date 2 has no book to compare with date 0's.
        assert result.index.equals(monthly_index[[0, 2, 3, 4]])
        assert result.isna().tolist() == [True, True, False, False]
        assert result.iloc[2:].tolist() == [1.0, 0.0]
        assert quantile_turnover(book)["Q1"].dropna().tolist() == [1.0, 0.0]

    def test_all_quantiles(self, factor_df):
        quantiles = to_quantiles(factor_df, n_quantiles=3, axis=1)
        result = quantile_turnover(quantiles)
        assert list(result.columns) == ["Q1", "Q2", "Q3"]
        pd.testing.assert_series_equal(result["Q2"], quantile_turnover(quantiles, 2).reindex(result.index),
                                       check_names=False)
