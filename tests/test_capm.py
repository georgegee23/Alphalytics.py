"""Tests for alphalytics.returns.capm — beta, CAPM, rolling beta."""

import numpy as np
import pandas as pd
import pytest

from alphalytics.returns import (
    beta,
    bull_bear_beta,
    capm_table,
    rolling_beta,
)


class TestBeta:
    def test_basic(self, returns_df, benchmark_series):
        result = beta(returns_df, benchmark_series)
        assert isinstance(result, pd.Series)
        assert len(result) == 2
        assert result.notna().all()

    def test_zero_variance_benchmark(self, returns_df, monthly_index):
        flat = pd.Series(0.005, index=monthly_index, name="flat")
        result = beta(returns_df, flat)
        assert result.isna().all(), "Flat benchmark → NaN beta"

    def test_single_obs_returns_nan(self, monthly_index):
        rets = pd.DataFrame({"A": [0.01]}, index=monthly_index[:1])
        bench = pd.Series([0.02], index=monthly_index[:1])
        result = beta(rets, bench)
        assert result.isna().all()

    def test_gap_uses_pairwise_sample(self, beta_gap_returns, beta_gap_benchmark):
        result = beta(beta_gap_returns, beta_gap_benchmark)
        assert result["A"] == pytest.approx(1.4)

    def test_misaligned_index_raises(self, returns_df, monthly_index):
        bad_bench = pd.Series(0.01, index=pd.date_range("2000-01-31", periods=36, freq="ME"))
        with pytest.raises(ValueError):
            beta(returns_df, bad_bench)


class TestBullBearBeta:
    def test_returns_dataframe(self, returns_df, benchmark_series):
        result = bull_bear_beta(returns_df, benchmark_series)
        assert isinstance(result, pd.DataFrame)
        assert "Bull Beta" in result.columns
        assert "Bear Beta" in result.columns

    def test_wrong_types(self, returns_df, benchmark_series):
        with pytest.raises(TypeError):
            bull_bear_beta(returns_df["StratA"], benchmark_series)
        with pytest.raises(TypeError):
            bull_bear_beta(returns_df, returns_df)


class TestComputeCAPM:
    def test_basic(self, returns_df, benchmark_series):
        result = capm_table(returns_df, benchmark_series, periods_per_year=12)
        assert isinstance(result, pd.DataFrame)
        assert "Beta" in result.columns
        assert "Annualized Alpha" in result.columns
        assert len(result) == 2

    def test_zero_variance_benchmark(self, returns_df, flat_benchmark):
        result = capm_table(returns_df, flat_benchmark, periods_per_year=12)
        assert result["Beta"].isna().all(), "Flat benchmark → NaN beta"

    def test_no_benchmark_uses_mean(self, returns_df):
        result = capm_table(returns_df, periods_per_year=12)
        assert isinstance(result, pd.DataFrame)

    def test_empty_raises(self, monthly_index):
        empty_df = pd.DataFrame(index=monthly_index[:0], columns=["A"])
        with pytest.raises(ValueError):
            capm_table(empty_df)


class TestCapmRiskFreeRate:
    def test_a_fund_half_in_cash_has_no_alpha(self, benchmark_series):
        cash = 0.004
        fund = pd.DataFrame({"Half": 0.5 * benchmark_series + 0.5 * cash})
        row = capm_table(fund, benchmark_series, periods_per_year=12, rfr=cash).loc["Half"]
        assert row["Beta"] == pytest.approx(0.5)
        assert row["Periodic Alpha"] == pytest.approx(0, abs=1e-12)
        assert row["Annualized Alpha"] == pytest.approx(0, abs=1e-12)
        # Without the risk-free rate, half of the cash return counts as skill.
        assert capm_table(fund, benchmark_series, 12).loc["Half", "Annualized Alpha"] == pytest.approx(0.5 * cash * 12)


class TestRollingBeta:
    def test_basic(self, returns_df, benchmark_series):
        result = rolling_beta(returns_df, benchmark_series, window=12)
        assert isinstance(result, pd.DataFrame)
        assert result.columns.tolist() == returns_df.columns.tolist()

    def test_flat_benchmark_gives_nan(self, returns_df, flat_benchmark):
        result = rolling_beta(returns_df, flat_benchmark, window=12)
        assert result.isna().all().all(), "Flat benchmark windows → NaN"

    def test_internal_gap_is_not_compressed(self):
        idx = pd.date_range("2020-01-31", periods=6, freq="ME")
        bench = pd.Series([0.01, -0.02, 0.03, -0.01, 0.02, 0.04], index=idx, name="B")
        strat = (bench * 1.5).to_frame("S")
        strat.iloc[2, 0] = np.nan
        result = rolling_beta(strat, bench, window=3)
        assert result.loc[idx[-1], "S"] == pytest.approx(1.5)
        assert pd.isna(result.loc[idx[3], "S"])
