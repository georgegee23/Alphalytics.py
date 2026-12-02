"""Tests for alphalytics.returns.ratios — Sharpe, Sortino, Calmar, Omega."""

import numpy as np
import pandas as pd
import pytest

from alphalytics.returns import annualized_return_since_inception
from alphalytics.returns import cvar, max_drawdown, ulcer_index
from alphalytics.returns.ratios import (
    sharpe_ratio,
    sortino_ratio,
    calmar_ratio,
    martin_ratio,
    starr,
)
from alphalytics.returns import omega_ratio


class TestCalendarRatios:
    @staticmethod
    def _with_base_row():
        idx = pd.date_range("2020-12-31", periods=25, freq="ME")
        rets = pd.Series([np.nan] + [0.03, -0.01] * 12, index=idx, name="A")
        return rets

    def test_calmar_uses_calendar_return(self):
        rets = self._with_base_row()
        expected = annualized_return_since_inception(rets, annualize="calendar") / abs(max_drawdown(rets))
        assert calmar_ratio(rets, annualize="calendar") == pytest.approx(expected)

    def test_martin_annualizes_rfr_over_the_same_days(self):
        rets = self._with_base_row()
        rfr = 0.002
        exponent = 24 * 365.25 / 730
        expected = (annualized_return_since_inception(rets, annualize="calendar")
                    - ((1 + rfr) ** exponent - 1)) / ulcer_index(rets)
        assert martin_ratio(rets, rfr=rfr, annualize="calendar") == pytest.approx(expected)

    def test_martin_start_with_periods_raises(self):
        with pytest.raises(ValueError, match="calendar"):
            martin_ratio(self._with_base_row(), start="2020-12-31")


class TestSharpeRatio:
    def test_basic(self, returns_df):
        result = sharpe_ratio(returns_df, periods_per_year=12)
        assert isinstance(result, pd.Series)
        assert len(result) == 2
        assert result.notna().all()

    def test_series_input(self, returns_df):
        result = sharpe_ratio(returns_df["StratA"], periods_per_year=12)
        assert isinstance(result, (float, np.floating))

    def test_zero_volatility_returns_nan(self, flat_returns):
        result = sharpe_ratio(flat_returns, periods_per_year=12)
        assert result.isna().all(), "Zero-vol returns should produce NaN, not inf"

    def test_zero_vol_series_returns_nan(self, monthly_index):
        flat = pd.Series(0.01, index=monthly_index, name="flat")
        result = sharpe_ratio(flat, periods_per_year=12)
        assert np.isnan(result), "Zero-vol Series should return NaN"

    def test_positive_for_positive_mean(self, monthly_index):
        rng = np.random.default_rng(1)
        rets = pd.Series(rng.normal(0.02, 0.01, len(monthly_index)), index=monthly_index)
        assert sharpe_ratio(rets, periods_per_year=12) > 0


class TestSortinoRatio:
    def test_basic(self, returns_df):
        result = sortino_ratio(returns_df, periods_per_year=12)
        assert isinstance(result, pd.Series)
        assert result.notna().all()

    def test_no_downside_returns_nan(self, positive_only_returns):
        result = sortino_ratio(positive_only_returns, periods_per_year=12)
        if isinstance(result, pd.Series):
            assert result.isna().all(), "No downside periods → NaN (not inf)"
        else:
            assert np.isnan(result), "No downside periods → NaN (not inf)"

    def test_series_input(self, returns_df):
        result = sortino_ratio(returns_df["StratA"], periods_per_year=12)
        assert isinstance(result, (float, np.floating))


class TestCalmarRatio:
    def test_basic(self, returns_df):
        result = calmar_ratio(returns_df, periods_per_year=12)
        assert isinstance(result, pd.Series)

    def test_no_drawdown_returns_nan(self, positive_only_returns):
        result = calmar_ratio(positive_only_returns, periods_per_year=12)
        assert result.isna().all(), "Zero max-drawdown should give NaN, not inf"

    def test_uses_compounded_return(self, alternating_monthly_returns):
        ann = annualized_return_since_inception(alternating_monthly_returns, periods_per_year=12)
        mdd = abs(max_drawdown(alternating_monthly_returns))
        assert ann == pytest.approx((1.08 ** 6) - 1)
        assert calmar_ratio(alternating_monthly_returns, periods_per_year=12) == pytest.approx(ann / mdd)
        ui = ulcer_index(alternating_monthly_returns)
        assert martin_ratio(alternating_monthly_returns, periods_per_year=12) == pytest.approx(ann / ui)
        es = abs(cvar(alternating_monthly_returns))
        assert starr(alternating_monthly_returns, periods_per_year=12) == pytest.approx(
            ann / (es * np.sqrt(12))
        )


class TestOmegaRatio:
    def test_basic(self, returns_df):
        result = omega_ratio(returns_df)
        assert isinstance(result, pd.Series)
        assert result.notna().all()

    def test_no_losses_returns_nan(self, positive_only_returns):
        result = omega_ratio(positive_only_returns)
        assert result.isna().all(), "No losses → NaN"

    def test_series_no_losses(self, positive_only_returns):
        result = omega_ratio(positive_only_returns["AlwaysUp"])
        assert np.isnan(result)
