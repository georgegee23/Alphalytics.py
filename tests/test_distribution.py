"""Tests for alphalytics.returns.distribution: tail risk and normality."""

import warnings

import numpy as np
import pandas as pd
import pytest

from alphalytics.returns import anderson_darling_pvalue, cvar, distribution_table


class TestCVaR:
    @pytest.mark.parametrize("alpha, one_in", [(0.95, 20), (0.9, 10), (0.8, 5)])
    def test_keeps_the_observation_on_the_quantile(self, alpha, one_in):
        # With one_in * k + 1 observations the quantile is the (k + 1)th smallest itself.
        rng = np.random.default_rng(0)
        for k in range(1, 60):
            r = np.sort(rng.normal(0, 0.03, one_in * k + 1))
            assert cvar(pd.Series(rng.permutation(r)), alpha) == pytest.approx(r[:k + 1].mean())

    def test_between_observations(self):
        # The 5% quantile of 30 observations lies between the 2nd and 3rd smallest.
        r = pd.Series(np.random.default_rng(1).normal(0, 0.03, 30))
        assert cvar(r) == pytest.approx(r.nsmallest(2).mean())

    def test_ties_and_gaps(self):
        r = pd.Series([-0.02, np.nan, -0.02, -0.02, 0.01, 0.03])
        assert cvar(r) == pytest.approx(-0.02)
        assert np.isnan(cvar(r * np.nan))
        frame = pd.DataFrame({"A": r, "B": -r})
        assert cvar(frame).tolist() == pytest.approx([-0.02, -0.03])


class TestDistributionTable:
    @pytest.mark.parametrize("tail, label", [
        (0.05, "CVaR 95%"), (0.1, "CVaR 90%"), (0.025, "CVaR 97.5%"), (0.014, "CVaR 98.6%"), (0.005, "CVaR 99.5%"),
    ])
    def test_cvar_column_names_its_confidence_level(self, returns_df, tail, label):
        table = distribution_table(returns_df, tail_quantile=tail)
        assert [c for c in table.columns if c.startswith("CVaR")] == [label, "CVaR 99%"]
        assert table.loc["StratA", label] == pytest.approx(cvar(returns_df["StratA"], 1 - tail))
        assert table.loc["StratA", "CVaR 99%"] == pytest.approx(cvar(returns_df["StratA"], 0.99))

    def test_one_percent_tail_has_one_cvar_column(self, returns_df):
        columns = distribution_table(returns_df, tail_quantile=0.01).columns
        assert [c for c in columns if c.startswith("CVaR")] == ["CVaR 99%"]


class TestAndersonDarling:
    def test_p_value_does_not_rise_again_for_large_samples(self):
        fat_tailed = pd.Series(np.random.default_rng(0).standard_t(3, 40_000))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            p_values = [anderson_darling_pvalue(fat_tailed.iloc[:n]) for n in (500, 5_000, 25_000, 40_000)]
        assert p_values == sorted(p_values, reverse=True)
        assert p_values[-1] < 1e-100

    def test_normal_sample_is_not_rejected(self):
        assert anderson_darling_pvalue(pd.Series(np.random.default_rng(1).normal(size=500))) > 0.05

    def test_too_few_observations(self):
        assert np.isnan(anderson_darling_pvalue(pd.Series(np.arange(7.0))))
