"""Tests for alphalytics.plotting."""

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for CI

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from alphalytics.plotting.performance import (
    plot_capm, plot_capture_hit_rate, plot_compare_drawdowns, plot_deviation, plot_hit_rates,
    plot_risk_return, plot_risk_stability, plot_rolling_active_return,
    plot_rolling_information_ratio, plot_rolling_overunder, plot_sortino, plot_win_loss,
    plot_cumulative_performance, plot_trailing_performance,
)
from alphalytics.returns import capm_table, compare_drawdowns, performance_table, vol_of_vol
from alphalytics.returns import annualized_return_common_inception
from alphalytics.returns.ratios import sharpe_ratio, sortino_ratio
from alphalytics.returns import annualized_volatility, annualized_return_since_inception
from alphalytics.factors import ic_decay, information_coefficient, quantile_returns, to_quantiles
from alphalytics.plotting.factors import (
    plot_factor_data,
    plot_ic_decay, plot_ic_qq, plot_ic_summary, plot_quantile_forward_returns,
    plot_quantile_risk_metrics, plot_quantile_turnover,
)


@pytest.fixture
def strategy_returns():
    """Synthetic multi-strategy return DataFrame."""
    np.random.seed(42)
    dates = pd.bdate_range("2020-01-01", periods=252)
    return pd.DataFrame(
        np.random.randn(252, 3) * 0.01,
        index=dates,
        columns=["Fund A", "Fund B", "Fund C"],
    )


@pytest.fixture
def benchmark_returns(strategy_returns):
    """Synthetic benchmark return Series aligned to strategy_returns."""
    np.random.seed(99)
    return pd.Series(
        np.random.randn(len(strategy_returns)) * 0.01,
        index=strategy_returns.index,
        name="Benchmark",
    )


class TestPlotCaptureHitRate:
    def test_returns_fig_and_ax(self, strategy_returns, benchmark_returns):
        fig, ax = plot_capture_hit_rate(strategy_returns, benchmark_returns)
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        plt.close(fig)

    def test_axes_labels(self, strategy_returns, benchmark_returns):
        fig, ax = plot_capture_hit_rate(strategy_returns, benchmark_returns)
        assert ax.get_xlabel() == "Overall Capture"
        assert ax.get_ylabel() == "Hit Rate"
        plt.close(fig)

    def test_custom_title(self, strategy_returns, benchmark_returns):
        fig, ax = plot_capture_hit_rate(
            strategy_returns, benchmark_returns, title="My Title"
        )
        assert ax.get_title() == "My Title"
        plt.close(fig)

    def test_reference_lines_present(self, strategy_returns, benchmark_returns):
        fig, ax = plot_capture_hit_rate(strategy_returns, benchmark_returns)
        lines = [l for l in ax.get_lines() if l.get_linestyle() == "--"]
        assert len(lines) >= 2
        plt.close(fig)

    def test_custom_figsize(self, strategy_returns, benchmark_returns):
        fig, ax = plot_capture_hit_rate(
            strategy_returns, benchmark_returns, figsize=(8, 6)
        )
        w, h = fig.get_size_inches()
        assert abs(w - 8) < 0.5 and abs(h - 6) < 0.5
        plt.close(fig)

    def test_single_marker_string(self, strategy_returns, benchmark_returns):
        """A single marker string should apply to all points without error."""
        fig, ax = plot_capture_hit_rate(strategy_returns, benchmark_returns, markers='D')
        plt.close(fig)

    def test_marker_dict(self, strategy_returns, benchmark_returns):
        """A dict of markers should map correctly."""
        m = {"Fund A": "o", "Fund B": "s", "Fund C": "D"}
        fig, ax = plot_capture_hit_rate(strategy_returns, benchmark_returns, markers=m)
        plt.close(fig)

    def test_undefined_overall_capture_warns(self):
        idx = pd.date_range("2020-01-31", periods=24, freq="ME")
        bench = pd.Series([0.03, -0.02] * 12, index=idx, name="Bench")
        frame = pd.DataFrame({
            "Convex": np.where(bench > 0, 0.3 * bench, -0.2 * bench),
            "Index": bench.to_numpy() * 1.1,
        }, index=idx)
        with pytest.warns(UserWarning, match="Convex"):
            fig, ax = plot_capture_hit_rate(frame, bench, markers="o")
        plt.close(fig)


class TestFrequencyDefaults:
    def test_cumulative_performance_infers_monthly(self):
        idx = pd.date_range("2015-01-31", periods=72, freq="ME")
        rets = pd.DataFrame({"A": np.linspace(0.0, 0.02, len(idx))}, index=idx)
        fig, axes = plot_cumulative_performance(rets)
        try:
            cells = axes[2].tables[0].get_celld()
            header = [cells[(0, c)].get_text().get_text() for c in range(9)]
            assert header[1:] == ["1M", "3M", "YTD", "1 Year", "3 Year", "5 Year", "10 Year", "SI"]
            # 1M is the last monthly return, not 21 months compounded.
            assert cells[(1, 1)].get_text().get_text() == f"{rets['A'].iloc[-1]:.2%}"
            assert cells[(1, 7)].get_text().get_text() == "N/A"
        finally:
            plt.close(fig)

    def test_growth_of_one_dollar_has_distinct_ticks(self, strategy_returns):
        fig, axes = plot_cumulative_performance(strategy_returns)
        fig.canvas.draw()
        labels = [t.get_text() for t in axes[0].get_yticklabels()]
        assert len(labels) > 2 and len(set(labels)) == len(labels)
        plt.close(fig)

    def test_trailing_performance_infers_daily(self, strategy_returns):
        fig, ax = plot_trailing_performance(strategy_returns)
        try:
            expected = performance_table(strategy_returns, periods_per_year=252)["1 Year"]
            n_periods = len(ax.get_xticks())
            year_col = [t.get_text() for t in ax.get_xticklabels()].index("1-Year")
            heights = [ax.patches[i * n_periods + year_col].get_height()
                for i in range(len(strategy_returns.columns))]
            assert heights == pytest.approx(expected.to_list())
        finally:
            plt.close(fig)

    def test_trailing_performance_calendar(self):
        idx = pd.bdate_range("2020-01-01", "2022-12-30")
        rng = np.random.default_rng(8)
        rets = pd.DataFrame(rng.normal(0.0004, 0.01, (len(idx), 2)), index=idx, columns=["S", "B"])
        start = "2019-12-31"
        fig, ax = plot_trailing_performance(rets, annualize="calendar", start=start)
        try:
            expected = performance_table(rets, annualize="calendar", start=start)
            n_periods = len(ax.get_xticks())
            ci_col = [t.get_text() for t in ax.get_xticklabels()].index("CI")
            heights = [ax.patches[i * n_periods + ci_col].get_height()
                for i in range(len(rets.columns))]
            assert heights == pytest.approx(expected["SI"].to_list())
        finally:
            plt.close(fig)

    def test_cumulative_performance_calendar(self):
        idx = pd.date_range("2014-12-31", periods=73, freq="ME")
        rets = pd.DataFrame({"A": np.linspace(0.0, 0.02, len(idx))}, index=idx)
        rets.iloc[0] = np.nan
        fig, axes = plot_cumulative_performance(rets, annualize="calendar")
        try:
            cells = axes[2].tables[0].get_celld()
            expected = performance_table(rets, annualize="calendar")
            assert cells[(1, 8)].get_text().get_text() == f"{expected.loc['A', 'SI']:.2%}"
        finally:
            plt.close(fig)


class TestRiskReturnSlope:
    def test_slope_matches_sharpe(self, strategy_returns):
        fig, ax = plot_risk_return(strategy_returns, periods_per_year=252)
        try:
            for i, col in enumerate(strategy_returns.columns):
                x, y = ax.collections[i].get_offsets()[0]
                expected = sharpe_ratio(strategy_returns[col], periods_per_year=252)
                assert y / x == pytest.approx(expected)
        finally:
            plt.close(fig)

    def test_geometric_matches_table_figures(self):
        idx = pd.date_range("2015-01-31", periods=60, freq="ME")
        rng = np.random.default_rng(7)
        rets = pd.DataFrame(rng.normal(0.008, 0.04, (60, 2)), index=idx, columns=["S", "B"])
        fig, ax = plot_risk_return(rets, return_method="geometric")
        try:
            exp_ret = annualized_return_common_inception(rets, periods_per_year=12)
            exp_vol = annualized_volatility(rets, periods_per_year=12)
            for i, col in enumerate(rets.columns):
                x, y = ax.collections[i].get_offsets()[0]
                assert x == pytest.approx(exp_vol[col])
                assert y == pytest.approx(exp_ret[col])
                # Geometric sits below arithmetic for volatile returns.
                assert y < rets[col].mean() * 12
        finally:
            plt.close(fig)

    def test_geometric_uses_shared_periods(self):
        idx = pd.date_range("2015-01-31", periods=60, freq="ME")
        rng = np.random.default_rng(3)
        rets = pd.DataFrame(rng.normal(0.008, 0.04, (60, 2)), index=idx, columns=["S", "B"])
        rets.iloc[:12, 0] = np.nan  # S starts a year later
        fig, ax = plot_risk_return(rets, return_method="geometric")
        try:
            x, _ = ax.collections[1].get_offsets()[0]
            assert x == pytest.approx(annualized_volatility(rets["B"].iloc[12:], periods_per_year=12))
        finally:
            plt.close(fig)

    def test_unknown_return_method_raises(self, strategy_returns):
        with pytest.raises(ValueError):
            plot_risk_return(strategy_returns, return_method="log")

    def test_geometric_calendar_keeps_base_row(self):
        idx = pd.date_range("2014-12-31", periods=61, freq="ME")
        rng = np.random.default_rng(5)
        rets = pd.DataFrame(rng.normal(0.008, 0.04, (61, 2)), index=idx, columns=["S", "B"])
        rets.iloc[0] = np.nan  # base-date row
        fig, ax = plot_risk_return(rets, return_method="geometric", annualize="calendar")
        try:
            exp_ret = annualized_return_common_inception(rets, annualize="calendar")
            for i, col in enumerate(rets.columns):
                _, y = ax.collections[i].get_offsets()[0]
                assert y == pytest.approx(exp_ret[col])
        finally:
            plt.close(fig)

    def test_calendar_needs_geometric(self, strategy_returns):
        with pytest.raises(ValueError, match="geometric"):
            plot_risk_return(strategy_returns, annualize="calendar")

    def test_sortino_slope_uses_excess_over_mar(self, strategy_returns):
        mar = 0.001
        fig, ax = plot_sortino(strategy_returns, mar=mar, periods_per_year=252)
        try:
            for i, col in enumerate(strategy_returns.columns):
                x, y = ax.collections[i].get_offsets()[0]
                expected = float(sortino_ratio(strategy_returns[col], mar=mar, periods_per_year=252))
                assert y / x == pytest.approx(expected)
        finally:
            plt.close(fig)


class TestFactorPlots:
    def test_factor_data_rejects_infinite_values(self, factor_df):
        fig, axes = plot_factor_data(factor_df)
        plt.close(fig)
        bad = factor_df.copy()
        bad.iloc[4, 2] = np.inf
        open_figures = plt.get_fignums()
        with pytest.raises(ValueError, match="factor has an infinite value"):
            plot_factor_data(bad)
        assert plt.get_fignums() == open_figures

    @pytest.fixture
    def factor_data(self):
        idx = pd.date_range("2018-01-05", periods=120, freq="W-FRI")
        rng = np.random.default_rng(11)
        returns = pd.DataFrame(rng.normal(0.002, 0.03, (len(idx), 20)), index=idx,
                               columns=[f"S{i}" for i in range(20)])
        factor = returns.shift(-1) + rng.normal(0, 0.03, returns.shape)
        return factor, returns

    def test_quantile_risk_metrics_uses_package_metrics(self, factor_data):
        factor, returns = factor_data
        q_returns = quantile_returns(to_quantiles(factor, 5), returns)
        fig, axes = plot_quantile_risk_metrics(q_returns)
        try:
            heights = [p.get_height() for p in axes[0].patches]
            expected = annualized_return_since_inception(q_returns, periods_per_year=52)
            assert heights == pytest.approx(expected.to_list())
        finally:
            plt.close(fig)

    def test_ic_plots(self, factor_data):
        factor, returns = factor_data
        fig, axes = plot_ic_summary(factor, returns, window=12, periods=2)
        # The IC series is drawn from its first date, not from the first rolling mean.
        ic = information_coefficient(factor, returns, 2).dropna()
        assert axes[2].get_lines()[0].get_ydata() == pytest.approx(ic.to_numpy())
        plt.close(fig)
        fig, ax = plot_ic_decay(factor, returns, max_periods=4)
        assert ax[0].get_lines()[0].get_ydata() == pytest.approx(
            ic_decay(factor, returns, 4)["Mean"].to_numpy())
        plt.close(fig)

    def test_quantile_plots(self, factor_data):
        factor, returns = factor_data
        quantiles = to_quantiles(factor, 5)
        fig, ax = plot_quantile_forward_returns(quantiles, returns, periods=[4])
        assert ax.shape == (2, 1)
        plt.close(fig)
        fig, ax = plot_quantile_turnover(quantiles)
        plt.close(fig)

    def test_quantile_turnover_does_not_draw_on_an_open_figure(self, factor_data):
        factor, _ = factor_data
        open_fig, open_ax = plt.subplots()
        fig, ax = plot_quantile_turnover(to_quantiles(factor, 5), figsize=(9, 3))
        assert fig is not open_fig and not open_ax.patches
        assert len(ax.patches) == 5
        assert fig.get_size_inches().tolist() == [9, 3]
        plt.close("all")

    def test_ic_qq_takes_the_raw_ic(self, factor_data):
        ic = information_coefficient(*factor_data, 4)
        assert ic.isna().any()
        fig, ax = plot_ic_qq(ic)
        assert np.isfinite(ax.get_lines()[1].get_ydata()).all()
        plt.close(fig)

    def test_ic_summary_with_a_window_longer_than_the_history(self, factor_data):
        factor, returns = factor_data
        fig, axes = plot_ic_summary(factor, returns, window=500)
        assert axes[2].get_lines()[0].get_ydata().size == 119
        plt.close(fig)


class TestSingleStrategyCharts:
    def test_hit_rates_reject_several_strategies(self, strategy_returns, benchmark_returns):
        with pytest.raises(ValueError, match="returns must be a single series, got 3 columns"):
            plot_hit_rates(strategy_returns, benchmark_returns)
        with pytest.raises(ValueError, match="single series"):
            plot_win_loss(strategy_returns, benchmark_returns)
        heights = []
        for returns in (strategy_returns["Fund A"], strategy_returns[["Fund A"]]):
            fig, ax = plot_hit_rates(returns, benchmark_returns)
            heights.append([p.get_height() for p in ax.patches])
            plt.close(fig)
        assert heights[0] == heights[1]
        assert heights[0][0] == pytest.approx((strategy_returns["Fund A"] > benchmark_returns).mean())

    def test_win_loss_without_a_losing_period(self, benchmark_returns):
        # Always ahead in up markets, mixed in down markets.
        ahead = benchmark_returns + np.where(benchmark_returns > 0, 0.001, 0.002 * np.resize([1, -1], 252))
        fig, ax = plot_win_loss(ahead, benchmark_returns)
        labels = [t.get_text() for t in ax.texts]
        assert labels[1] == "\N{INFINITY}" and labels[0].endswith("x") and labels[2].endswith("x")
        assert ax.patches[1].get_height() == ax.get_ylim()[1]
        plt.close(fig)
        fig, ax = plot_win_loss(benchmark_returns + 0.001, benchmark_returns)
        assert [t.get_text() for t in ax.texts] == ["\N{INFINITY}"] * 3
        plt.close(fig)

    def test_capm_takes_the_risk_free_rate(self, strategy_returns, benchmark_returns):
        fig, ax = plot_capm(strategy_returns, benchmark_returns, markers="o", rfr=0.001)
        expected = capm_table(strategy_returns, benchmark_returns, rfr=0.001)["Annualized Alpha"]
        drawn = np.concatenate([c.get_offsets()[:, 1] for c in ax.collections])
        assert np.isin(np.round(expected, 10), np.round(drawn, 10)).all()
        plt.close(fig)


class TestShortHistories:
    """A series too short for a statistic must not break or hide the others."""

    def test_risk_stability_keeps_the_other_points_in_view(self, strategy_returns):
        frame = strategy_returns.copy()
        frame.iloc[:-20, 0] = np.nan       # Fund A: 20 returns, too few for a 36-period window
        for anchor_zero in (True, False):
            fig, ax = plot_risk_stability(frame, window=36, anchor_zero=anchor_zero)
            low, high = ax.get_ylim()
            for fund in ("Fund B", "Fund C"):
                assert low < vol_of_vol(frame[fund], window=36, periods_per_year=252, normalized=True) < high
            plt.close(fig)

    def test_scatters_skip_an_empty_series(self, strategy_returns):
        frame = strategy_returns.copy()
        frame["Fund A"] = np.nan
        for plot in (plot_risk_return, plot_sortino, plot_deviation, plot_risk_stability):
            for anchor_zero in (True, False):
                fig, ax = plot(frame, anchor_zero=anchor_zero)
                x, y = ax.collections[1].get_offsets()[0]
                assert ax.get_xlim()[0] < x < ax.get_xlim()[1] and ax.get_ylim()[0] < y < ax.get_ylim()[1]
                plt.close(fig)

    def test_compare_drawdowns_before_the_fund_existed(self):
        idx = pd.date_range("2015-01-31", periods=60, freq="ME")
        bench = pd.Series(0.01, index=idx, name="Bench")
        bench.iloc[5:9] = -0.05
        fund = pd.DataFrame({"New": bench.where(np.arange(60) >= 40)})
        fig, axes = plot_compare_drawdowns(compare_drawdowns(fund, bench, n=1))
        assert np.isfinite(axes[0].get_ylim()).all()
        plt.close(fig)

    def test_overunder_counts_the_windows_with_a_total_loss(self, strategy_returns, benchmark_returns):
        fund = strategy_returns["Fund A"].copy()
        fund.iloc[-1] = -1.0
        fig, ax = plot_rolling_overunder(fund, benchmark_returns, window=12)
        points = np.concatenate([c.get_offsets() for c in ax.collections if len(c.get_offsets()) > 1])
        assert len(points) == 252 - 11 and points.min() == -1.0
        plt.close(fig)

    @pytest.mark.parametrize("plot", [plot_rolling_active_return, plot_rolling_information_ratio])
    def test_rolling_window_longer_than_the_history(self, strategy_returns, benchmark_returns, plot):
        for returns in (strategy_returns, strategy_returns["Fund A"]):
            fig, ax = plot(returns, benchmark_returns, window=300)
            assert "no full window" in ax.texts[0].get_text()
            plt.close(fig)
            fig, ax = plot(returns, benchmark_returns, window=60)
            dates = strategy_returns.index[[59, -1]].strftime("%m/%d/%Y")
            assert ax.texts[0].get_text().endswith(f"Time Period: {dates[0]} to {dates[1]}")
            plt.close(fig)
