"""The public API: one name per function, and return types that follow the input."""

import importlib

import numpy as np
import pandas as pd
import pytest

import alphalytics as al
import alphalytics.factors as factors_pkg
import alphalytics.returns as returns_pkg


def test_every_exported_name_exists():
    for pkg in (returns_pkg, factors_pkg, al):
        assert [n for n in pkg.__all__ if not hasattr(pkg, n)] == []
        assert len(set(pkg.__all__)) == len(pkg.__all__)


@pytest.mark.parametrize("name", [
    "ann_return", "return_n", "capture_ratios", "pain_ratio", "evaluate_rar",
    "cs_spearmanr", "compute_ic_stats", "factor_decay", "compute_quantile_returns",
    "fwd_quantile_stats", "compute_forward_returns", "compute_quantile_turnover",
    "plot_spearman_rank", "qqplot_ic", "plot_factor_decay", "plot_quantiles_annual_turnover",
])
def test_old_names_are_gone(name):
    assert not hasattr(al, name)


@pytest.mark.parametrize("module", ["metrics", "risk", "relative", "capm", "aggregators"])
def test_old_modules_are_gone(module):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(f"alphalytics.returns.{module}")


def test_single_column_frame_gives_a_series(returns_df):
    one = returns_df[["StratA"]]
    assert isinstance(al.downside_variance(one), pd.Series)
    assert isinstance(al.sortino_ratio(one, periods_per_year=12), pd.Series)
    assert isinstance(al.sortino_ratio(one["StratA"], periods_per_year=12), float)
    assert isinstance(al.upside_variance(one["StratA"]), float)


def test_overall_capture_function():
    idx = pd.date_range("2020-01-31", periods=24, freq="ME")
    bench = pd.Series([0.03, -0.02] * 12, index=idx, name="Bench")
    frame = pd.DataFrame({
        "Convex": np.where(bench > 0, 0.3 * bench, -0.2 * bench),
        "Index": bench.to_numpy(),
    }, index=idx)
    result = al.overall_capture(frame, bench)
    assert np.isnan(result["Convex"])
    assert result["Index"] == pytest.approx(1.0)
    pd.testing.assert_series_equal(result, al.capture_table(frame, bench)["Overall Capture"],
                                   check_names=False)
