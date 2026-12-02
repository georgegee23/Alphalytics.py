"""Old names, old keyword arguments and old module paths keep working, with a warning."""

import importlib
import sys

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import alphalytics as al
import alphalytics.returns as returns_pkg
from alphalytics.returns import DEPRECATED_NAMES


@pytest.mark.parametrize("old, new", sorted(DEPRECATED_NAMES.items()))
def test_old_name_wraps_new_function(old, new):
    alias = getattr(al, old)
    assert alias.__wrapped__ is getattr(al, new)
    assert alias.__name__ == old


def test_old_name_warns_and_gives_the_same_result(returns_df, benchmark_series):
    with pytest.warns(FutureWarning, match="ann_return is deprecated.*annualized_return"):
        old = al.ann_return(returns_df, years=1, periods_per_year=12)
    assert old.equals(al.annualized_return(returns_df, years=1, periods_per_year=12))

    with pytest.warns(FutureWarning, match="capture_ratios is deprecated"):
        old = al.capture_ratios(returns_df, benchmark_series)
    pd.testing.assert_frame_equal(old, al.capture_table(returns_df, benchmark_series))


def test_pain_ratio_is_omega(returns_df):
    with pytest.warns(FutureWarning, match="use omega_ratio"):
        old = al.pain_ratio(returns_df)
    assert old.equals(al.omega_ratio(returns_df))


def _messages(record):
    return " | ".join(str(w.message) for w in record)


def test_old_keyword_warns_and_is_mapped(returns_df, benchmark_series):
    with pytest.warns(FutureWarning) as record:
        old = al.hit_rate(strategy_returns=returns_df, benchmark_returns=benchmark_series)
    assert "'strategy_returns' argument is now called 'returns'" in _messages(record)
    assert "'benchmark_returns' argument is now called 'benchmark'" in _messages(record)
    assert old.equals(al.hit_rate(returns_df, benchmark_series))


def test_old_name_with_old_keywords(returns_df):
    with pytest.warns(FutureWarning, match="return_n is deprecated"):
        old = al.return_n(rets=returns_df, n=12)
    assert old.equals(al.trailing_return(returns_df, periods=12))


def test_old_and_new_keyword_together_is_an_error(returns_df, benchmark_series):
    with pytest.raises(TypeError, match="both"):
        al.hit_rate(returns_df, benchmark=benchmark_series, benchmark_returns=benchmark_series)


def test_drawdown_strategies_keyword(returns_df, benchmark_series):
    with pytest.warns(FutureWarning, match="'strategies' argument is now called 'returns'"):
        old = al.drawdowns_table(strategies=returns_df, benchmark=benchmark_series)
    pd.testing.assert_frame_equal(old, al.drawdowns_table(returns_df, benchmark_series))


def test_plot_keywords(returns_df):
    with pytest.warns(FutureWarning) as record:
        fig, _ = al.plot_risk_return(returns_df, fig_size=(3, 3), font_size=6)
    plt.close(fig)
    assert "'fig_size' argument is now called 'figsize'" in _messages(record)
    assert "'font_size' argument is now called 'fontsize'" in _messages(record)


def test_quantile_turnover_aliases(factor_df):
    quantiles = al.to_quantiles(factor_df, 5)
    with pytest.warns(FutureWarning, match="compute_quantile_turnover is deprecated"):
        one = al.compute_quantile_turnover(quantiles, target_quantile=1)
    assert one.equals(al.quantile_turnover(quantiles, 1))
    with pytest.warns(FutureWarning, match="compute_quantiles_turnover is deprecated"):
        every = al.compute_quantiles_turnover(quantiles)
    pd.testing.assert_frame_equal(every, al.quantile_turnover(quantiles))


@pytest.mark.parametrize("module, name", [
    ("metrics", "ann_return"), ("risk", "annual_std"), ("relative", "hit_rates"),
    ("capm", "compute_capm"), ("aggregators", "evaluate_rar"),
])
def test_old_module_path_still_imports(module, name):
    full = f"alphalytics.returns.{module}"
    sys.modules.pop(full, None)
    with pytest.warns(FutureWarning, match=f"{full} is deprecated"):
        mod = importlib.import_module(full)
    assert callable(getattr(mod, name))


def test_moved_ratios_still_importable_from_ratios():
    from alphalytics.returns.ratios import deviation_ratio, tail_dispersion_ratio, treynor_ratio
    assert treynor_ratio is al.treynor_ratio
    assert deviation_ratio is al.deviation_ratio
    assert tail_dispersion_ratio is al.tail_dispersion_ratio


def test_every_exported_name_exists():
    assert [n for n in returns_pkg.__all__ if not hasattr(returns_pkg, n)] == []
    assert [n for n in al.__all__ if not hasattr(al, n)] == []
    assert len(set(returns_pkg.__all__)) == len(returns_pkg.__all__)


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
