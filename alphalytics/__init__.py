from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("Alphalytics")
except PackageNotFoundError:
    __version__ = "unknown"
finally:
    del version, PackageNotFoundError

# --- Returns-based analysis (new names, plus old names that warn when called) ---
from .returns import *  # noqa: F401,F403
from .returns import __all__ as _returns_all

# --- Factor analysis ---
from .factors import (
    cs_spearmanr, ts_spearmanr, compute_ic_stats, factor_decay,
    to_quantiles, compute_quantile_returns, get_quantile_holdings,
    compute_mean_quantile_forward_return, fwd_quantile_stats,
    calculate_autocorrelation, compute_factor_autocorr,
    quantile_turnover,
    compute_forward_returns,
    # Old names, kept working with a FutureWarning when called.
    compute_quantile_turnover, compute_quantiles_turnover,
)

# --- Plotting ---
from .plotting import (
    plot_growth, plot_cumulative_performance, plot_risk_return, plot_sortino, plot_risk_stability, plot_deviation,
    plot_ridgeline, plot_qq,
    plot_capture_ratios, plot_capture, plot_tail_capture, plot_capm, plot_capture_hit_rate, plot_hit_rates, plot_win_loss,
    plot_area, plot_rolling_overunder, plot_xy_symmetric,
    plot_rolling_information_ratio, plot_rolling_active_return, plot_rolling_return,
    plot_trailing_performance,
    plot_factor_data, plot_quantiles_risk_metrics,
    plot_quantile_correlations, plot_spearman_rank,
    plot_ic_hist, qqplot_ic, plot_ic_summary,
    plot_factor_decay, plot_forward_returns,
    plot_quantiles_annual_turnover,

    # Drawdown Analysis
    plot_compare_drawdowns, plot_compare_drawdown_volatility,
)

# --- Utilities ---
from .utils import detect_extreme_outliers, detect_internal_nan, fill_first_nan

__all__ = [
    # returns: see alphalytics.returns for the modules
    *_returns_all,
    # factors.ic
    "cs_spearmanr", "ts_spearmanr", "compute_ic_stats", "factor_decay",
    # factors.quantiles
    "to_quantiles", "compute_quantile_returns", "get_quantile_holdings",
    "compute_mean_quantile_forward_return", "fwd_quantile_stats",
    # factors.turnover
    "calculate_autocorrelation", "compute_factor_autocorr", "quantile_turnover",
    "compute_quantile_turnover", "compute_quantiles_turnover",
    # factors.utils
    "compute_forward_returns",
    # plotting
    "plot_growth", "plot_cumulative_performance", "plot_risk_return", "plot_sortino", "plot_risk_stability", "plot_deviation",
    "plot_ridgeline", "plot_qq",
    "plot_capture_ratios", "plot_capture", "plot_tail_capture", "plot_capm", "plot_capture_hit_rate", "plot_hit_rates", "plot_win_loss",
    "plot_area", "plot_rolling_overunder", "plot_xy_symmetric",
    "plot_factor_data", "plot_quantiles_risk_metrics",
    "plot_quantile_correlations", "plot_spearman_rank",
    "plot_ic_hist", "qqplot_ic", "plot_ic_summary",
    "plot_factor_decay", "plot_forward_returns",
    "plot_quantiles_annual_turnover",
    "plot_rolling_information_ratio", "plot_rolling_active_return", "plot_rolling_return",
    "plot_trailing_performance",
    "plot_compare_drawdowns", "plot_compare_drawdown_volatility",
    # utils
    "detect_extreme_outliers", "detect_internal_nan", "fill_first_nan",
]
