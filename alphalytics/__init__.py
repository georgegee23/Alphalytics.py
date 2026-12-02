from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("Alphalytics")
except PackageNotFoundError:
    __version__ = "unknown"
finally:
    del version, PackageNotFoundError

# --- Returns-based analysis ---
from .returns import *  # noqa: F401,F403
from .returns import __all__ as _returns_all

# --- Factor analysis ---
from .factors import *  # noqa: F401,F403
from .factors import __all__ as _factors_all

# --- Plotting ---
from .plotting import (
    plot_growth, plot_cumulative_performance, plot_risk_return, plot_sortino, plot_risk_stability, plot_deviation,
    plot_ridgeline, plot_qq,
    plot_capture_ratios, plot_capture, plot_tail_capture, plot_capm, plot_capture_hit_rate, plot_hit_rates, plot_win_loss,
    plot_area, plot_rolling_overunder, plot_xy_symmetric,
    plot_rolling_information_ratio, plot_rolling_active_return, plot_rolling_return,
    plot_trailing_performance,
    plot_factor_data, plot_quantile_risk_metrics, plot_quantile_correlations,
    plot_ic_series, plot_ic_hist, plot_ic_qq, plot_ic_summary, plot_ic_decay,
    plot_quantile_forward_returns, plot_quantile_turnover,

    # Drawdown Analysis
    plot_compare_drawdowns, plot_compare_drawdown_volatility,
)

# --- Utilities ---
from .utils import detect_extreme_outliers, detect_internal_nan, fill_first_nan

__all__ = [
    # returns: see alphalytics.returns for the modules
    *_returns_all,
    # factors: see alphalytics.factors for the modules
    *_factors_all,
    # plotting
    "plot_growth", "plot_cumulative_performance", "plot_risk_return", "plot_sortino", "plot_risk_stability", "plot_deviation",
    "plot_ridgeline", "plot_qq",
    "plot_capture_ratios", "plot_capture", "plot_tail_capture", "plot_capm", "plot_capture_hit_rate", "plot_hit_rates", "plot_win_loss",
    "plot_area", "plot_rolling_overunder", "plot_xy_symmetric",
    "plot_factor_data", "plot_quantile_risk_metrics", "plot_quantile_correlations",
    "plot_ic_series", "plot_ic_hist", "plot_ic_qq", "plot_ic_summary", "plot_ic_decay",
    "plot_quantile_forward_returns", "plot_quantile_turnover",
    "plot_rolling_information_ratio", "plot_rolling_active_return", "plot_rolling_return",
    "plot_trailing_performance",
    "plot_compare_drawdowns", "plot_compare_drawdown_volatility",
    # utils
    "detect_extreme_outliers", "detect_internal_nan", "fill_first_nan",
]
