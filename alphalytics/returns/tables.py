"""Summary tables: the trailing performance table and the multi-metric tearsheets."""

from typing import Literal

import numpy as np
import pandas as pd

from alphalytics._deprecation import deprecated_alias, renamed_arguments
from alphalytics.utils import _infer_periods_per_year
from ._annualize import DateLike, InsufficientHistoryError, _check_annualize
from .performance import (
    trailing_return, ytd_return, annualized_return, annualized_return_common_inception, _calendar_trailing_return,
)
from .volatility import annualized_volatility, vol_of_vol, annualized_upside_deviation, annualized_downside_deviation, deviation_ratio
from .distribution import tail_count, cvar
from .ratios import sharpe_ratio, sortino_ratio, calmar_ratio, martin_ratio, starr
from .benchmark import treynor_ratio, active_return, tracking_error, information_ratio
from .capture import up_capture, down_capture, tail_capture_ratio, _overall_capture
from .consistency import (
    hit_rate, bull_hit_rate, bear_hit_rate, skill_hit_rate,
    win_loss_ratio, bull_win_loss_ratio, bear_win_loss_ratio,
)


@renamed_arguments(rets="returns")
def performance_table(returns: pd.DataFrame, periods_per_year: int | float | None = None,
    annualize: Literal["periods", "calendar"] = "periods",
    start: DateLike | None = None) -> pd.DataFrame:
    """Builds a standard institutional performance table (1M, 3M, YTD, 1Y, 3Y, 5Y, 10Y, SI).

    Trailing windows are the last periods of the shared calendar. A missing
    return in one strategy does not delete that date for the others, and it
    does not pull an older return into the window. A strategy whose track
    record does not span a window (it launched inside it, or has no return
    on the last date) is NaN for that window. A gap strictly inside the
    window is skipped. Common SI is the only column that requires every
    strategy to be present on every date.

    ``annualize`` picks one convention for every column:

    - ``"periods"`` (default): 1M and 3M are the last ``P/12`` and ``P/4``
      rows, the year columns the last ``k * P`` rows, and SI is annualized
      over ``n / P`` years.
    - ``"calendar"``: every window is an exact calendar span ending on the
      last date (see `annualized_return`), and SI is annualized over elapsed days
      (see `annualized_return_common_inception`). A window whose start the data do not
      reach is NaN. Nothing is inferred from the index, so daily data with
      any number of sessions per year, and irregular dates, are handled.

    YTD is the calendar year in both methods.

    Args:
        returns: Periodic returns of the strategies.
        periods_per_year: Frequency of the data (12 for monthly, 252 for daily).
            Inferred from the index if None. Ignored for ``"calendar"``.
        annualize: ``"periods"`` (default) or ``"calendar"``.
        start: Calendar method only: the base date of the common period for
            SI (see `annualized_return_common_inception`).

    Returns:
        A table where rows are strategies and columns are trailing timeframes.

    Raises:
        ValueError: No returns; an invalid ``annualize`` or ``start``; or, for
            calendar SI, no ``start`` and no index date before the common
            period. A common period shorter than a year leaves SI NaN.
    """
    _check_annualize(annualize, start)
    if returns.dropna(how="all").empty:
        raise ValueError("No returns to tabulate.")

    if annualize == "calendar":
        return _performance_table_calendar(returns, start)

    if periods_per_year is None:
        periods_per_year = _infer_periods_per_year(returns.index)

    # Trailing windows stay on the original calendar, one column at a time.

    # 1-Month Return (Safely compounds daily/weekly data if needed)
    m1_n = int(periods_per_year / 12)
    m1 = trailing_return(returns, m1_n)
    m1.name = "1M"

    # 3-Month Return
    m3_n = int(periods_per_year / 4)
    m3 = trailing_return(returns, m3_n)
    m3.name = "3M"

    ytd = ytd_return(returns)
    yr1 = annualized_return(returns, years=1, periods_per_year=periods_per_year)
    yr3 = annualized_return(returns, years=3, periods_per_year=periods_per_year)
    yr5 = annualized_return(returns, years=5, periods_per_year=periods_per_year)
    yr10 = annualized_return(returns, years=10, periods_per_year=periods_per_year)

    # Common SI is the overlap. A history shorter than a year stays blank.
    try:
        si = annualized_return_common_inception(returns, periods_per_year=periods_per_year)
    except InsufficientHistoryError:
        si = pd.Series(np.nan, index=returns.columns, name="SI")

    # 4. Concatenate into a single presentation DataFrame
    perf_table = pd.concat([m1, m3, ytd, yr1, yr3, yr5, yr10, si], axis=1)

    return perf_table


def _performance_table_calendar(returns: pd.DataFrame, start) -> pd.DataFrame:
    """`performance_table` with every window on calendar time."""
    m1 = _calendar_trailing_return(returns, 1).rename("1M")
    m3 = _calendar_trailing_return(returns, 3).rename("3M")
    ytd = ytd_return(returns)
    years = [annualized_return(returns, years=k, annualize="calendar") for k in (1, 3, 5, 10)]

    try:
        si = annualized_return_common_inception(returns, annualize="calendar", start=start)
    except InsufficientHistoryError:
        si = pd.Series(np.nan, index=returns.columns, name="SI")

    return pd.concat([m1, m3, ytd, *years, si], axis=1)


@renamed_arguments(strategy_returns="returns", benchmark_returns="benchmark")
def consistency_table(returns: pd.DataFrame | pd.Series, benchmark: pd.Series,
    periods_per_year: int = None) -> pd.DataFrame:
    """Evaluates the relative consistency and active risk of one or multiple strategies.

    Args:
        returns: Periodic returns for the strategy/strategies.
        benchmark: Periodic returns for the benchmark.
        periods_per_year: Annualization factor (252 for daily, 12 for monthly).
            Inferred from the index if None.

    Returns:
        A tearsheet with strategies as rows and consistency/risk metrics as columns,
        with all values as floats.
    """
    if isinstance(returns, pd.Series):
        strategy_name = returns.name or "Strategy"
        strat_df = returns.to_frame(name=strategy_name)
    else:
        strat_df = returns

    if periods_per_year is None:
        periods_per_year = _infer_periods_per_year(strat_df.index)

    results = {}

    for col in strat_df.columns:
        strat = strat_df[col]

        results[col] = {
            "Hit Rate": hit_rate(strat, benchmark),
            "Bull Hit Rate": bull_hit_rate(strat, benchmark),
            "Bear Hit Rate": bear_hit_rate(strat, benchmark),
            "Skill Hit Rate": skill_hit_rate(strat, benchmark),
            "Act. Ret. (Ann.)": active_return(strat, benchmark, periods_per_year),
            "TE (Ann.)": tracking_error(strat, benchmark, periods_per_year),
            "Info Ratio": information_ratio(strat, benchmark, periods_per_year),
        }

    return pd.DataFrame(results).T


@renamed_arguments(strategy_returns="returns", benchmark_returns="benchmark")
def asymmetry_table(returns: pd.DataFrame | pd.Series,
    benchmark: pd.Series) -> pd.DataFrame:
    """Evaluates the up/down asymmetry and payoff profile of one or multiple strategies.

    Overall Capture is NaN when Down Capture is zero or negative (see
    `capture_table`).

    Args:
        returns: Periodic returns for the strategy/strategies.
        benchmark: Periodic returns for the benchmark.

    Returns:
        A tearsheet with strategies as rows and asymmetry/payoff metrics as columns,
        with all values as floats.
    """
    if isinstance(returns, pd.Series):
        strategy_name = returns.name or "Strategy"
        strat_df = returns.to_frame(name=strategy_name)
    else:
        strat_df = returns

    results = {}

    for col in strat_df.columns:
        strat = strat_df[col]

        up = up_capture(strat, benchmark)
        down = down_capture(strat, benchmark)

        results[col] = {
            "Up Capture": up,
            "Down Capture": down,
            "Overall Capture": _overall_capture(up, down),
            "Tail Capture": tail_capture_ratio(strat, benchmark),
            "Bull Win/Loss": bull_win_loss_ratio(strat, benchmark),
            "Bear Win/Loss": bear_win_loss_ratio(strat, benchmark),
            "Win/Loss Ratio": win_loss_ratio(strat, benchmark),

        }

    return pd.DataFrame(results).T


@renamed_arguments(strategy_returns="returns", benchmark_returns="benchmark")
def risk_adjusted_return_table(returns: pd.DataFrame | pd.Series,
    benchmark: pd.Series, rfr: float = 0.0,
    periods_per_year: int = None, alpha: float = 0.95) -> pd.DataFrame:
    """Evaluates risk-adjusted return metrics for one or multiple strategies.

    Each metric divides return by a different flavour of risk: total volatility
    (Sharpe), downside deviation (Sortino), systematic risk (Treynor), max
    drawdown (Calmar), Ulcer Index (Martin), and Conditional VaR (STARR).
    Sortino's MAR is set to `rfr` so all metrics share a common excess-return
    convention.

    Args:
        returns: Periodic returns for the strategy/strategies.
        benchmark: Periodic returns for the benchmark (used for Treynor beta).
        rfr: Risk-free rate per period. Defaults to 0.0.
        periods_per_year: Annualization factor (252 for daily, 12 for monthly).
            Inferred from the index if None.
        alpha: CVaR confidence level used by STARR. Defaults to 0.95.

    Returns:
        A tearsheet with strategies as rows and risk-adjusted return metrics as
        columns, with all values as floats.
    """
    if isinstance(returns, pd.Series):
        strategy_name = returns.name or "Strategy"
        strat_df = returns.to_frame(name=strategy_name)
    else:
        strat_df = returns

    if periods_per_year is None:
        periods_per_year = _infer_periods_per_year(strat_df.index)

    results = {}

    for col in strat_df.columns:
        strat = strat_df[col]

        results[col] = {
            "Sharpe": sharpe_ratio(strat, rfr=rfr, periods_per_year=periods_per_year),
            "Sortino": sortino_ratio(strat, mar=rfr, periods_per_year=periods_per_year),
            "Treynor": treynor_ratio(strat, benchmark, rfr=rfr, periods_per_year=periods_per_year),
            "Calmar": calmar_ratio(strat, periods_per_year=periods_per_year),
            "Martin": martin_ratio(strat, rfr=rfr, periods_per_year=periods_per_year),
            "STARR": starr(strat, rfr=rfr, alpha=alpha, periods_per_year=periods_per_year),
        }

    return pd.DataFrame(results).T


@renamed_arguments(strategy_returns="returns")
def dispersion_table(returns: pd.DataFrame | pd.Series,
    window: int = 36, periods_per_year: int = None, mar: float = 0.0,
    normalized_vov: bool = True) -> pd.DataFrame:
    """Evaluates the dispersion / volatility profile of one or multiple strategies.

    Bundles total volatility, time-variation of volatility (vol-of-vol), and
    upside/downside dispersion components — all annualized and comparable
    across strategies with different absolute risk levels.

    Args:
        returns: Periodic returns for the strategy/strategies.
        window: Rolling window size for vol-of-vol's inner sigma_t.
        periods_per_year: Annualization factor (252 for daily, 12 for monthly).
            Inferred from the index if None.
        mar: Minimum Acceptable Return for the upside/downside split. Defaults to 0.0.
        normalized_vov: If True, vol-of-vol is reported as the coefficient of
            variation (std(sigma_t) / mean(sigma_t)) — unitless and comparable
            across strategies. Defaults to True.

    Returns:
        A tearsheet with strategies as rows and dispersion metrics as columns,
        with all values as floats.
    """
    if isinstance(returns, pd.Series):
        strategy_name = returns.name or "Strategy"
        strat_df = returns.to_frame(name=strategy_name)
    else:
        strat_df = returns

    if periods_per_year is None:
        periods_per_year = _infer_periods_per_year(strat_df.index)

    results = {}

    for col in strat_df.columns:
        strat = strat_df[col]

        results[col] = {
            "Volatility (Ann.)": annualized_volatility(strat, periods_per_year=periods_per_year),
            "Vol of Vol": vol_of_vol(strat, window=window,
                periods_per_year=periods_per_year, normalized=normalized_vov),
            "Upside Dev (Ann.)": annualized_upside_deviation(strat, mar=mar,
                periods_per_year=periods_per_year),
            "Downside Dev (Ann.)": annualized_downside_deviation(strat, mar=mar,
                periods_per_year=periods_per_year),
            "UD/DD Ratio": deviation_ratio(strat, mar=mar),
        }

    return pd.DataFrame(results).T


@renamed_arguments(strategy_returns="returns")
def distribution_table(returns: pd.DataFrame | pd.Series,
    tail_quantile: float = 0.05) -> pd.DataFrame:
    """Evaluates the distributional shape of one or multiple strategies.

    Bundles sample-size and tail-count diagnostics with classical moments
    (skewness, excess kurtosis) and CVaR (Expected Shortfall) at the chosen
    tail quantile. Tail counts use empirical quantiles of each strategy's
    own distribution, matching the convention of `cvar` and `tail_index`.

    Args:
        returns: Periodic returns for the strategy/strategies.
        tail_quantile: Quantile defining the tail thresholds. Defaults to
            0.05 (5% / 95%).

    Returns:
        A tearsheet with strategies as rows and distributional metrics as
        columns.
    """
    if isinstance(returns, pd.Series):
        strategy_name = returns.name or "Strategy"
        strat_df = returns.to_frame(name=strategy_name)
    else:
        strat_df = returns

    results = {}

    for col in strat_df.columns:
        strat = strat_df[col]

        alpha_main = 1 - tail_quantile
        row = {
            "N Obs": int(strat.dropna().shape[0]),
            "N Left Tail": tail_count(strat, tail="left", quantile=tail_quantile),
            "N Right Tail": tail_count(strat, tail="right", quantile=tail_quantile),
            f"CVaR {alpha_main:.0%}": cvar(strat, alpha=alpha_main),
        }
        if not np.isclose(alpha_main, 0.99):
            row["CVaR 99%"] = cvar(strat, alpha=0.99)
        row["Skewness"] = strat.skew()
        row["Excess Kurtosis"] = strat.kurt()
        results[col] = row

    return pd.DataFrame(results).T


__all__ = [
    "performance_table", "consistency_table", "asymmetry_table",
    "risk_adjusted_return_table", "dispersion_table", "distribution_table",
]

# Old names, kept working with a FutureWarning.
evaluate_consistency = deprecated_alias(consistency_table, "evaluate_consistency")
evaluate_asymmetry = deprecated_alias(asymmetry_table, "evaluate_asymmetry")
evaluate_rar = deprecated_alias(risk_adjusted_return_table, "evaluate_rar")
evaluate_dispersion = deprecated_alias(dispersion_table, "evaluate_dispersion")
evaluate_distribution = deprecated_alias(distribution_table, "evaluate_distribution")
