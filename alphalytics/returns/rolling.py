"""Rolling-window versions of the return, risk and benchmark metrics.

Every function here uses the same window rule: a window produces a value only
when each of its ``window`` rows has the data the metric needs (the
strategy's return and, where used, the benchmark's or the MAR). Otherwise
it is NaN. A Series in gives a Series out; a DataFrame gives a DataFrame.
"""

import warnings
from typing import Optional, Union

import numpy as np
import pandas as pd

from alphalytics.utils import _checks_dates, _infer_periods_per_year


def _rolling_growth(returns: Union[pd.Series, pd.DataFrame], window: int) -> Union[pd.Series, pd.DataFrame]:
    """Product of ``1 + r`` over each full window: 0 when it holds a -100% return, NaN for one below that.

    Summed as logs. A total loss is kept out of them (log 0 is -inf, which a
    rolling sum cannot take back out) and applied afterwards.
    """
    wiped = returns == -1
    logs = np.log1p(returns.where(returns >= -1).mask(wiped, 0.0))
    growth = np.exp(logs.rolling(window, min_periods=window).sum())
    return growth.mask((wiped.astype(float).rolling(window).max() > 0) & growth.notna(), 0.0)


@_checks_dates
def rolling_volatility(returns: Union[pd.Series, pd.DataFrame], window: int,
    periods_per_year: int = None, ddof: int = 1) -> Union[pd.Series, pd.DataFrame]:
    """
    Annualized rolling volatility.

        sigma_t = std(R_{t-w+1}, ..., R_t) * sqrt(P)

    Rolling-window counterpart to `annualized_volatility`. Same shape as the input
    (Series in / Series out, DataFrame in / DataFrame out), with the first
    `window - 1` rows NaN by construction and dropped from the result.

    Args:
        returns: A pandas Series or DataFrame of periodic returns.
        window (int): Rolling window size in periods.
        periods_per_year (int, optional): Annualization factor P. Inferred if None.
        ddof (int): Delta Degrees of Freedom. Defaults to 1 (sample std).

    Returns:
        pd.Series (Series input) or pd.DataFrame (DataFrame input) of rolling
        annualized volatility.
    """
    if periods_per_year is None:
        periods_per_year = _infer_periods_per_year(returns.index)

    result = returns.rolling(window=window).std(ddof=ddof) * np.sqrt(periods_per_year)
    return result.dropna(how="all")


@_checks_dates
def rolling_annualized_return(returns: Union[pd.Series, pd.DataFrame], window: int,
    periods_per_year: Optional[int] = None) -> Union[pd.Series, pd.DataFrame]:

    """
    Calculates the annualized rolling return for a time series or DataFrame
    of simple periodic returns.

    Parameters
    ----------
    returns : pd.Series or pd.DataFrame
        Simple periodic returns (e.g., 0.01 for 1%). Each column in a
        DataFrame is processed independently.
    window : int
        Rolling window size in periods (e.g., 252 for 1-year on daily data).
    periods_per_year : int, optional
        Periods in a year. Inferred from a DatetimeIndex if not provided.

    Returns
    -------
    pd.Series or pd.DataFrame
        Annualized rolling returns with NaN for the first (window - 1) rows.
        Shape matches the input — NaN rows are NOT dropped. A window that
        holds a -100% return is -1.

    Notes
    -----
    Period inference relies on `alphalytics.utils._infer_periods_per_year`.
    """
    if not isinstance(returns, (pd.Series, pd.DataFrame)):
        raise TypeError(f"Expected pd.Series or pd.DataFrame, got {type(returns)}")
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    if window > len(returns):
        warnings.warn(
            f"window ({window}) exceeds the length of returns ({len(returns)}). "
            "Result will be all NaN."
        )

    if periods_per_year is None:
        if not isinstance(returns.index, pd.DatetimeIndex):
            raise ValueError(
                "returns must have a DatetimeIndex to infer periods_per_year "
                "automatically. Provide it explicitly instead."
            )
        periods_per_year = _infer_periods_per_year(returns.index)

    if periods_per_year <= 0:
        raise ValueError(f"periods_per_year must be positive, got {periods_per_year}")

    return _rolling_growth(returns, window) ** (periods_per_year / window) - 1


@_checks_dates
def rolling_beta(returns: Union[pd.Series, pd.DataFrame], benchmark: pd.Series,
    window: int = 12) -> Union[pd.Series, pd.DataFrame]:
    """
    Calculates rolling beta using native vectorized pandas methods.
    Mathematically identical to Cov(R, B) / Var(B) with ddof=1.

    The window stays on the original calendar. A missing row is not dropped
    before the roll, so it cannot pull a later return into an earlier window.
    A window with fewer than ``window`` paired observations is NaN. The
    result keeps every row of the aligned calendar, leading NaNs included.
    """
    is_series = isinstance(returns, pd.Series)
    if is_series:
        returns = returns.to_frame(name=returns.name or "Strategy")

    # 1. Align data. Keep gaps in place.
    combined = pd.concat([returns, benchmark.rename("__benchmark__")], axis=1)
    aligned_returns = combined[returns.columns]
    aligned_bench = combined["__benchmark__"]

    # 2. Vectorized rolling covariance and variance
    # pandas smartly broadcasts the benchmark Series against every column in the DataFrame
    rolling_cov = aligned_returns.rolling(window=window, min_periods=window).cov(aligned_bench)
    rolling_var = aligned_bench.rolling(window=window, min_periods=window).var()

    # 3. Divide to get rolling beta (div(axis=0) ensures correct date alignment)
    rolling_betas = rolling_cov.div(rolling_var, axis=0)
    # Same flat-benchmark guard as beta(), including near-zero variance.
    flat = np.isclose(rolling_var.to_numpy(dtype=float), 0.0, atol=1e-15)
    rolling_betas.loc[flat] = np.nan

    return rolling_betas.iloc[:, 0] if is_series else rolling_betas


@_checks_dates
def rolling_active_return(returns: Union[pd.Series, pd.DataFrame], benchmark: pd.Series,
    window: int, periods_per_year: int = None, method: str = "arithmetic") -> Union[pd.Series, pd.DataFrame]:
    """Rolling annualized active return (strategy minus benchmark).

    Args:
        returns: Periodic returns in decimal form (Series or DataFrame).
        benchmark: Periodic returns for the benchmark in decimal form.
        window: Rolling window size in periods.
        periods_per_year: Annualization factor. If None, inferred from the index.
        method: 'arithmetic' — rolling mean of excess returns, annualized.
                'geometric' — annualized compound return of each series, then differenced.

    Returns:
        pd.Series or pd.DataFrame of rolling annualized active returns.
    """
    # Standardize input
    if isinstance(returns, pd.Series):
        strategy_name = returns.name or "Strategy"
        strat_df = returns.to_frame(name=strategy_name)
    else:
        strat_df = returns.copy()

    # Align on common index
    strat_df, bench = strat_df.align(benchmark, join="inner", axis=0)

    # Infer annualization factor if not provided
    if periods_per_year is None:
        periods_per_year = _infer_periods_per_year(strat_df.index)

    if method == "arithmetic":
        # Keep the original calendar. Dropping incomplete rows first would
        # pull the next valid return into a window that still contains a gap.
        excess = strat_df.sub(bench, axis=0)
        result = excess.rolling(window=window, min_periods=window).mean() * periods_per_year
    elif method == "geometric":
        ann_factor = periods_per_year / window
        rol_strat = _rolling_growth(strat_df, window) ** ann_factor - 1
        rol_bench = _rolling_growth(bench, window) ** ann_factor - 1
        result = rol_strat.sub(rol_bench, axis=0)
    else:
        raise ValueError(f"method must be 'arithmetic' or 'geometric', got '{method}'")

    result = result.dropna(how="all")

    # Return Series if single-column input
    if result.shape[1] == 1 and isinstance(returns, pd.Series):
        return result.iloc[:, 0]
    return result


@_checks_dates
def rolling_tracking_error(returns: Union[pd.Series, pd.DataFrame], benchmark: pd.Series,
    window: int, periods_per_year: int = None, method: str = "arithmetic") -> Union[pd.Series, pd.DataFrame]:
    """Rolling annualized tracking error (std of active returns).

    Args:
        returns: Periodic returns in decimal form (Series or DataFrame).
        benchmark: Periodic returns for the benchmark in decimal form.
        window: Rolling window size in periods.
        periods_per_year: Annualization factor. If None, inferred from the index.
        method: 'arithmetic' — rolling std of arithmetic excess returns, annualized by sqrt rule.
                'geometric' — rolling std of per-period geometric excess returns, annualized by sqrt rule.

    Returns:
        pd.Series or pd.DataFrame of rolling annualized tracking error.
    """
    # Standardize input
    if isinstance(returns, pd.Series):
        strategy_name = returns.name or "Strategy"
        strat_df = returns.to_frame(name=strategy_name)
    else:
        strat_df = returns.copy()

    strat_df, bench = strat_df.align(benchmark, join="inner", axis=0)

    if periods_per_year is None:
        periods_per_year = _infer_periods_per_year(strat_df.index)

    if method == "arithmetic":
        excess = strat_df.sub(bench, axis=0)
        result = excess.rolling(window=window).std(ddof=1) * np.sqrt(periods_per_year)
    elif method == "geometric":
        # Per-period geometric excess return: (1+r_strat)/(1+r_bench) - 1
        geo_excess = (1 + strat_df).div(1 + bench, axis=0) - 1
        result = geo_excess.rolling(window=window).std(ddof=1) * np.sqrt(periods_per_year)
    else:
        raise ValueError(f"method must be 'arithmetic' or 'geometric', got '{method}'")

    result = result.dropna(how="all")

    if result.shape[1] == 1 and isinstance(returns, pd.Series):
        return result.iloc[:, 0]
    return result


@_checks_dates
def rolling_information_ratio(returns: Union[pd.Series, pd.DataFrame], benchmark: pd.Series,
    window: int, periods_per_year: int = None) -> Union[pd.Series, pd.DataFrame]:
    """Compute rolling annualized information ratio for one or more strategies.

    The information ratio is defined as the annualized mean excess return
    divided by the annualized tracking error over a rolling window.

    Args:
        returns: Periodic returns in decimal form. Series name or
            DataFrame column names are used as output labels.
        benchmark: Periodic returns for the benchmark in decimal form.
        window: Rolling window size in periods.
        periods_per_year: Annualization factor. If None, inferred from
            the index frequency (252 daily, 52 weekly, 12 monthly,
            4 quarterly).

    Returns:
        pd.Series (Series input) or pd.DataFrame (one column per strategy)
        of rolling information ratios. NaN for a window over which the
        excess return never varies.
    """
    rol_ar = rolling_active_return(returns, benchmark,
        window, periods_per_year, method="arithmetic")
    rol_te = rolling_tracking_error(returns, benchmark,
        window, periods_per_year, method="arithmetic")

    # Ensure DataFrame for consistent division
    was_series = isinstance(rol_ar, pd.Series)
    if was_series:
        rol_ar = rol_ar.to_frame()
        rol_te = rol_te.to_frame()

    # A window of constant excess return has no tracking error. The rolling
    # deviation leaves a rounding residue there, so look at the range instead.
    strat_df, bench = _as_frame(returns)[0].align(benchmark, join="inner", axis=0)
    excess = strat_df.sub(bench, axis=0).rolling(window)
    varies = (excess.max() - excess.min()) > 1e-12
    rolling_ir = (rol_ar / rol_te).where(varies).replace([np.inf, -np.inf], np.nan)

    return _finish(rolling_ir, was_series)


@_checks_dates
def rolling_hit_rate(returns: Union[pd.Series, pd.DataFrame], benchmark: pd.Series,
                            window: int) -> Union[pd.Series, pd.DataFrame]:
    """Rolling Hit Rate / Batting Average (proportion of periods with positive excess returns).

    The window stays on the original calendar. A missing period is left out
    of the proportion rather than counted as a miss.

    Args:
        returns: Periodic returns in decimal form (Series or DataFrame).
        benchmark: Periodic returns for the benchmark in decimal form.
        window: Rolling window size in periods.

    Returns:
        pd.Series or pd.DataFrame of rolling batting averages.
    """
    if isinstance(returns, pd.Series):
        strategy_name = returns.name or "Strategy"
        strat_df = returns.to_frame(name=strategy_name)
    else:
        strat_df = returns.copy()

    strat_df, bench = strat_df.align(benchmark, join="inner", axis=0)

    # Keep the original calendar. A missing excess return is not a miss, and
    # dropping it first would pull the next return into this window.
    excess = strat_df.sub(bench, axis=0)
    hits = (excess > 0).astype(float).mask(excess.isna())

    # Rolling mean of a binary mask yields the proportion of 1s (the hit rate).
    # A window needs ``window`` finite observations.
    result = hits.rolling(window=window, min_periods=window).mean().dropna(how="all")

    if result.shape[1] == 1 and isinstance(returns, pd.Series):
        return result.iloc[:, 0]
    return result


# ------------------------------------------------------------ Omega and capture

def _as_frame(returns: Union[pd.Series, pd.DataFrame]) -> tuple:
    """A DataFrame view of ``returns`` and whether the input was a Series."""
    if isinstance(returns, pd.Series):
        return returns.to_frame(name=returns.name or "Strategy"), True
    return returns, False


def _finish(result: pd.DataFrame, was_series: bool) -> Union[pd.Series, pd.DataFrame]:
    """Drop rows with no value in any column; a Series in gives a Series out."""
    result = result.dropna(how="all")
    return result.iloc[:, 0] if was_series else result


def _full_sum(values: Union[pd.Series, pd.DataFrame], window: int):
    """Rolling sum that is NaN unless all ``window`` rows are present."""
    return values.rolling(window, min_periods=window).sum()


@_checks_dates
def rolling_omega_ratio(returns: Union[pd.Series, pd.DataFrame],
    mar: Union[float, pd.Series] = 0.0, window: int = 36) -> Union[pd.Series, pd.DataFrame]:
    """Rolling Omega Ratio over a trailing window.

    Each full window gives the same value as `omega_ratio` on that window:
    the sum of excess gains over ``mar`` divided by the sum of excess losses.
    MAR (Minimum Acceptable Return) may be a scalar per-period threshold
    (default 0.0) or a pd.Series benchmark for a relative Omega.

    Args:
        returns: Periodic returns in decimal form (Series or DataFrame).
        mar: Scalar threshold or pd.Series benchmark.
        window: Rolling window size in periods.

    Returns:
        pd.Series or pd.DataFrame of rolling Omega ratios. NaN for a window
        with a missing return (or MAR) or with no losses.
    """
    frame, was_series = _as_frame(returns)
    if isinstance(mar, pd.Series):
        frame, mar = frame.align(mar, join="inner", axis=0)
        excess = frame.sub(mar, axis=0)
    else:
        excess = frame - mar

    full = _full_sum(excess.notna().astype(float), window) == window
    gains = _full_sum(excess.clip(lower=0).fillna(0.0), window)
    losses = _full_sum((-excess).clip(lower=0).fillna(0.0), window)
    # Count the gains and losses so a window without any is exactly 0 or NaN,
    # not a rounding residue left by values that rolled out of the window.
    gains = gains.where(_full_sum((excess > 0).astype(float), window) > 0, 0.0)
    losses = losses.where(_full_sum((excess < 0).astype(float), window) > 0)

    return _finish((gains / losses).where(full), was_series)


def _rolling_geometric_capture(frame: pd.DataFrame, bench: pd.Series, window: int,
    direction: str) -> pd.DataFrame:
    """Rolling `up_capture` / `down_capture` for each column, on aligned data.

    Within each full window: the geometric mean return of the strategy over
    the benchmark's up (or down) rows, divided by the benchmark's over the
    same rows. A window with no such rows, or with a return at or below
    -100% among them, is NaN -- as in the static functions.
    """
    regime = (bench > 0) if direction == "up" else (bench < 0)
    out = {}
    for col in frame.columns:
        strat = frame[col]
        paired = strat.notna() & bench.notna()
        full = _full_sum(paired.astype(float), window) == window
        in_regime = paired & regime
        wiped = in_regime & ((strat <= -1) | (bench <= -1))
        usable = in_regime & ~wiped

        n = _full_sum(in_regime.astype(float), window)
        n_wiped = _full_sum(wiped.astype(float), window)
        log_strat = np.log1p(strat.where(usable, 0.0))
        log_bench = np.log1p(bench.where(usable, 0.0))
        geo_strat = np.exp(_full_sum(log_strat, window) / n) - 1
        geo_bench = np.exp(_full_sum(log_bench, window) / n) - 1

        ratio = geo_strat / geo_bench.where(geo_bench != 0)
        out[col] = ratio.where(full & (n > 0) & (n_wiped == 0))
    return pd.DataFrame(out, index=frame.index)


def _rolling_capture(returns, benchmark, window, directions):
    frame, was_series = _as_frame(returns)
    frame, bench = frame.align(benchmark, join="inner", axis=0)
    parts = [_rolling_geometric_capture(frame, bench, window, d) for d in directions]
    result = parts[0] if len(parts) == 1 else parts[0] - parts[1]
    return _finish(result, was_series)


@_checks_dates
def rolling_up_capture(returns: Union[pd.Series, pd.DataFrame], benchmark: pd.Series,
    window: int) -> Union[pd.Series, pd.DataFrame]:
    """Rolling Up Capture Ratio using the Geometric Mean method.

    Within each rolling window, only periods where the benchmark return is
    positive are considered. The ratio is the geometric-mean strategy return
    over those up-market periods divided by the geometric-mean benchmark return
    over the same periods -- `up_capture` applied to the window.

    Args:
        returns: Periodic returns in decimal form (Series or DataFrame).
        benchmark: Periodic returns for the benchmark in decimal form.
        window: Rolling window size in periods.

    Returns:
        pd.Series or pd.DataFrame of rolling up capture ratios. NaN where a
        window has a missing return, no up-market periods, or a benchmark
        geo-mean of zero.
    """
    return _rolling_capture(returns, benchmark, window, ("up",))


@_checks_dates
def rolling_down_capture(returns: Union[pd.Series, pd.DataFrame], benchmark: pd.Series,
    window: int) -> Union[pd.Series, pd.DataFrame]:
    """Rolling Down Capture Ratio using the Geometric Mean method.

    Within each rolling window, only periods where the benchmark return is
    negative are considered. The ratio is the geometric-mean strategy return
    over those down-market periods divided by the geometric-mean benchmark
    return over the same periods -- `down_capture` applied to the window.

    Args:
        returns: Periodic returns in decimal form (Series or DataFrame).
        benchmark: Periodic returns for the benchmark in decimal form.
        window: Rolling window size in periods.

    Returns:
        pd.Series or pd.DataFrame of rolling down capture ratios. NaN where a
        window has a missing return, no down-market periods, or a benchmark
        geo-mean of zero.
    """
    return _rolling_capture(returns, benchmark, window, ("down",))


@_checks_dates
def rolling_capture_spread(returns: Union[pd.Series, pd.DataFrame], benchmark: pd.Series,
    window: int) -> Union[pd.Series, pd.DataFrame]:
    """Rolling Capture Spread: rolling Up Capture − rolling Down Capture.

    A positive spread indicates asymmetric upside participation over the
    window (captures more of rallies than drawdowns); a negative spread
    indicates the reverse. NaN propagates from either side.

    Args:
        returns: Periodic returns in decimal form (Series or DataFrame).
        benchmark: Periodic returns for the benchmark in decimal form.
        window: Rolling window size in periods.

    Returns:
        pd.Series or pd.DataFrame of rolling capture spreads.
    """
    return _rolling_capture(returns, benchmark, window, ("up", "down"))


__all__ = [
    "rolling_volatility", "rolling_annualized_return", "rolling_beta",
    "rolling_active_return", "rolling_tracking_error", "rolling_information_ratio",
    "rolling_hit_rate", "rolling_omega_ratio",
    "rolling_up_capture", "rolling_down_capture", "rolling_capture_spread",
]
