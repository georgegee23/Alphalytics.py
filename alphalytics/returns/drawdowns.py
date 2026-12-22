"""Drawdowns: the underwater path, episodes, and drawdown-based risk."""

from typing import Union

import numpy as np
import pandas as pd

from alphalytics.utils import _checks_dates, _infer_periods_per_year


def _series_drawdowns(returns: pd.Series) -> pd.Series:
    """Drawdown path for one series, anchored at starting wealth of 1.

    A gap in this series is skipped in its own wealth path and comes back
    as NaN. It does not affect any other series.
    """
    out = pd.Series(np.nan, index=returns.index, dtype=float, name=returns.name)
    clean = returns.dropna()
    if clean.empty:
        return out

    wealth = (1 + clean).cumprod()
    peaks = np.maximum(wealth.cummax().to_numpy(), 1.0)
    drawdowns = pd.Series(wealth.to_numpy() / peaks - 1.0, index=clean.index)
    # A new high is exactly zero. Tiny positives are floating-point noise.
    drawdowns = drawdowns.mask(drawdowns > 0, 0.0)
    out.loc[drawdowns.index] = drawdowns
    return out


@_checks_dates
def to_drawdowns(returns: Union[pd.Series, pd.DataFrame]) -> Union[pd.Series, pd.DataFrame]:
    """
    Calculates the historical drawdowns from a series of financial returns.

    Wealth starts at 1 before the first return, so a loss in the opening
    period is a drawdown from invested capital. Each column is computed
    on its own: a missing return in one column does not remove that date
    from the others.

    Args:
        returns: A pandas Series (single asset) or DataFrame (multiple assets) of returns.
                 (e.g., 0.05 for 5%, -0.02 for -2%).

    Returns:
        A pandas Series or DataFrame of drawdowns (expressed as negative decimals).
    """
    if isinstance(returns, pd.Series):
        return _series_drawdowns(returns)
    if isinstance(returns, pd.DataFrame):
        return pd.DataFrame({col: _series_drawdowns(returns[col]) for col in returns.columns})
    raise TypeError("Input must be a pandas Series or DataFrame.")


def _index_pos(index: pd.Index, label) -> int:
    loc = index.get_loc(label)
    if isinstance(loc, slice):
        return int(loc.start)
    if isinstance(loc, np.ndarray):
        return int(np.flatnonzero(loc)[0])
    return int(loc)


def _episode_bounds(drawdowns: pd.Series) -> list:
    """Underwater episodes on an anchored drawdown path.

    ``inception`` is True when the episode begins before the first return,
    so there is no in-sample date with drawdown zero ahead of it. The
    peak date is then the first underwater timestamp, and that period's
    return belongs to the episode.

    Missing observations are dropped before the runs are formed. A gap
    inside a decline is not a recovery and does not start a second episode.
    """
    observed = drawdowns.dropna()
    under = observed.lt(0)
    if not bool(under.any()):
        return []

    run_id = under.ne(under.shift(fill_value=False)).cumsum()
    episodes = []
    for _, group in observed[under].groupby(run_id[under]):
        start = group.index[0]
        end = group.index[-1]
        start_pos = _index_pos(observed.index, start)
        prior = observed.iloc[:start_pos].eq(0)
        if bool(prior.any()):
            peak_date = prior[prior].index[-1]
            inception = False
        else:
            peak_date = start
            inception = True

        end_pos = _index_pos(observed.index, end)
        after = observed.iloc[end_pos + 1:]
        recovered = after[after.eq(0)]
        if len(recovered):
            recovery_date = recovered.index[0]
            status = "Recovered"
        else:
            recovery_date = pd.NaT
            status = "Ongoing"

        episodes.append({
            "peak_date": peak_date,
            "trough_date": group.idxmin(),
            "depth": float(group.min()),
            "inception": inception,
            "recovery_date": recovery_date,
            "status": status,
        })
    return episodes


def _window_returns(returns: pd.Series, peak_date, end_date, inception: bool) -> pd.Series:
    """Returns that belong to an episode, through ``end_date`` inclusive.

    When the peak is an in-sample high, the return on the peak date is
    excluded. When the peak is starting capital, the first return is included.
    """
    if len(returns.dropna()) == 0:
        return returns.dropna()
    if pd.isna(end_date):
        end_date = returns.dropna().index[-1]
    if inception:
        window = returns.loc[:end_date]
    else:
        window = returns.loc[(returns.index > peak_date) & (returns.index <= end_date)]
    return window.dropna()


@_checks_dates
def max_drawdown(returns: Union[pd.Series, pd.DataFrame]) -> Union[float, pd.Series]:
    """Maximum drawdown from a series of returns."""
    return to_drawdowns(returns).min()


@_checks_dates
def top_drawdowns(returns: pd.Series, n: int = 5, periods_per_year: int = None) -> pd.DataFrame:
    """
    Identifies the top N worst drawdowns for a single asset, including dates, duration,
    and the annualized volatility experienced during the drawdown.

    Args:
        returns: A single pandas Series of returns.
        n: The number of top drawdowns to return.
        periods_per_year: Used to annualize the volatility. Inferred from the
            index when omitted.

    Returns:
        A pandas DataFrame detailing the worst drawdown periods.
    """
    if not isinstance(returns, pd.Series):
        raise TypeError("Please pass a single pandas Series (e.g., returns['SPY']).")

    if periods_per_year is None:
        periods_per_year = _infer_periods_per_year(returns.index)

    drawdowns = to_drawdowns(returns)
    episodes = _episode_bounds(drawdowns)
    if not episodes:
        return pd.DataFrame()

    last_valid = drawdowns.dropna().index[-1]
    results = []
    for episode in episodes:
        peak_date = episode["peak_date"]
        trough_date = episode["trough_date"]
        recovery_date = episode["recovery_date"]
        duration_end = recovery_date if pd.notna(recovery_date) else last_valid
        duration = len(_window_returns(returns, peak_date, duration_end, episode["inception"]))
        vol_returns = _window_returns(returns, peak_date, trough_date, episode["inception"])
        if len(vol_returns) < 2:
            period_volatility = np.nan
        else:
            period_volatility = vol_returns.std(ddof=1) * np.sqrt(periods_per_year)

        results.append({
            "Peak": peak_date.strftime('%Y-%m-%d'),
            "Trough": trough_date.strftime('%Y-%m-%d'),
            "Recovery": recovery_date.strftime('%Y-%m-%d') if pd.notna(recovery_date) else "N/A",
            "Depth": episode["depth"],
            "Duration": duration,
            "Volatility (Ann)": period_volatility,
            "Status": episode["status"],
        })

    df = pd.DataFrame(results)
    df = df.sort_values(by="Depth", ascending=True).head(n)
    df.reset_index(drop=True, inplace=True)
    return df


@_checks_dates
def compare_drawdowns(returns: Union[pd.Series, pd.DataFrame], benchmark: pd.Series, 
    n: int = 5, periods_per_year: int = None) -> dict:
    """
    Compares strategy behaviour during the benchmark's worst drawdown periods.

    Args:
        returns: A pandas Series (single) or DataFrame (multiple) of strategy returns.
        benchmark:  A pandas Series of benchmark returns.
        n:          Number of top benchmark drawdowns to analyse.
        periods_per_year: Annualisation factor (inferred from index if None).

    Returns:
        dict: Keyed by benchmark peak date string (e.g. '2020-02-19').
              Each value is a DataFrame with strategies as rows and columns:
                - Peak / Trough:     Benchmark period boundary dates.
                - Depth:             Worst drawdown experienced during the window.
                - Volatility (Ann):  Annualised std of returns during the window.
                - Time to Trough:    Periods from the peak until the strategy's own
                                     wealth low inside the benchmark's peak-to-trough
                                     window (need not align with the benchmark trough).
                - Time to Recovery:  Periods from the peak until the strategy's
                                     wealth returns to its pre-episode peak, after
                                     first falling below it inside the benchmark's
                                     peak-to-trough window. The recovery may come
                                     after the benchmark trough. ``0`` if the
                                     strategy never trades below that peak inside
                                     the window. NaN if it went below and has not
                                     recovered by the end of the sample.
                - Periods Underwater: Count of periods from the peak through the
                                     benchmark trough where strategy wealth is
                                     below the pre-episode peak.

              The window covers only dates from the benchmark episode: when the
              episode starts at the benchmark's first return, strategy returns
              before that date are ignored. A strategy with no returns inside
              the window is NaN in every numeric column.
    """
    if not isinstance(benchmark, pd.Series):
        raise TypeError("benchmark must be a pd.Series.")

    if isinstance(returns, pd.Series):
        returns = returns.to_frame()

    if periods_per_year is None:
        periods_per_year = _infer_periods_per_year(benchmark.index)

    episodes = _episode_bounds(to_drawdowns(benchmark))
    if not episodes:
        return {}

    episodes = sorted(episodes, key=lambda episode: episode["depth"])[:n]

    result = {}
    for episode in episodes:
        peak_date = episode["peak_date"]
        trough_date = episode["trough_date"]
        inception = episode["inception"]

        rows = {}
        for col in returns.columns:
            strat = returns[col]
            post = strat.dropna()
            if inception:
                # The benchmark's first return opens the episode. Anything the
                # strategy earned before the benchmark began is not part of it.
                post = post[post.index >= peak_date]
            else:
                post = post[post.index > peak_date]
            episode_returns = post.loc[:trough_date] if len(post) else post

            if len(episode_returns) == 0:
                strat_depth = np.nan
                vol = np.nan
            else:
                strat_depth = float(to_drawdowns(episode_returns).min())
                if len(episode_returns) > 1:
                    vol = float(episode_returns.std(ddof=1) * np.sqrt(periods_per_year))
                else:
                    vol = np.nan

            # A strategy with no returns inside the window has nothing to report.
            time_to_trough = np.nan
            time_to_recovery = np.nan
            periods_underwater = np.nan

            if len(episode_returns) > 0:
                wealth = (1 + post).cumprod()
                wealth_episode = wealth.loc[:trough_date]
                strat_trough_date = wealth_episode.idxmin()
                time_to_trough = _index_pos(wealth.index, strat_trough_date) + 1
                underwater = wealth_episode < 1.0
                periods_underwater = int(underwater.sum())

                # Only a dip inside the benchmark's peak-to-trough window needs
                # recovering. A later, unrelated drawdown is not this episode's.
                # The recovery itself may come after the benchmark trough.
                if not bool(underwater.any()):
                    time_to_recovery = 0.0
                else:
                    breach = underwater[underwater].index[0]
                    recovered = wealth.loc[breach:]
                    recovered = recovered[recovered >= 1.0]
                    if len(recovered) > 0:
                        time_to_recovery = _index_pos(wealth.index, recovered.index[0]) + 1

            rows[col] = {
                "Peak": peak_date.strftime('%Y-%m-%d'),
                "Trough": trough_date.strftime('%Y-%m-%d'),
                "Depth": strat_depth,
                "Volatility (Ann)": vol,
                "Time to Trough": time_to_trough,
                "Time to Recovery": time_to_recovery,
                "Periods Underwater": periods_underwater,
            }

        key = peak_date.strftime('%Y-%m-%d')
        result[key] = pd.DataFrame(rows).T

    return result


def _pivot_comparison(comparison: dict, field: str, columns: pd.Index) -> pd.DataFrame:
    """
    Reshapes a `compare_drawdowns` result into a flat table for one field.

    Args:
        comparison: The dict returned by `compare_drawdowns`.
        field:      Column of each sub-frame to extract (e.g. "Depth").
        columns:    Strategy names, used to fix the column order and to give
                    the table its shape when `comparison` is empty.

    Returns:
        A DataFrame with index "Date Range" ("peak to trough"), strategy
        tickers as columns, and float values.
    """
    rows = {}
    for peak_str, sub_df in comparison.items():
        # Empty when `returns` has no columns — nothing to pull out.
        if sub_df.empty:
            continue
        trough_str = sub_df["Trough"].iloc[0]
        rows[f"{peak_str} to {trough_str}"] = sub_df[field]

    # `compare_drawdowns` builds its sub-frames from dicts mixing date strings
    # with numbers, so the extracted column is object dtype — cast it back or
    # .round()/.mean()/.style break downstream.
    # Keys are ISO dates, so a lexicographic sort_index() is chronological.
    table = pd.DataFrame(rows, index=columns).T.sort_index().astype(float)
    table.index.name = "Date Range"
    table.columns.name = "Ticker"
    return table


@_checks_dates
def drawdowns_table(returns: Union[pd.Series, pd.DataFrame], benchmark: pd.Series,
    n: int = 5) -> pd.DataFrame:
    """
    Flat table of strategy drawdown depths during the benchmark's worst N drawdowns.

    Compact reshape of `compare_drawdowns` — one row per benchmark drawdown
    window (peak-to-trough), one column per strategy, values are the
    strategy's worst drawdown depth observed inside that window.

    Args:
        returns: A pandas Series (single) or DataFrame (multiple) of strategy returns.
        benchmark:  A pandas Series of benchmark returns.
        n:          Number of top benchmark drawdowns to include.

    Returns:
        A DataFrame with index "Date Range" formatted ``"YYYY-MM-DD to YYYY-MM-DD"``
        (peak to trough), strategy tickers as columns, and depth (negative
        decimal, e.g. ``-0.36`` = 36% drawdown) as float values. Sorted
        chronologically by peak date. If the benchmark never went underwater,
        a row-less DataFrame with the same columns and axis names.
    """
    comparison = compare_drawdowns(returns, benchmark, n=n)

    columns = (returns.to_frame() if isinstance(returns, pd.Series) else returns).columns
    return _pivot_comparison(comparison, "Depth", columns)


@_checks_dates
def time_to_recovery_table(returns: Union[pd.Series, pd.DataFrame], benchmark: pd.Series,
    n: int = 5) -> pd.DataFrame:
    """
    Flat table of strategy time-to-recovery during the benchmark's worst N drawdowns.

    Compact reshape of `compare_drawdowns` — one row per benchmark drawdown
    window (peak-to-trough), one column per strategy, values are the number
    of periods the strategy took to return to its pre-episode peak (its
    wealth level at the benchmark peak date). The recovery may extend
    beyond the benchmark's trough date.

    Args:
        returns: A pandas Series (single) or DataFrame (multiple) of strategy returns.
        benchmark:  A pandas Series of benchmark returns.
        n:          Number of top benchmark drawdowns to include.

    Returns:
        A DataFrame with index "Date Range" formatted ``"YYYY-MM-DD to YYYY-MM-DD"``
        (peak to trough), strategy tickers as columns, and time to recovery
        (in periods) as float values. ``0`` means the strategy never went below
        its pre-episode peak inside the benchmark's peak-to-trough window;
        ``NaN`` means it went underwater and has not yet recovered, or has no
        returns inside the window. Sorted chronologically by peak date. If the benchmark
        never went underwater, a row-less DataFrame with the same columns and
        axis names.
    """
    comparison = compare_drawdowns(returns, benchmark, n=n)

    columns = (returns.to_frame() if isinstance(returns, pd.Series) else returns).columns
    return _pivot_comparison(comparison, "Time to Recovery", columns)


@_checks_dates
def average_drawdown(returns: Union[pd.Series, pd.DataFrame]) -> Union[float, pd.Series]:
    """
    Calculates the average drawdown (the mean of all underwater periods).
    
    Args:
        returns: A pandas Series (single asset) or DataFrame (multiple assets) of returns.
        
    Returns:
        A float (if input is a Series) or a pandas Series (if input is a DataFrame).
        Returns 0.0 if the asset was never underwater, NaN if it has no returns.
    """
    if not isinstance(returns, (pd.Series, pd.DataFrame)):
        raise TypeError("Input must be a pandas Series or DataFrame.")
    
    # 1. Generate the continuous drawdown timeseries
    drawdowns = to_drawdowns(returns)
    
    # 2. Mask the all-time highs
    # By filtering for < 0, all the 0 values become NaN. 
    # This is crucial because pandas .mean() automatically ignores NaNs.
    underwater_only = drawdowns[drawdowns < 0]
    
    # 3. Calculate the mean of the underwater periods
    avg_drawdown = underwater_only.mean()
    
    # 4. An asset that never went underwater averages 0; one without returns has no average
    has_returns = drawdowns.notna().any()
    if isinstance(avg_drawdown, pd.Series):
        return avg_drawdown.fillna(0.0).where(has_returns)
    if not has_returns:
        return np.nan
    return float(avg_drawdown) if pd.notna(avg_drawdown) else 0.0


@_checks_dates
def average_drawdown_duration(returns: Union[pd.Series, pd.DataFrame]) -> Union[float, pd.Series]:
    """
    Average drawdown duration in periods across all underwater episodes.

    For each drawdown episode (peak to recovery), counts the number of periods
    spent underwater. Returns the mean across all episodes.

    Args:
        returns: A pandas Series (single asset) or DataFrame (multiple assets) of returns.

    Returns:
        A float (if input is a Series) or a pandas Series (if input is a DataFrame).
        Returns 0.0 if the asset was never underwater, NaN if it has no returns.
    """
    if not isinstance(returns, (pd.Series, pd.DataFrame)):
        raise TypeError("Input must be a pandas Series or DataFrame.")

    if isinstance(returns, pd.DataFrame):
        return pd.Series(
            {col: average_drawdown_duration(returns[col]) for col in returns.columns}
        )

    dd = to_drawdowns(returns)
    if dd.isna().all():
        return np.nan
    is_zero = dd == 0
    period_id = is_zero.cumsum()
    underwater = dd[dd < 0]

    if underwater.empty:
        return 0.0

    durations = underwater.groupby(period_id[underwater.index]).size()

    return durations.mean()


@_checks_dates
def ulcer_index(returns: Union[pd.Series, pd.DataFrame]) -> Union[float, pd.Series]:
    """
    Ulcer Index — root-mean-square drawdown (Peter Martin).

        UI = sqrt( mean(D_t^2) )

    Where D_t is the drawdown from the running peak at time t. Unlike
    `max_drawdown`, the Ulcer Index penalises both depth *and* duration of
    drawdowns: long, shallow underwater stretches accumulate as much as
    short, deep ones. Peak periods (D_t = 0) are included in the mean.

    Output is on the same decimal scale as `to_drawdowns` (e.g. 0.08 = 8%).

    Args:
        returns: A pandas Series or DataFrame of periodic returns.

    Returns:
        A float (Series input) or pd.Series (DataFrame input).
    """
    drawdowns = to_drawdowns(returns)
    return np.sqrt((drawdowns ** 2).mean())


__all__ = [
    "to_drawdowns", "max_drawdown", "top_drawdowns", "compare_drawdowns",
    "drawdowns_table", "time_to_recovery_table",
    "average_drawdown", "average_drawdown_duration", "ulcer_index",
]
