"""Returns over periods.

Trailing, year-to-date, calendar-year and annualized returns, cumulative
growth, and average gain and loss.
"""

import warnings
from typing import Literal, Optional, Union

import numpy as np
import pandas as pd

from alphalytics.utils import _checks_dates, _infer_periods_per_year
from ._annualize import (
    DateLike, InsufficientHistoryError, _DAYS_PER_YEAR,
    _as_base_date, _calendar_window_start, _check_annualize, _require_calendar_index,
)


def _covers_window(returns: pd.DataFrame, start: int, end: int = -1) -> pd.Series:
    """Columns whose track record spans rows ``start`` through ``end``.

    ``end`` defaults to the last row. A column covers the window when it has
    an observation on or before the window's first row and an observation on
    its last row. A strategy that launched inside the window, or stopped
    reporting before it ended, does not cover it: compounding its shorter
    history would understate a multi-year return once annualized over the
    full window. A gap strictly inside the window is still skipped.
    """
    started = returns.iloc[: start + 1].notna().any()
    current = returns.iloc[end].notna()
    return started & current


def _calendar_trailing_return(returns: pd.DataFrame, months: int) -> pd.Series:
    """Compounded return over the trailing ``months`` calendar months, per column.

    NaN for every column when the data do not form the window (see
    `_calendar_window_start`), and for a column whose track record does
    not span it (see `_covers_window`).
    """
    _require_calendar_index(returns.index)
    start = _calendar_window_start(returns.index, months)
    if start is None:
        return pd.Series(np.nan, index=returns.columns, dtype=float)
    ret = (returns.iloc[start:] + 1).prod() - 1
    return ret.where(_covers_window(returns, start), np.nan)


@_checks_dates
def trailing_return(returns: pd.DataFrame, periods: int) -> pd.Series:
    """
    Calculates the cumulative trailing return over the last ``periods`` rows.

    A window shorter than one period is undefined (``iloc[-0:]`` would
    otherwise compound the whole history) and returns NaN. A column whose
    track record does not span the window is NaN (see `_covers_window`).
    For a window of calendar months, see `performance_table` with
    ``annualize="calendar"``.
    """
    if periods < 1 or len(returns) < periods:
        return pd.Series(np.nan, index=returns.columns, dtype=float, name=f"{periods} Period")

    window = returns.iloc[-periods:]
    ret = (window + 1).prod() - 1
    ret = ret.where(_covers_window(returns, len(returns) - periods), np.nan)
    ret.name = f"{periods} Period"
    return ret


@_checks_dates
def ytd_return(returns: pd.DataFrame, periods_per_year: int | float | None = None) -> pd.Series:
    """
    Calculates YTD return using the calendar year of the last available date.
    Assumes returns has a sorted DatetimeIndex.

    A column with no observation on or before the first date of that year
    (it launched during the year) or on the last date is NaN. Every column
    is NaN when the data themselves begin part-way through the year, as in
    `calendar_returns`.

    ``periods_per_year`` is used only to recognize the first period of the
    year. It is inferred from the index when omitted; when the dates have no
    recognized frequency, the data must begin in January.
    """
    if returns.empty:
        return pd.Series(0.0, index=returns.columns)

    # Identify the current year based on the very last data point
    current_year = returns.index[-1].year

    # Slice only the returns belonging to that year
    in_year = returns.index.year == current_year
    ytd_data = returns[in_year]
    start = int(np.argmax(in_year))

    # Calculate geometric return for that slice
    ytd_rets = (ytd_data + 1).prod() - 1
    covered = _covers_window(returns, start)
    if start == 0:
        if periods_per_year is None:
            try:
                periods_per_year = _infer_periods_per_year(returns.index)
            except ValueError:
                periods_per_year = 12
        covered &= _starts_year(returns.index[0], periods_per_year)
    ytd_rets = ytd_rets.where(covered, np.nan)
    ytd_rets.name = "YTD"
    return ytd_rets


# Weekends and holidays move the first and last trading days of a year by up
# to three days, so sub-monthly data gets that much slack at the year's edges.
_EDGE_SLACK_DAYS = 3


def _starts_year(date: pd.Timestamp, periods_per_year: int | float) -> bool:
    """Whether ``date`` falls in the first period of its calendar year."""
    if periods_per_year <= 12:
        return date.month <= 12 // periods_per_year
    return date.dayofyear <= 365.25 / periods_per_year + _EDGE_SLACK_DAYS


def _ends_year(date: pd.Timestamp, periods_per_year: int) -> bool:
    """Whether ``date`` falls in the last period of its calendar year."""
    if periods_per_year <= 12:
        return date.month > 12 - 12 // periods_per_year
    days_left = (date.replace(month=12, day=31).normalize() - date.normalize()).days
    return days_left <= 365.25 / periods_per_year + _EDGE_SLACK_DAYS


@_checks_dates
def calendar_returns(returns: Union[pd.Series, pd.DataFrame], periods_per_year: int = None,
                     ytd_label: Optional[str] = None) -> Union[pd.Series, pd.DataFrame]:
    """
    Compounded return for each calendar year.

    A year is reported only when the data begin by its first period, so a
    first year that starts part-way through is left out, even when it is
    also the final year. The final year is reported year-to-date when the
    data end before its last period; that value equals `ytd_return`.

    Each column follows the same coverage rule as the trailing returns (see
    `_covers_window`): it needs an observation on or before the year's first
    row and on its last row, or that year is NaN for it -- it launched during
    the year, or stopped reporting before the year ended. A gap strictly
    inside a year is skipped.

    Args:
        returns: Periodic returns (Series or DataFrame) with a sorted DatetimeIndex.
        periods_per_year: Used only to recognize the first and last period of
            a year. Inferred from the index when omitted.
        ytd_label: If given, an incomplete final year is labelled with this
            string (e.g. "YTD") instead of its year number.

    Returns:
        Series (Series input) or DataFrame (DataFrame input) indexed by
        calendar year, oldest first. The index is named "Year".
    """
    frame = returns.to_frame() if isinstance(returns, pd.Series) else returns

    rows = {}
    if not frame.empty:
        if periods_per_year is None:
            periods_per_year = _infer_periods_per_year(frame.index)
        years = frame.index.year
        for year in pd.unique(years):
            pos = np.flatnonzero(years == year)
            start, end = int(pos[0]), int(pos[-1])
            if start == 0 and not _starts_year(frame.index[0], periods_per_year):
                continue  # the data begin part-way through this year
            ret = (frame.iloc[start:end + 1] + 1).prod() - 1
            rows[year] = ret.where(_covers_window(frame, start, end), np.nan)

    out = pd.DataFrame(list(rows.values()), index=list(rows.keys()),
                       columns=frame.columns, dtype=float)
    if (ytd_label is not None and len(out)
            and out.index[-1] == frame.index[-1].year
            and not _ends_year(frame.index[-1], periods_per_year)):
        out.index = list(out.index[:-1]) + [ytd_label]
    out.index.name = "Year"

    if isinstance(returns, pd.Series):
        return out.iloc[:, 0].rename(returns.name)
    return out


@_checks_dates
def annualized_return(returns: pd.DataFrame, years: int = 3, periods_per_year: int | float | None = None,
    annualize: Literal["periods", "calendar"] = "periods") -> pd.Series:
    """
    Calculates the annualized trailing return over a specific number of years.

        R_ann = (1 + R_window) ** (1 / years) - 1

    The two methods choose the window differently:

    - ``"periods"`` (default): the last ``years * periods_per_year`` rows,
      to the nearest row. ``periods_per_year`` is inferred from the index
      when omitted.
    - ``"calendar"``: the rows dated within ``years`` calendar years of the
      last date -- the exact span a trailing return "as of" that date
      covers, however many sessions it held. The data must reach back to
      the window's start: the base date before its first return has to be
      in the index (see `_calendar_window_start`). ``periods_per_year`` is
      ignored. For month-end or coarser data with no missing rows, both
      methods select the same rows.

    A column whose track record does not span the window is NaN (see
    `_covers_window`).
    """
    if years < 1:
        raise ValueError(f"years must be >= 1 to annualize, got {years}")
    _check_annualize(annualize)

    if annualize == "calendar":
        n_ret = _calendar_trailing_return(returns, 12 * years)
        ann_ret = (n_ret + 1) ** (1 / years) - 1
        ann_ret.name = f"{years} Year"
        return ann_ret

    if periods_per_year is None:
        periods_per_year = _infer_periods_per_year(returns.index)

    n = round(years * periods_per_year)

    # Safety check: If history is shorter than requested periods, return NaN.
    # Keep the label so a table built from these columns stays readable.
    if len(returns) < n:
        return pd.Series(np.nan, index=returns.columns, dtype=float, name=f"{years} Year")

    # 1. Calculate cumulative return over the sliced last 'n' periods.
    window = returns.iloc[-n:]
    n_ret = (window + 1).prod() - 1
    n_ret = n_ret.where(_covers_window(returns, len(returns) - n), np.nan)

    # 2. Annualize the cumulative return
    ann_ret = (n_ret + 1) ** (1 / years) - 1
    ann_ret.name = f"{years} Year"

    return ann_ret


@_checks_dates
def annualized_return_common_inception(returns: pd.DataFrame, periods_per_year: int | float | None = None,
    annualize: Literal["periods", "calendar"] = "periods",
    start: DateLike | None = None) -> pd.Series:
    """
    Calculates the annualized Since Inception return over the COMMON period.
    Forces an apples-to-apples comparison by only evaluating dates where
    all strategies in the DataFrame have overlapping data.

    With R the compounded return over the common rows:

        periods:   R_ann = (1 + R) ** (P / n) - 1          (default)
        calendar:  R_ann = (1 + R) ** (365.25 / days) - 1

    ``periods`` divides the count of common returns ``n`` by a fixed
    ``P = periods_per_year``. ``calendar`` uses the elapsed time
    ``days = (end - start).days``, where ``end`` is the last date of the
    common period and ``start`` is its base date. That is the
    Morningstar / GIPS convention, and with daily data it does not drift
    when a year has more or fewer than 252 sessions.

    Args:
        returns: Periodic simple returns, one column per strategy.
        periods_per_year: ``P`` for the periods method. Inferred from the
            index when omitted, using the calendar before incomplete rows
            are dropped. Ignored when ``annualize="calendar"``.
        annualize: ``"periods"`` (default) or ``"calendar"``.
        start: Calendar method only. The inception (base) date: the date of
            the starting level, before the first common return. A return is
            dated at the end of its period, so this date is not one of the
            return dates. When omitted, the index date immediately before
            the first common return is used -- for example the leading NaN
            row that ``prices.pct_change()`` leaves on the base date. Pass
            the base date of the common period, not an earlier inception of
            one strategy, or time when not every strategy was present is
            counted.

    Returns:
        Annualized return per strategy, named "SI".

    Raises:
        InsufficientHistoryError: A ``ValueError`` raised when the common
            period is shorter than one year (``P`` returns for the periods
            method, 365.25 days for calendar) or there is none.
        ValueError: ``annualize`` is not ``"periods"`` or ``"calendar"``;
            ``start`` is given with the periods method, or falls after the
            first common return; the calendar method has no ``start`` and no
            index date before the first common return; or the dates are not
            in ascending order.
        TypeError: The calendar method is used on a non-datetime index.

    Note:
        A row dropped inside the common period (a gap in any one strategy)
        is skipped by both methods. The periods method also leaves it out
        of ``n``; the calendar method still counts its time.

    Example:
        >>> idx = pd.date_range("2020-12-31", periods=25, freq="ME")
        >>> returns = pd.DataFrame({"Fund": 0.01}, index=idx)
        >>> returns.iloc[0] = np.nan  # base-date row, as prices.pct_change() leaves it
        >>> annualized_return_common_inception(returns).round(4)  # 24 returns / 12 per year
        Fund    0.1268
        Name: SI, dtype: float64
        >>> annualized_return_common_inception(returns, annualize="calendar").round(4)  # 730 days
        Fund    0.1269
        Name: SI, dtype: float64
        >>> annualized_return_common_inception(returns.iloc[1:], annualize="calendar",
        ...                      start="2020-12-31").round(4)
        Fund    0.1269
        Name: SI, dtype: float64
    """
    _check_annualize(annualize, start)

    if returns.empty:
        return pd.Series(np.nan, index=returns.columns)

    if annualize == "calendar":
        return _common_inception_calendar(returns, start)

    if periods_per_year is None:
        periods_per_year = _infer_periods_per_year(returns.index)

    # 1. Align data: Keep only dates where ALL columns have data
    aligned_rets = returns.dropna()

    total_periods = len(aligned_rets)

    # 2. Safety Check: Ensure the overlapping period is at least 1 year
    if total_periods < periods_per_year:
        raise InsufficientHistoryError("The overlapping 'apples-to-apples' history is less than 1 year. Cannot annualize.")

    years = total_periods / periods_per_year

    # 3. Calculate total cumulative return over the perfectly aligned period
    cumret = (aligned_rets + 1).prod() - 1

    # 4. Annualize based on the exact fractional years of the common period
    si_ret = (cumret + 1) ** (1 / years) - 1
    si_ret.name = "SI"

    return si_ret


def _common_inception_calendar(returns: pd.DataFrame, start: DateLike | None) -> pd.Series:
    """Calendar-time branch of `annualized_return_common_inception` for a non-empty frame."""
    dates = returns.index
    _require_calendar_index(dates)

    complete = returns.notna().all(axis=1).to_numpy()
    if not complete.any():
        raise InsufficientHistoryError(
            "There is no overlapping 'apples-to-apples' history. Cannot annualize.")
    complete_pos = np.flatnonzero(complete)
    first, end = dates[complete_pos[0]], dates[complete_pos[-1]]

    if start is None:
        if complete_pos[0] == 0:
            raise ValueError(
                f"annualize='calendar' needs the base date before the first common return "
                f"({first:%Y-%m-%d}), and the index has no earlier date. Pass start= with the "
                "inception date: the date of the starting level, one period before the first return."
            )
        start = dates[complete_pos[0] - 1]
    else:
        start = _as_base_date(start, dates)
        if start > first:
            raise ValueError(
                f"start ({start:%Y-%m-%d}) is after the first common return ({first:%Y-%m-%d}). "
                "start is the base date before that return."
            )

    days = (end - start).days
    if days < _DAYS_PER_YEAR:
        raise InsufficientHistoryError(
            f"The overlapping 'apples-to-apples' history is {days} days, less than 1 calendar "
            "year. Cannot annualize."
        )
    years = days / _DAYS_PER_YEAR

    cumret = (returns[complete] + 1).prod() - 1
    si_ret = (cumret + 1) ** (1 / years) - 1
    si_ret.name = "SI"
    return si_ret


@_checks_dates
def annualized_return_since_inception(returns: Union[pd.Series, pd.DataFrame],
    periods_per_year: int | float | None = None,
    annualize: Literal["periods", "calendar"] = "periods",
    start: DateLike | None = None) -> Union[float, pd.Series]:
    """Annualized compounded return over the whole sample.

        periods:   R_ann = prod(1 + r) ** (periods_per_year / n) - 1   (default)
        calendar:  R_ann = prod(1 + r) ** (365.25 / days) - 1

    ``n`` is the count of finite returns in each column. NaNs are skipped
    per column. A non-positive growth path (a return below -100%, or a
    negative product) is NaN. A path that hits exactly -100% annualizes
    to -1.

    For ``"calendar"``, ``days`` runs from each column's base date to its
    last finite return. The base date is the index date immediately before
    the column's first finite return, so a strategy that launched later
    uses its own. A column whose first return is on the first date has no
    such date in the index: ``start`` supplies it. A gap inside a column
    still counts as elapsed time. Unlike `annualized_return_common_inception`, a history
    shorter than a year is annualized, as in the periods method.

    Args:
        returns: Periodic simple returns.
        periods_per_year: Annualization factor. Inferred from the index
            when omitted. Ignored for ``"calendar"``.
        annualize: ``"periods"`` (default) or ``"calendar"``.
        start: Calendar method only: the base date before the first row of
            the index, used by columns whose first return is on that row.

    Raises:
        ValueError: An invalid ``annualize``; ``start`` with the periods
            method, or after the first date; or, for ``"calendar"``, a
            column whose first return is on the first date when ``start``
            is not given.
    """
    _check_annualize(annualize, start)
    if annualize == "calendar":
        return _since_inception_calendar(returns, start)

    if periods_per_year is None:
        periods_per_year = _infer_periods_per_year(returns.index)
    if periods_per_year <= 0:
        raise ValueError(f"periods_per_year must be positive, got {periods_per_year}")

    def _one(series: pd.Series):
        r = series.dropna()
        n = len(r)
        if n == 0:
            return np.nan
        growth = float((1 + r).prod())
        if growth < 0:
            return np.nan
        if growth == 0:
            return -1.0
        return float(growth ** (periods_per_year / n) - 1)

    if isinstance(returns, pd.Series):
        return _one(returns)
    if not isinstance(returns, pd.DataFrame):
        raise TypeError(f"returns must be a Series or DataFrame, got {type(returns).__name__}")
    return returns.apply(_one, axis=0)


def _since_inception_calendar(returns: Union[pd.Series, pd.DataFrame],
    start: DateLike | None) -> Union[float, pd.Series]:
    """Calendar-time branch of `annualized_return_since_inception`."""
    if not isinstance(returns, (pd.Series, pd.DataFrame)):
        raise TypeError(f"returns must be a Series or DataFrame, got {type(returns).__name__}")
    dates = returns.index
    _require_calendar_index(dates)
    if start is not None:
        start = _as_base_date(start, dates)
        if len(dates) and start > dates[0]:
            raise ValueError(
                f"start ({start:%Y-%m-%d}) is after the first date ({dates[0]:%Y-%m-%d}). "
                "start is the base date before the first row."
            )

    def _one(series: pd.Series):
        pos = np.flatnonzero(series.notna().to_numpy())
        if len(pos) == 0:
            return np.nan
        growth = float((1 + series.iloc[pos]).prod())
        if growth < 0:
            return np.nan
        if growth == 0:
            return -1.0
        if pos[0] > 0:
            base = dates[pos[0] - 1]
        elif start is not None:
            base = start
        else:
            raise ValueError(
                f"annualize='calendar' needs the base date before {series.name!r}'s first "
                f"return ({dates[0]:%Y-%m-%d}), and the index has no earlier date. Pass "
                "start= with the date of the starting level."
            )
        days = (dates[pos[-1]] - base).days
        if days <= 0:
            return np.nan
        return float(growth ** (_DAYS_PER_YEAR / days) - 1)

    if isinstance(returns, pd.Series):
        return _one(returns)
    return returns.apply(_one, axis=0)


@_checks_dates
def cumulative_growth(returns: pd.DataFrame, init_value: float = 1.0) -> pd.DataFrame:
    """Compute cumulative growth from a DataFrame of periodic returns.

    Args:
        returns: Periodic returns in decimal form with a DatetimeIndex.
        init_value: Starting value for the growth series.

    Returns:
        Cumulative growth values that start from ``init_value`` on the base
        date, one period before the first return. When the index has that
        date, as the leading NaN row that ``prices.pct_change()`` leaves,
        its row holds the value; otherwise a row is prepended, if the index
        frequency can be inferred.
    """
    growth = (returns + 1).cumprod() * init_value

    has_return = returns.notna().any(axis=1).to_numpy()
    first = int(has_return.argmax()) if has_return.any() else 0
    if first > 0:
        growth.iloc[first - 1] = init_value
        return growth

    dt_freq = returns.index.inferred_freq

    if dt_freq:
        init_dt = returns.index[0] - pd.tseries.frequencies.to_offset(dt_freq)
        init_row = pd.DataFrame(init_value, index=[init_dt], columns=returns.columns)
        growth = pd.concat([init_row, growth]).sort_index()
    else:

        warnings.warn(
            "Could not infer index frequency — initial value row not prepended.",
            stacklevel=2,
        )

    return growth


@_checks_dates
def average_gain(returns: Union[pd.Series, pd.DataFrame]) -> Union[float, pd.Series]:
    """
    Mean of the positive periodic returns -- the typical winning period.

    Zero returns and gaps (NaN) are in neither `average_gain` nor
    `average_loss`. NaN when there is no positive period.

    Returns:
        float (Series input) or pd.Series (DataFrame input).
    """
    return returns.where(returns > 0).mean()


@_checks_dates
def average_loss(returns: Union[pd.Series, pd.DataFrame]) -> Union[float, pd.Series]:
    """
    Mean of the negative periodic returns -- the typical losing period.

    The result is negative. Zero returns and gaps (NaN) are excluded. NaN when
    there is no negative period.

    Returns:
        float (Series input) or pd.Series (DataFrame input).
    """
    return returns.where(returns < 0).mean()


__all__ = [
    "trailing_return", "ytd_return", "calendar_returns",
    "annualized_return", "annualized_return_common_inception", "annualized_return_since_inception",
    "cumulative_growth", "average_gain", "average_loss",
]
