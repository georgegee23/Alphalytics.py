"""Annualization helpers shared by the returns modules.

The periods and calendar conventions, date handling for calendar windows,
and the error raised when a history is too short to annualize.
"""

import datetime
from typing import Optional, Union

import numpy as np
import pandas as pd
from pandas.tseries.holiday import GoodFriday, USMemorialDay

from alphalytics.utils import _infer_periods_per_year  # noqa: F401  (shared here)


# Anything pd.Timestamp accepts as a single date (pd.Timestamp is a datetime.date).
DateLike = Union[str, datetime.date, np.datetime64]


# Average days per year, counting leap years.
_DAYS_PER_YEAR = 365.25


# How far a trailing window's base date may sit before the window's calendar
# start: weekends and holiday closures. Monthly or coarser data gets no more
# than this, so a quarterly row cannot stand in for a one-month window.
_WINDOW_SLACK_DAYS = 6


class InsufficientHistoryError(ValueError):
    """The history is too short to annualize (less than one year)."""


def _check_annualize(annualize: str, start=None) -> None:
    """Validate an ``annualize`` choice and that ``start`` is used only with calendar."""
    if annualize not in ("periods", "calendar"):
        raise ValueError(f"annualize must be 'periods' or 'calendar', got {annualize!r}")
    if start is not None and annualize != "calendar":
        raise ValueError("start only applies when annualize='calendar'.")


def _require_calendar_index(index: pd.Index) -> None:
    """Calendar annualization reads dates, so they must be datetimes.

    Their order is checked on the way in, as for every function.
    """
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError(
            "annualize='calendar' needs a DatetimeIndex. "
            "Convert it with returns.index = pd.to_datetime(returns.index)."
        )


def _as_base_date(start: DateLike, index: pd.DatetimeIndex) -> pd.Timestamp:
    """``start`` as a Timestamp in the index's time zone."""
    start = pd.Timestamp(start)
    if index.tz is not None and start.tzinfo is None:
        start = start.tz_localize(index.tz)
    return start


def _is_month_end(date: pd.Timestamp) -> bool:
    """Whether ``date`` is the last day of its month, or the last trading day.

    The trading days left in the month are its weekdays, less Good Friday
    and Memorial Day: the only US market holidays that can fall on the last
    weekday of a month (e.g. Good Friday, 2024-03-29).
    """
    if date.is_month_end:
        return True
    if date.dayofweek > 4:
        return False
    day = date.tz_localize(None).normalize()
    next_day, next_month = day + pd.Timedelta(days=1), day + pd.offsets.MonthBegin(1)
    holidays = [d for rule in (GoodFriday, USMemorialDay) for d in rule.dates(day, next_month)]
    return bool(np.busday_count(next_day.date(), next_month.date(), holidays=[d.date() for d in holidays]) == 0)


def _calendar_window_start(index: pd.DatetimeIndex, months: int) -> Optional[int]:
    """Position of the first row of the trailing window ``months`` calendar months long.

    The window ends on the last date. Its calendar start is that date
    ``months`` months earlier, moved to its month end when the last date is
    a month end or the last trading day of its month (see `_is_month_end`),
    so month-end data lines up month for month. The window holds the rows
    dated after the start.

    Monthly or coarser data that end a few days before the month does are
    tried at the month end too, when the plain date finds no base: their
    last trading day may precede a holiday of another market.

    The base -- the last date on or before the start -- must be in the
    index, and no further before the start than the slack: one period less
    a day for sub-monthly data, at least ``_WINDOW_SLACK_DAYS``, and only
    ``_WINDOW_SLACK_DAYS`` for monthly or coarser data. Otherwise the data
    do not reach back to the start, or are too coarse to form the window
    (one month of quarterly data), and the result is None.
    """
    if len(index) < 2:
        return None
    median_gap = pd.Series(index).diff().dt.days.median()
    slack = _WINDOW_SLACK_DAYS
    if median_gap < 27:
        slack = max(slack, median_gap - 1)

    end = index[-1]
    cutoff = end - pd.DateOffset(months=months)
    month_end = cutoff + pd.offsets.MonthEnd(0)
    if _is_month_end(end):
        cutoffs = [month_end]
    elif median_gap >= 27 and end.days_in_month - end.day <= _WINDOW_SLACK_DAYS:
        cutoffs = [cutoff, month_end]
    else:
        cutoffs = [cutoff]

    for cutoff in cutoffs:
        base_pos = int(index.searchsorted(cutoff, side="right")) - 1
        if base_pos >= 0 and (cutoff - index[base_pos]).days <= slack:
            return base_pos + 1
    return None
