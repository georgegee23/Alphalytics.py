"""Annualization helpers shared by the returns modules.

The periods and calendar conventions, date handling for calendar windows,
and the error raised when a history is too short to annualize.
"""

import datetime
from typing import Optional, Union

import numpy as np
import pandas as pd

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
    """Calendar annualization reads dates, so they must be datetimes in ascending order."""
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError(
            "annualize='calendar' needs a DatetimeIndex. "
            "Convert it with returns.index = pd.to_datetime(returns.index)."
        )
    if not index.is_monotonic_increasing:
        raise ValueError(
            "annualize='calendar' needs dates in ascending order. Sort with returns.sort_index()."
        )


def _as_base_date(start: DateLike, index: pd.DatetimeIndex) -> pd.Timestamp:
    """``start`` as a Timestamp in the index's time zone."""
    start = pd.Timestamp(start)
    if index.tz is not None and start.tzinfo is None:
        start = start.tz_localize(index.tz)
    return start


def _calendar_window_start(index: pd.DatetimeIndex, months: int) -> Optional[int]:
    """Position of the first row of the trailing window ``months`` calendar months long.

    The window ends on the last date. Its calendar start is that date
    ``months`` months earlier, moved to its month end when the last date is
    a month end or the last business day of its month, so month-end data
    (business month-ends included) lines up month for month. The window
    holds the rows dated after the start.

    The base -- the last date on or before the start -- must be in the
    index, and no further before the start than the slack: one period less
    a day for sub-monthly data, at least ``_WINDOW_SLACK_DAYS``, and only
    ``_WINDOW_SLACK_DAYS`` for monthly or coarser data. Otherwise the data
    do not reach back to the start, or are too coarse to form the window
    (one month of quarterly data), and the result is None.
    """
    if len(index) < 2:
        return None
    end = index[-1]
    cutoff = end - pd.DateOffset(months=months)
    if end.is_month_end or end + pd.offsets.BMonthEnd(0) == end:
        cutoff = cutoff + pd.offsets.MonthEnd(0)

    base_pos = int(index.searchsorted(cutoff, side="right")) - 1
    if base_pos < 0:
        return None

    median_gap = pd.Series(index).diff().dt.days.median()
    slack = _WINDOW_SLACK_DAYS
    if median_gap < 27:
        slack = max(slack, median_gap - 1)
    if (cutoff - index[base_pos]).days > slack:
        return None
    return base_pos + 1
