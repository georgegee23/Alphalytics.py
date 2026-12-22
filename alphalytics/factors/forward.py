"""Forward returns: what a factor value known at t is scored against."""

from typing import Union

import numpy as np
import pandas as pd

from alphalytics.utils import _check_dates
from ._checks import _check_finite, _check_positive_int


def forward_returns(returns: Union[pd.Series, pd.DataFrame], periods: int = 1) -> Union[pd.Series, pd.DataFrame]:
    """Compounded return over the next ``periods`` rows, labelled at the start.

    The value at date t is ``prod(1 + r[t+1 .. t+periods]) - 1``: the return
    earned by holding from the close of t. A factor value known at t is
    scored against it without any further shifting.

    A window with a missing return is NaN, as is a window that runs past
    the last row, so a gap is never compounded as a 0% period. A return of
    -100% or worse inside the window makes it -1.

    Args:
        returns: Periodic simple returns, one row per date.
        periods: The horizon in rows. Must be a positive integer.

    Returns:
        Forward returns with the same index and columns as ``returns``.

    Raises:
        ValueError: A bad ``periods``, unsorted or repeated dates, or an
            infinite return.
    """
    if not isinstance(returns, (pd.Series, pd.DataFrame)):
        raise TypeError(f"returns must be a pd.Series or pd.DataFrame, got {type(returns).__name__}")
    _check_dates(returns.index, "returns")
    _check_finite(returns, "returns")
    _check_positive_int(periods, "periods")

    wiped = returns <= -1
    if periods == 1:
        return returns.mask(wiped, -1.0).shift(-1)

    # Sum logs instead of multiplying, so the cost does not grow with the
    # horizon. A wiped-out period is kept out of the logs (log 0 is -inf,
    # which a rolling sum cannot take back out) and applied afterwards.
    logs = np.log1p(returns.mask(wiped, 0.0))
    total = logs.rolling(periods, min_periods=periods).sum()
    any_wiped = wiped.astype(float).where(returns.notna()).rolling(periods, min_periods=periods).max() > 0
    return np.expm1(total).mask(any_wiped, -1.0).shift(-periods)


__all__ = ["forward_returns"]
