"""Books built from quantile labels: weights, holding period and trading costs.

A book formed at the close of date t, from the labels and weights known at
t, earns the returns of t+1 onward, as in `quantile_returns`. Between
rebalances its weights drift with its assets' returns, so turnover and
costs count every trade needed to reach the new target from the drifted
book, including the trades that restore equal (or target) weights, not
only the names that change.
"""

import numpy as np
import pandas as pd

from ._checks import (
    _check_cost, _check_frame, _check_no_blank_rows, _check_positive_int, _check_same_shape, _check_weight_by,
)
from .quantiles import _labels


def quantile_weights(quantiles: pd.DataFrame, quantile, weight_by: pd.DataFrame | None = None) -> pd.DataFrame:
    """Target weights of the book that holds the assets labelled ``quantile``.

    Args:
        quantiles: Quantile labels known at each date, dates x assets.
        quantile: The label to hold, e.g. 10.
        weight_by: Values to weight the members by, known at each date and
            shaped like ``quantiles``, e.g. market caps. ``None`` (default)
            weights members equally. A member with a missing or zero
            weight is not held.

    Returns:
        Weights shaped like ``quantiles``, summing to 1 on each date with a
        member and 0 everywhere else.
    """
    _check_frame(quantiles, "quantiles")
    members = quantiles.eq(quantile)
    if weight_by is None:
        raw = members.astype(float)
    else:
        _check_weight_by(weight_by, quantiles, "quantiles")
        raw = weight_by.where(members & weight_by.notna(), 0.0).astype(float)
    total = raw.sum(axis=1)
    return raw.div(total.where(total > 0), axis=0).fillna(0.0)


def portfolio_returns(weights: pd.DataFrame, returns: pd.DataFrame, holding: int = 1,
                      cost: float = 0.0) -> pd.DataFrame:
    """Returns, turnover and trading costs of a long-only book.

    The book is formed at the close of the first date with a target whose
    next period has returns, and rebalanced to the target every ``holding``
    rows after that; in between, its weights drift with its assets'
    returns. On a rebalance date without a target (no asset has a weight)
    the book is held as it is. An asset with no return in a period leaves
    the book from then on, as a delisting would, and the rest is
    reweighted; it comes back only at a rebalance. If every asset held
    leaves, the book holds cash at 0% until the next rebalance buys the
    new target.

    Args:
        weights: Target weights known at each date, dates x assets, e.g.
            from `quantile_weights`. Each row is scaled to sum to 1;
            missing means 0.
        returns: Periodic returns with the same index and columns.
        holding: Rows between rebalances. 1 (default) rebalances every
            period.
        cost: One-way trading cost as a fraction of the value traded,
            e.g. 0.001 for 10 bp.

    Returns:
        One row per date from the first period after the book is formed to
        the last date with a return:

        - Gross: the book's return over the period; 0 while it holds cash.
        - Turnover: the trade made at the previous close, as the sum of
          absolute weight changes / 2, which is the share of the book sold
          (and bought). 0 between rebalances; NaN after the first
          formation, which is not charged; 0.5 when a book is bought from
          cash, since nothing is sold. For an equal-weighted book whose
          returns are all zero (no drift) and whose number of names is
          unchanged, this is `quantile_turnover`; resizing the remaining
          names when the count changes is traded too.
        - Cost: ``cost`` times the value traded, 2 x Turnover.
        - Net: Gross - Cost.

    Raises:
        ValueError: Mismatched inputs, unsorted or repeated dates, a date
            with no returns between dates that have them, a negative
            weight, an infinite value, a bad ``holding`` or ``cost``.
    """
    _check_same_shape(weights, returns, "weights", "returns")
    _check_positive_int(holding, "holding")
    _check_cost(cost)
    if (weights < 0).any(axis=None):
        raise ValueError("weights must not be negative: the book is long-only (see long_short_returns)")
    _check_no_blank_rows(returns)
    return _run_book(weights, returns, holding, cost, clock=_formation_row(weights, returns))


def _rows_with_returns(returns: pd.DataFrame) -> np.ndarray:
    """Positions of the rows on which any asset has a return."""
    return np.flatnonzero(returns.notna().any(axis=1))


def _formation_row(weights: pd.DataFrame, returns: pd.DataFrame) -> int:
    """Position of the first date with a target whose next period has returns; the row count if there is none."""
    n, rows = len(weights), _rows_with_returns(returns)
    first = rows[0] if len(rows) else n
    formed = np.flatnonzero((weights.sum(axis=1).to_numpy() > 0) & (np.arange(n) >= first - 1))
    return int(formed[0]) if len(formed) else n


def _run_book(weights: pd.DataFrame, returns: pd.DataFrame, holding: int, cost: float, clock: int) -> pd.DataFrame:
    """`portfolio_returns` on checked inputs, rebalanced every ``holding`` rows counted from row ``clock``.

    The book is formed on its own first possible date whatever the clock
    says, so two books can be formed on different dates and still
    rebalance together.
    """
    target = weights.fillna(0.0).to_numpy(dtype=float)
    period_returns = returns.to_numpy(dtype=float)
    totals = target.sum(axis=1)

    n = len(target)
    gross = np.full(n, np.nan)
    turnover = np.full(n, np.nan)
    rows = _rows_with_returns(returns)
    last = rows[-1] if len(rows) else -1
    start = _formation_row(weights, returns)
    cash = np.zeros(target.shape[1])
    held = None        # weights after the last trade, drifted to the latest close; zeros = cash
    traded = np.nan    # one-sided turnover of the trade that formed `held`
    for t in range(start, last + 1):
        if held is not None:
            r = period_returns[t]
            live = np.where(np.isnan(r), 0.0, held)
            size = live.sum()
            turnover[t] = traded
            if size > 0:
                grown = live / size * (1 + np.maximum(np.nan_to_num(r), -1.0))
                value = grown.sum()
                gross[t] = value - 1
                held = grown / value if value > 0 else cash
            else:      # every asset held has left: cash until the next rebalance
                gross[t] = 0.0
                held = cash
            traded = 0.0
        if (t == start or (t - clock) % holding == 0) and totals[t] > 0:
            new = target[t] / totals[t]
            traded = np.abs(new - held).sum() / 2 if held is not None else np.nan
            held = new

    result = pd.DataFrame({"Gross": gross, "Turnover": turnover}, index=returns.index)
    result["Cost"] = 2 * cost * result["Turnover"].fillna(0.0)
    result["Net"] = result["Gross"] - result["Cost"]
    return _with_freq(result[result["Gross"].notna()], returns.index)


def long_short_returns(quantiles: pd.DataFrame, returns: pd.DataFrame, long=None, short=None,
                       weight_by: pd.DataFrame | None = None, holding: int = 1,
                       cost: float = 0.0) -> pd.DataFrame:
    """Long one quantile and short another, with a holding period and costs.

    Each leg is a `portfolio_returns` book of one unit, built with
    `quantile_weights`, so the spread is the long leg's return minus the
    short leg's, each per unit of its own value. With ``holding=1`` and no
    ``weight_by``, Gross is the difference of the two `quantile_returns`
    columns, except on a date when every member of a leg lacks a return:
    that leg holds cash (0%) there, where `quantile_returns` has NaN.

    Both legs rebalance on the same dates, every ``holding`` rows from the
    date the later leg is first formed, which is where the spread begins.

    Args:
        quantiles: Quantile labels known at each date, dates x assets.
        returns: Periodic returns with the same index and columns.
        long: Label to buy. ``None`` (default) is the highest label.
        short: Label to sell. ``None`` (default) is the lowest label.
        weight_by: Values to weight each leg's members by; see
            `quantile_weights`.
        holding: Rows between rebalances of both legs; see
            `portfolio_returns`.
        cost: One-way trading cost as a fraction of the value traded.

    Returns:
        One row per date on which both legs have a return:

        - Long, Short: each leg's gross return.
        - Gross: Long - Short.
        - Cost: the cost of both legs' trades, per unit of each leg.
        - Net: Gross - Cost.
        - Long Turnover, Short Turnover: as Turnover in `portfolio_returns`.

    Raises:
        ValueError: Mismatched inputs, unsorted or repeated dates, a date
            with no returns between dates that have them, an infinite
            value, no labels, the same label on both sides, or a label
            that no asset ever has.
    """
    _check_same_shape(quantiles, returns, "quantiles", "returns")
    _check_positive_int(holding, "holding")
    _check_cost(cost)
    _check_no_blank_rows(returns)
    labels = _labels(quantiles)
    if not labels:
        raise ValueError("quantiles has no labels")
    long = labels[-1] if long is None else long
    short = labels[0] if short is None else short
    if long == short:
        raise ValueError(f"long and short must be different labels, got {long!r} for both")
    for side in (long, short):
        if side not in labels:
            raise ValueError(f"no asset is ever labelled {side!r}")

    books = [quantile_weights(quantiles, side, weight_by) for side in (long, short)]
    clock = max(_formation_row(weights, returns) for weights in books)
    legs = [_run_book(weights, returns, holding, cost, clock) for weights in books]
    dates = legs[0].index.intersection(legs[1].index)
    long_leg, short_leg = (leg.loc[dates] for leg in legs)
    result = pd.DataFrame({
        "Long": long_leg["Gross"],
        "Short": short_leg["Gross"],
        "Gross": long_leg["Gross"] - short_leg["Gross"],
        "Cost": long_leg["Cost"] + short_leg["Cost"],
    })
    result["Net"] = result["Gross"] - result["Cost"]
    result["Long Turnover"] = long_leg["Turnover"]
    result["Short Turnover"] = short_leg["Turnover"]
    return _with_freq(result, returns.index)


def _with_freq(frame: pd.DataFrame, like: pd.Index) -> pd.DataFrame:
    """Carry the frequency of ``like`` over, when the dates still fit it."""
    frame = frame.copy()
    try:
        frame.index.freq = like.freq
    except (ValueError, AttributeError):
        pass
    return frame


__all__ = ["quantile_weights", "portfolio_returns", "long_short_returns"]
