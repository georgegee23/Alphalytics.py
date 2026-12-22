"""Input checks shared by the factor modules."""

from numbers import Real

import numpy as np
import pandas as pd

from alphalytics.utils import _check_dates, _date_label


def _check_positive_int(value, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _check_finite(data: pd.Series | pd.DataFrame, name: str) -> None:
    """Raise on an infinite value, naming the first one.

    It almost always comes from a division by zero upstream. Unlike NaN it
    is not skipped: it would rank as the best or worst asset of its date
    and turn sums and averages infinite. Text columns (group labels) are
    left alone.
    """
    frame = data.to_frame() if isinstance(data, pd.Series) else data
    frame = frame.select_dtypes(include="number")
    infinite = np.isinf(frame.to_numpy(dtype=float, na_value=np.nan))
    if not infinite.any():
        return
    rows, cols = np.nonzero(infinite)
    asset = f" for {frame.columns[cols[0]]}" if isinstance(data, pd.DataFrame) else ""
    others = f" (and {rows.size - 1} more)" if rows.size > 1 else ""
    raise ValueError(f"{name} has an infinite value on {_date_label(frame.index[rows[0]])}{asset}{others}, "
                     "usually from a division by zero; fix it, or set it to NaN to treat it as missing")


def _check_frame(frame, name: str) -> None:
    """A DataFrame without infinite values whose dates are unique and in ascending order."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{name} must be a pd.DataFrame, got {type(frame).__name__}")
    _check_dates(frame.index, name)
    _check_finite(frame, name)


def _check_same_shape(frame: pd.DataFrame, like: pd.DataFrame, name: str, like_name: str) -> None:
    """Both are DataFrames with the same dates and the same assets.

    Requiring the same columns, not just overlapping ones, stops an asset
    that is missing from one input from silently dropping out.
    """
    _check_frame(frame, name)
    _check_frame(like, like_name)
    if not frame.index.equals(like.index) or not frame.columns.equals(like.columns):
        raise ValueError(f"{name} and {like_name} must have the same index and columns")


def _check_weight_by(weight_by: pd.DataFrame, like: pd.DataFrame, like_name: str) -> None:
    _check_same_shape(weight_by, like, "weight_by", like_name)
    if (weight_by < 0).any().any():
        raise ValueError("weight_by must not be negative")


def _check_no_blank_rows(returns: pd.DataFrame) -> None:
    """Raise on a date where no asset has a return, between dates that have them.

    Such a row is almost always bad data (a holiday left in a daily table, a
    data outage, an empty resampled period), and read as data it would look
    like every held asset leaving the book at once. Blank rows before the
    first or after the last date with a return are allowed: converting
    prices to returns leaves one at the start.
    """
    filled = returns.notna().any(axis=1).to_numpy()
    rows = np.flatnonzero(filled)
    if not rows.size:
        return
    blank = rows[0] + np.flatnonzero(~filled[rows[0]:rows[-1] + 1])
    if blank.size:
        others = f" (and {blank.size - 1} other dates)" if blank.size > 1 else ""
        raise ValueError(f"returns has no values on {_date_label(returns.index[blank[0]])}{others}, "
                         "between dates that have them; drop or fill those rows")


def _check_cost(cost) -> None:
    if isinstance(cost, bool) or not isinstance(cost, Real) or not np.isfinite(cost) or cost < 0:
        raise ValueError(f"cost must be a non-negative number, got {cost!r}")


def _group_frame(groups, like: pd.DataFrame) -> pd.DataFrame:
    """Group labels by date and asset, shaped like ``like``.

    ``groups`` is either a Series of labels by asset, the same on every
    date (e.g. sectors), or a DataFrame shaped like ``like`` for labels that
    change through time. An asset missing from the Series has no group.
    """
    if isinstance(groups, pd.Series):
        labels = groups.reindex(like.columns).to_numpy()
        return pd.DataFrame([labels] * len(like), index=like.index, columns=like.columns)
    if isinstance(groups, pd.DataFrame):
        _check_same_shape(groups, like, "groups", "factor")
        return groups
    raise TypeError(f"groups must be a pd.Series by asset or a pd.DataFrame, got {type(groups).__name__}")


def _cells_by_group(values: pd.DataFrame, groups: pd.DataFrame):
    """The cells of ``values`` that have a value and a group, as flat arrays.

    Returns ``(rows, cols, x, keys)``: each cell's row and column position,
    its value, and an integer key that the cells of the same date (row) and
    group share, ready for ``pd.Series(x).groupby(keys)``.
    """
    x = values.to_numpy(dtype=float)
    labels = groups.to_numpy()
    rows, cols = np.nonzero(~np.isnan(x) & pd.notna(labels))
    codes, uniques = pd.factorize(labels[rows, cols])
    keys = rows.astype(np.int64) * max(len(uniques), 1) + codes
    return rows, cols, x[rows, cols], keys
