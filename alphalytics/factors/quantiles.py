"""Quantile buckets and the returns each bucket earns.

Quantile labels formed at date t earn the returns after t: `quantile_returns`
labels them on the date they are earned (a return series), while
`quantile_forward_returns` labels them on the formation date (the
counterpart of the IC).
"""

import numpy as np
import pandas as pd

from .forward import _check_positive_int, forward_returns


def to_quantiles(factor: pd.DataFrame, n_quantiles: int, axis: int = 1) -> pd.DataFrame:
    """Bucket factor values into quantiles labelled 1 .. ``n_quantiles``.

    The default ranks each row across assets (a cross-section). Pass
    ``axis=0`` to rank each asset through time instead. A slice that
    cannot form exactly ``n_quantiles`` bins, including ties that collapse
    bins, is returned as NaN so a label always means the same bucket.

    Args:
        factor: Factor values, dates x assets.
        n_quantiles: Number of quantiles. Must be a positive integer.
        axis: 1 (default) to rank each row, 0 to rank each column.

    Returns:
        Quantile labels with the shape of ``factor``. Missing factor
        values stay NaN.

    Raises:
        TypeError: ``factor`` is not a DataFrame.
        ValueError: A bad ``n_quantiles`` or ``axis``, or no numeric column.
    """
    if not isinstance(factor, pd.DataFrame):
        raise TypeError(f"factor must be a pd.DataFrame, got {type(factor).__name__}")
    if not isinstance(n_quantiles, int) or n_quantiles <= 0:
        raise ValueError("n_quantiles must be a positive integer")
    if axis not in (0, 1):
        raise ValueError("axis must be 0 (columns) or 1 (rows)")
    if factor.select_dtypes(include=np.number).columns.empty:
        raise ValueError("factor must contain at least one numeric column")

    def _bucket(x: pd.Series) -> pd.Series:
        valid = x.dropna()
        if len(valid) < n_quantiles:
            return pd.Series(np.nan, index=x.index)
        try:
            labels = pd.qcut(valid, q=n_quantiles, labels=False, duplicates="drop")
        except ValueError:
            return pd.Series(np.nan, index=x.index)
        # A collapsed bin count would reuse labels that mean different things
        # on dates that formed the full set of quantiles.
        if labels.nunique(dropna=True) != n_quantiles:
            return pd.Series(np.nan, index=x.index)
        return (labels + 1).reindex(x.index)

    return factor.apply(_bucket, axis=axis)[factor.columns]


def quantile_members(quantiles: pd.DataFrame, quantile) -> pd.DataFrame:
    """True where an asset is in ``quantile`` on a date.

    Args:
        quantiles: Quantile labels, dates x assets.
        quantile: The label to select, e.g. 1.

    Returns:
        A boolean DataFrame with the shape of ``quantiles``. A missing
        label is False.
    """
    if not isinstance(quantiles, pd.DataFrame):
        raise TypeError(f"quantiles must be a pd.DataFrame, got {type(quantiles).__name__}")
    return quantiles.eq(quantile)


def _check_aligned(quantiles: pd.DataFrame, returns: pd.DataFrame) -> None:
    if not isinstance(quantiles, pd.DataFrame):
        raise TypeError(f"quantiles must be a pd.DataFrame, got {type(quantiles).__name__}")
    if not isinstance(returns, pd.DataFrame):
        raise TypeError(f"returns must be a pd.DataFrame, got {type(returns).__name__}")
    if not quantiles.index.equals(returns.index) or not quantiles.columns.equals(returns.columns):
        raise ValueError("quantiles and returns must have the same index and columns")


def _labels(quantiles: pd.DataFrame) -> list:
    """Quantile labels present anywhere in ``quantiles``, ascending."""
    return sorted(quantiles.stack().dropna().unique())


def _mean_by_quantile(labels: pd.DataFrame, values: pd.DataFrame) -> pd.DataFrame:
    """Equal-weighted mean of ``values`` per date and label, columns Q1, Q2, ..."""
    data = pd.DataFrame({"quantile": labels.stack(), "value": values.stack()}).dropna()
    if data.empty:
        return pd.DataFrame(index=labels.index[:0])
    table = data.groupby([data.index.get_level_values(0), "quantile"])["value"].mean().unstack()
    table.columns = [f"Q{int(q)}" for q in table.columns]
    table.columns.name = None
    return table


def quantile_returns(quantiles: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    """Equal-weighted return of each quantile, on the date it is earned.

    The labels at t pick the assets whose returns at t+1 are averaged, so
    the result is a return series per quantile, ready for the returns
    functions (`performance_table`, `plot_quantile_risk_metrics`, ...).

    Args:
        quantiles: Quantile labels known at each date, dates x assets.
        returns: Periodic returns with the same index and columns.

    Returns:
        Columns "Q1", "Q2", ...; dates on which any quantile has a return.

    Raises:
        ValueError: The inputs differ in index or columns.
    """
    _check_aligned(quantiles, returns)
    table = _mean_by_quantile(quantiles.shift(1), returns)
    try:
        table.index.freq = returns.index.freq
    except (ValueError, AttributeError):
        pass
    return table.dropna(how="all")


def quantile_forward_returns(quantiles: pd.DataFrame, returns: pd.DataFrame, periods: int = 1) -> pd.DataFrame:
    """Equal-weighted forward return of each quantile, on its formation date.

    At each date t, the mean over the assets labelled q at t of their
    compounded return over t+1 .. t+periods (see `forward_returns`). An
    asset whose forward window has a gap is left out of that date's mean.

    Args:
        quantiles: Quantile labels known at each date, dates x assets.
        returns: Periodic returns with the same index and columns.
        periods: Forward horizon in rows.

    Returns:
        Columns "Q1", "Q2", ...; dates on which any quantile has a value.
    """
    _check_aligned(quantiles, returns)
    _check_positive_int(periods, "periods")
    return _mean_by_quantile(quantiles, forward_returns(returns, periods)).dropna(how="all")


def quantile_forward_table(quantiles: pd.DataFrame, returns: pd.DataFrame, periods: int = 1) -> pd.DataFrame:
    """Mean forward return of each quantile, and that mean over its dispersion.

    Summarizes `quantile_forward_returns` across dates. "Risk-Adjusted
    Return" is the mean divided by the standard deviation across dates,
    per ``periods`` horizon and not annualized; NaN when the deviation is 0.
    For ``periods > 1`` the forward returns of consecutive dates overlap.

    Args:
        quantiles: Quantile labels known at each date, dates x assets.
        returns: Periodic returns with the same index and columns.
        periods: Forward horizon in rows.

    Returns:
        One row per quantile label present in ``quantiles`` ("Q1", ...),
        columns "Return" and "Risk-Adjusted Return".
    """
    by_date = quantile_forward_returns(quantiles, returns, periods)
    by_date = by_date.reindex(columns=[f"Q{int(q)}" for q in _labels(quantiles)])
    mean = by_date.mean()
    std = by_date.std()
    return pd.DataFrame({"Return": mean, "Risk-Adjusted Return": mean / std.where(std > 0)})


__all__ = [
    "to_quantiles", "quantile_members", "quantile_returns",
    "quantile_forward_returns", "quantile_forward_table",
]
