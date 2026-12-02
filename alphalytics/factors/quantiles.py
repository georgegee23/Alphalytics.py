"""Quantile buckets and the returns each bucket earns.

Quantile labels formed at date t earn the returns after t: `quantile_returns`
labels them on the date they are earned (a return series), while
`quantile_forward_returns` labels them on the formation date (the
counterpart of the IC).
"""

import numpy as np
import pandas as pd

from ._checks import (
    _check_frame, _check_positive_int, _check_same_shape, _check_weight_by, _group_frame, _long,
)
from .forward import forward_returns


def to_quantiles(factor: pd.DataFrame, n_quantiles: int, axis: int = 1,
                 groups: pd.Series | pd.DataFrame | None = None) -> pd.DataFrame:
    """Bucket factor values into quantiles labelled 1 .. ``n_quantiles``.

    The default ranks each row across assets (a cross-section). Pass
    ``axis=0`` to rank each asset through time instead. A slice that
    cannot form exactly ``n_quantiles`` bins, including ties that collapse
    bins, is returned as NaN so a label always means the same bucket.

    With ``groups`` (e.g. sectors), each group is bucketed on its own on
    each date, so every quantile holds a slice of every group and a
    portfolio built on it takes no bet on the groups themselves.

    Args:
        factor: Factor values, dates x assets.
        n_quantiles: Number of quantiles. Must be a positive integer.
        axis: 1 (default) to rank each row, 0 to rank each column.
        groups: Group labels, as a Series by asset or, for labels that
            change through time, a DataFrame like ``factor``. Requires
            ``axis=1``. An asset without a group, and every asset of a
            group that cannot form ``n_quantiles`` bins on a date, is NaN.

    Returns:
        Quantile labels with the shape of ``factor``. Missing factor
        values stay NaN.

    Raises:
        TypeError: ``factor`` or ``groups`` has the wrong type.
        ValueError: A bad ``n_quantiles`` or ``axis``, ``groups`` with
            ``axis=0``, or no numeric column.
    """
    _check_frame(factor, "factor")
    _check_positive_int(n_quantiles, "n_quantiles")
    if axis not in (0, 1):
        raise ValueError("axis must be 0 (columns) or 1 (rows)")
    if factor.select_dtypes(include=np.number).columns.empty:
        raise ValueError("factor must contain at least one numeric column")
    if groups is not None and axis != 1:
        raise ValueError("groups needs axis=1: quantiles within each group on each date")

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

    if groups is None:
        return factor.apply(_bucket, axis=axis)[factor.columns]

    groups = _group_frame(groups, factor)
    values = _long(factor.where(groups.notna()))
    if values.empty:
        return pd.DataFrame(np.nan, index=factor.index, columns=factor.columns)
    keys = [values.index.get_level_values(0), _long(groups).reindex(values.index).to_numpy()]
    labels = values.groupby(keys).transform(_bucket).astype(float)
    return labels.unstack().reindex(index=factor.index, columns=factor.columns)


def quantile_members(quantiles: pd.DataFrame, quantile) -> pd.DataFrame:
    """True where an asset is in ``quantile`` on a date.

    Args:
        quantiles: Quantile labels, dates x assets.
        quantile: The label to select, e.g. 1.

    Returns:
        A boolean DataFrame with the shape of ``quantiles``. A missing
        label is False.
    """
    _check_frame(quantiles, "quantiles")
    return quantiles.eq(quantile)


def _labels(quantiles: pd.DataFrame) -> list:
    """Quantile labels present anywhere in ``quantiles``, ascending."""
    return sorted(quantiles.stack().dropna().unique())


def _mean_by_quantile(labels: pd.DataFrame, values: pd.DataFrame,
                      weights: pd.DataFrame | None = None) -> pd.DataFrame:
    """Mean of ``values`` per date and label, columns Q1, Q2, ...

    Equal-weighted, or weighted by ``weights`` over the assets with a
    positive weight.
    """
    data = {"quantile": labels.stack(), "value": values.stack()}
    if weights is not None:
        data["weight"] = weights.stack()
    data = pd.DataFrame(data).dropna()
    if weights is not None:
        data = data[data["weight"] > 0]
    if data.empty:
        return pd.DataFrame(index=labels.index[:0])
    keys = [data.index.get_level_values(0), "quantile"]
    if weights is None:
        table = data.groupby(keys)["value"].mean()
    else:
        data["weighted"] = data["value"] * data["weight"]
        sums = data.groupby(keys)[["weighted", "weight"]].sum()
        table = sums["weighted"] / sums["weight"]
    table = table.unstack()
    table.columns = [f"Q{int(q)}" for q in table.columns]
    table.columns.name = None
    return table


def quantile_returns(quantiles: pd.DataFrame, returns: pd.DataFrame,
                     weight_by: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return of each quantile, on the date it is earned.

    The labels at t pick the assets whose returns at t+1 are averaged, so
    the result is a return series per quantile, ready for the returns
    functions (`performance_table`, `plot_quantile_risk_metrics`, ...).
    Each quantile is rebalanced every period; `portfolio_returns` holds a
    book for longer and charges trading costs.

    Args:
        quantiles: Quantile labels known at each date, dates x assets.
        returns: Periodic returns with the same index and columns.
        weight_by: Values to weight the members by, known at each date and
            shaped like ``returns``, e.g. market caps. ``None`` (default)
            weights members equally. A member with a missing or zero
            weight is left out.

    Returns:
        Columns "Q1", "Q2", ...; dates on which any quantile has a return.

    Raises:
        ValueError: The inputs differ in index or columns, or a weight is
            negative.
    """
    _check_same_shape(quantiles, returns, "quantiles", "returns")
    if weight_by is not None:
        _check_weight_by(weight_by, returns, "returns")
        weight_by = weight_by.shift(1)
    table = _mean_by_quantile(quantiles.shift(1), returns, weight_by)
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
    _check_same_shape(quantiles, returns, "quantiles", "returns")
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
