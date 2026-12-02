"""How fast a factor, and the quantile books built from it, change.

Lags are applied on the original index, so a missing date stays a gap
instead of closing up.
"""

import numpy as np
import pandas as pd

from .forward import _check_positive_int
from .quantiles import _labels


def _check_frame(frame: pd.DataFrame, name: str) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{name} must be a pd.DataFrame, got {type(frame).__name__}")


def factor_autocorrelation(factor: pd.DataFrame, lag: int = 1) -> pd.Series:
    """Autocorrelation through time of each asset's raw factor value.

    Args:
        factor: Factor values, dates x assets.
        lag: Lag in rows.

    Returns:
        Autocorrelation by asset. NaN for an asset with ``lag + 1`` or
        fewer values, or whose values do not vary over the overlap.
    """
    _check_frame(factor, "factor")
    _check_positive_int(lag, "lag")
    result = {}
    # A factor that does not vary has no autocorrelation: NaN, without
    # NumPy's divide-by-zero warning for every such asset and lag.
    with np.errstate(divide="ignore", invalid="ignore"):
        for column in factor.columns:
            series = factor[column]
            result[column] = np.nan if series.count() <= lag + 1 else series.autocorr(lag=lag)
    return pd.Series(result, dtype=float)


def factor_autocorrelation_decay(factor: pd.DataFrame, max_lag: int = 12) -> pd.Series:
    """Mean across assets of `factor_autocorrelation` at lags 1 .. ``max_lag``.

    Args:
        factor: Factor values, dates x assets.
        max_lag: The longest lag, inclusive.

    Returns:
        Mean autocorrelation by lag ("Lag"), skipping assets where it is NaN.
    """
    _check_positive_int(max_lag, "max_lag")
    result = pd.Series({lag: factor_autocorrelation(factor, lag).mean() for lag in range(1, max_lag + 1)},
                       dtype=float)
    result.index.name = "Lag"
    return result


def factor_rank_autocorrelation(factor: pd.DataFrame, lag: int = 1) -> pd.Series:
    """Cross-sectional rank correlation of the factor with itself ``lag`` rows earlier.

    The usual proxy for a factor's turnover: near 1 the ranking barely
    changes and a portfolio built on it trades little.

    Args:
        factor: Factor values, dates x assets.
        lag: Lag in rows.

    Returns:
        Spearman correlation by date, named "Rank Autocorrelation". NaN on
        the first ``lag`` dates and on a date with fewer than two assets
        ranked on both.
    """
    _check_frame(factor, "factor")
    _check_positive_int(lag, "lag")
    result = factor.corrwith(factor.shift(lag), axis=1, method="spearman")
    result.name = "Rank Autocorrelation"
    return result


def _single_quantile_turnover(quantiles: pd.DataFrame, quantile) -> pd.Series:
    """`quantile_turnover` for one label, on the dates with any label."""
    quantiles = quantiles.dropna(how="all")
    # 1 where the asset is in the quantile. NaN membership is not a holding.
    held = (quantiles == quantile).astype(float)
    previous = held.shift(1)

    held_now = held > 0
    held_prev = previous.fillna(0.0) > 0
    # The first date has no prior book. An empty union (nobody held on
    # either date) is undefined, not zero turnover.
    has_history = previous.notna().any(axis=1)
    union = (held_now | held_prev).sum(axis=1).astype(float)
    intersection = (held_now & held_prev).sum(axis=1).astype(float)
    turnover = 1 - intersection / union.where(union > 0)
    return turnover.where(has_history)


def quantile_turnover(quantiles: pd.DataFrame, quantile=None):
    """Turnover of quantile membership from each date to the next.

    Turnover is ``1 - |intersection| / |union|`` of the names in a quantile
    on two consecutive dates, so names that enter count as well as names
    that leave. The first date is NaN, as is a date when nobody is in the
    quantile on either side.

    Args:
        quantiles: Quantile labels, one row per date and one column per asset.
        quantile: The label to follow (e.g. 1). ``None`` (default) gives
            every quantile present in ``quantiles``.

    Returns:
        pd.Series for one quantile; for ``None``, a DataFrame with columns
        "Q1", "Q2", ... and the dates on which any quantile has a value.
    """
    _check_frame(quantiles, "quantiles")
    if quantile is not None:
        return _single_quantile_turnover(quantiles, quantile)
    table = pd.DataFrame({f"Q{int(q)}": _single_quantile_turnover(quantiles, q) for q in _labels(quantiles)})
    return table.reindex(quantiles.index).dropna(how="all")


__all__ = [
    "factor_autocorrelation", "factor_autocorrelation_decay", "factor_rank_autocorrelation",
    "quantile_turnover",
]
