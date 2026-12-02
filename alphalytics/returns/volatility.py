"""Volatility: total, downside and upside dispersion, and vol-of-vol."""

from typing import Union

import numpy as np
import pandas as pd

from alphalytics._deprecation import deprecated_alias
from alphalytics.utils import _infer_periods_per_year
from .rolling import rolling_volatility


def annualized_volatility(returns: Union[pd.Series, pd.DataFrame], periods_per_year: int = None, ddof: int = 1):
    """
    Calculates the annualized standard deviation of returns.

    Parameters:
    returns: A pandas Series or DataFrame of periodic returns.
    periods_per_year (int, optional): Trading periods in a year. Inferred if None.
    ddof (int): Delta Degrees of Freedom. Defaults to 1 for sample standard deviation.
    """
    if periods_per_year is None:
        periods_per_year = _infer_periods_per_year(returns.index)
        
    # Explicitly pass ddof to the pandas .std() method
    return returns.std(ddof=ddof) * np.sqrt(periods_per_year)


def vol_of_vol(returns: Union[pd.Series, pd.DataFrame], window: int,
    periods_per_year: int = None, ddof: int = 1, normalized: bool = True
    ) -> Union[float, pd.Series]:
    """
    Volatility of volatility — dispersion of the rolling volatility series.

        VolOfVol Ratio = std(sigma_t) / mean(sigma_t)   if normalized=True (default)
        VolOfVol       = std(sigma_t)                   if normalized=False

    sigma_t is the annualized rolling volatility from `rolling_volatility`.
    The normalized form is the coefficient of variation of rolling vol —
    unitless and comparable across strategies with different absolute risk
    levels — and is the default since cross-strategy comparison is the
    typical use case.

    Args:
        returns: A pandas Series or DataFrame of periodic returns.
        window (int): Rolling window size used to compute sigma_t.
        periods_per_year (int, optional): Annualization factor. Inferred if None.
        ddof (int): Delta Degrees of Freedom for both the rolling std and the
            outer std. Defaults to 1.
        normalized (bool): If True, return std(sigma_t) / mean(sigma_t).
            Defaults to True.

    Returns:
        A float (Series input) or pd.Series (DataFrame input).
        NaN when the rolling-vol series is too short for the outer std, or
        (normalized=True) when mean(sigma_t) is zero.
    """
    rol_vol = rolling_volatility(returns, window=window,
        periods_per_year=periods_per_year, ddof=ddof)

    sigma_std = rol_vol.std(ddof=ddof)

    if not normalized:
        return sigma_std

    sigma_mean = rol_vol.mean()

    if isinstance(sigma_mean, pd.Series):
        return sigma_std / sigma_mean.where(sigma_mean != 0)

    if pd.isna(sigma_mean) or sigma_mean == 0:
        return np.nan
    return float(sigma_std / sigma_mean)


def _semi_variance(returns: Union[pd.Series, pd.DataFrame], mar: float, ddof: int,
    side: str) -> Union[float, pd.Series]:
    """Second moment of returns on one side of ``mar``.

    The denominator is the count of finite returns in each column, minus
    ``ddof``. Missing rows are not observations. ``side="down"`` zeros out
    returns above ``mar``; ``side="up"`` zeros out returns below it.
    """
    if isinstance(returns, pd.Series):
        frame = returns.to_frame()
    elif isinstance(returns, pd.DataFrame):
        frame = returns
    else:
        raise TypeError(f"returns must be a pd.Series or pd.DataFrame, got {type(returns).__name__}")

    valid = frame.notna().sum()
    centered = frame - mar
    if side == "down":
        deviations = centered.clip(upper=0)
    else:
        deviations = centered.clip(lower=0)

    denom = (valid - ddof).where(valid > ddof)
    result = (deviations ** 2).sum() / denom
    # A Series gives a scalar; a DataFrame -- even with one column -- a Series.
    return result.iloc[0] if isinstance(returns, pd.Series) else result


def downside_variance(returns: Union[pd.Series, pd.DataFrame], mar: float = 0.0, ddof: int = 0) -> Union[float, pd.Series]:
    """
    Downside variance — volatility of returns below the MAR.

    Only penalizes returns that fall below the Minimum Acceptable Return (MAR).
    The denominator is the count of finite observations (not just downside
    periods), which is the Sortino convention. The default ``ddof`` is 0,
    so that denominator is ``n``.

    Args:
        returns: A pandas Series or DataFrame of periodic returns.
        mar (float): Minimum Acceptable Return threshold. Defaults to 0.0.
        ddof (int): Degrees of freedom for the variance denominator. Defaults to 0.

    Returns:
        A float (Series input) or pd.Series (DataFrame input).
        NaN when observations are insufficient (finite n <= ddof or n == 0).
    """
    return _semi_variance(returns, mar=mar, ddof=ddof, side="down")


def annualized_downside_deviation(returns: Union[pd.Series, pd.DataFrame], mar: float = 0.0,
    ddof: int = 0, periods_per_year: int = None) -> Union[float, pd.Series]:
    """
    Annualized downside deviation (square root of annualized downside variance).

    Args:
        returns: A pandas Series or DataFrame of periodic returns.
        mar (float): Minimum Acceptable Return threshold. Defaults to 0.0.
        ddof (int): Degrees of freedom for the variance denominator. Defaults to 0.
        periods_per_year (int, optional): Trading periods in a year. Inferred if None.

    Returns:
        A float (Series input) or pd.Series (DataFrame input).
        NaN when observations are insufficient (finite n <= ddof or n == 0).
    """
    if periods_per_year is None:
        periods_per_year = _infer_periods_per_year(returns.index)

    return np.sqrt(downside_variance(returns, mar=mar, ddof=ddof) * periods_per_year)


def upside_variance(returns: Union[pd.Series, pd.DataFrame], mar: float = 0.0, ddof: int = 0) -> Union[float, pd.Series]:
    """
    Upside variance — volatility of returns above the MAR.

    Mirror of `downside_variance`. Only counts returns that exceed the
    Minimum Acceptable Return (MAR). The denominator is the count of finite
    observations (not just upside periods), the same denominator as
    `downside_variance`.

    Args:
        returns: A pandas Series or DataFrame of periodic returns.
        mar (float): Minimum Acceptable Return threshold. Defaults to 0.0.
        ddof (int): Degrees of freedom for the variance denominator. Defaults to 0.

    Returns:
        A float (Series input) or pd.Series (DataFrame input).
        NaN when observations are insufficient (finite n <= ddof or n == 0).
    """
    return _semi_variance(returns, mar=mar, ddof=ddof, side="up")


def annualized_upside_deviation(returns: Union[pd.Series, pd.DataFrame], mar: float = 0.0,
    ddof: int = 0, periods_per_year: int = None) -> Union[float, pd.Series]:
    """
    Annualized upside deviation (square root of annualized upside variance).

    Mirror of `annualized_downside_deviation`. Useful as the numerator in
    upside-vs-downside dispersion comparisons that share the Sortino-
    convention denominator (total N).

    Args:
        returns: A pandas Series or DataFrame of periodic returns.
        mar (float): Minimum Acceptable Return threshold. Defaults to 0.0.
        ddof (int): Degrees of freedom for the variance denominator. Defaults to 0.
        periods_per_year (int, optional): Trading periods in a year. Inferred if None.

    Returns:
        A float (Series input) or pd.Series (DataFrame input).
        NaN when observations are insufficient (finite n <= ddof or n == 0).
    """
    if periods_per_year is None:
        periods_per_year = _infer_periods_per_year(returns.index)

    return np.sqrt(upside_variance(returns, mar=mar, ddof=ddof) * periods_per_year)


def variance_ratio(returns: Union[pd.Series, pd.DataFrame], mar: float = 0.0, ddof: int = 1) -> Union[float, pd.Series]:
    """
    Variance ratio — semi-variance divided by total variance.

        VR = downside_variance / var(returns)

    The share of total return dispersion attributable to moves below the MAR.
    A complement to skewness for assessing asymmetry of the risk profile:
    higher values indicate downside moves dominate total volatility.

    Both numerator and denominator use the same ddof. The numerator follows
    the Sortino convention (denominator = n - ddof, total observations), so
    with mar = mean(returns) the ratio is bounded in [0, 1]; with mar = 0
    (default) it can exceed 1 when the mean is sufficiently negative.

    Args:
        returns: A pandas Series or DataFrame of periodic returns.
        mar (float): Minimum Acceptable Return threshold. Defaults to 0.0.
        ddof (int): Degrees of freedom. Defaults to 1.

    Returns:
        A float (Series input) or pd.Series (DataFrame input).
        NaN when total variance is zero or observations are insufficient.
    """
    if not isinstance(returns, (pd.Series, pd.DataFrame)):
        raise TypeError(f"returns must be a pd.Series or pd.DataFrame, got {type(returns).__name__}")

    down_var = downside_variance(returns, mar=mar, ddof=ddof)
    total_var = returns.var(ddof=ddof)

    if isinstance(total_var, pd.Series):
        return down_var / total_var.where(total_var != 0)

    if pd.isna(total_var) or total_var == 0:
        return np.nan
    return float(down_var / total_var)


def deviation_ratio(returns: Union[pd.Series, pd.DataFrame],
    mar: float = 0.0, ddof: int = 0) -> Union[float, pd.Series]:
    """
    Upside / Downside Deviation Ratio (UD/DD).

        UD/DD = sqrt(upside_variance) / sqrt(downside_variance)

    Ratio of upside deviation to downside deviation relative to the MAR.
    Values above 1 indicate upside dispersion exceeds downside dispersion —
    a positively-skewed risk profile.

    Both sides use the Sortino convention (denominator = N - ddof) via
    `upside_variance` and `downside_variance`, so the ratio simplifies to
    sqrt( sum((r - mar)₊²) / sum((mar - r)₊²) ).

    Args:
        returns: A pandas Series or DataFrame of periodic returns.
        mar: Minimum Acceptable Return threshold. Defaults to 0.0.
        ddof (int): Degrees of freedom shared by both variances. Defaults to 0.

    Returns:
        A float (Series input) or pd.Series (DataFrame input).
        NaN when downside variance is zero or observations are insufficient.
    """
    up_var = upside_variance(returns, mar=mar, ddof=ddof)
    dn_var = downside_variance(returns, mar=mar, ddof=ddof)

    if isinstance(dn_var, pd.Series):
        return np.sqrt(up_var / dn_var.where(dn_var > 0))

    if pd.isna(dn_var) or dn_var == 0:
        return np.nan
    return float(np.sqrt(up_var / dn_var))


__all__ = [
    "annualized_volatility", "vol_of_vol",
    "downside_variance", "annualized_downside_deviation",
    "upside_variance", "annualized_upside_deviation",
    "variance_ratio", "deviation_ratio",
]

# Old names, kept working with a FutureWarning.
annual_std = deprecated_alias(annualized_volatility, "annual_std")
ann_downside_deviation = deprecated_alias(annualized_downside_deviation, "ann_downside_deviation")
ann_upside_deviation = deprecated_alias(annualized_upside_deviation, "ann_upside_deviation")
