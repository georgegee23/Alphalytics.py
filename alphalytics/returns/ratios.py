"""Risk-adjusted return ratios on a strategy's own returns.

Sharpe, Sortino, Calmar, Martin, STARR, Rachev, Omega and the tail ratio.
Ratios against a benchmark live in `alphalytics.returns.benchmark`.
"""

from typing import Literal, Union

import numpy as np
import pandas as pd

from alphalytics._deprecation import deprecated_alias, renamed_arguments
from alphalytics.utils import _infer_periods_per_year
from ._annualize import DateLike, _check_annualize
from .performance import annualized_return_since_inception
from .volatility import downside_variance
from .drawdowns import max_drawdown, ulcer_index
from .distribution import cvar

# Moved to other modules; still importable from here.
from .benchmark import treynor_ratio  # noqa: F401
from .volatility import deviation_ratio  # noqa: F401
from .distribution import tail_dispersion_ratio  # noqa: F401


def sharpe_ratio(returns: Union[pd.Series, pd.DataFrame], rfr: float = 0.0,
    periods_per_year: int = None, annualize: bool = True) -> Union[float, pd.Series]:
    """
    Sharpe ratio — mean excess return per unit of total volatility.

    Args:
        returns: A pandas Series or DataFrame of periodic returns.
        rfr: Risk-free rate per period. Defaults to 0.0.
        periods_per_year: Annualisation factor (inferred from index if None).
            Ignored when ``annualize=False``.
        annualize: If True (default), scale the per-period ratio by
            ``sqrt(periods_per_year)``. Set to False to return the raw
            per-period ratio.

    Returns:
        A float (Series input) or pd.Series (DataFrame input).
    """
    excess = returns - rfr
    std = excess.std()
    if isinstance(std, pd.Series):
        std = std.where(~np.isclose(std, 0, atol=1e-12), np.nan)
    elif std == 0 or np.isclose(std, 0, atol=1e-12):
        return np.nan

    ratio = excess.mean() / std

    if not annualize:
        return ratio

    if periods_per_year is None:
        periods_per_year = _infer_periods_per_year(returns.index)
    return ratio * np.sqrt(periods_per_year)


def sortino_ratio(returns: Union[pd.Series, pd.DataFrame], mar: float = 0.0,
    periods_per_year: int = None, ddof: int = 0,
    annualize: bool = True) -> Union[float, pd.Series]:
    """
    Sortino Ratio — mean excess return per unit of downside deviation.

    Improves on the Sharpe Ratio by penalizing only downside volatility,
    making it more appropriate for strategies with asymmetric return distributions.

    Args:
        returns: A pandas Series or DataFrame of periodic returns.
        mar (float): Minimum Acceptable Return threshold. Defaults to 0.0.
        periods_per_year (int): Annualization factor. Inferred from index if None.
            Ignored when ``annualize=False``.
        ddof (int): Degrees of freedom for downside variance. Defaults to 0,
            so the Sortino denominator is the count of finite returns.
        annualize: If True (default), scale the per-period ratio by
            ``sqrt(periods_per_year)``. Set to False to return the raw
            per-period ratio.

    Returns:
        A float (Series input) or pd.Series (DataFrame input).
        NaN when downside deviation is zero or undefined.
    """
    is_series = isinstance(returns, pd.Series)
    if is_series:
        returns = returns.to_frame()

    down_var = downside_variance(returns, mar=mar, ddof=ddof)
    down_dev = np.sqrt(down_var).replace(0, np.nan)

    mean_excess_return = returns.mean() - mar

    sortino = mean_excess_return / down_dev

    if annualize:
        if periods_per_year is None:
            periods_per_year = _infer_periods_per_year(returns.index)
        sortino = sortino * np.sqrt(periods_per_year)

    # A Series gives a scalar; a DataFrame -- even with one column -- a Series.
    return sortino.iloc[0] if is_series else sortino


def calmar_ratio(returns: Union[pd.Series, pd.DataFrame],
    periods_per_year: int | float | None = None,
    annualize: Literal["periods", "calendar"] = "periods",
    start: DateLike | None = None) -> Union[float, pd.Series]:

    """
    Calmar ratio — compounded annual return divided by the absolute maximum drawdown.

    The numerator is `annualized_return_since_inception`: the compounded growth of the
    sample raised to ``periods_per_year / n``, or with
    ``annualize="calendar"`` to ``365.25 / days`` of elapsed time.

    Args:
        returns: A pandas Series or DataFrame of periodic returns.
        periods_per_year: Annualisation factor (inferred from index if None).
            Ignored for ``"calendar"``.
        annualize: ``"periods"`` (default) or ``"calendar"``.
        start: Calendar method only: see `annualized_return_since_inception`.

    Returns:
        A float (Series input) or pd.Series (DataFrame input).
    """
    ann_ret = annualized_return_since_inception(returns, periods_per_year=periods_per_year,
        annualize=annualize, start=start)
    mdd = np.abs(max_drawdown(returns))

    if isinstance(mdd, pd.Series):
        mdd = mdd.replace(0, np.nan)
    elif mdd == 0:
        return np.nan

    return ann_ret / mdd


def martin_ratio(returns: Union[pd.Series, pd.DataFrame], rfr: float = 0.0,
    periods_per_year: int | float | None = None,
    annualize: Literal["periods", "calendar"] = "periods",
    start: DateLike | None = None) -> Union[float, pd.Series]:
    """
    Martin Ratio (a.k.a. Ulcer Performance Index) — annualised excess return
    per unit of Ulcer Index.

        Martin = (annualised return - annualised rfr) / Ulcer Index

    A drawdown-based analogue of the Sharpe ratio: the denominator is the
    root-mean-square drawdown rather than return volatility, so the metric
    rewards strategies that produce excess return without spending long
    stretches underwater. Compared to Calmar, which divides by max drawdown
    only, Martin penalises the full drawdown trajectory (depth × duration).
    The strategy return is the compounded sample return from
    `annualized_return_since_inception`, matching `calmar_ratio`. A constant per-period
    ``rfr`` is compounded as ``(1 + rfr) ** periods_per_year - 1``. With
    ``annualize="calendar"`` both are annualized over elapsed time: ``rfr``
    is compounded over the same returns and days as each column.

    Args:
        returns: A pandas Series or DataFrame of periodic returns.
        rfr: Risk-free rate per period. Defaults to 0.0.
        periods_per_year: Annualisation factor (inferred from index if None).
            Ignored for ``"calendar"``.
        annualize: ``"periods"`` (default) or ``"calendar"``.
        start: Calendar method only: see `annualized_return_since_inception`.

    Returns:
        A float (Series input) or pd.Series (DataFrame input).
        NaN where the Ulcer Index is zero (no drawdowns) or undefined.
    """
    if annualize == "calendar":
        ann_ret = annualized_return_since_inception(returns, annualize="calendar", start=start)
        # The risk-free rate earned on the same dates as each column.
        ann_rfr = annualized_return_since_inception(returns * 0 + rfr, annualize="calendar", start=start)
    else:
        _check_annualize(annualize, start)
        if periods_per_year is None:
            periods_per_year = _infer_periods_per_year(returns.index)
        ann_ret = annualized_return_since_inception(returns, periods_per_year=periods_per_year)
        ann_rfr = (1 + rfr) ** periods_per_year - 1
    ui = ulcer_index(returns)

    if isinstance(ui, pd.Series):
        ui = ui.where(~np.isclose(ui, 0, atol=1e-12), np.nan)
    elif ui == 0 or np.isclose(ui, 0, atol=1e-12):
        return np.nan

    return (ann_ret - ann_rfr) / ui


def starr(returns: Union[pd.Series, pd.DataFrame], rfr: float = 0.0,
    alpha: float = 0.95, annualize: bool = True,
    periods_per_year: int = None) -> Union[float, pd.Series]:
    """
    STARR (Stable Tail-Adjusted Return Ratio, Rachev et al.).

        STARR        = mean(r - rfr) / |CVaR_α(r)|                            (per-period)
        STARR_ann    = (R_ann - R_f_ann) / (|CVaR_α(r)| * sqrt(P))            (annualised)

    A coherent-risk analogue of the Sharpe ratio: replaces the standard
    deviation in the denominator with Conditional VaR, so dispersion above
    the mean is ignored and only worst-tail losses penalise the ratio.

    By default the result is per-period — pre-scale `rfr` to the same period
    as `returns`. With ``annualize=True`` the numerator is the geometric
    annualised excess return and the per-period CVaR magnitude is scaled by
    sqrt(P), matching the standard convention used to compare against an
    annualised Sharpe ratio. The sqrt(P) scaling is exact only for i.i.d.
    Gaussian returns; for fat-tailed series it understates the true annual
    tail risk and the metric becomes approximate.

    Args:
        returns: A pandas Series or DataFrame of periodic returns.
        rfr: Risk-free rate per period. Defaults to 0.0.
        alpha: CVaR confidence level. Defaults to 0.95 (5% tail).
        annualize: If True (default), return the annualised form. Set to
            False for the raw per-period ratio.
        periods_per_year: Annualisation factor (inferred from index if
            None). Ignored when ``annualize=False``.

    Returns:
        A float (Series input) or pd.Series (DataFrame input).
        NaN where CVaR is zero or undefined (e.g. empty tail).
    """
    es_abs = np.abs(cvar(returns, alpha=alpha))

    if isinstance(es_abs, pd.Series):
        es_abs = es_abs.where(~np.isclose(es_abs, 0, atol=1e-12), np.nan)
    elif es_abs == 0 or np.isclose(es_abs, 0, atol=1e-12):
        return np.nan

    if not annualize:
        return (returns - rfr).mean() / es_abs

    if periods_per_year is None:
        periods_per_year = _infer_periods_per_year(returns.index)

    ann_ret = annualized_return_since_inception(returns, periods_per_year=periods_per_year)
    ann_rfr = (1 + rfr) ** periods_per_year - 1
    return (ann_ret - ann_rfr) / (es_abs * np.sqrt(periods_per_year))


def rachev_ratio(returns: Union[pd.Series, pd.DataFrame],
    alpha: float = 0.95) -> Union[float, pd.Series]:
    """
    Rachev Ratio — ratio of upper-tail expected gain to lower-tail expected loss.

        Rachev = CVaR_α(gains) / |CVaR_α(losses)|

    Both tails are evaluated at the same confidence level α: the numerator is
    the mean return in the best (1 - α) fraction of observations, the
    denominator is the magnitude of the mean return in the worst (1 - α)
    fraction. A value above 1 means the average win in the upper tail
    exceeds the average loss in the lower tail.

    Conceptual sibling of `tail_ratio`, which uses tail *means* above/below
    quantile cutoffs. Rachev uses Expected Shortfall on both sides — a
    coherent risk measure — so the result is more stable in fat-tailed
    samples.

    Args:
        returns: A pandas Series or DataFrame of periodic returns.
        alpha: Confidence level applied symmetrically to both tails.
            Defaults to 0.95 (5% tail on each side).

    Returns:
        A float (Series input) or pd.Series (DataFrame input).
        NaN where either tail is empty or the loss tail magnitude is zero.
    """
    upper = -cvar(-returns, alpha=alpha)
    lower = -cvar(returns, alpha=alpha)

    if isinstance(lower, pd.Series):
        lower = lower.where(~np.isclose(lower, 0, atol=1e-12), np.nan)
    elif lower == 0 or np.isclose(lower, 0, atol=1e-12):
        return np.nan

    return upper / lower


def tail_ratio(returns: Union[pd.Series, pd.DataFrame],
    upper: float = 0.9, lower: float = 0.1) -> Union[float, pd.Series]:
    """
    Tail Gain/Loss Ratio (conditional tail expectation ratio).

    Ratio of the average upper-tail return to the absolute average lower-tail
    return:

        Tail G/L = avg(r | r > q_upper) / |avg(r | r < q_lower)|

    A value above 1 indicates the average winning tail exceeds the average
    losing tail in magnitude — a positively skewed payoff profile.

    Args:
        returns: A pandas Series or DataFrame of periodic returns.
        upper: Upper quantile threshold. Defaults to 0.9.
        lower: Lower quantile threshold. Defaults to 0.1.

    Returns:
        A float (Series input) or pd.Series (DataFrame input).
        NaN when either tail is empty or the lower-tail mean is zero.
    """
    if isinstance(returns, pd.DataFrame):
        return returns.apply(lambda col: tail_ratio(col, upper, lower))

    r = returns.dropna()
    if r.empty: return np.nan

    q_up = r.quantile(upper)
    q_lo = r.quantile(lower)

    upper_tail = r[r > q_up]
    lower_tail = r[r < q_lo]

    if upper_tail.empty or lower_tail.empty: return np.nan

    avg_up = upper_tail.mean()
    avg_lo = abs(lower_tail.mean())

    if avg_lo == 0: return np.nan
    return float(avg_up / avg_lo)


@renamed_arguments(strategy_returns="returns")
def omega_ratio(returns: Union[pd.Series, pd.DataFrame],
    mar: Union[float, pd.Series] = 0.0) -> Union[float, pd.Series]:

    """Ratio of cumulative excess gains to cumulative excess losses over MAR.

    MAR (Minimum Acceptable Return) may be a scalar per-period threshold
    (default 0.0) or a pd.Series benchmark for a relative Omega.
    Returns NaN when there are no losses.
    """

    if isinstance(returns, pd.DataFrame):
        return returns.apply(lambda col: omega_ratio(col, mar))

    if isinstance(mar, pd.Series):
        returns, mar = returns.align(mar, join='inner')

    excess = (returns - mar).dropna()
    if excess.empty: return np.nan

    gains = excess[excess > 0].sum()
    losses = abs(excess[excess < 0].sum())

    if losses == 0: return np.nan
    return float(gains / losses)


__all__ = [
    "sharpe_ratio", "sortino_ratio", "calmar_ratio", "martin_ratio", "starr",
    "rachev_ratio", "tail_ratio", "omega_ratio",
]

# Old name, kept working with a FutureWarning. It was Omega at a zero
# threshold under another name.
pain_ratio = deprecated_alias(omega_ratio, "pain_ratio")
