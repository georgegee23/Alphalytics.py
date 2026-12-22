"""The shape of the return distribution: tail risk, skew, and normality."""

import warnings
from typing import Optional, Union

import numpy as np
import pandas as pd
from scipy import stats
from alphalytics.utils import _checks_dates


@_checks_dates
def cvar(returns: Union[pd.Series, pd.DataFrame],
    alpha: float = 0.95) -> Union[float, pd.Series]:
    """
    Historical Conditional Value-at-Risk (Expected Shortfall).

        CVaR_α = E[ r | r <= q_(1-α) ]

    The mean return in the worst (1 - α) tail of the empirical distribution.
    Returned in the same sign convention as the input — losses come out
    negative (e.g. a CVaR of -0.04 means the expected loss in the worst-tail
    scenario is 4%).

    No distributional assumption: this is the historical/empirical estimator,
    appropriate for fat-tailed return series where Gaussian VaR understates
    risk.

    Args:
        returns: A pandas Series or DataFrame of periodic returns.
        alpha: Confidence level. Defaults to 0.95 (5% tail).

    Returns:
        A float (Series input) or pd.Series (DataFrame input).
        NaN where the series is empty.
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    if isinstance(returns, pd.DataFrame):
        return returns.apply(lambda col: cvar(col, alpha))

    r = returns.dropna()
    if r.empty: return np.nan

    # The largest observation at or below the quantile. 1 - 0.9 is a hair
    # under 0.1, so a quantile that lands on an observation must be allowed
    # for rounding or that observation is lost.
    position = int((len(r) - 1) * (1 - alpha) + 1e-9)
    threshold = np.sort(r.to_numpy())[position]
    return float(r[r <= threshold].mean())


@_checks_dates
def anderson_darling_pvalue(returns: Union[pd.Series, pd.DataFrame]) -> Union[float, pd.Series]:
    """
    Anderson-Darling test for normality — returns the p-value.

    Tests the null hypothesis that returns are drawn from a normal
    distribution. Small p-values (< 0.05) indicate rejection — the empirical
    distribution deviates from normal more than chance would explain. The
    AD statistic puts extra weight on the tails, so it is particularly
    sensitive to fat-tailed deviations.

    The p-value is computed from the modified statistic via the
    D'Agostino & Stephens (1986) piecewise approximation, which is the
    standard closed-form mapping used in most statistical packages.

    Args:
        returns: A pandas Series or DataFrame of periodic returns.

    Returns:
        A float (Series input) or pd.Series (DataFrame input) of p-values
        in [0, 1]. NaN where the series has fewer than 8 observations
        (the regime where the approximation is unreliable).
    """
    if isinstance(returns, pd.DataFrame):
        return returns.apply(anderson_darling_pvalue)

    r = returns.dropna()
    n = len(r)
    if n < 8: return np.nan

    with warnings.catch_warnings():
        # SciPy is changing how anderson reports p-values; only the statistic is used here.
        warnings.simplefilter("ignore", FutureWarning)
        a2 = stats.anderson(r.values, dist="norm").statistic
    a2_mod = a2 * (1 + 0.75 / n + 2.25 / n ** 2)

    if a2_mod >= 0.6:
        # The quadratic turns back up at its vertex (about 153, where p is
        # already 1e-190), so a larger statistic keeps the value there.
        a2_mod = min(a2_mod, 5.709 / (2 * 0.0186))
        p = np.exp(1.2937 - 5.709 * a2_mod + 0.0186 * a2_mod ** 2)
    elif a2_mod >= 0.34:
        p = np.exp(0.9177 - 4.279 * a2_mod - 1.38 * a2_mod ** 2)
    elif a2_mod >= 0.2:
        p = 1 - np.exp(-8.318 + 42.796 * a2_mod - 59.938 * a2_mod ** 2)
    else:
        p = 1 - np.exp(-13.436 + 101.14 * a2_mod - 223.73 * a2_mod ** 2)

    return float(np.clip(p, 0.0, 1.0))


@_checks_dates
def bowley_skewness(returns: Union[pd.Series, pd.DataFrame],
    q: float = 0.25) -> Union[float, pd.Series]:
    """
    Bowley (quartile-based) skewness coefficient.

        Bowley = (Q_{1-q} + Q_q - 2 * median) / (Q_{1-q} - Q_q)

    Robust, quantile-based skewness measure bounded in [-1, 1]. Negative
    values indicate a left-skewed (downside-heavy) distribution; positive
    values indicate a right-skewed distribution. Less sensitive to outliers
    than the third-moment skewness, since it depends only on the inter-quartile
    spread and the median.

    Args:
        returns: A pandas Series or DataFrame of periodic returns.
        q: Lower-tail quantile defining the spread. Defaults to 0.25
            (classic Bowley using Q1, Q2, Q3). Pass a smaller value
            (e.g. 0.10) for the Hinkley generalization that puts more
            weight on the tails.

    Returns:
        A float (Series input) or pd.Series (DataFrame input).
        NaN when the inter-quantile range is zero or observations are
        insufficient.
    """
    if not 0 < q < 0.5:
        raise ValueError(f"q must be in (0, 0.5), got {q}")

    if isinstance(returns, pd.DataFrame):
        return returns.apply(lambda col: bowley_skewness(col, q=q))

    r = returns.dropna()
    if len(r) < 3: return np.nan

    q_lo, median, q_hi = r.quantile([q, 0.5, 1 - q]).values
    iqr = q_hi - q_lo
    if iqr <= 0: return np.nan

    return float((q_hi + q_lo - 2 * median) / iqr)


@_checks_dates
def tail_count(returns: Union[pd.Series, pd.DataFrame],
    tail: str = "left", quantile: float = 0.05) -> Union[int, pd.Series]:
    """
    Count of observations beyond an empirical tail quantile.

        N_left  = #{ r_t : r_t < Q(quantile) }
        N_right = #{ r_t : r_t > Q(1 - quantile) }

    Distribution-free tail-mass diagnostic. NaNs are dropped before the
    quantile is estimated, so the count reflects the observed sample only.
    The strict inequality means observations exactly on the boundary are
    excluded, so for continuous data the count is approximately
    ``quantile * n``; ties at the cutoff (common with discretized or
    rounded data) can produce a smaller count.

    Args:
        returns: A pandas Series or DataFrame of periodic returns.
        tail: ``"left"`` (default) for the loss tail, ``"right"`` for the
            gain tail.
        quantile: Tail cutoff in (0, 0.5). Defaults to 0.05 (5% / 95%).

    Returns:
        An int (Series input) or pd.Series of ints (DataFrame input).
        0 when the series is empty.
    """
    if tail not in ("left", "right"):
        raise ValueError(f"tail must be 'left' or 'right', got {tail!r}")
    if not 0 < quantile < 0.5:
        raise ValueError(f"quantile must be in (0, 0.5), got {quantile}")

    if isinstance(returns, pd.DataFrame):
        return returns.apply(lambda col: tail_count(col, tail=tail, quantile=quantile))

    r = returns.dropna()
    if r.empty: return 0

    if tail == "left":
        threshold = r.quantile(quantile)
        return int((r < threshold).sum())

    threshold = r.quantile(1 - quantile)
    return int((r > threshold).sum())


@_checks_dates
def tail_index(returns: Union[pd.Series, pd.DataFrame],
    tail: str = "left", k: Optional[int] = None,
    frac: float = 0.1) -> Union[float, pd.Series]:
    """
    Hill estimator of the tail index ``α`` for a return distribution.

    For a power-law tail ``P(|R| > x) ~ x^{-α}``, the tail index α
    quantifies how fast the tail decays — *smaller α means a heavier
    tail* (more mass in extreme outcomes). Typical equity returns sit
    around α ≈ 3-5; values below ~3 imply infinite kurtosis, below ~2
    imply infinite variance.

    The Hill estimator is computed on the ``k`` largest tail magnitudes:

        ξ̂_H = (1/k) Σ_{i=1}^{k} ln(X_{(i)} / X_{(k+1)}),    α̂ = 1 / ξ̂_H

    where X_{(1)} ≥ X_{(2)} ≥ … are the sorted absolute tail values
    (losses for ``tail="left"``, gains for ``tail="right"``).

    Args:
        returns: A pandas Series or DataFrame of periodic returns.
        tail: ``"left"`` (default) for the loss tail, ``"right"`` for
            the gain tail.
        k: Number of order statistics used in the estimator. If ``None``,
            defaults to ``max(10, int(frac * n_tail))``, where ``n_tail``
            is the count of strictly negative (or positive) observations.
        frac: Fraction of tail observations to use when ``k`` is None.
            Defaults to ``0.1`` (top 10% of the chosen tail).

    Returns:
        A float (Series input) or pd.Series (DataFrame input). NaN when
        the chosen tail has too few observations or the estimator
        degenerates (non-positive ξ̂).
    """
    if tail not in ("left", "right"):
        raise ValueError(f"tail must be 'left' or 'right', got {tail!r}")
    if not 0 < frac < 1:
        raise ValueError(f"frac must be in (0, 1), got {frac}")

    if isinstance(returns, pd.DataFrame):
        return returns.apply(lambda col: tail_index(col, tail=tail, k=k, frac=frac))

    r = returns.dropna().values
    if len(r) < 20: return np.nan

    if tail == "left":
        tail_vals = -r[r < 0]
    else:
        tail_vals = r[r > 0]

    n_tail = len(tail_vals)
    if n_tail < 11: return np.nan

    x = np.sort(tail_vals)[::-1]

    k_use = int(k) if k is not None else max(10, int(frac * n_tail))
    k_use = min(k_use, n_tail - 1)
    if k_use < 5: return np.nan

    threshold = x[k_use]
    if threshold <= 0: return np.nan

    xi = float(np.mean(np.log(x[:k_use] / threshold)))
    if xi <= 0: return np.nan

    return 1.0 / xi


@_checks_dates
def tail_dispersion_ratio(returns: Union[pd.Series, pd.DataFrame],
    upper: float = 0.9, lower: float = 0.1) -> Union[float, pd.Series]:
    """
    Tail Dispersion Ratio — std of upper-tail returns ÷ std of lower-tail returns.

        Tail Dispersion = std(r | r > q_upper) / std(r | r < q_lower)

    Quantile-cutoff counterpart to `deviation_ratio`: measures how spread-out
    the extreme returns are within each tail. A value above 1 indicates the
    upper tail is more dispersed (fatter right tail) than the lower tail.

    Complements `tail_ratio`, which compares tail *means* at the same cutoffs;
    `tail_dispersion_ratio` compares tail *spreads*.

    Args:
        returns: A pandas Series or DataFrame of periodic returns.
        upper: Upper quantile threshold. Defaults to 0.9.
        lower: Lower quantile threshold. Defaults to 0.1.

    Returns:
        A float (Series input) or pd.Series (DataFrame input).
        NaN when either tail has fewer than 2 observations or the lower-tail
        std is zero.
    """
    if isinstance(returns, pd.DataFrame):
        return returns.apply(lambda col: tail_dispersion_ratio(col, upper, lower))

    r = returns.dropna()
    if r.empty: return np.nan

    q_up = r.quantile(upper)
    q_lo = r.quantile(lower)

    upper_tail = r[r > q_up]
    lower_tail = r[r < q_lo]

    if len(upper_tail) < 2 or len(lower_tail) < 2: return np.nan

    up_std = upper_tail.std(ddof=1)
    lo_std = lower_tail.std(ddof=1)

    if lo_std == 0: return np.nan
    return float(up_std / lo_std)


__all__ = [
    "cvar", "anderson_darling_pvalue", "bowley_skewness",
    "tail_count", "tail_index", "tail_dispersion_ratio",
]
