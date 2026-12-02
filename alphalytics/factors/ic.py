"""Information coefficient: how well a factor ranks the returns that follow it.

Every function here takes the factor as known at date t and the asset
returns as earned in each period, on the same dates. A factor value at t is
scored against the compounded return over the next ``periods`` rows,
t+1 .. t+periods (see `forward_returns`), so neither input needs shifting.
"""

from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import binomtest, kurtosis, skew, wilcoxon
from scipy.stats import t as student_t

from .forward import _check_positive_int, forward_returns

Alternative = Literal["two-sided", "greater", "less"]
_ALTERNATIVES = ("two-sided", "greater", "less")


def _check_inputs(factor: pd.DataFrame, returns: pd.DataFrame) -> None:
    if not isinstance(factor, pd.DataFrame):
        raise TypeError(f"factor must be a pd.DataFrame, got {type(factor).__name__}")
    if not isinstance(returns, pd.DataFrame):
        raise TypeError(f"returns must be a pd.DataFrame, got {type(returns).__name__}")
    # Forward returns are built from the rows of `returns`; a factor on
    # other dates would be scored against the wrong horizon.
    if not factor.index.equals(returns.index):
        raise ValueError("factor and returns must have the same index")


def _check_alternative(alternative: str) -> None:
    if alternative not in _ALTERNATIVES:
        raise ValueError(f"alternative must be one of {_ALTERNATIVES}, got {alternative!r}")


def information_coefficient(factor: pd.DataFrame, returns: pd.DataFrame, periods: int = 1,
    method: Literal["spearman", "pearson", "kendall"] = "spearman") -> pd.Series:
    """Cross-sectional correlation of the factor with the returns that follow.

    At each date t, the correlation across assets between the factor at t
    and the forward return over t+1 .. t+periods. Spearman (the default) is
    the usual rank IC.

    Args:
        factor: Factor values known at each date, dates x assets.
        returns: Periodic returns on the same dates, dates x assets.
            Assets are matched by column name.
        periods: Forward horizon in rows.
        method: Correlation method passed to pandas.

    Returns:
        IC by date, named "IC". NaN on a date with fewer than two assets
        that have both values, which includes the last ``periods`` dates.
    """
    _check_inputs(factor, returns)
    _check_positive_int(periods, "periods")
    ic = factor.corrwith(forward_returns(returns, periods), axis=1, method=method)
    ic.name = "IC"
    return ic


def time_series_ic(factor: pd.DataFrame, returns: pd.DataFrame, periods: int = 1,
    method: Literal["spearman", "pearson", "kendall"] = "spearman") -> pd.Series:
    """Correlation through time of each asset's factor with its forward return.

    A per-asset diagnostic rather than a test of the factor. For
    ``periods > 1`` consecutive forward returns overlap.

    Args:
        factor: Factor values known at each date, dates x assets.
        returns: Periodic returns on the same dates, dates x assets.
        periods: Forward horizon in rows.
        method: Correlation method passed to pandas.

    Returns:
        IC by asset, named "IC". NaN for an asset with fewer than two dates
        that have both values.
    """
    _check_inputs(factor, returns)
    _check_positive_int(periods, "periods")
    ic = factor.corrwith(forward_returns(returns, periods), axis=0, method=method)
    ic.name = "IC"
    return ic


def _newey_west_pvalue(ic: pd.Series, lags: int, alternative: str) -> float:
    """t-test of mean IC = 0 with a Newey-West (Bartlett) long-run variance.

    With ``lags=0`` this is the ordinary one-sample t-test: the variance
    uses the same ``n - 1`` divisor, and the test has ``n - 1`` degrees of
    freedom.
    """
    x = ic.to_numpy(dtype=float)
    n = len(x)
    e = x - x.mean()
    long_run = e @ e
    for k in range(1, min(lags, n - 1) + 1):
        long_run += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k])
    long_run /= n - 1
    if long_run <= 0:
        return np.nan
    t_stat = x.mean() / np.sqrt(long_run / n)
    if alternative == "greater":
        return float(student_t.sf(t_stat, n - 1))
    if alternative == "less":
        return float(student_t.cdf(t_stat, n - 1))
    return float(2 * student_t.sf(abs(t_stat), n - 1))


def _ic_stats(ic: pd.Series, alternative: str, overlap: int = 1) -> dict:
    """Summary statistics and significance tests for one series of ICs.

    ``overlap`` is the number of periods each IC's forward return spans.
    Consecutive ICs then share ``overlap - 1`` periods of returns, so the
    t-test uses Newey-West with that many lags, and the rank tests use
    every ``overlap``-th IC, which share none.
    """
    n = len(ic)
    mean = ic.mean() if n else np.nan
    std = ic.std() if n > 1 else np.nan
    spread = n > 1 and not np.isclose(std, 0, atol=1e-12)
    sample = ic.iloc[::overlap]
    positive = int((sample > 0).sum())

    if n < 2:
        t_pval = wilcoxon_pval = np.nan
    elif not spread:
        # A constant IC has an infinite t-statistic, which SciPy reports
        # with a warning and lost precision.
        rejects = ((alternative == "greater" and mean > 0)
                   or (alternative == "less" and mean < 0)
                   or (alternative == "two-sided" and mean != 0))
        t_pval = wilcoxon_pval = 0.0 if rejects else 1.0
    else:
        t_pval = _newey_west_pvalue(ic, overlap - 1, alternative)
        wilcoxon_pval = (float(wilcoxon(sample, alternative=alternative, zero_method="wilcox").pvalue)
                         if len(sample) > 1 and sample.ne(0).any() else np.nan)

    return {
        "Mean": mean,
        "Std": std,
        "ICIR": mean / std if spread else np.nan,
        "Skew": float(skew(ic)) if spread else np.nan,
        "Kurtosis": float(kurtosis(ic)) if spread else np.nan,
        "T P-Value": t_pval,
        "Wilcoxon P-Value": wilcoxon_pval,
        "IC > 0": (ic > 0).mean() if n else np.nan,
        "Sign P-Value": (binomtest(positive, len(sample), p=0.5, alternative=alternative).pvalue
                         if len(sample) else np.nan),
        "Observations": n,
    }


def ic_summary(factor: pd.DataFrame, returns: pd.DataFrame, periods: int = 1,
    alternative: Alternative = "greater",
    method: Literal["spearman", "pearson", "kendall"] = "spearman") -> pd.DataFrame:
    """Mean, dispersion and significance of the information coefficient.

    Columns:

    - Mean, Std: of the IC by date.
    - ICIR: Mean / Std, the IC information ratio (per period, not annualized).
    - Skew, Kurtosis: of the IC by date (excess kurtosis).
    - T P-Value: t-test of mean IC against 0.
    - Wilcoxon P-Value: signed-rank test of the IC against 0.
    - IC > 0: share of dates with a positive IC.
    - Sign P-Value: binomial test of the share of positive ICs against 1/2.
    - Observations: dates with an IC.

    For ``periods > 1`` the forward returns of consecutive dates overlap by
    ``periods - 1`` rows, so neighbouring ICs are correlated and ordinary
    tests overstate significance. The t-test then uses a Newey-West
    variance with ``periods - 1`` lags, and the Wilcoxon and sign tests use
    every ``periods``-th IC, starting from the first, which share no
    returns. The descriptive columns use every IC. For ``periods=1`` all
    three are the ordinary tests.

    Args:
        factor: Factor values known at each date, dates x assets.
        returns: Periodic returns on the same dates, dates x assets.
        periods: Forward horizon in rows.
        alternative: The alternative hypothesis of the tests: "greater"
            (IC > 0, the default), "less" (for a factor expected to rank
            backwards) or "two-sided".
        method: Correlation method passed to pandas.

    Returns:
        One row, indexed by the horizon ("Periods").

    Raises:
        ValueError: No date has an IC.
    """
    _check_alternative(alternative)
    ic = information_coefficient(factor, returns, periods, method).dropna()
    if ic.empty:
        raise ValueError("No date has an IC: each needs two assets with a factor and a forward return")
    return pd.DataFrame([_ic_stats(ic, alternative, overlap=periods)], index=pd.Index([periods], name="Periods"))


def ic_decay(factor: pd.DataFrame, returns: pd.DataFrame, max_periods: int = 24, step: int = 1,
    alternative: Alternative = "greater",
    method: Literal["spearman", "pearson", "kendall"] = "spearman",
    cumulative: bool = True) -> pd.DataFrame:
    """IC statistics at each horizon from 1 to ``max_periods``.

    Two ways to read "horizon k":

    - ``cumulative=True`` (default): the factor against the compounded
      return over the next k periods, i.e. `ic_summary` with
      ``periods=k``. A factor whose signal persists shows a mean IC that
      grows with k simply because more periods of the same edge add up.
    - ``cumulative=False``: the factor against the single return k periods
      ahead (at t+k only). This is the factor's marginal information about
      period k, and shows directly when the signal has faded: the lag at
      which its mean IC reaches 0 is how long a position stays useful.

    Args:
        factor: Factor values known at each date, dates x assets.
        returns: Periodic returns on the same dates, dates x assets.
        max_periods: The longest horizon, inclusive.
        step: Gap between horizons.
        alternative: See `ic_summary`.
        method: Correlation method passed to pandas.
        cumulative: Compounded return over the horizon (True) or the single
            return at its end (False).

    Returns:
        The `ic_summary` columns, one row per horizon ("Periods"). A horizon
        with no IC has NaN statistics and 0 observations. Cumulative rows
        use the overlap-robust tests of `ic_summary`; single-period returns
        do not overlap, so marginal rows use the ordinary tests.
    """
    _check_inputs(factor, returns)
    _check_positive_int(max_periods, "max_periods")
    _check_positive_int(step, "step")
    _check_alternative(alternative)

    def _row(periods: int) -> dict:
        if cumulative:
            ic = information_coefficient(factor, returns, periods, method)
            return _ic_stats(ic.dropna(), alternative, overlap=periods)
        # The factor at t, moved to t+k-1, meets the one-period return at t+k.
        ic = information_coefficient(factor.shift(periods - 1), returns, 1, method)
        return _ic_stats(ic.dropna(), alternative)

    rows = {periods: _row(periods) for periods in range(1, max_periods + 1, step)}
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "Periods"
    return table


__all__ = ["information_coefficient", "time_series_ic", "ic_summary", "ic_decay"]
