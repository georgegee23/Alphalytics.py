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

from ._checks import _cells_by_group, _check_positive_int, _check_same_shape, _group_frame
from .forward import forward_returns

Alternative = Literal["two-sided", "greater", "less"]
Method = Literal["spearman", "pearson", "kendall"]
_ALTERNATIVES = ("two-sided", "greater", "less")
_METHODS = ("spearman", "pearson", "kendall")


def _check_inputs(factor: pd.DataFrame, returns: pd.DataFrame, method: str = "spearman") -> None:
    # Forward returns are built from the rows of `returns`; a factor on
    # other dates would be scored against the wrong horizon.
    _check_same_shape(factor, returns, "factor", "returns")
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")


def _check_alternative(alternative: str) -> None:
    if alternative not in _ALTERNATIVES:
        raise ValueError(f"alternative must be one of {_ALTERNATIVES}, got {alternative!r}")


def _pearson_by_row(x: pd.DataFrame, y: pd.DataFrame) -> pd.Series:
    """Pearson correlation of x and y on each row; both have the same missing cells.

    NaN on a row with fewer than two values or with a constant x or y.
    """
    x_dev = x.sub(x.mean(axis=1), axis=0)
    y_dev = y.sub(y.mean(axis=1), axis=0)
    num = (x_dev * y_dev).sum(axis=1)
    den = np.sqrt((x_dev ** 2).sum(axis=1) * (y_dev ** 2).sum(axis=1))
    # Test for a constant row on the values: rounding can leave a constant
    # row with tiny nonzero deviations that would correlate perfectly.
    flat = x.max(axis=1).eq(x.min(axis=1)) | y.max(axis=1).eq(y.min(axis=1))
    corr = (num / den.where(~flat & (den > 0))).clip(-1, 1)
    return corr.where(x.count(axis=1) >= 2)


def _within_groups(values: pd.DataFrame, groups: pd.DataFrame, method: str) -> pd.DataFrame:
    """Values made comparable only within their group on each date.

    Spearman: the rank within the group, centred and divided by the group's
    size, so every group spans the same range. Pearson: the value minus its
    group's mean. A group with one asset on a date is left out.
    """
    rows, cols, x, keys = _cells_by_group(values, groups)
    by_group = pd.Series(x).groupby(keys, sort=False)
    size = by_group.transform("size").to_numpy()
    if method == "spearman":
        result = (by_group.rank().to_numpy() - (size + 1) / 2) / size
    else:
        result = x - by_group.transform("mean").to_numpy()
    keep = size > 1
    out = np.full(values.shape, np.nan)
    out[rows[keep], cols[keep]] = result[keep]
    return pd.DataFrame(out, index=values.index, columns=values.columns)


def _cross_sectional_ic(factor: pd.DataFrame, forward: pd.DataFrame, method: str, groups) -> pd.Series:
    """Correlation across assets on each date, over the assets with both values (and a group)."""
    if groups is None:
        return factor.corrwith(forward, axis=1, method=method)
    if method == "kendall":
        raise ValueError("groups works with the spearman and pearson methods")
    both = factor.notna() & forward.notna() & groups.notna()
    x = _within_groups(factor.where(both), groups, method)
    y = _within_groups(forward.where(both), groups, method)
    return _pearson_by_row(x, y)


def information_coefficient(factor: pd.DataFrame, returns: pd.DataFrame, periods: int = 1,
    method: Method = "spearman", groups: pd.Series | pd.DataFrame | None = None) -> pd.Series:
    """Cross-sectional correlation of the factor with the returns that follow.

    At each date t, the correlation across assets between the factor at t
    and the forward return over t+1 .. t+periods, over the assets that have
    both. Spearman (the default) is the usual rank IC.

    With ``groups`` (e.g. sectors), assets are compared only with others in
    their group on the same date, so a factor gets no credit for picking
    the better group. Both the factor and the forward return are ranked
    within each group, centred and scaled by the group's size (Spearman), or
    demeaned within each group (Pearson), before the correlation is taken
    across all assets. The result is close to the average of the
    within-group ICs, weighted by group size.

    Args:
        factor: Factor values known at each date, dates x assets.
        returns: Periodic returns with the same index and columns.
        periods: Forward horizon in rows.
        method: "spearman", "pearson" or "kendall".
        groups: Group labels, as a Series by asset or, for labels that
            change through time, a DataFrame like ``factor``. Assets without
            a group, and groups with a single asset on a date, are left
            out. Not available with "kendall".

    Returns:
        IC by date, named "IC". NaN on a date with fewer than two assets
        that have both values, which includes the last ``periods`` dates,
        and on a date when either side is constant.
    """
    _check_inputs(factor, returns, method)
    _check_positive_int(periods, "periods")
    if groups is not None:
        groups = _group_frame(groups, factor)
    ic = _cross_sectional_ic(factor, forward_returns(returns, periods), method, groups)
    ic.name = "IC"
    return ic


def time_series_ic(factor: pd.DataFrame, returns: pd.DataFrame, periods: int = 1,
    method: Method = "spearman") -> pd.Series:
    """Correlation through time of each asset's factor with its forward return.

    A per-asset diagnostic rather than a test of the factor. For
    ``periods > 1`` consecutive forward returns overlap.

    Args:
        factor: Factor values known at each date, dates x assets.
        returns: Periodic returns with the same index and columns.
        periods: Forward horizon in rows.
        method: "spearman", "pearson" or "kendall".

    Returns:
        IC by asset, named "IC". NaN for an asset with fewer than two dates
        that have both values.
    """
    _check_inputs(factor, returns, method)
    _check_positive_int(periods, "periods")
    ic = factor.corrwith(forward_returns(returns, periods), axis=0, method=method)
    ic.name = "IC"
    return ic


def _overlap_t_pvalue(ic: pd.Series, overlap: int, alternative: str) -> float:
    """t-test of mean IC = 0 for ICs whose forward returns span ``overlap`` periods.

    ``ic`` has one entry per date, NaN where there is no IC. ICs up to
    ``overlap - 1`` dates apart share periods of returns, so their
    autocovariances run to lag ``overlap - 1`` and stop there. Lags count
    dates, not ICs: a date without an IC is a gap, so it does not make two
    ICs look closer than they are; a pair with a missing side adds nothing.

    The long-run variance adds those autocovariances in full
    (Hansen-Hodrick): for ICs of independent periods it estimates the true
    variance, which Newey-West's declining weights understate (by about a
    third at 26 periods). Sampling noise can make that sum zero or
    negative; Newey-West over the same lags, which cannot be negative, is
    used then.

    With ``overlap=1`` both are the ordinary one-sample t-test on the ICs
    there are: the variance uses the ``n - 1`` divisor, and the test has
    ``n - 1`` degrees of freedom.
    """
    x = ic.to_numpy(dtype=float)
    valid = ~np.isnan(x)
    n = int(valid.sum())
    dates = len(x)
    e = np.where(valid, x - x[valid].mean(), 0.0)
    lags = np.arange(1, min(overlap - 1, dates - 1) + 1)
    autocov = np.array([e[k:] @ e[:dates - k] for k in lags])
    long_run = (e @ e + 2 * autocov.sum()) / (n - 1)
    if long_run <= 0:
        long_run = (e @ e + 2 * (1 - lags / overlap) @ autocov) / (n - 1)
    if long_run <= 0:
        return np.nan
    t_stat = x[valid].mean() / np.sqrt(long_run / n)
    if alternative == "greater":
        return float(student_t.sf(t_stat, n - 1))
    if alternative == "less":
        return float(student_t.cdf(t_stat, n - 1))
    return float(2 * student_t.sf(abs(t_stat), n - 1))


def _spaced(positions: np.ndarray, gap: int) -> np.ndarray:
    """Which of the increasing ``positions`` to keep so that each is at least ``gap`` after the last kept."""
    keep, last = [], -np.inf
    for i, position in enumerate(positions):
        if position - last >= gap:
            keep.append(i)
            last = position
    return np.array(keep, dtype=int)


def _ic_stats(ic_by_date: pd.Series, alternative: str, overlap: int = 1) -> dict:
    """Summary statistics and significance tests for one series of ICs.

    ``ic_by_date`` has one entry per date, NaN where there is no IC, so
    that distances between ICs are counted in dates. ``overlap`` is the
    number of periods each IC's forward return spans: ICs fewer than
    ``overlap`` dates apart share returns, so the t-test uses
    autocovariances up to lag ``overlap - 1`` (`_overlap_t_pvalue`), and
    the rank tests use ICs at least ``overlap`` dates apart, taken in order
    from the first, which share none.
    """
    valid = ic_by_date.notna().to_numpy()
    ic = ic_by_date[valid]
    n = len(ic)
    mean = ic.mean() if n else np.nan
    std = ic.std() if n > 1 else np.nan
    spread = n > 1 and not np.isclose(std, 0, atol=1e-12)
    sample = ic.iloc[_spaced(np.flatnonzero(valid), overlap)]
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
        t_pval = _overlap_t_pvalue(ic_by_date, overlap, alternative)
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
    alternative: Alternative = "two-sided", method: Method = "spearman",
    groups: pd.Series | pd.DataFrame | None = None) -> pd.DataFrame:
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
    tests overstate significance. The t-test then uses a Hansen-Hodrick
    variance, which adds the ICs' autocovariances up to lag
    ``periods - 1`` in full (Newey-West over the same lags when that sum
    is not positive), and the Wilcoxon and sign tests use ICs at least
    ``periods`` dates apart, taken in order from the first, which share no
    returns. Distances count dates, so a date without an IC leaves a gap
    rather than bringing its neighbours closer. The descriptive columns
    use every IC. For ``periods=1`` all three are the ordinary tests.

    Args:
        factor: Factor values known at each date, dates x assets.
        returns: Periodic returns with the same index and columns.
        periods: Forward horizon in rows.
        alternative: The alternative hypothesis of the tests: "two-sided"
            (the default), "greater" (IC > 0, for a factor whose sign was
            fixed before looking at the data) or "less".
        method: "spearman", "pearson" or "kendall".
        groups: Compare assets only within these groups; see
            `information_coefficient`.

    Returns:
        One row, indexed by the horizon ("Periods").

    Raises:
        ValueError: No date has an IC.
    """
    _check_alternative(alternative)
    ic = information_coefficient(factor, returns, periods, method, groups)
    if not ic.notna().any():
        raise ValueError("No date has an IC: each needs two assets with a factor and a forward return")
    return pd.DataFrame([_ic_stats(ic, alternative, overlap=periods)], index=pd.Index([periods], name="Periods"))


def ic_decay(factor: pd.DataFrame, returns: pd.DataFrame, max_periods: int = 24, step: int = 1,
    alternative: Alternative = "two-sided", method: Method = "spearman",
    cumulative: bool = True, groups: pd.Series | pd.DataFrame | None = None) -> pd.DataFrame:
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
        returns: Periodic returns with the same index and columns.
        max_periods: The longest horizon, inclusive.
        step: Gap between horizons.
        alternative: See `ic_summary`.
        method: "spearman", "pearson" or "kendall".
        cumulative: Compounded return over the horizon (True) or the single
            return at its end (False).
        groups: Compare assets only within these groups; see
            `information_coefficient`. Groups that change through time are
            taken on the factor's date.

    Returns:
        The `ic_summary` columns, one row per horizon ("Periods"). A horizon
        with no IC has NaN statistics and 0 observations. Cumulative rows
        use the overlap-robust tests of `ic_summary`; single-period returns
        do not overlap, so marginal rows use the ordinary tests.
    """
    _check_inputs(factor, returns, method)
    _check_positive_int(max_periods, "max_periods")
    _check_positive_int(step, "step")
    _check_alternative(alternative)
    if groups is not None:
        groups = _group_frame(groups, factor)

    def _row(periods: int) -> dict:
        if cumulative:
            ic = information_coefficient(factor, returns, periods, method, groups)
            return _ic_stats(ic, alternative, overlap=periods)
        # The factor at t, moved to t+k-1, meets the one-period return at
        # t+k; its groups move with it.
        lagged = None if groups is None else groups.shift(periods - 1)
        ic = information_coefficient(factor.shift(periods - 1), returns, 1, method, lagged)
        return _ic_stats(ic, alternative)

    rows = {periods: _row(periods) for periods in range(1, max_periods + 1, step)}
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "Periods"
    return table


__all__ = ["information_coefficient", "time_series_ic", "ic_summary", "ic_decay"]
