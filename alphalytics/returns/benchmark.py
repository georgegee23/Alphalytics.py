"""Strategy against a benchmark: CAPM beta and alpha, Treynor, active return,
tracking error and the information ratio."""

from typing import Union

import numpy as np
import pandas as pd

from alphalytics.utils import _checks_dates, _infer_periods_per_year


@_checks_dates
def beta(returns: pd.DataFrame, benchmark: pd.Series) -> pd.Series:
    """
    Calculates beta for multiple strategies against a benchmark.

    Beta = Cov(Strategy, Benchmark) / Var(Benchmark) using sample statistics (ddof=1).
    Requires at least 2 observations; otherwise returns NaN for each strategy.

    Args:
        returns (pd.DataFrame): Periodic returns of the strategies (columns = strategy names).
        benchmark (pd.Series): Periodic returns of the benchmark.

    Returns:
        pd.Series: Beta for each strategy.

    Raises:
        ValueError: If returns and benchmark do not share the same index.
    """
    if not returns.index.equals(benchmark.index):
        raise ValueError(
            "returns and benchmark must share the same index. "
            "Align them before calling beta()."
        )

    betas = {}
    for col in returns.columns:
        # Pairwise: a gap in one strategy does not shrink the others,
        # and the covariance and benchmark variance share one sample size.
        pair = pd.concat([returns[col], benchmark], axis=1).dropna()
        if len(pair) < 2:
            betas[col] = np.nan
            continue
        y = pair.iloc[:, 0]
        x = pair.iloc[:, 1]
        bm_variance = x.var(ddof=1)
        if bm_variance == 0 or np.isclose(bm_variance, 0, atol=1e-15):
            betas[col] = np.nan
            continue
        betas[col] = y.cov(x) / bm_variance

    return pd.Series(betas, index=returns.columns, dtype=float)


@_checks_dates
def bull_bear_beta(returns: pd.DataFrame, benchmark: pd.Series) -> pd.DataFrame:
    """
    Bull Market Beta (benchmark > 0) and Bear Market Beta (benchmark < 0)
    for each strategy.

    Computed on the common overlapping period only, so all strategies are
    comparable. Zero-return benchmark periods are excluded from both regimes.
    NaN is returned for a regime with fewer than 2 observations.

    Args:
        returns (pd.DataFrame): Periodic returns, one column per strategy.
        benchmark (pd.Series): Periodic benchmark returns.

    Returns:
        pd.DataFrame: Bull Beta and Bear Beta per strategy (index = strategy names).

    Raises:
        TypeError: If inputs are not the expected pandas types.
    """
    if not isinstance(returns, pd.DataFrame):
        raise TypeError(f"returns must be a pd.DataFrame, got {type(returns).__name__}")
    if not isinstance(benchmark, pd.Series):
        raise TypeError(f"benchmark must be a pd.Series, got {type(benchmark).__name__}")

    combined = pd.concat([returns, benchmark.rename("__benchmark__")], axis=1).dropna()

    if combined.empty:
        return pd.DataFrame(
            {"Bull Beta": np.nan, "Bear Beta": np.nan},
            index=returns.columns,
        )

    aligned_returns = combined[returns.columns]
    aligned_bench   = combined["__benchmark__"]

    bull_periods = aligned_bench > 0
    bear_periods = aligned_bench < 0

    bull_beta = beta(aligned_returns[bull_periods], aligned_bench[bull_periods])
    bear_beta = beta(aligned_returns[bear_periods], aligned_bench[bear_periods])

    return pd.DataFrame({"Bull Beta": bull_beta, "Bear Beta": bear_beta})


@_checks_dates
def capm_table(returns: pd.DataFrame, benchmark: pd.Series = None, periods_per_year: int = None,
               rfr: float = 0.0) -> pd.DataFrame:
    """
    Calculates CAPM Beta and Annualized Alpha for multiple strategies simultaneously.

        Periodic Alpha = mean(r - rfr) - Beta * mean(b - rfr)

    Args:
        returns (pd.DataFrame): Periodic returns of the strategies.
        benchmark (pd.Series, optional): Periodic returns of the benchmark.
                                         Defaults to an equal-weight average of all strategies.
        periods_per_year (int, optional): Periods per year (e.g., 252 for daily, 12 for monthly).
                                Inferred from the returns' index when None.
        rfr (float): Risk-free rate per period. Defaults to 0.0, which credits (1 - Beta) * rfr
                                to alpha: a fund half in cash looks skilled when cash pays well.

    Benchmark alignment follows the same contract as beta(): returns and
    benchmark must share the same index. Annualized Alpha uses the linear
    Jensen's-alpha convention (Periodic Alpha * periods_per_year).

    Returns:
        pd.DataFrame: A summary table with Beta, Periodic Alpha, and Annualized Alpha for each strategy.

    Raises:
        TypeError: If inputs are not the expected pandas types.
        ValueError: If returns is empty, or returns and benchmark do not share the same index.
    """
    # 1. Validate inputs
    if not isinstance(returns, pd.DataFrame):
        raise TypeError(f"returns must be a pd.DataFrame, got {type(returns).__name__}")

    if returns.empty:
        raise ValueError("returns cannot be empty")

    if benchmark is None:
        benchmark = returns.mean(axis=1)
        benchmark.name = "Benchmark"
    elif not isinstance(benchmark, pd.Series):
        raise TypeError(f"benchmark must be a pd.Series, got {type(benchmark).__name__}")

    if not returns.index.equals(benchmark.index):
        raise ValueError(
            "returns and benchmark must share the same index. "
            "Align them before calling capm_table()."
        )

    if periods_per_year is None:
        periods_per_year = _infer_periods_per_year(returns.index)

    # 2. Align data and drop periods with missing values
    data = pd.concat([returns, benchmark.rename("__benchmark__")], axis=1).dropna()
    aligned_returns = data[returns.columns]
    aligned_bench = data["__benchmark__"]

    empty_result = pd.DataFrame(
        {"Beta": np.nan, "Periodic Alpha": np.nan, "Annualized Alpha": np.nan},
        index=returns.columns,
    )
    if len(data) < 2:
        return empty_result

    # 3. Beta (reuses the validated, zero-variance-guarded implementation)
    betas = beta(aligned_returns, aligned_bench)

    # Calculate Periodic Alpha, then Annualize it
    # Annualized Alpha = Periodic Alpha * Periods per Year
    periodic_alphas = (aligned_returns.mean() - rfr) - betas * (aligned_bench.mean() - rfr)
    annualized_alphas = periodic_alphas * periods_per_year

    # 4. Format Output
    capm_df = pd.DataFrame({
        "Beta": betas,
        "Periodic Alpha": periodic_alphas,
        "Annualized Alpha": annualized_alphas
    })

    return capm_df


@_checks_dates
def treynor_ratio(returns: Union[pd.Series, pd.DataFrame], benchmark: pd.Series,
    rfr: float = 0.0, periods_per_year: int = None,
    annualize: bool = True) -> Union[float, pd.Series]:
    """
    Treynor ratio — excess return per unit of systematic risk.

        Treynor = mean(r - rfr) / β                       (per-period)
                = (mean(r - rfr) * periods_per_year) / β  (annualised)

    Where β is the strategy's beta to the benchmark (sample covariance with
    ddof=1). Unlike the Sharpe ratio, the denominator is systematic risk
    only, so Treynor rewards strategies that earn excess return without
    taking on additional market exposure. Annualisation is linear (not
    sqrt) because β is dimensionless — only the numerator scales.

    Inputs are aligned on their common index and rows with NaNs are dropped
    before computing both the mean excess return and beta.

    Args:
        returns: A pandas Series or DataFrame of periodic returns.
        benchmark: Periodic returns of the benchmark.
        rfr: Risk-free rate per period. Defaults to 0.0.
        periods_per_year: Annualisation factor (inferred from index if None).
            Ignored when ``annualize=False``.
        annualize: If True (default), scale the per-period ratio by
            ``periods_per_year``. Set to False to return the raw
            per-period ratio.

    Returns:
        A float (Series input) or pd.Series (DataFrame input).
        NaN where beta is zero, undefined, or the benchmark is flat.
    """
    if not isinstance(benchmark, pd.Series):
        raise TypeError(f"benchmark must be a pd.Series, got {type(benchmark).__name__}")

    is_series = isinstance(returns, pd.Series)
    if is_series:
        returns = returns.to_frame()

    combined = pd.concat([returns, benchmark.rename("__benchmark__")], axis=1).dropna()
    aligned_returns = combined[returns.columns]
    aligned_bench = combined["__benchmark__"]

    betas = beta(aligned_returns, aligned_bench)
    betas = betas.where(~np.isclose(betas, 0, atol=1e-15), np.nan)

    mean_excess = aligned_returns.mean() - rfr
    treynor = mean_excess / betas

    if annualize:
        if periods_per_year is None:
            periods_per_year = _infer_periods_per_year(returns.index)
        treynor = treynor * periods_per_year

    return treynor.iloc[0] if is_series else treynor


@_checks_dates
def active_return(returns: Union[pd.Series, pd.DataFrame], benchmark: pd.Series,
    periods_per_year: int = None) -> Union[float, pd.Series]:
    """
    Computes the annualized arithmetic mean of excess returns.
    """
    # Handle DataFrame recursion
    if isinstance(returns, pd.DataFrame):
        return returns.apply(lambda col: active_return(col, benchmark, periods_per_year))

    # Align data to avoid mismatched date errors
    strat, bench = returns.align(benchmark, join='inner')
    excess = (strat - bench).dropna()

    if excess.empty:
        return np.nan

    if periods_per_year is None:
        periods_per_year = _infer_periods_per_year(excess.index)

    # Annualize the mean excess return
    return float(excess.mean() * periods_per_year)


@_checks_dates
def tracking_error(returns: Union[pd.Series, pd.DataFrame],
    benchmark: pd.Series, periods_per_year: int = None) -> Union[float, pd.Series]:
    """
    Computes the annualized standard deviation of excess returns.
    """
    if isinstance(returns, pd.DataFrame):
        return returns.apply(lambda col: tracking_error(col, benchmark, periods_per_year))

    strat, bench = returns.align(benchmark, join='inner')
    excess = (strat - bench).dropna()

    # Require at least 2 data points for standard deviation
    if len(excess) < 2:
        return np.nan

    if periods_per_year is None:
        periods_per_year = _infer_periods_per_year(excess.index)

    # Calculate sample standard deviation (ddof=1) and annualize it
    return float(excess.std(ddof=1) * np.sqrt(periods_per_year))


@_checks_dates
def information_ratio(returns: Union[pd.Series, pd.DataFrame], benchmark: pd.Series,
    periods_per_year: int = None) -> Union[float, pd.Series]:
    """
    Computes the annualized Information Ratio (Active Return / Tracking Error).

    NaN when the tracking error is zero: the excess return never varies.
    """
    if isinstance(returns, pd.DataFrame):
        return returns.apply(lambda col: information_ratio(col, benchmark, periods_per_year))

    # We can just call our other two functions directly
    ann_active_return = active_return(returns, benchmark, periods_per_year)
    ann_active_risk = tracking_error(returns, benchmark, periods_per_year)

    # A constant excess return leaves a tracking error of rounding size, not exactly 0
    if pd.isna(ann_active_risk) or np.isclose(ann_active_risk, 0, atol=1e-12):
        return np.nan

    return float(ann_active_return / ann_active_risk)


__all__ = [
    "beta", "bull_bear_beta", "capm_table", "treynor_ratio",
    "active_return", "tracking_error", "information_ratio",
]
