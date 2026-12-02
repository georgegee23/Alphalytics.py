"""Capture ratios: how much of the benchmark's up and down markets a strategy takes."""

from typing import Union

import numpy as np
import pandas as pd

from alphalytics._deprecation import deprecated_alias, renamed_arguments


def _geometric_capture(returns: Union[pd.Series, pd.DataFrame], benchmark: pd.Series,
    direction: str) -> Union[float, pd.Series]:
    """Geometric capture of each strategy against the benchmark.

    Each column is paired with the benchmark on its own dates. A missing
    return in one strategy does not remove that date from the others.
    A return at or below -100% makes the log-return undefined, so that
    strategy's ratio is NaN.
    """
    scalar_input = isinstance(returns, pd.Series)
    if scalar_input:
        returns = returns.to_frame(name=returns.name or "Strategy")

    ratios = {}
    for col in returns.columns:
        pair = pd.DataFrame({
            "strategy": returns[col],
            "benchmark": benchmark,
        }).dropna()
        if direction == "down":
            market = pair[pair["benchmark"] < 0]
        else:
            market = pair[pair["benchmark"] > 0]
        n = len(market)
        if n == 0:
            ratios[col] = np.nan
            continue

        strat_r = market["strategy"]
        bench_r = market["benchmark"]
        if bool((strat_r <= -1).any() or (bench_r <= -1).any()):
            ratios[col] = np.nan
            continue

        port_geo_avg = float(np.exp(np.log1p(strat_r).sum() / n) - 1)
        bench_geo_avg = float(np.exp(np.log1p(bench_r).sum() / n) - 1)
        if bench_geo_avg == 0:
            ratios[col] = np.nan
        else:
            ratios[col] = port_geo_avg / bench_geo_avg

    result = pd.Series(ratios, dtype=float)
    return float(result.iloc[0]) if scalar_input else result


@renamed_arguments(benchmark_returns="benchmark")
def up_capture(returns: Union[pd.Series, pd.DataFrame], benchmark: pd.Series) -> Union[float, pd.Series]:
    """
    Calculates the Up Capture Ratio using the Geometric Mean method.

    Each strategy is paired with the benchmark on that strategy's own
    dates. A missing observation in one column does not remove the date
    from the others. A return at or below -100% makes the ratio NaN.

    Args:
        returns: Periodic returns (e.g., monthly) of the strategies (Series or DataFrame).
        benchmark (pd.Series): Periodic returns (e.g., monthly) of the benchmark.

    Returns:
        float or pd.Series: The ratios (e.g., 1.05 = 105%). Returns np.nan if no up markets occur.
    """
    return _geometric_capture(returns, benchmark, "up")


@renamed_arguments(benchmark_returns="benchmark")
def down_capture(returns: Union[pd.Series, pd.DataFrame], benchmark: pd.Series) -> Union[float, pd.Series]:
    """
    Calculates the Down Capture Ratio using the Geometric Mean method.

    Each strategy is paired with the benchmark on that strategy's own
    dates. A missing observation in one column does not remove the date
    from the others. A return at or below -100% makes the ratio NaN.

    Args:
        returns: Periodic returns (e.g., monthly) of the strategies (Series or DataFrame).
        benchmark (pd.Series): Periodic returns (e.g., monthly) of the benchmark.

    Returns:
        float or pd.Series: The ratios (e.g., 0.95 = 95%). Returns np.nan if no down markets occur.
    """
    return _geometric_capture(returns, benchmark, "down")


@renamed_arguments(benchmark_returns="benchmark")
def capture_spread(returns: Union[pd.Series, pd.DataFrame],
    benchmark: pd.Series) -> Union[float, pd.Series]:
    """
    Calculates the Capture Spread: Up Capture − Down Capture.

    A positive spread indicates asymmetric upside participation (captures
    more of rallies than drawdowns); a negative spread indicates the
    reverse. NaN propagates if either side is undefined.

    Args:
        returns: Periodic returns of the strategies (Series or DataFrame).
        benchmark (pd.Series): Periodic returns of the benchmark.

    Returns:
        float or pd.Series: Up Capture minus Down Capture.
    """
    return up_capture(returns, benchmark) - down_capture(returns, benchmark)


@renamed_arguments(strategy_returns="returns", benchmark_returns="benchmark")
def tail_capture_ratio(returns: Union[pd.Series, pd.DataFrame],
    benchmark: pd.Series, upper: float = 0.9, lower: float = 0.1) -> Union[float, pd.Series]:
    """
    Tail Capture Ratio.

    Ratio of upper-tail capture to lower-tail capture, where each capture is
    the strategy's conditional mean divided by the benchmark's conditional
    mean in the same benchmark-tail regime:

        Tail Up Capture   = E[R_strat | R_bench >= q_upper]
                            / E[R_bench | R_bench >= q_upper]
        Tail Down Capture = E[R_strat | R_bench <= q_lower]
                            / E[R_bench | R_bench <= q_lower]
        Tail Capture      = Tail Up Capture / Tail Down Capture

    Values above 1 indicate favorable tail asymmetry: the strategy captures
    more of the benchmark's upper tail than its lower tail. The benchmark
    evaluated against itself returns 1.0 by construction.

    Args:
        returns: A pandas Series or DataFrame of periodic returns.
        benchmark: A pandas Series of benchmark periodic returns.
        upper: Upper quantile threshold on the benchmark. Defaults to 0.9.
        lower: Lower quantile threshold on the benchmark. Defaults to 0.1.

    Returns:
        A float (Series input) or pd.Series (DataFrame input).
        NaN when either tail is empty, the benchmark's lower-tail mean is zero,
        or the lower-tail capture is zero.
    """
    if isinstance(returns, pd.DataFrame):
        return returns.apply(
            lambda col: tail_capture_ratio(col, benchmark, upper, lower)
        )

    df = pd.concat([returns, benchmark], axis=1, join='inner').dropna()
    if df.empty: return np.nan
    strat, bench = df.iloc[:, 0], df.iloc[:, 1]

    q_up = bench.quantile(upper)
    q_lo = bench.quantile(lower)

    up_mask = bench >= q_up
    lo_mask = bench <= q_lo

    if not up_mask.any() or not lo_mask.any(): return np.nan

    bench_up_mean = bench[up_mask].mean()
    bench_lo_mean = bench[lo_mask].mean()

    if bench_up_mean == 0 or bench_lo_mean == 0: return np.nan

    up_capture = strat[up_mask].mean() / bench_up_mean
    lo_capture = strat[lo_mask].mean() / bench_lo_mean

    if lo_capture == 0: return np.nan
    return float(up_capture / lo_capture)


def _overall_capture(up, down):
    """Up capture divided by down capture, defined only for positive down capture.

    A negative down capture means the strategy gained while the benchmark
    fell. Dividing by it flips the sign of the ratio and ranks the best
    defensive profiles as the worst, so it is NaN, as is a zero down
    capture. The capture spread (up - down) still compares those strategies.
    """
    if isinstance(down, pd.Series):
        return up / down.where(down > 0)
    if pd.isna(down) or down <= 0:
        return np.nan
    return up / down


def overall_capture(returns: Union[pd.Series, pd.DataFrame],
    benchmark: pd.Series) -> Union[float, pd.Series]:
    """
    Overall Capture: Up Capture / Down Capture.

    Above 1, the strategy keeps more of the benchmark's rallies than of its
    declines. NaN when Down Capture is zero or negative -- the strategy did
    not lose in down markets -- because dividing by it would flip the sign
    and rank the best defensive profiles as the worst. Compare those with
    `capture_spread`.

    Args:
        returns: Periodic returns of the strategies (Series or DataFrame).
        benchmark (pd.Series): Periodic returns of the benchmark.

    Returns:
        float (Series input) or pd.Series (DataFrame input).
    """
    return _overall_capture(up_capture(returns, benchmark), down_capture(returns, benchmark))


@renamed_arguments(benchmark_returns="benchmark")
def capture_table(returns: pd.DataFrame, benchmark: pd.Series) -> pd.DataFrame:
    """
    Calculates Up Capture, Down Capture, Overall Capture and Spread for multiple strategies.

    Overall Capture is Up Capture / Down Capture. It is NaN when Down Capture
    is zero or negative, where the ratio's sign stops meaning anything; use
    Spread to compare those strategies.

    Args:
        returns (pd.DataFrame): Periodic returns of the strategies.
        benchmark (pd.Series): Periodic returns of the benchmark.

    Returns:
        pd.DataFrame: A summary table with strategies as rows and capture metrics as columns.
    """

    # 1. Calculate ratios using our vectorized functions
    # (These functions already handle the date alignment and dropna internally!)
    up = up_capture(returns, benchmark)
    down = down_capture(returns, benchmark)
    capture = _overall_capture(up, down)
    spread = up - down
    
    # 2. Combine into a clean summary DataFrame
    summary_df = pd.DataFrame({
        "Up Capture": up,
        "Down Capture": down,
        "Overall Capture":capture,
        "Spread": spread
    })


    return summary_df


__all__ = [
    "up_capture", "down_capture", "capture_spread", "overall_capture",
    "tail_capture_ratio", "capture_table",
]

# Old name, kept working with a FutureWarning.
capture_ratios = deprecated_alias(capture_table, "capture_ratios")
