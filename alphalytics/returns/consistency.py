"""Consistency against a benchmark: hit rates and win/loss (payoff) ratios."""

from typing import Union

import numpy as np
import pandas as pd

from alphalytics._deprecation import deprecated_alias, renamed_arguments


@renamed_arguments(strategy_returns="returns", benchmark_returns="benchmark")
def hit_rate(returns: Union[pd.Series, pd.DataFrame],
    benchmark: pd.Series) -> Union[float, pd.Series]:

    """Overall percentage of periods the strategy beats the benchmark."""

    if isinstance(returns, pd.DataFrame):
        return returns.apply(lambda col: hit_rate(col, benchmark))

    excess = (returns - benchmark).dropna()
    if excess.empty: return np.nan

    return float((excess > 0).mean())


@renamed_arguments(strategy_returns="returns", benchmark_returns="benchmark")
def bull_hit_rate(returns: Union[pd.Series, pd.DataFrame],
    benchmark: pd.Series) -> Union[float, pd.Series]:

    """Hit rate only during benchmark up-markets."""

    if isinstance(returns, pd.DataFrame):
        return returns.apply(lambda col: bull_hit_rate(col, benchmark))

    pair = pd.concat(
        [returns, benchmark], axis=1, join="inner"
    ).dropna()
    if pair.empty:
        return np.nan

    strat, bench = pair.iloc[:, 0], pair.iloc[:, 1]
    bull = bench > 0
    if not bool(bull.any()):
        return np.nan

    return float((strat[bull] - bench[bull] > 0).mean())


@renamed_arguments(strategy_returns="returns", benchmark_returns="benchmark")
def bear_hit_rate(returns: Union[pd.Series, pd.DataFrame],
    benchmark: pd.Series) -> Union[float, pd.Series]:

    """Hit rate only during benchmark down-markets."""

    if isinstance(returns, pd.DataFrame):
        return returns.apply(lambda col: bear_hit_rate(col, benchmark))

    pair = pd.concat(
        [returns, benchmark], axis=1, join="inner"
    ).dropna()
    if pair.empty:
        return np.nan

    strat, bench = pair.iloc[:, 0], pair.iloc[:, 1]
    bear = bench < 0
    if not bool(bear.any()):
        return np.nan

    return float((strat[bear] - bench[bear] > 0).mean())


@renamed_arguments(strategy_returns="returns", benchmark_returns="benchmark")
def skill_hit_rate(returns: Union[pd.Series, pd.DataFrame],
    benchmark: pd.Series) -> Union[float, pd.Series]:
    """
    Skill Hit Rate — outperformance consistency net of market direction.

        Skill Hit Rate = Bull Hit Rate + Bear Hit Rate − 1

    Ranges from −1 to +1. A strategy that beats the benchmark in every up
    period and every down period scores +1; one that never beats it scores −1.
    Zero means the two regimes cancel — the classic case is a high-beta fund
    that wins whenever the benchmark rises (bull ≈ 1) and loses whenever it
    falls (bear ≈ 0), netting to 0 despite a flattering overall hit rate.

    Because each regime is weighted equally, the result is unaffected by how
    many up versus down periods the sample happens to contain, whereas
    `hit_rate` drifts upward in a sample dominated by rallies. Periods where
    the benchmark is exactly 0 are excluded from both regimes.

    This is Youden's J statistic (Youden, 1950) applied to relative returns:
    J = sensitivity + specificity − 1, treating "beats the benchmark" as the
    test outcome and the benchmark's direction as the condition. J is the
    standard measure of a binary classifier's ability to discriminate
    independently of prevalence — here, independently of the market's up/down
    mix — which is exactly the property that makes it a cleaner read on skill
    than the raw hit rate.

    Args:
        returns: Periodic returns of the strategies (Series or DataFrame).
        benchmark (pd.Series): Periodic returns of the benchmark.

    Returns:
        float (Series input) or pd.Series (DataFrame input).
        NaN if the sample contains no up periods or no down periods.
    """
    return (bull_hit_rate(returns, benchmark)
            + bear_hit_rate(returns, benchmark) - 1)


def hit_rate_table(returns: pd.DataFrame, benchmark: pd.Series) -> pd.DataFrame:
    """
    Calculates Overall, Up Market, and Down Market Hit Rate for multiple strategies.

    IMPORTANT: All metrics are computed on the COMMON overlapping period only
    (i.e., dates where EVERY strategy AND the benchmark have valid returns).
    This guarantees perfect comparability across strategies.

    Hit Rate is the percentage of periods where the strategy outperformed the benchmark,
    expressed as a decimal (e.g., 0.65 for 65%). Up/Down markets exclude periods where benchmark == 0.

    Skill Hit Rate (Bull + Bear − 1) weights both regimes equally, so it does not
    drift with the up/down mix of the sample. This is Youden's J statistic;
    see `skill_hit_rate`.

    Args:
        returns (pd.DataFrame): Periodic returns of the strategies (columns = strategy names).
        benchmark (pd.Series): Periodic returns of the benchmark.

    Returns:
        pd.DataFrame: Summary table with the four hit rate metrics per strategy.
    """
    # 1. Input validation
    if not isinstance(returns, pd.DataFrame):
        raise TypeError(f"returns must be a pd.DataFrame, got {type(returns).__name__}")
    if not isinstance(benchmark, pd.Series):
        raise TypeError(f"benchmark must be a pd.Series, got {type(benchmark).__name__}")

    # 2. Align on index + keep only common valid dates
    data = returns.copy()
    data["bench_"] = benchmark                    # pandas aligns automatically
    data = data.dropna(how="any")                 # drop row if ANY NaN present

    if data.empty:
        # No overlapping data at all — same columns as the populated path
        return pd.DataFrame(
            {
                "Hit Rate": np.nan,
                "Bull Hit Rate": np.nan,
                "Bear Hit Rate": np.nan,
                "Skill Hit Rate": np.nan,
            },
            index=returns.columns,
        )

    aligned_returns = data[returns.columns]       # or data.drop(columns=["bench_"])
    aligned_bench = data["bench_"]

    # 3. Overall Hit Rate: % of time Strategy > Benchmark
    overall_avg = aligned_returns.gt(aligned_bench, axis=0).mean()

    # 4. Up Market Hit Rate: % of time Strategy > Benchmark (when Bench > 0)
    up_mask = aligned_bench > 0
    if up_mask.sum() > 0:
        up_avg = aligned_returns.loc[up_mask].gt(aligned_bench.loc[up_mask], axis=0).mean()
    else:
        up_avg = pd.Series(np.nan, index=aligned_returns.columns)

    # 5. Down Market Hit Rate: % of time Strategy > Benchmark (when Bench < 0)
    down_mask = aligned_bench < 0
    if down_mask.sum() > 0:
        down_avg = aligned_returns.loc[down_mask].gt(aligned_bench.loc[down_mask], axis=0).mean()
    else:
        down_avg = pd.Series(np.nan, index=aligned_returns.columns)

    # 6. Final table
    hitrate_df = pd.DataFrame(
        {
            "Hit Rate": overall_avg,
            "Bull Hit Rate": up_avg,
            "Bear Hit Rate": down_avg,
            "Skill Hit Rate": up_avg + down_avg - 1,
        }
    )

    return hitrate_df


@renamed_arguments(strategy_returns="returns", benchmark_returns="benchmark")
def win_loss_ratio(returns: Union[pd.Series, pd.DataFrame],
    benchmark: pd.Series) -> Union[float, pd.Series]:

    """Overall ratio of average outperformance to absolute average underperformance."""

    if isinstance(returns, pd.DataFrame):
        return returns.apply(lambda col: win_loss_ratio(col, benchmark))

    strat, bench = returns.align(benchmark, join='inner')
    excess = (strat - bench).dropna()
    if excess.empty: return np.nan

    wins, losses = excess[excess > 0], excess[excess < 0]
    if wins.empty and losses.empty: return np.nan

    avg_win = wins.mean() if not wins.empty else 0.0
    avg_loss = abs(losses.mean()) if not losses.empty else 0.0

    if avg_loss == 0: return np.inf
    return float(avg_win / avg_loss)


@renamed_arguments(strategy_returns="returns", benchmark_returns="benchmark")
def bull_win_loss_ratio(returns: Union[pd.Series, pd.DataFrame],
    benchmark: pd.Series) -> Union[float, pd.Series]:

    """Win/loss ratio only during benchmark up-markets."""

    if isinstance(returns, pd.DataFrame):
        return returns.apply(lambda col: bull_win_loss_ratio(col, benchmark))

    strat, bench = returns.align(benchmark, join='inner')
    bull_excess = (strat[bench > 0] - bench[bench > 0]).dropna()
    if bull_excess.empty: return np.nan

    wins, losses = bull_excess[bull_excess > 0], bull_excess[bull_excess < 0]
    if wins.empty and losses.empty: return np.nan

    avg_win = wins.mean() if not wins.empty else 0.0
    avg_loss = abs(losses.mean()) if not losses.empty else 0.0

    if avg_loss == 0: return np.inf
    return float(avg_win / avg_loss)


@renamed_arguments(strategy_returns="returns", benchmark_returns="benchmark")
def bear_win_loss_ratio(returns: Union[pd.Series, pd.DataFrame],
    benchmark: pd.Series) -> Union[float, pd.Series]:

    """Win/loss ratio only during benchmark down-markets."""

    if isinstance(returns, pd.DataFrame):
        return returns.apply(lambda col: bear_win_loss_ratio(col, benchmark))

    strat, bench = returns.align(benchmark, join='inner')
    bear_excess = (strat[bench < 0] - bench[bench < 0]).dropna()
    if bear_excess.empty: return np.nan

    wins, losses = bear_excess[bear_excess > 0], bear_excess[bear_excess < 0]
    if wins.empty and losses.empty: return np.nan

    avg_win = wins.mean() if not wins.empty else 0.0
    avg_loss = abs(losses.mean()) if not losses.empty else 0.0

    if avg_loss == 0: return np.inf
    return float(avg_win / avg_loss)


__all__ = [
    "hit_rate", "bull_hit_rate", "bear_hit_rate", "skill_hit_rate", "hit_rate_table",
    "win_loss_ratio", "bull_win_loss_ratio", "bear_win_loss_ratio",
]

# Old name, kept working with a FutureWarning.
hit_rates = deprecated_alias(hit_rate_table, "hit_rates")
