
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import matplotlib.gridspec as gridspec

from scipy.stats import norm, probplot

from alphalytics.utils import _infer_periods_per_year
from alphalytics.returns.benchmark import capm_table
from alphalytics.returns.drawdowns import max_drawdown, to_drawdowns
from alphalytics.returns.performance import annualized_return_since_inception
from alphalytics.returns.ratios import calmar_ratio, sharpe_ratio, sortino_ratio, tail_ratio
from alphalytics.returns.volatility import annualized_volatility
from alphalytics.factors._checks import _check_finite
from alphalytics.factors.ic import information_coefficient, ic_summary, ic_decay
from alphalytics.factors.quantiles import quantile_forward_table
from alphalytics.factors.turnover import quantile_turnover


# =============== RAW FACTOR DATA ANALYSIS ============== #

def plot_factor_data(factor: pd.DataFrame):
    """Cross-sectional mean of the factor through time, and its histogram."""
    _check_finite(factor, "factor")
    fig, ax = plt.subplots(2, 1, figsize=(10, 6))
    factor.mean(axis=1).plot(title="Mean Factor Value & Distribution", ax=ax[0], xlabel="", color="black")
    factor.mean(axis=1).hist(ax=ax[1], bins=30, color="skyblue")

    return fig, ax


def plot_quantile_risk_metrics(quantile_returns: pd.DataFrame, benchmark: pd.Series = None,
                               periods_per_year: int = None):
    """Plot return, risk and drawdown metrics for each quantile.

    Args:
        quantile_returns: Returns of each quantile (columns), e.g. from
            `quantile_returns`, with a datetime index.
        benchmark: Benchmark returns on the same index. If None, the
            equal-weighted mean of the quantiles.
        periods_per_year: Annualization factor. Inferred from the index when
            omitted.

    Returns:
        The matplotlib Figure and tuple of Axes objects: Annualized Return,
        Volatility, Sharpe Ratio, Beta, Annualized Alpha, Tail Ratio,
        Sortino Ratio, Calmar Ratio, Max Drawdown, and the drawdown paths.
    """
    fontsize, width = 10, 0.8
    if periods_per_year is None:
        periods_per_year = _infer_periods_per_year(quantile_returns.index)

    capm_stats = capm_table(quantile_returns, benchmark=benchmark, periods_per_year=periods_per_year)
    # (title, values, percent axis). Ratio axes keep matplotlib's own tick
    # labels: a fixed one-decimal format would print a 0.25 tick as "0.2".
    panels = [
        ("Annualized Return", annualized_return_since_inception(quantile_returns, periods_per_year=periods_per_year), True),
        ("Volatility", annualized_volatility(quantile_returns, periods_per_year=periods_per_year), True),
        ("Sharpe Ratio", sharpe_ratio(quantile_returns, periods_per_year=periods_per_year), False),
        ("Beta", capm_stats["Beta"], False),
        ("Annualized Alpha", capm_stats["Annualized Alpha"], True),
        ("Tail Ratio", tail_ratio(quantile_returns), False),
        ("Sortino Ratio", sortino_ratio(quantile_returns, periods_per_year=periods_per_year), False),
        ("Calmar Ratio", calmar_ratio(quantile_returns, periods_per_year=periods_per_year), False),
        ("Max Drawdown", max_drawdown(quantile_returns).abs(), True),
    ]

    fig = plt.figure(figsize=(10, 10))
    gs = fig.add_gridspec(4, 3, height_ratios=[0.75, 0.75, 0.75, 2])

    axes = []
    for i, (title, values, percent) in enumerate(panels):
        ax = fig.add_subplot(gs[i // 3, i % 3])
        values.plot.bar(ax=ax, title=title, width=width, fontsize=fontsize, xlabel="")
        if percent:
            ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1))
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
        axes.append(ax)

    ax_full = fig.add_subplot(gs[3, :])
    to_drawdowns(quantile_returns).plot(ax=ax_full, title="Drawdowns", legend=False, xlabel="", fontsize=fontsize)
    ax_full.yaxis.set_major_formatter(mtick.PercentFormatter(1))
    ax_full.legend(ncols=5, loc='best', fontsize=fontsize)

    plt.tight_layout()

    return fig, (*axes, ax_full)


def plot_quantile_correlations(returns: pd.DataFrame, title: str = None):
    """
    Plot quantile correlations and returns analysis.

    The demeaning process helps analyze relative performance by removing the overall trend across all quantiles for each time period.

    Args:
        returns (pd.DataFrame): DataFrame with quantile returns
        title (str, optional): Custom title for the plot
    """

    fontsize, width = 10, 0.8

    # Calculate demeaned returns
    demeaned_rets = returns.sub(returns.mean(axis=1), axis=0)

    # Create figure with 3 subplots
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 8))

    # Plot 1: Demeaned Q1 and Q5 returns
    demeaned_rets.iloc[:, [0, -1]].plot(
        ax=ax1,
        title="Demeaned Long/Short Quantile Returns",
        xlabel="",
        fontsize=fontsize
    )
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0))  # xmax=1 for decimal input
    ax1.legend(ncols=5, loc='best', fontsize=fontsize)

    # Plot 2: Demeaned correlations bar plot
    demeaned_rets.corr().iloc[0].plot(
        kind="bar",
        ax=ax2,
        width=width,
        title="Demeaned Correlations to Q1",
        xlabel="",
        fontsize=fontsize
    )
    ax2.set_xticklabels([])  # Hide x-axis labels
    for container in ax2.containers:
        ax2.bar_label(container, fmt='{:,.2f}', fontsize=fontsize)

    # Plot 3: Original correlations bar plot
    returns.corr().iloc[0].plot(
        kind="bar",
        ax=ax3,
        width=width,
        title="Correlations to Q1",
        fontsize=fontsize
    )
    for container in ax3.containers:
        ax3.bar_label(container, fmt='{:,.2f}', label_type='edge', fontsize=fontsize)

    plt.setp(ax3.get_xticklabels(), rotation=0, ha='center')
    if title:
        fig.suptitle(title, y=1.02)
    plt.tight_layout()

    return fig, (ax1, ax2, ax3)


# =============== INFORMATION COEFFICIENT ============== #

def plot_ic_series(ic: pd.Series, window: int, ax=None):
    """The IC by date (left axis) and its rolling mean over ``window`` dates (right axis).

    Every IC is drawn; the rolling mean starts once ``window`` ICs exist,
    and is empty when there are fewer.
    """
    ic = ic.dropna()
    data = pd.concat([ic, ic.rolling(window).mean()], axis=1)
    data.columns = ["IC", "Rolling Mean"]

    if ax is None:
        fig, ax1 = plt.subplots()
    else:
        ax1 = ax
        fig = ax1.get_figure()

    ax1.plot(data["IC"], color='skyblue', alpha=0.7)
    ax1.set_ylabel('IC', color='blue')
    ax1.tick_params(axis='y', labelcolor='blue')

    # Center the left y-axis around 0
    bound = data["IC"].abs().max()
    if bound > 0:
        ax1.set_ylim(-bound, bound)
    ax1.legend(["IC"], loc='upper left')
    ax1.hlines(0, data.index[0], data.index[-1], color='gray', linestyle='--', alpha=0.5)

    ax2 = ax1.twinx()
    ax2.plot(data["Rolling Mean"], color='black')
    ax2.set_ylabel('Rolling IC', color='black')
    ax2.tick_params(axis='y', labelcolor='black')
    ax2.legend(["Rolling Mean"], loc='upper right')

    # Center the right y-axis around 0
    bound = data["Rolling Mean"].abs().max()
    if bound > 0:
        ax2.set_ylim(-bound, bound)

    return fig, ax1


def plot_ic_hist(ic: pd.Series, ax=None):
    """Histogram of the IC with a zero-mean normal curve of the same deviation."""
    mean_ic = ic.mean()
    std_ic = ic.std()

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()

    ic.hist(bins=30, density=True, alpha=0.6, color='skyblue', label='IC Histogram', ax=ax)

    x = np.linspace(ic.min(), ic.max(), ic.size)
    ax.plot(x, norm.pdf(x, 0, std_ic), 'b-', lw=2, label='Normal Fit')
    ax.axvline(x=0, color='gray', linestyle='--', alpha=0.7)

    ax.set_title('IC Distribution', fontsize=14)
    ax.set_xlabel('IC', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.legend([f'Mean {mean_ic:.3f}\nStd {std_ic:.3f}', 'Normal Fit'], loc='upper left')
    ax.grid(True, linestyle='--', alpha=0.7)

    return fig, ax


def plot_ic_qq(ic: pd.Series, ax=None):
    """Normal Q-Q plot of the IC, over the dates that have one."""
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()

    probplot(ic.dropna(), dist="norm", plot=ax)

    ax.set_title('IC Normal Dist. Q-Q')
    ax.set_xlabel('Normal Distribution Quantile')
    ax.set_ylabel('Observed Quantile')

    ax.get_lines()[0].set_color('skyblue')  # Points
    ax.get_lines()[0].set_marker('o')
    ax.get_lines()[1].set_color('red')   # Reference line

    ax.grid(True, linestyle='--', alpha=0.7)

    return fig, ax


def _format_stat(column: str, value) -> str:
    if pd.isna(value):
        return "N/A"
    if column == "Observations":
        return f"{int(value):d}"
    return f"{value:.4f}"


def plot_ic_summary(factor: pd.DataFrame, returns: pd.DataFrame, window: int, periods: int = 1,
                    alternative: str = "two-sided", groups=None) -> tuple[plt.Figure, np.ndarray]:
    """IC histogram, Q-Q plot, IC series and the `ic_summary` table.

    Args:
        factor: Factor values known at each date, dates x assets.
        returns: Periodic returns on the same dates, unshifted.
        window: Rolling-mean window for the IC series, in dates.
        periods: Forward horizon in rows.
        alternative: Alternative hypothesis of the tests; see `ic_summary`.
        groups: Compare assets only within these groups; see
            `information_coefficient`.

    Returns:
        The Figure and an array of the three Axes.
    """
    ic = information_coefficient(factor, returns, periods, groups=groups).dropna()
    stats = ic_summary(factor, returns, periods, alternative=alternative, groups=groups)

    fig = plt.figure(figsize=(10, 10))
    gs = gridspec.GridSpec(2, 2)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, :])

    plot_ic_hist(ic, ax=ax1)
    plot_ic_qq(ic, ax=ax2)
    plot_ic_series(ic, window=window, ax=ax3)

    row = stats.iloc[0]
    # Ten columns share the width: break the long headers onto two lines.
    headers = [{"Observations": "Obs."}.get(col, col.replace(" P-Value", "\nP-Value")) for col in stats.columns]
    plot_table = ax3.table(
        cellText=[[_format_stat(col, row[col]) for col in stats.columns]],
        colLabels=headers,
        loc="bottom",
        cellLoc="center",
        bbox=[0, -0.45, 1, 0.2]
    )

    plot_table.auto_set_font_size(False)
    plot_table.set_fontsize(8)
    for i in range(len(stats.columns)):
        cell = plot_table[0, i]
        cell.set_text_props(fontweight="bold")
        cell.set_facecolor("#e6f2ff")

    horizon = "1 period" if periods == 1 else f"{periods} periods"
    fig.suptitle(f"Information Coefficient (Spearman Rank), {horizon} forward", y=1.02, fontsize=16)
    plt.tight_layout()
    plt.subplots_adjust(hspace=0.2)

    return fig, np.array([ax1, ax2, ax3])


def plot_ic_decay(factor: pd.DataFrame, returns: pd.DataFrame, max_periods: int = 24,
                  periods_label: str = "Periods", cumulative: bool = True, groups=None):
    """Mean IC and its t-test p-value at each horizon from 1 to ``max_periods``.

    A cumulative horizon that leaves fewer than two non-overlapping ICs has
    no p-value, so that line can end before the other (see `ic_summary`).

    ``cumulative`` and ``groups`` are passed to `ic_decay`: the compounded
    return over each horizon (True) or the single return at its end
    (False), and the groups to compare assets within.
    """
    decay = ic_decay(factor, returns, max_periods, cumulative=cumulative, groups=groups)
    fig, ax = plt.subplots(2, 1, sharex=True, figsize=(10, 5))

    decay['Mean'].plot(ax=ax[0], marker='o', linestyle='-', color='skyblue')
    ax[0].set_title('IC Decay' if cumulative else 'IC Decay (single period at each lag)', fontsize=14)
    ax[0].set_ylabel('Mean IC')
    ax[0].grid(True, linestyle='--', alpha=0.7)
    ax[0].axhline(y=0.0, color='red', linestyle='--', alpha=0.5)

    decay['T P-Value'].plot(ax=ax[1], marker='o', linestyle='-', color='black')
    ax[1].set_title('P-Value of Mean IC', fontsize=14)
    ax[1].set_xlabel(f'Horizon ({periods_label})')
    ax[1].set_ylabel('P-Value')
    ax[1].tick_params(axis='x', rotation=45)
    ax[1].grid(True, linestyle='--', alpha=0.7)
    ax[1].axhline(y=0.05, color='gray', linestyle='--', alpha=0.5, label='p=0.05')
    ax[1].legend()

    plt.tight_layout()

    return fig, ax


# =============== QUANTILES ============== #

def plot_quantile_forward_returns(quantiles: pd.DataFrame, returns: pd.DataFrame, periods: list,
                                  periods_label: str = "Periods", figsize: tuple = (10, 6)):
    """Mean and risk-adjusted forward return of each quantile at several horizons.

    The top row shows the mean forward return of each quantile and the
    bottom row that mean over its deviation across dates (see
    `quantile_forward_table`), one column per horizon.

    Args:
        quantiles: Quantile labels known at each date, dates x assets.
        returns: Periodic returns with the same index and columns, unshifted.
        periods: Forward horizons in rows (e.g. [1, 4, 13]).
        periods_label: Unit of the horizons for the subplot titles.
        figsize: Figure size as (width, height) in inches.

    Returns:
        The matplotlib Figure and a 2 x len(periods) Axes array.
    """
    n_rows = 2
    fig, ax = plt.subplots(n_rows, len(periods), figsize=figsize, squeeze=False)
    fig.text(-0.02, 0.6, 'Mean Forward Return', rotation=90, fontsize=12)
    fig.text(-0.02, 0.1, 'Risk-Adjusted Return', rotation=90, fontsize=12)

    for idx, period in enumerate(periods):
        table = quantile_forward_table(quantiles, returns, period)
        table["Return"].plot(kind="bar", ax=ax[0, idx], title=f"{period}-{periods_label}",
                             xlabel="", width=0.9, legend=False, color='black')
        table["Risk-Adjusted Return"].plot(kind="bar", ax=ax[1, idx], title=f"{period}-{periods_label}",
                                           xlabel="", width=0.9, legend=False, color='skyblue')

        for row in range(n_rows):
            ax[row, idx].tick_params(axis='both', labelsize=8)
            ax[row, idx].set_xticklabels(ax[row, idx].get_xticklabels(), rotation=0)
            ax[row, idx].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.2}'))
            ax[row, idx].grid(axis='y', linestyle='--', alpha=0.7)
            ax[row, idx].title.set_fontsize(10)

    plt.suptitle("Quantile Forward Returns", fontsize=14, y=0.99)
    plt.tight_layout()

    return fig, ax


def plot_quantile_turnover(quantiles: pd.DataFrame, periods_per_year: int = None, figsize=(10, 4)):
    """Mean one-sided turnover of each quantile per period (`quantile_turnover`), times ``periods_per_year``."""
    if periods_per_year is None:
        periods_per_year = _infer_periods_per_year(quantiles.index)
    annual = quantile_turnover(quantiles).mean() * periods_per_year
    fig, ax = plt.subplots(figsize=figsize)
    annual.plot(kind="bar", title="Annual Quantile Turnover", ax=ax, color='black')
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1))
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)

    return fig, ax
