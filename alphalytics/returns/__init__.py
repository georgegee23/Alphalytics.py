"""Returns-based analysis, one module per topic.

- performance:  trailing, YTD, calendar-year and annualized returns; growth
- volatility:   total, downside and upside dispersion; vol-of-vol
- drawdowns:    the underwater path, episodes, drawdown tables
- distribution: CVaR, skew, tail counts and tail index, normality
- ratios:       Sharpe, Sortino, Calmar, Martin, STARR, Rachev, Omega
- benchmark:    beta, CAPM alpha, Treynor, active return, tracking error, IR
- capture:      up / down / tail capture, overall capture, spread
- consistency:  hit rates and win/loss ratios
- rolling:      every rolling_* metric, with one window rule
- tables:       performance_table and the multi-metric tearsheets
"""

from . import (
    performance, volatility, drawdowns, distribution, ratios,
    benchmark, capture, consistency, rolling, tables,
)
from ._annualize import DateLike, InsufficientHistoryError
from .performance import *  # noqa: F401,F403
from .volatility import *  # noqa: F401,F403
from .drawdowns import *  # noqa: F401,F403
from .distribution import *  # noqa: F401,F403
from .ratios import *  # noqa: F401,F403
from .benchmark import *  # noqa: F401,F403
from .capture import *  # noqa: F401,F403
from .consistency import *  # noqa: F401,F403
from .rolling import *  # noqa: F401,F403
from .tables import *  # noqa: F401,F403

__all__ = [
    "DateLike", "InsufficientHistoryError",
    *performance.__all__, *volatility.__all__, *drawdowns.__all__,
    *distribution.__all__, *ratios.__all__, *benchmark.__all__, *capture.__all__,
    *consistency.__all__, *rolling.__all__, *tables.__all__,
]
