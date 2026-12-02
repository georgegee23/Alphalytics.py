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

# Old names, kept working with a FutureWarning when called.
from .performance import (
    return_n, return_ytd, ann_return, ann_return_common_si, compounded_ann_return, cumgrowth,
)
from .volatility import annual_std, ann_downside_deviation, ann_upside_deviation
from .ratios import pain_ratio
from .benchmark import compute_capm, active_risk
from .capture import capture_ratios
from .consistency import hit_rates
from .rolling import annualized_rolling_return, rolling_active_risk
from .tables import (
    evaluate_consistency, evaluate_asymmetry, evaluate_rar,
    evaluate_dispersion, evaluate_distribution,
)

DEPRECATED_NAMES = {
    "return_n": "trailing_return",
    "return_ytd": "ytd_return",
    "ann_return": "annualized_return",
    "ann_return_common_si": "annualized_return_common_inception",
    "compounded_ann_return": "annualized_return_since_inception",
    "cumgrowth": "cumulative_growth",
    "annual_std": "annualized_volatility",
    "ann_downside_deviation": "annualized_downside_deviation",
    "ann_upside_deviation": "annualized_upside_deviation",
    "pain_ratio": "omega_ratio",
    "compute_capm": "capm_table",
    "active_risk": "tracking_error",
    "capture_ratios": "capture_table",
    "hit_rates": "hit_rate_table",
    "annualized_rolling_return": "rolling_annualized_return",
    "rolling_active_risk": "rolling_tracking_error",
    "evaluate_consistency": "consistency_table",
    "evaluate_asymmetry": "asymmetry_table",
    "evaluate_rar": "risk_adjusted_return_table",
    "evaluate_dispersion": "dispersion_table",
    "evaluate_distribution": "distribution_table",
}

__all__ = [
    "DateLike", "InsufficientHistoryError",
    *performance.__all__, *volatility.__all__, *drawdowns.__all__,
    *distribution.__all__, *ratios.__all__, *benchmark.__all__, *capture.__all__,
    *consistency.__all__, *rolling.__all__, *tables.__all__,
    *DEPRECATED_NAMES,
]
