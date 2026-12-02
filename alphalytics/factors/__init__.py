"""Factor analysis, one module per topic.

The factor at date t is scored against the returns after t. Pass factor
values and per-period returns on the same dates, unshifted: each function
builds the forward return it needs.

- forward:   forward_returns, the compounded return over the next rows
- ic:        information coefficient, its summary statistics and decay
- quantiles: quantile buckets and the returns each bucket earns
- turnover:  factor autocorrelation and quantile turnover
"""

from . import forward, ic, quantiles, turnover
from .forward import *  # noqa: F401,F403
from .ic import *  # noqa: F401,F403
from .quantiles import *  # noqa: F401,F403
from .turnover import *  # noqa: F401,F403

__all__ = [*forward.__all__, *ic.__all__, *quantiles.__all__, *turnover.__all__]
