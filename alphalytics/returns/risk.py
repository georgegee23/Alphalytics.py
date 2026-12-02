"""Deprecated module: its contents moved to `alphalytics.returns.volatility`,
`alphalytics.returns.drawdowns`, `alphalytics.returns.distribution` and
`alphalytics.returns.rolling`.

Import from those modules, or from `alphalytics` / `alphalytics.returns`.
"""

import warnings

warnings.warn(
    "alphalytics.returns.risk is deprecated; import from alphalytics.returns "
    "(the functions now live in volatility, drawdowns, distribution and rolling).",
    FutureWarning, stacklevel=2,
)

from .volatility import *  # noqa: E402,F401,F403
from .volatility import annual_std, ann_downside_deviation, ann_upside_deviation  # noqa: E402,F401
from .drawdowns import *  # noqa: E402,F401,F403
from .distribution import *  # noqa: E402,F401,F403
from .rolling import rolling_volatility  # noqa: E402,F401
