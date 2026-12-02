"""Deprecated module: its contents moved to `alphalytics.returns.consistency`,
`alphalytics.returns.capture`, `alphalytics.returns.benchmark`,
`alphalytics.returns.ratios` (Omega) and `alphalytics.returns.rolling`.

Import from those modules, or from `alphalytics` / `alphalytics.returns`.
"""

import warnings

warnings.warn(
    "alphalytics.returns.relative is deprecated; import from alphalytics.returns "
    "(the functions now live in consistency, capture, benchmark, ratios and rolling).",
    FutureWarning, stacklevel=2,
)

from .consistency import *  # noqa: E402,F401,F403
from .consistency import hit_rates  # noqa: E402,F401
from .capture import *  # noqa: E402,F401,F403
from .capture import capture_ratios  # noqa: E402,F401
from .benchmark import (  # noqa: E402,F401
    active_return, tracking_error, active_risk, information_ratio,
)
from .ratios import omega_ratio  # noqa: E402,F401
from .rolling import (  # noqa: E402,F401
    rolling_active_return, rolling_tracking_error, rolling_active_risk,
    rolling_information_ratio, rolling_hit_rate, rolling_omega_ratio,
    rolling_up_capture, rolling_down_capture, rolling_capture_spread,
)
