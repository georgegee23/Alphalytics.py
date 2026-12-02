"""Deprecated module: its contents moved to `alphalytics.returns.benchmark`
(and `rolling_beta` to `alphalytics.returns.rolling`).

Import from those modules, or from `alphalytics` / `alphalytics.returns`.
"""

import warnings

warnings.warn(
    "alphalytics.returns.capm is deprecated; import from alphalytics.returns "
    "(the functions now live in alphalytics.returns.benchmark and rolling).",
    FutureWarning, stacklevel=2,
)

from .benchmark import beta, bull_bear_beta, capm_table, compute_capm  # noqa: E402,F401
from .rolling import rolling_beta  # noqa: E402,F401
