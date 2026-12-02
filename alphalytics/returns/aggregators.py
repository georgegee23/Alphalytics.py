"""Deprecated module: its contents moved to `alphalytics.returns.tables`.

Import from that module, or from `alphalytics` / `alphalytics.returns`.
"""

import warnings

warnings.warn(
    "alphalytics.returns.aggregators is deprecated; import from alphalytics.returns "
    "(the functions now live in alphalytics.returns.tables).",
    FutureWarning, stacklevel=2,
)

from .tables import *  # noqa: E402,F401,F403
from .tables import (  # noqa: E402,F401
    evaluate_consistency, evaluate_asymmetry, evaluate_rar,
    evaluate_dispersion, evaluate_distribution,
)
