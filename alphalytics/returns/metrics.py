"""Deprecated module: its contents moved to `alphalytics.returns.performance`
(and `rolling_annualized_return` to `alphalytics.returns.rolling`).

Import from those modules, or from `alphalytics` / `alphalytics.returns`.
"""

import warnings

warnings.warn(
    "alphalytics.returns.metrics is deprecated; import from alphalytics.returns "
    "(the functions now live in alphalytics.returns.performance).",
    FutureWarning, stacklevel=2,
)

from ._annualize import DateLike, InsufficientHistoryError  # noqa: E402,F401
from .performance import *  # noqa: E402,F401,F403
from .performance import (  # noqa: E402,F401
    return_n, return_ytd, ann_return, ann_return_common_si, compounded_ann_return, cumgrowth,
)
from .rolling import rolling_annualized_return, annualized_rolling_return  # noqa: E402,F401
