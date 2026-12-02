"""Input checks shared by the factor modules."""

from numbers import Real

import numpy as np
import pandas as pd


def _check_positive_int(value, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _check_frame(frame, name: str) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{name} must be a pd.DataFrame, got {type(frame).__name__}")


def _check_same_shape(frame: pd.DataFrame, like: pd.DataFrame, name: str, like_name: str) -> None:
    """Both are DataFrames with the same dates and the same assets.

    Requiring the same columns, not just overlapping ones, stops an asset
    that is missing from one input from silently dropping out.
    """
    _check_frame(frame, name)
    _check_frame(like, like_name)
    if not frame.index.equals(like.index) or not frame.columns.equals(like.columns):
        raise ValueError(f"{name} and {like_name} must have the same index and columns")


def _check_weight_by(weight_by: pd.DataFrame, like: pd.DataFrame, like_name: str) -> None:
    _check_same_shape(weight_by, like, "weight_by", like_name)
    if (weight_by < 0).any().any():
        raise ValueError("weight_by must not be negative")


def _check_cost(cost) -> None:
    if isinstance(cost, bool) or not isinstance(cost, Real) or not np.isfinite(cost) or cost < 0:
        raise ValueError(f"cost must be a non-negative number, got {cost!r}")


def _group_frame(groups, like: pd.DataFrame) -> pd.DataFrame:
    """Group labels by date and asset, shaped like ``like``.

    ``groups`` is either a Series of labels by asset, the same on every
    date (e.g. sectors), or a DataFrame shaped like ``like`` for labels that
    change through time. An asset missing from the Series has no group.
    """
    if isinstance(groups, pd.Series):
        labels = groups.reindex(like.columns).to_numpy()
        return pd.DataFrame([labels] * len(like), index=like.index, columns=like.columns)
    if isinstance(groups, pd.DataFrame):
        _check_same_shape(groups, like, "groups", "factor")
        return groups
    raise TypeError(f"groups must be a pd.Series by asset or a pd.DataFrame, got {type(groups).__name__}")


def _long(frame: pd.DataFrame) -> pd.Series:
    """The non-missing values of ``frame``, indexed by (date, asset)."""
    values = frame.stack()
    return values[values.notna()]
