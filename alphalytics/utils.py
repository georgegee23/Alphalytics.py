
import functools
import inspect

import pandas as pd
import numpy as np



# =============== CLEAN DATA ============== #

def detect_extreme_outliers(df:pd.DataFrame, iqr_multiplier:int=4, threshold_percentage=0.10) -> list:

    """Detects columns that contain extreme outliers relative the column's values.

    Args:
        df: DataFrame to analyze for outliers.
        iqr_multiplier: Multiplier for IQR to identify extreme outliers
            (standard is 1.5, 3.0 for extreme).
        threshold_percentage: Minimum percentage of extreme outliers
            required to flag a column.

    Returns:
        List of column names containing extreme outliers.
    """
    outlier_columns = []

    # Process only numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        # Skip columns with all NaN values
        if df[col].isna().all():
            continue

        # Calculate Q1, Q3, and IQR
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1

        # Define lower and upper bounds for extreme outliers
        lower_bound = q1 - (iqr_multiplier * iqr)
        upper_bound = q3 + (iqr_multiplier * iqr)

        # Identify outliers
        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)][col]

        # Calculate percentage of outliers
        outlier_percentage = len(outliers) / len(df[col].dropna())

        # Add column to the list if it exceeds the threshold
        if outlier_percentage >= threshold_percentage:
            outlier_columns.append(col)

    return outlier_columns


def detect_internal_nan(df: pd.DataFrame) -> list[str]:
    """Detect columns in a DataFrame that have internal NaN values.

    An "internal NaN" means the column (treated as a Series) starts and ends
    with non-NaN values but has at least one NaN in between. This indicates
    interruptions in the data.

    Args:
        df: The input DataFrame to check. Each column should be numeric
            or support NaN checks.

    Returns:
        A list of column names that have internal NaNs.

    Examples:
        >>> test_dict = {"A": [0.01, 0.02, 0.03, -0.02, 0.03, 0.05],
        ...              "B": [0.03, 0.01, -0.01, np.nan, np.nan, np.nan],
        ...              "C": [np.nan, np.nan, np.nan, 0.03, -0.01, 0.04],
        ...              "D": [0.01, np.nan, np.nan, np.nan, 0.05, 0.06],
        ...              "E": [0.01, np.nan, 0.03, np.nan, 0.05, 0.06]}
        >>> test_df = pd.DataFrame(test_dict, index=pd.date_range("2023-01-31", periods=6, freq="ME"))
        >>> detect_internal_nan(test_df)
        ['D', 'E']

    Note:
        - Assumes the DataFrame columns are Series with at least 3 elements
          (shorter columns can't have "internal" NaNs).
        - Uses pd.isna() for NaN detection, which works for float, object,
          and other dtypes supporting NaNs.
        - Does not modify the input DataFrame.
    """

    def has_internal_nans(s: pd.Series) -> bool:
        # Helper function to check a single Series for internal NaNs
        if len(s) < 3:  # Too short to have interruptions "between" values
            return False

        # Trim leading and trailing NaN values to find the valid data range
        first_valid = s.first_valid_index()
        last_valid = s.last_valid_index()

        if first_valid is None or last_valid is None:
            return False  # All NaN

        trimmed = s.loc[first_valid:last_valid]

        # If the trimmed range has any NaN, those are internal gaps
        return trimmed.isna().any()

    # List to collect qualifying column names
    columns_with_internal_nans = []

    # Iterate over each column and apply the check
    for col in df.columns:
        if has_internal_nans(df[col]):
            columns_with_internal_nans.append(col)

    return columns_with_internal_nans


def fill_first_nan(series: pd.Series, value: float = 1.0) -> pd.Series:
    """Fill the first NaN value in a time series with a specified value.

    Args:
        series: Time series data with datetime index.
        value: Value to fill the first NaN with.

    Returns:
        Series with first NaN filled.

    Raises:
        TypeError: If input is not a pandas Series.
        ValueError: If series is empty or has no NaN values.
    """
    # Input validation
    if not isinstance(series, pd.Series):
        raise TypeError(f"series must be a pd.Series, got {type(series).__name__}")

    if len(series) == 0:
        raise ValueError("Series is empty")

    if not series.isna().any():
        return series

    # Find first NaN date
    first_nan_idx = series.index[series.isna()][0]

    # Create copy to avoid modifying original
    result = series.copy()
    result.loc[first_nan_idx] = value

    return result


# Seven-day data has each weekend day on 1/7 (14%) of its dates. A trading-day
# series with a few stray weekend prints stays far below this.
_SEVEN_DAY_WEEKEND_SHARE = 0.10


def _infer_periods_per_year(index: pd.DatetimeIndex) -> int:
    """Infer the number of periods per year from a DatetimeIndex.

    Recognized median gaps are daily (252), weekly (52), biweekly (26),
    monthly (12), quarterly (4), and annual (1). Anything else raises,
    including sub-daily data and an index shorter than two dates.

    Daily data that trades seven days a week (crypto, calendar-day NAVs)
    has the same one-day median gap as trading-day data, so it is told
    apart by its weekend dates: when Saturdays and Sundays each make up at
    least a tenth of the dates, it is 365 periods per year. A Sunday-to-
    Thursday or Monday-to-Saturday market has only one of the two weekend
    days and stays at 252.

    Args:
        index: The datetime index to analyze.

    Returns:
        Periods per year for a recognized sampling frequency.

    Raises:
        TypeError: If ``index`` is not a datetime index.
        ValueError: If the index is shorter than two dates or the median
            gap is not a recognized frequency.
    """
    if not isinstance(index, pd.DatetimeIndex):
        # Reject numeric/positional indexes outright — pandas would otherwise
        # reinterpret integers as epoch-nanosecond timestamps and silently
        # guess a (wrong) frequency. Only attempt to parse string/object dates.
        if pd.api.types.is_numeric_dtype(index):
            index = None
        else:
            try:
                index = pd.DatetimeIndex(index)
            except (TypeError, ValueError):
                index = None
        if index is None:
            raise TypeError(
                "Cannot infer periods_per_year from a non-datetime index. "
                "Either give the returns a DatetimeIndex "
                "(e.g. df.index = pd.to_datetime(df.index)) or pass "
                "periods_per_year explicitly (252 daily, 52 weekly, 12 monthly)."
            )

    if len(index) < 2:
        raise ValueError(
            "Cannot infer periods_per_year from an index shorter than two dates. "
            "Pass periods_per_year explicitly."
        )

    median_days = pd.Series(index).diff().dt.days.median()
    if pd.isna(median_days):
        raise ValueError(
            "Cannot infer periods_per_year: the index has no usable gaps. "
            "Pass periods_per_year explicitly."
        )

    # Sub-daily gaps truncate to 0 days. Do not treat them as daily.
    if median_days < 1:
        raise ValueError(
            f"Cannot infer periods_per_year from a sub-daily median gap "
            f"({median_days:g} days). Pass periods_per_year explicitly."
        )
    if median_days <= 3:
        weekday = index.dayofweek
        saturdays = float(np.mean(weekday == 5))
        sundays = float(np.mean(weekday == 6))
        if min(saturdays, sundays) >= _SEVEN_DAY_WEEKEND_SHARE:
            return 365
        return 252
    if 6 <= median_days <= 8:
        return 52
    if 13 <= median_days <= 16:
        return 26
    if 27 <= median_days <= 33:
        return 12
    if 85 <= median_days <= 95:
        return 4
    if 360 <= median_days <= 370:
        return 1

    raise ValueError(
        f"Cannot infer periods_per_year from a median gap of {median_days:g} days. "
        "Pass periods_per_year explicitly "
        "(252 daily, 52 weekly, 26 biweekly, 12 monthly, 4 quarterly, 1 annual)."
    )


__all__ = [
    "detect_extreme_outliers",
    "detect_internal_nan",
    "fill_first_nan",
]


# =============== DATE CHECKS ============== #

def _date_label(value) -> str:
    """A date as text: just the day when it has no time of day."""
    if isinstance(value, pd.Timestamp) and value == value.normalize():
        return str(value.date())
    return str(value)


def _check_dates(index: pd.Index, name: str) -> None:
    """Raise unless the dates (rows) of ``name`` are unique and in ascending order.

    Every function reads rows in order, so shuffled or repeated dates would
    give a plausible but wrong answer. Sorting quietly is not done: two rows
    for one date cannot be resolved, and out-of-order dates usually mean
    the data went wrong upstream.
    """
    if index.is_unique and index.is_monotonic_increasing:
        return
    if not index.is_unique:
        repeated = index[index.duplicated()][0]
        raise ValueError(f"{name} has more than one row for {_date_label(repeated)}; keep one row per date")
    raise ValueError(f"{name} has dates out of order; sort it first, e.g. {name} = {name}.sort_index()")


def _checks_dates(func):
    """Run `_check_dates` on the ``returns`` and ``benchmark`` arguments of ``func``.

    Only pandas objects are checked; an array has no dates to check.
    """
    signature = inspect.signature(func)
    names = [name for name in ("returns", "benchmark") if name in signature.parameters]

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        arguments = signature.bind_partial(*args, **kwargs).arguments
        for name in names:
            value = arguments.get(name)
            if isinstance(value, (pd.Series, pd.DataFrame)):
                _check_dates(value.index, name)
        return func(*args, **kwargs)

    return wrapper
