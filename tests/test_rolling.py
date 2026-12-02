"""Tests for alphalytics.returns.rolling — the shared window rule."""

import numpy as np
import pandas as pd
import pytest

from alphalytics.returns import (
    down_capture, omega_ratio, rolling_beta, rolling_capture_spread, rolling_down_capture,
    rolling_omega_ratio, rolling_up_capture, up_capture,
)

WINDOW = 12


@pytest.fixture
def gappy():
    """Two strategies: B starts 20 months late, A misses one month."""
    rng = np.random.default_rng(4)
    idx = pd.date_range("2015-01-31", periods=60, freq="ME")
    bench = pd.Series(rng.normal(0.005, 0.04, 60), index=idx, name="Bench")
    frame = pd.DataFrame({
        "A": 0.8 * bench + rng.normal(0.002, 0.02, 60),
        "B": 1.2 * bench + rng.normal(0.0, 0.02, 60),
    }, index=idx)
    frame.iloc[:20, 1] = np.nan
    frame.iloc[40, 0] = np.nan
    return frame, bench


def _windows(frame, other):
    for end in range(WINDOW - 1, len(frame)):
        rows = slice(end - WINDOW + 1, end + 1)
        yield frame.index[end], frame.iloc[rows], other.iloc[rows]


@pytest.mark.parametrize("rolling_fn, static_fn", [
    (rolling_up_capture, up_capture),
    (rolling_down_capture, down_capture),
])
def test_capture_matches_static_on_full_windows(gappy, rolling_fn, static_fn):
    frame, bench = gappy
    rolled = rolling_fn(frame, bench, window=WINDOW).reindex(frame.index)
    for date, window, bench_window in _windows(frame, bench):
        for col in frame.columns:
            got = rolled.loc[date, col]
            if window[col].isna().any():
                assert np.isnan(got), (date, col)
            else:
                assert got == pytest.approx(static_fn(window[col], bench_window)), (date, col)


def test_capture_spread_is_up_minus_down(gappy):
    frame, bench = gappy
    spread = rolling_capture_spread(frame, bench, window=WINDOW)
    expected = (rolling_up_capture(frame, bench, window=WINDOW)
                - rolling_down_capture(frame, bench, window=WINDOW)).dropna(how="all")
    pd.testing.assert_frame_equal(spread, expected)


@pytest.mark.parametrize("use_benchmark", [False, True])
def test_omega_matches_static_on_full_windows(gappy, use_benchmark):
    frame, bench = gappy
    mar = bench if use_benchmark else 0.002
    rolled = rolling_omega_ratio(frame, mar, window=WINDOW).reindex(frame.index)
    mar_series = bench if use_benchmark else pd.Series(0.002, index=frame.index)
    for date, window, mar_window in _windows(frame, mar_series):
        for col in frame.columns:
            got = rolled.loc[date, col]
            if window[col].isna().any():
                assert np.isnan(got), (date, col)
            else:
                expected = omega_ratio(window[col], mar_window if use_benchmark else 0.002)
                assert got == pytest.approx(expected), (date, col)


def test_late_starter_needs_a_full_window(gappy):
    frame, bench = gappy
    first = rolling_up_capture(frame["B"], bench, window=WINDOW).first_valid_index()
    assert first == frame.index[20 + WINDOW - 1]


def test_omega_without_losses_is_nan():
    idx = pd.date_range("2020-01-31", periods=12, freq="ME")
    result = rolling_omega_ratio(pd.Series(0.01, index=idx, name="Up"), 0.0, window=6)
    assert result.empty


def test_series_in_series_out(gappy):
    frame, bench = gappy
    for fn in (rolling_up_capture, rolling_down_capture, rolling_capture_spread):
        out = fn(frame["A"], bench, window=WINDOW)
        assert isinstance(out, pd.Series) and out.name == "A"
    assert isinstance(rolling_omega_ratio(frame["A"], 0.0, window=WINDOW), pd.Series)
    beta_series = rolling_beta(frame["A"], bench, window=WINDOW)
    assert isinstance(beta_series, pd.Series)
    pd.testing.assert_series_equal(beta_series, rolling_beta(frame, bench, window=WINDOW)["A"])
