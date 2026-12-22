"""Tests for alphalytics.returns.metrics — return calculations."""

import warnings

import numpy as np
import pandas as pd
import pytest

from alphalytics.returns import (
    InsufficientHistoryError,
    trailing_return,
    ytd_return,
    annualized_return,
    annualized_return_common_inception,
    annualized_return_since_inception,
    calendar_returns,
    cumulative_growth,
    rolling_annualized_return,
    average_gain,
    average_loss,
    performance_table,
)


class TestTrailingReturn:
    def test_basic(self, returns_df):
        result = trailing_return(returns_df, periods=12)
        assert isinstance(result, pd.Series)
        assert result.notna().all()

    def test_insufficient_data(self, returns_df):
        result = trailing_return(returns_df, periods=100)
        assert result.isna().all()

    def test_non_positive_window_is_nan(self, returns_df):
        result = trailing_return(returns_df, periods=0)
        assert result.isna().all()
        assert list(result.index) == list(returns_df.columns)


class TestReturnYTD:
    def test_basic(self, returns_df):
        result = ytd_return(returns_df)
        assert isinstance(result, pd.Series)

    def test_empty(self, monthly_index):
        empty = pd.DataFrame(index=monthly_index[:0], columns=["A"])
        result = ytd_return(empty)
        assert (result == 0).all()

    def test_mid_year_launch_is_nan_alone_or_beside_an_older_fund(self):
        idx = pd.date_range("2022-01-31", periods=24, freq="ME")
        frame = pd.DataFrame({"Old": 0.01, "New": 0.01}, index=idx)
        frame.loc[:"2023-06-30", "New"] = np.nan
        assert np.isnan(ytd_return(frame)["New"])
        alone = frame.loc["2023-07-31":, ["New"]]
        assert np.isnan(ytd_return(alone)["New"])
        assert np.isnan(performance_table(alone).loc["New", "YTD"])
        assert calendar_returns(alone).empty
        # Data that begin with the year have a YTD.
        assert ytd_return(frame.loc["2023"])["Old"] == pytest.approx(1.01 ** 12 - 1)

    def test_daily_and_unrecognized_frequencies(self):
        daily = pd.DataFrame({"A": 0.001}, index=pd.bdate_range("2021-01-04", "2021-03-31"))
        assert ytd_return(daily)["A"] == pytest.approx(1.001 ** len(daily) - 1)
        assert np.isnan(ytd_return(daily.iloc[10:])["A"])
        irregular = pd.DataFrame({"A": 0.05}, index=pd.to_datetime(["2021-01-20", "2021-03-10", "2021-05-31"]))
        assert ytd_return(irregular)["A"] == pytest.approx(1.05 ** 3 - 1)
        assert np.isnan(ytd_return(irregular.iloc[1:])["A"])
        # One row: the caller's frequency settles it.
        june = pd.DataFrame({"A": [0.05]}, index=pd.to_datetime(["2021-06-30"]))
        assert np.isnan(ytd_return(june)["A"])
        assert ytd_return(june, periods_per_year=2)["A"] == pytest.approx(0.05)


class TestAnnReturn:
    def test_basic(self, returns_df):
        result = annualized_return(returns_df, years=1, periods_per_year=12)
        assert isinstance(result, pd.Series)

    def test_insufficient_history(self, returns_df):
        result = annualized_return(returns_df, years=10, periods_per_year=12)
        assert result.isna().all()

    def test_years_below_one_raises(self, returns_df):
        with pytest.raises(ValueError):
            annualized_return(returns_df, years=0)

    def test_float_periods_per_year(self, returns_df):
        whole = annualized_return(returns_df, years=1, periods_per_year=12.0)
        assert whole.equals(annualized_return(returns_df, years=1, periods_per_year=12))
        pd.testing.assert_frame_equal(performance_table(returns_df, 12.0), performance_table(returns_df, 12))
        # 3 x 365.25 / 7 = 156.5 weeks: the nearest whole row.
        weekly = pd.DataFrame({"A": np.random.default_rng(0).normal(0, 0.02, 200)},
                              index=pd.date_range("2018-01-05", periods=200, freq="W-FRI"))
        rows = round(3 * 365.25 / 7)
        expected = (1 + weekly["A"].iloc[-rows:]).prod() ** (1 / 3) - 1
        assert annualized_return(weekly, years=3, periods_per_year=365.25 / 7)["A"] == pytest.approx(expected)

    def test_infers_monthly_frequency(self, returns_df):
        inferred = annualized_return(returns_df, years=1)
        explicit = annualized_return(returns_df, years=1, periods_per_year=12)
        assert inferred.equals(explicit)


class TestTrailingCoverage:
    """A trailing window needs a track record that spans it."""

    @staticmethod
    def _frame():
        idx = pd.date_range("2015-01-31", periods=60, freq="ME")
        new = np.full(60, np.nan)
        new[-24:] = 0.01  # launched two years before the end
        return pd.DataFrame({"OLD": np.full(60, 0.01), "NEW": new}, index=idx)

    def test_late_launch_is_nan_beyond_its_history(self):
        frame = self._frame()
        three = annualized_return(frame, years=3, periods_per_year=12)
        assert three["OLD"] == pytest.approx(1.01 ** 12 - 1)
        assert np.isnan(three["NEW"])
        two = annualized_return(frame, years=2, periods_per_year=12)
        assert two["NEW"] == pytest.approx(1.01 ** 12 - 1)

    def test_late_launch_return_n(self):
        frame = self._frame()
        assert np.isnan(trailing_return(frame, 36)["NEW"])
        assert trailing_return(frame, 24)["NEW"] == pytest.approx(1.01 ** 24 - 1)

    def test_stale_series_is_nan(self):
        frame = self._frame()
        frame.iloc[-1, 0] = np.nan  # OLD has no return on the last date
        assert np.isnan(annualized_return(frame, years=1, periods_per_year=12)["OLD"])

    def test_internal_gap_is_skipped(self):
        frame = self._frame()
        frame.iloc[-6, 0] = np.nan
        result = annualized_return(frame, years=1, periods_per_year=12)["OLD"]
        assert result == pytest.approx(1.01 ** 11 - 1)

    def test_ytd_needs_start_of_year(self):
        idx = pd.date_range("2020-01-31", periods=18, freq="ME")  # ends Jun 2021
        frame = pd.DataFrame({"A": 0.01, "B": np.nan}, index=idx)
        frame.loc["2021-03-31":, "B"] = 0.01
        ytd = ytd_return(frame)
        assert ytd["A"] == pytest.approx(1.01 ** 6 - 1)
        assert np.isnan(ytd["B"])

    def test_short_history_keeps_label(self):
        frame = self._frame()
        assert annualized_return(frame, years=10, periods_per_year=12).name == "10 Year"
        assert trailing_return(frame, 100).name == "100 Period"


class TestCalendarTrailing:
    """annualized_return(annualize="calendar") selects an exact calendar span."""

    @staticmethod
    def _daily():
        idx = pd.bdate_range("2021-01-01", "2024-12-31")
        return pd.DataFrame({"A": 0.0004}, index=idx)

    def test_daily_one_year_is_the_calendar_year(self):
        rets = self._daily()
        n_2024 = int((rets.index.year == 2024).sum())  # 262 weekdays, not 252
        result = annualized_return(rets, years=1, annualize="calendar")["A"]
        assert result == pytest.approx(1.0004 ** n_2024 - 1)
        periods = annualized_return(rets, years=1, periods_per_year=252)["A"]
        assert periods == pytest.approx(1.0004 ** 252 - 1)

    def test_daily_three_years_annualized_over_exactly_three(self):
        rets = self._daily()
        n = int((rets.index.year >= 2022).sum())
        result = annualized_return(rets, years=3, annualize="calendar")["A"]
        assert result == pytest.approx(1.0004 ** (n / 3) - 1)

    def test_month_end_data_matches_periods(self):
        idx = pd.date_range("2015-01-31", periods=73, freq="ME")
        rets = pd.DataFrame({"A": np.random.default_rng(1).normal(0.01, 0.03, 73)}, index=idx)
        for k in (1, 3, 5):
            calendar = annualized_return(rets, years=k, annualize="calendar")
            assert calendar.equals(annualized_return(rets, years=k, periods_per_year=12))

    def test_business_month_end_data_lines_up(self):
        idx = pd.date_range("2015-01-01", periods=73, freq="BME")
        rets = pd.DataFrame({"A": np.random.default_rng(2).normal(0.01, 0.03, 73)}, index=idx)
        for k in (1, 3, 5):
            calendar = annualized_return(rets, years=k, annualize="calendar")
            assert calendar.to_numpy() == pytest.approx(
                annualized_return(rets, years=k, periods_per_year=12).to_numpy())

    @pytest.mark.parametrize("end, base", [
        ("2018-03-29", "2017-03-31"), ("2024-03-28", "2023-03-31"),  # Good Friday ends the month
        ("2021-05-28", "2020-05-31"),                                # Memorial Day ends the month
        ("2023-03-30", "2022-03-30"),                                # a trading day is still to come
        ("2022-04-14", "2021-04-14"),                                # Good Friday, mid-month
    ])
    def test_daily_month_end_before_a_holiday(self, end, base):
        idx = pd.bdate_range("2015-01-01", end)
        rets = pd.DataFrame({"A": 0.0004}, index=idx)
        rows = int((idx > base).sum())
        assert annualized_return(rets, years=1, annualize="calendar")["A"] == pytest.approx(1.0004 ** rows - 1)

    @pytest.mark.parametrize("last", ["2018-03-29", "2021-05-28", "2024-03-28", "2021-12-30"])
    def test_last_trading_day_data_lines_up(self, last):
        # The last one is not a US holiday: Tokyo and Frankfurt close on December 31.
        months = pd.date_range(end=pd.Timestamp(last) + pd.offsets.MonthEnd(0), periods=73, freq="BME")
        idx = months[months < last].append(pd.DatetimeIndex([last]))
        rets = pd.DataFrame({"A": np.random.default_rng(3).normal(0.01, 0.03, len(idx))}, index=idx)
        calendar = performance_table(rets, annualize="calendar", start="2010-01-01")
        periods = performance_table(rets, periods_per_year=12)
        columns = ["1M", "3M", "1 Year", "3 Year", "5 Year"]
        assert periods.loc["A", columns].notna().all()
        assert calendar.loc["A", columns].to_numpy() == pytest.approx(periods.loc["A", columns].to_numpy())

    def test_monthly_data_dated_before_month_end_line_up(self):
        for idx in (pd.date_range("2018-01-01", "2024-04-30", freq="WOM-4FRI"),
                    pd.date_range("2018-01-01", "2024-04-30", freq="MS") + pd.Timedelta(days=23)):
            rets = pd.DataFrame({"A": np.random.default_rng(4).normal(0.01, 0.03, len(idx))}, index=idx)
            for k in (1, 3, 5):
                calendar = annualized_return(rets, years=k, annualize="calendar")
                assert calendar.to_numpy() == pytest.approx(
                    annualized_return(rets, years=k, periods_per_year=12).to_numpy())

    def test_weekly_one_year(self):
        idx = pd.date_range("2018-01-05", periods=298, freq="W-FRI")  # ends mid-month
        rets = pd.DataFrame({"A": 0.001}, index=idx)
        weeks = int((idx > idx[-1] - pd.DateOffset(years=1)).sum())
        result = annualized_return(rets, years=1, annualize="calendar")["A"]
        assert result == pytest.approx(1.001 ** weeks - 1)

    def test_window_needs_its_base_date(self):
        idx = pd.date_range("2020-01-31", periods=36, freq="ME")  # no row for 2019-12-31
        rets = pd.DataFrame({"A": 0.01}, index=idx)
        assert np.isnan(annualized_return(rets, years=3, annualize="calendar")["A"])
        with_base = pd.concat([pd.DataFrame({"A": [np.nan]}, index=[pd.Timestamp("2019-12-31")]), rets])
        result = annualized_return(with_base, years=3, annualize="calendar")["A"]
        assert result == pytest.approx(1.01 ** 12 - 1)

    def test_late_launch_is_nan(self):
        rets = self._daily()
        rets["NEW"] = np.nan
        rets.loc["2023-06-01":, "NEW"] = 0.0004
        assert np.isnan(annualized_return(rets, years=3, annualize="calendar")["NEW"])
        assert annualized_return(rets, years=1, annualize="calendar")["NEW"] == pytest.approx(
            annualized_return(rets, years=1, annualize="calendar")["A"])

    def test_keeps_label(self):
        assert annualized_return(self._daily(), years=10, annualize="calendar").name == "10 Year"

    def test_unknown_method_raises(self):
        with pytest.raises(ValueError, match="annualize"):
            annualized_return(self._daily(), years=1, annualize="actual")


class TestCompoundedAnnReturnCalendar:
    @staticmethod
    def _with_base_row():
        idx = pd.date_range("2020-12-31", periods=25, freq="ME")
        rets = pd.DataFrame({"A": 0.01}, index=idx)
        rets.iloc[0] = np.nan
        return rets

    def test_base_row(self):
        result = annualized_return_since_inception(self._with_base_row(), annualize="calendar")["A"]
        assert result == pytest.approx(1.01 ** (24 * 365.25 / 730) - 1)

    def test_later_column_uses_its_own_base(self):
        rets = self._with_base_row()
        rets["B"] = np.nan
        rets.loc["2021-07-31":, "B"] = 0.02  # base 2021-06-30, 18 returns
        days = (rets.index[-1] - pd.Timestamp("2021-06-30")).days
        result = annualized_return_since_inception(rets, annualize="calendar")["B"]
        assert result == pytest.approx(1.02 ** (18 * 365.25 / days) - 1)

    def test_first_row_return_needs_start(self):
        rets = self._with_base_row().iloc[1:]
        with pytest.raises(ValueError, match="start="):
            annualized_return_since_inception(rets, annualize="calendar")
        result = annualized_return_since_inception(rets["A"], annualize="calendar", start="2020-12-31")
        assert result == pytest.approx(1.01 ** (24 * 365.25 / 730) - 1)

    def test_start_after_first_date_raises(self):
        rets = self._with_base_row().iloc[1:]
        with pytest.raises(ValueError, match="after the first date"):
            annualized_return_since_inception(rets, annualize="calendar", start="2021-02-15")

    def test_start_with_periods_raises(self, returns_df):
        with pytest.raises(ValueError, match="calendar"):
            annualized_return_since_inception(returns_df, start="2019-12-31")


class TestAnnReturnCommonSI:
    def test_short_history_is_insufficient_history_error(self, monthly_index):
        short = pd.DataFrame({"A": [0.01] * 6}, index=monthly_index[:6])
        with pytest.raises(InsufficientHistoryError):
            annualized_return_common_inception(short, periods_per_year=12)

    def test_basic(self, returns_df):
        result = annualized_return_common_inception(returns_df, periods_per_year=12)
        assert isinstance(result, pd.Series)
        assert result.notna().all()

    def test_too_short_raises(self, monthly_index):
        short = pd.DataFrame({"A": [0.01] * 6}, index=monthly_index[:6])
        with pytest.raises(ValueError):
            annualized_return_common_inception(short, periods_per_year=12)

    def test_infers_monthly_frequency(self, returns_df):
        inferred = annualized_return_common_inception(returns_df)
        explicit = annualized_return_common_inception(returns_df, periods_per_year=12)
        assert inferred.equals(explicit)

    def test_daily_default_is_not_monthly(self, daily_index):
        rets = pd.DataFrame({"A": np.full(len(daily_index), 0.001)}, index=daily_index)
        inferred = annualized_return_common_inception(rets).iloc[0]
        as_monthly = annualized_return_common_inception(rets, periods_per_year=12).iloc[0]
        assert inferred == pytest.approx(annualized_return_common_inception(rets, periods_per_year=252).iloc[0])
        assert inferred != pytest.approx(as_monthly)

    def test_periods_is_the_default(self, returns_df):
        default = annualized_return_common_inception(returns_df)
        assert default.equals(annualized_return_common_inception(returns_df, annualize="periods"))
        expected = (returns_df + 1).prod() ** (12 / 36) - 1
        assert default.to_numpy() == pytest.approx(expected.to_numpy())

    def test_float_periods_per_year(self):
        idx = pd.date_range("2020-01-03", periods=60, freq="W-FRI")
        rets = pd.DataFrame({"A": 0.002}, index=idx)
        ppy = 365.25 / 7
        result = annualized_return_common_inception(rets, periods_per_year=ppy)["A"]
        assert result == pytest.approx(1.002 ** ppy - 1)


class TestAnnReturnCommonSICalendar:
    @staticmethod
    def _monthly_with_base_row():
        """2020-12-31 base row (NaN), then 24 monthly returns of 1%."""
        idx = pd.date_range("2020-12-31", periods=25, freq="ME")
        rets = pd.DataFrame({"A": 0.01}, index=idx)
        rets.iloc[0] = np.nan
        return rets

    def test_base_row_is_the_default_start(self):
        result = annualized_return_common_inception(self._monthly_with_base_row(), annualize="calendar")
        # 2020-12-31 to 2022-12-31 is 730 days.
        assert result["A"] == pytest.approx(1.01 ** (24 * 365.25 / 730) - 1)
        assert result.name == "SI"

    def test_explicit_start(self):
        rets = self._monthly_with_base_row().iloc[1:]
        result = annualized_return_common_inception(rets, annualize="calendar", start="2020-12-31")
        assert result["A"] == pytest.approx(1.01 ** (24 * 365.25 / 730) - 1)

    def test_default_start_is_date_before_common_period(self):
        idx = pd.date_range("2019-12-31", periods=37, freq="ME")
        rets = pd.DataFrame({"A": 0.01, "B": np.nan}, index=idx)
        rets.iloc[0, 0] = np.nan
        rets.loc["2021-01-31":, "B"] = 0.02  # common period opens 2021-01-31
        result = annualized_return_common_inception(rets, annualize="calendar")
        # Base date 2020-12-31 to 2022-12-31: 730 days, 24 common returns.
        assert result.to_numpy() == pytest.approx(
            [1.01 ** (24 * 365.25 / 730) - 1, 1.02 ** (24 * 365.25 / 730) - 1])

    def test_no_earlier_date_needs_start(self):
        rets = self._monthly_with_base_row().iloc[1:]
        with pytest.raises(ValueError, match="start="):
            annualized_return_common_inception(rets, annualize="calendar")

    def test_start_after_first_return_raises(self):
        rets = self._monthly_with_base_row()
        with pytest.raises(ValueError, match="after the first common return"):
            annualized_return_common_inception(rets, annualize="calendar", start="2021-02-15")

    def test_under_one_calendar_year_raises(self, daily_index):
        # 252 sessions passes the periods check, but spans only 354 days.
        rets = pd.DataFrame({"A": 0.001}, index=daily_index)
        annualized_return_common_inception(rets, periods_per_year=252)
        with pytest.raises(ValueError, match="less than 1 calendar year"):
            annualized_return_common_inception(rets, annualize="calendar", start="2022-12-30")

    def test_irregular_dates_need_no_frequency(self):
        dates = pd.to_datetime(["2020-02-15", "2020-06-01", "2020-09-30", "2021-03-31", "2021-06-30"])
        rets = pd.DataFrame({"A": 0.05}, index=dates)
        result = annualized_return_common_inception(rets, annualize="calendar", start="2020-01-01")
        assert result["A"] == pytest.approx(1.05 ** (5 * 365.25 / 546) - 1)

    def test_tz_aware_index_accepts_naive_start(self):
        rets = self._monthly_with_base_row().iloc[1:]
        aware = rets.tz_localize("UTC")
        result = annualized_return_common_inception(aware, annualize="calendar", start="2020-12-31")
        expected = annualized_return_common_inception(rets, annualize="calendar", start="2020-12-31")
        assert result.equals(expected)

    def test_unknown_method_raises(self, returns_df):
        with pytest.raises(ValueError, match="annualize"):
            annualized_return_common_inception(returns_df, annualize="actual")

    def test_start_with_periods_method_raises(self, returns_df):
        with pytest.raises(ValueError, match="calendar"):
            annualized_return_common_inception(returns_df, start="2019-12-31")

    def test_descending_dates_raise(self):
        rets = self._monthly_with_base_row().iloc[::-1]
        with pytest.raises(ValueError, match="out of order"):
            annualized_return_common_inception(rets, annualize="calendar")

    def test_non_datetime_index_raises(self):
        rets = pd.DataFrame({"A": [0.01] * 24})
        with pytest.raises(TypeError):
            annualized_return_common_inception(rets, annualize="calendar", start="2020-12-31")


class TestCompoundedAnnReturn:
    def test_alternating_monthly(self, alternating_monthly_returns):
        result = annualized_return_since_inception(alternating_monthly_returns, periods_per_year=12)
        assert result == pytest.approx((1.08 ** 6) - 1)


class TestCalendarReturns:
    @staticmethod
    def _monthly(start, periods, value=0.01):
        idx = pd.date_range(start, periods=periods, freq="ME")
        return pd.DataFrame({"A": np.full(periods, value)}, index=idx)

    def test_full_years(self):
        result = calendar_returns(self._monthly("2020-01-31", 24), periods_per_year=12)
        assert list(result.index) == [2020, 2021]
        assert result["A"].tolist() == pytest.approx([1.01 ** 12 - 1] * 2)
        assert result.index.name == "Year"

    def test_partial_first_year_is_left_out(self):
        result = calendar_returns(self._monthly("2019-03-31", 22), periods_per_year=12)
        assert list(result.index) == [2020]

    def test_partial_first_year_that_is_also_final_is_left_out(self):
        result = calendar_returns(self._monthly("2021-03-31", 6), periods_per_year=12)
        assert result.empty

    def test_partial_final_year_is_ytd(self):
        frame = self._monthly("2020-01-31", 18)  # ends Jun 2021
        result = calendar_returns(frame, periods_per_year=12)
        assert list(result.index) == [2020, 2021]
        assert result.loc[2021, "A"] == pytest.approx(1.01 ** 6 - 1)
        assert result.loc[2021, "A"] == pytest.approx(ytd_return(frame)["A"])

    def test_ytd_label(self):
        result = calendar_returns(self._monthly("2020-01-31", 18), periods_per_year=12,
                                  ytd_label="YTD")
        assert list(result.index) == [2020, "YTD"]

    def test_ytd_label_unused_when_final_year_is_complete(self):
        result = calendar_returns(self._monthly("2020-01-31", 24), periods_per_year=12,
                                  ytd_label="YTD")
        assert list(result.index) == [2020, 2021]

    def test_late_launch_is_nan_in_launch_year(self):
        frame = self._monthly("2019-01-31", 36)
        frame["B"] = np.nan
        frame.loc["2020-03-31":, "B"] = 0.02
        result = calendar_returns(frame, periods_per_year=12)
        assert np.isnan(result.loc[2020, "B"])
        assert result.loc[2021, "B"] == pytest.approx(1.02 ** 12 - 1)
        assert result.loc[2020, "A"] == pytest.approx(1.01 ** 12 - 1)

    def test_stale_column_is_nan_in_unfinished_year(self):
        frame = self._monthly("2019-01-31", 36)
        frame["B"] = 0.01
        frame.loc["2021-10-31":, "B"] = np.nan  # stopped reporting in 2021
        result = calendar_returns(frame, periods_per_year=12)
        assert np.isnan(result.loc[2021, "B"])
        assert result.loc[2020, "B"] == pytest.approx(1.01 ** 12 - 1)

    def test_internal_gap_is_skipped(self):
        frame = self._monthly("2020-01-31", 12)
        frame.iloc[5, 0] = np.nan
        result = calendar_returns(frame, periods_per_year=12)
        assert result.loc[2020, "A"] == pytest.approx(1.01 ** 11 - 1)

    def test_series_in_series_out(self):
        series = self._monthly("2020-01-31", 24)["A"]
        result = calendar_returns(series, periods_per_year=12)
        assert isinstance(result, pd.Series)
        assert result.name == "A"
        assert len(result) == 2

    def test_infers_monthly_frequency(self):
        frame = self._monthly("2019-03-31", 30)
        assert calendar_returns(frame).equals(calendar_returns(frame, periods_per_year=12))

    def test_quarterly(self):
        idx = pd.date_range("2020-03-31", periods=8, freq="QE")
        frame = pd.DataFrame({"A": 0.02}, index=idx)
        result = calendar_returns(frame)
        assert list(result.index) == [2020, 2021]
        assert result["A"].tolist() == pytest.approx([1.02 ** 4 - 1] * 2)

    def test_daily_year_edges(self):
        # 2021 opens on a Monday, Jan 4 (Jan 1 holiday, then a weekend): still a full year.
        idx = pd.bdate_range("2021-01-04", "2022-06-30")
        frame = pd.DataFrame({"A": 0.001}, index=idx)
        result = calendar_returns(frame, ytd_label="YTD")
        assert list(result.index) == [2021, "YTD"]
        n_2021 = int((idx.year == 2021).sum())
        assert result.loc[2021, "A"] == pytest.approx(1.001 ** n_2021 - 1)

    def test_daily_mid_january_start_is_partial(self):
        idx = pd.bdate_range("2021-01-15", "2022-12-30")
        frame = pd.DataFrame({"A": 0.001}, index=idx)
        assert list(calendar_returns(frame).index) == [2022]

    def test_empty(self, monthly_index):
        empty = pd.DataFrame(index=monthly_index[:0], columns=["A"], dtype=float)
        result = calendar_returns(empty)
        assert result.empty
        assert list(result.columns) == ["A"]


class TestAverageGainLoss:
    def test_series(self):
        r = pd.Series([0.02, -0.01, 0.04, -0.03, 0.0])
        assert average_gain(r) == pytest.approx(0.03)
        assert average_loss(r) == pytest.approx(-0.02)

    def test_zero_and_nan_are_excluded(self):
        r = pd.Series([0.02, 0.0, np.nan, -0.04])
        assert average_gain(r) == pytest.approx(0.02)
        assert average_loss(r) == pytest.approx(-0.04)

    def test_no_losses_is_nan(self):
        assert np.isnan(average_loss(pd.Series([0.01, 0.02])))

    def test_dataframe_per_column(self):
        df = pd.DataFrame({"A": [0.01, -0.02, 0.03], "B": [-0.01, -0.03, 0.05]})
        assert average_gain(df).tolist() == pytest.approx([0.02, 0.05])
        assert average_loss(df).tolist() == pytest.approx([-0.02, -0.02])


class TestCumgrowth:
    def test_basic(self, returns_df):
        result = cumulative_growth(returns_df)
        assert isinstance(result, pd.DataFrame)
        assert (result.iloc[-1] > 0).all()

    def test_custom_init(self, returns_df):
        result = cumulative_growth(returns_df, init_value=100)
        assert result.iloc[0].eq(100).all() or result.iloc[0].ge(99).all()

    def test_starts_on_the_base_date(self):
        prices = pd.DataFrame({"A": [100.0, 110.0, 121.0, 60.5]}, index=pd.date_range("2020-12-31", periods=4, freq="ME"))
        growth = cumulative_growth(prices.pct_change(), init_value=100)
        # The base date is in the index, so growth reproduces the prices, row for row.
        assert growth.index.equals(prices.index)
        assert growth["A"].to_numpy() == pytest.approx(prices["A"].to_numpy())
        # Without its row, one is prepended on that date.
        prepended = cumulative_growth(prices.pct_change().iloc[1:], init_value=100)
        pd.testing.assert_frame_equal(prepended, growth, check_freq=False)

    def test_blank_rows_before_the_base_date_stay_blank(self, monthly_index):
        returns = pd.DataFrame({"A": 0.1, "B": 0.1}, index=monthly_index[:6])
        returns.iloc[:3] = np.nan
        returns.iloc[3, 1] = np.nan
        growth = cumulative_growth(returns)
        assert growth.iloc[:2].isna().all(axis=None)
        assert growth.iloc[2].tolist() == [1.0, 1.0]
        assert growth.iloc[-1].tolist() == pytest.approx([1.1 ** 3, 1.1 ** 2])


class TestAnnualizedRollingReturn:
    def test_basic(self, returns_df):
        result = rolling_annualized_return(returns_df, window=12, periods_per_year=12)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(returns_df)

    def test_total_loss_in_the_window(self):
        idx = pd.date_range("2020-01-31", periods=8, freq="ME")
        returns = pd.DataFrame({"Lost": [0.1, -1.0, 0.1, 0.1, 0.1, 0.1, np.nan, 0.1],
                                "Short": [0.1, -1.5, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]}, index=idx)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = rolling_annualized_return(returns, window=3, periods_per_year=12)
        # The windows with the -100% month lose everything; later ones, and one with a gap, do not.
        assert result["Lost"].tolist() == pytest.approx([np.nan] * 2 + [-1.0] * 2 + [1.1 ** 12 - 1] * 2 + [np.nan] * 2, nan_ok=True)
        static = annualized_return_since_inception(returns["Lost"].iloc[1:4], periods_per_year=12)
        assert result["Lost"].iloc[3] == static
        # A return below -100% has no growth path.
        assert result["Short"].iloc[2:4].isna().all() and result["Short"].iloc[4:].notna().all()

    def test_window_too_large_warns(self, returns_df):
        with pytest.warns(UserWarning):
            rolling_annualized_return(returns_df, window=100, periods_per_year=12)

    def test_bad_type_raises(self):
        with pytest.raises(TypeError):
            rolling_annualized_return([0.01, 0.02], window=1, periods_per_year=12)

class TestDateOrder:
    """Every returns function refuses unsorted or repeated dates in returns and benchmark."""

    def test_every_public_function_checks(self):
        import inspect
        import alphalytics.returns as R
        functions = [getattr(R, name) for name in dir(R) if not name.startswith("_")]
        functions = [f for f in functions if inspect.isfunction(f) and f.__module__.startswith("alphalytics.returns")]
        assert len(functions) > 70
        assert all(hasattr(f, "__wrapped__") for f in functions)

    def test_unsorted_returns(self, returns_df):
        with pytest.raises(ValueError, match="returns has dates out of order"):
            calendar_returns(returns_df.iloc[::-1])
        with pytest.raises(ValueError, match="out of order"):
            average_gain(returns_df["StratA"].iloc[[1, 0, 2]])

    def test_repeated_dates(self, returns_df):
        repeated = returns_df.iloc[[0, 1, 1, 2]]
        with pytest.raises(ValueError, match=f"more than one row for {returns_df.index[1].date()}"):
            cumulative_growth(repeated)

    def test_unsorted_benchmark(self, returns_df, benchmark_series):
        from alphalytics.returns import hit_rate
        with pytest.raises(ValueError, match="benchmark has dates out of order"):
            hit_rate(returns_df, benchmark=benchmark_series.iloc[::-1])
        # A plain array has no dates to check.
        assert hit_rate(returns_df, benchmark_series.to_numpy()).notna().all()
