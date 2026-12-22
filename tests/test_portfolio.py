"""Tests for alphalytics.factors.portfolio: weights, holding period, drift, turnover and costs."""

import numpy as np
import pandas as pd
import pytest

from alphalytics.factors import (
    long_short_returns, portfolio_returns, quantile_returns, quantile_turnover, quantile_weights, to_quantiles,
)


@pytest.fixture
def idx():
    return pd.date_range("2020-01-31", periods=4, freq="ME")


def frame(rows, idx, columns="AB"):
    return pd.DataFrame(rows, index=idx, columns=list(columns), dtype=float)


class TestQuantileWeights:
    def test_equal_and_weighted(self, idx):
        quantiles = frame([[1, 1, 2]] * 4, idx, "ABC")
        assert quantile_weights(quantiles, 1).iloc[0].tolist() == [0.5, 0.5, 0.0]
        caps = frame([[1, 3, 5]] * 4, idx, "ABC")
        assert quantile_weights(quantiles, 1, caps).iloc[0].tolist() == [0.25, 0.75, 0.0]

    def test_no_member_or_no_weight_is_zero(self, idx):
        quantiles = frame([[1, 1], [2, 2], [1, 1], [1, 1]], idx)
        caps = frame([[1, np.nan], [1, 1], [0, 0], [1, 1]], idx)
        weights = quantile_weights(quantiles, 1, caps)
        assert weights.iloc[0].tolist() == [1.0, 0.0]
        assert weights.iloc[1].tolist() == [0.0, 0.0]
        assert weights.iloc[2].tolist() == [0.0, 0.0]

    def test_bad_weight_by(self, idx):
        quantiles = frame([[1, 1]] * 4, idx)
        with pytest.raises(ValueError):
            quantile_weights(quantiles, 1, frame([[1, -1]] * 4, idx))


class TestPortfolioReturns:
    def test_one_period_holding_is_quantile_returns(self, factor_df, asset_returns):
        quantiles = to_quantiles(factor_df, 3)
        caps = asset_returns.abs() + 0.01
        for weight_by in (None, caps):
            expected = quantile_returns(quantiles, asset_returns, weight_by)
            for q in (1, 3):
                book = portfolio_returns(quantile_weights(quantiles, q, weight_by), asset_returns)
                pd.testing.assert_series_equal(book["Gross"], expected[f"Q{q}"], check_names=False)

    def test_rebalancing_after_drift_is_traded(self, idx):
        weights = frame([[0.5, 0.5]] * 4, idx)
        returns = frame([[0, 0], [0.10, -0.10], [0, 0], [0, 0]], idx)
        book = portfolio_returns(weights, returns, cost=0.01)
        assert book.loc[idx[1], "Gross"] == pytest.approx(0.0)
        # A drifted to 55% and B to 45%: restoring 50/50 trades 5% of the book each way.
        assert book.loc[idx[2], "Turnover"] == pytest.approx(0.05)
        assert book.loc[idx[2], "Cost"] == pytest.approx(2 * 0.01 * 0.05)
        assert book.loc[idx[2], "Net"] == pytest.approx(-0.001)
        assert book.loc[idx[3], "Turnover"] == pytest.approx(0.0)

    def test_first_formation_is_not_charged(self, idx):
        book = portfolio_returns(frame([[0.5, 0.5]] * 4, idx), frame([[0.01, 0.02]] * 4, idx), cost=0.01)
        assert idx[0] not in book.index
        assert np.isnan(book.loc[idx[1], "Turnover"])
        assert book.loc[idx[1], "Cost"] == 0.0
        assert book.loc[idx[1], "Net"] == book.loc[idx[1], "Gross"]

    def test_holding_lets_weights_drift(self, idx):
        weights = frame([[0.5, 0.5]] * 4, idx)
        returns = frame([[0, 0], [0.10, -0.10], [0.0, 0.20], [0, 0]], idx)
        book = portfolio_returns(weights, returns, holding=2)
        # No trade at t1: t2 is earned on the drifted 55/45 book.
        assert book.loc[idx[2], "Gross"] == pytest.approx(0.45 * 0.20)
        assert book.loc[idx[2], "Turnover"] == 0.0
        # Rebalanced at t2 from the book drifted again by t2's returns.
        drifted_a = 0.55 / 1.09
        assert book.loc[idx[3], "Turnover"] == pytest.approx(abs(drifted_a - 0.5))
        # Rebalancing every period earns the 50/50 return instead.
        assert portfolio_returns(weights, returns).loc[idx[2], "Gross"] == pytest.approx(0.10)

    def test_turnover_is_quantile_turnover_without_drift_or_resizing(self, factor_df, monthly_index):
        quantiles = to_quantiles(factor_df, 3)
        flat = pd.DataFrame(0.0, index=monthly_index, columns=factor_df.columns)
        book = portfolio_returns(quantile_weights(quantiles, 3), flat)
        # The trade at t (reported at t+1) against quantile_turnover at t.
        expected = quantile_turnover(quantiles, 3).shift(1).reindex(book.index)
        size = quantiles.eq(3).sum(axis=1)
        same_size = size.eq(size.shift(1)).shift(1, fill_value=False).reindex(book.index, fill_value=False)
        assert same_size.sum() > 10
        assert book["Turnover"][same_size].to_numpy() == pytest.approx(expected[same_size].to_numpy())
        # When the book shrinks or grows, the remaining names are resized too.
        assert (book["Turnover"][~same_size].iloc[1:] >= expected[~same_size].iloc[1:] - 1e-12).all()

    def test_missing_return_leaves_the_book(self, idx):
        weights = frame([[0.5, 0.5]] * 4, idx)
        returns = frame([[0, 0], [np.nan, 0.04], [0.50, 0.02], [0, 0]], idx)
        book = portfolio_returns(weights, returns, holding=3)
        assert book.loc[idx[1], "Gross"] == pytest.approx(0.04)
        # A is gone until the next rebalance, so its +50% is not earned.
        assert book.loc[idx[2], "Gross"] == pytest.approx(0.02)

    def test_book_whose_assets_all_leave_holds_cash(self):
        idx = pd.date_range("2020-01-31", periods=7, freq="ME")
        weights = frame([[1.0, 0.0]] * 7, idx)
        returns = frame([[0, 0], [np.nan, 0.03], [0.10, 0.03], [0.20, 0.03],
                         [0.05, 0.03], [0.01, 0.03], [0.02, 0.03]], idx)
        book = portfolio_returns(weights, returns, holding=3, cost=0.01)
        # A, the only asset held, has no return at t1: the book is cash until t3's rebalance.
        assert book.index.equals(idx[1:])
        assert book.loc[idx[1:4], "Gross"].tolist() == [0.0, 0.0, 0.0]
        # Buying the whole book from cash sells nothing: turnover 0.5, cost = cost x 1.
        assert book.loc[idx[4], "Turnover"] == 0.5
        assert book.loc[idx[4], "Cost"] == pytest.approx(0.01)
        assert book.loc[idx[4], "Gross"] == pytest.approx(0.05)
        assert book.loc[idx[5], "Turnover"] == 0.0

    def test_wiped_out_book_holds_cash(self, idx):
        book = portfolio_returns(frame([[1.0, 0.0]] * 4, idx),
                                 frame([[0, 0], [-1.0, 0.1], [0.5, 0.1], [0.5, 0.1]], idx), holding=4)
        assert book["Gross"].tolist() == [-1.0, 0.0, 0.0]

    def test_internal_blank_row_raises(self, idx):
        weights = frame([[0.5, 0.5]] * 4, idx)
        returns = frame([[0.01, 0.02], [np.nan, np.nan], [0.01, 0.02], [0.01, 0.02]], idx)
        with pytest.raises(ValueError, match="no values on 2020-02-29, between"):
            portfolio_returns(weights, returns)
        returns.iloc[2] = np.nan
        with pytest.raises(ValueError, match=r"2020-02-29 \(and 1 other dates\)"):
            portfolio_returns(weights, returns)

    def test_leading_and_trailing_blank_rows_are_allowed(self):
        idx = pd.date_range("2020-01-31", periods=7, freq="ME")
        weights = frame([[0.5, 0.5]] * 7, idx)
        returns = frame([[np.nan, np.nan], [np.nan, np.nan], [0.01, 0.03], [0.0, 0.0],
                         [0.02, 0.04], [np.nan, np.nan], [np.nan, np.nan]], idx)
        book = portfolio_returns(weights, returns, holding=2)
        # Formed at t1, the day before returns start, and rebalanced at t3: its trade shows at t4.
        assert book.index.equals(idx[2:5])
        assert np.isnan(book.loc[idx[2], "Turnover"])
        assert book.loc[idx[3], "Turnover"] == 0.0
        assert book.loc[idx[4], "Turnover"] > 0
        assert portfolio_returns(weights, returns * np.nan).empty

    def test_rebalance_without_target_keeps_the_book(self, idx):
        weights = frame([[0.5, 0.5], [0, 0], [0, 0], [0, 0]], idx)
        returns = frame([[0, 0], [0.10, -0.10], [0.0, 0.20], [0, 0]], idx)
        book = portfolio_returns(weights, returns)
        assert book.loc[idx[2], "Gross"] == pytest.approx(0.45 * 0.20)
        assert book["Turnover"].iloc[1:].eq(0).all()

    def test_no_target_gives_no_rows(self, idx):
        book = portfolio_returns(frame([[0, 0]] * 4, idx), frame([[0.01, 0.02]] * 4, idx))
        assert book.empty and list(book.columns) == ["Gross", "Turnover", "Cost", "Net"]

    def test_bad_inputs(self, idx):
        weights, returns = frame([[0.5, 0.5]] * 4, idx), frame([[0.01, 0.02]] * 4, idx)
        with pytest.raises(ValueError):
            portfolio_returns(frame([[1.5, -0.5]] * 4, idx), returns)
        with pytest.raises(ValueError):
            portfolio_returns(weights, returns.iloc[1:])
        for holding in (0, 1.5, True):
            with pytest.raises(ValueError):
                portfolio_returns(weights, returns, holding=holding)
        for cost in (-0.01, np.nan, True, "1bp"):
            with pytest.raises(ValueError):
                portfolio_returns(weights, returns, cost=cost)


class TestLongShortReturns:
    def test_matches_the_quantile_spread(self, factor_df, asset_returns):
        quantiles = to_quantiles(factor_df, 3)
        spread = long_short_returns(quantiles, asset_returns, cost=0.002)
        q_returns = quantile_returns(quantiles, asset_returns)
        pd.testing.assert_series_equal(spread["Gross"], (q_returns["Q3"] - q_returns["Q1"]).loc[spread.index],
                                       check_names=False)
        assert list(spread.columns) == ["Long", "Short", "Gross", "Cost", "Net", "Long Turnover", "Short Turnover"]
        assert (spread["Net"] == spread["Gross"] - spread["Cost"]).all()
        expected_cost = 2 * 0.002 * (spread["Long Turnover"] + spread["Short Turnover"]).fillna(0)
        pd.testing.assert_series_equal(spread["Cost"], expected_cost, check_names=False)

    def test_chosen_legs(self, factor_df, asset_returns):
        quantiles = to_quantiles(factor_df, 3)
        spread = long_short_returns(quantiles, asset_returns, long=1, short=2)
        q_returns = quantile_returns(quantiles, asset_returns)
        pd.testing.assert_series_equal(spread["Long"], q_returns["Q1"].loc[spread.index], check_names=False)

    def test_a_leg_that_empties_keeps_the_other_legs_dates(self):
        idx = pd.date_range("2020-01-31", periods=5, freq="ME")
        quantiles = frame([[1, 2, 2]] * 5, idx, "ABC")
        returns = frame([[0, 0, 0], [np.nan, 0.02, 0.04], [0.01, 0.02, 0.04],
                         [0.01, 0.02, 0.04], [0.01, 0.02, 0.04]], idx, "ABC")
        spread = long_short_returns(quantiles, returns, holding=2)
        assert spread.index.equals(idx[1:])
        assert spread.loc[idx[1], "Long"] == pytest.approx(0.03)
        assert spread.loc[idx[1:3], "Short"].tolist() == [0.0, 0.0]
        assert spread.loc[idx[4], "Short Turnover"] == 0.0
        assert spread.loc[idx[3], "Short Turnover"] == 0.5

    def test_legs_rebalance_on_the_same_dates(self):
        idx = pd.date_range("2020-01-31", periods=8, freq="ME")
        # The short leg is formed at t0, but nothing is labelled 2 before t1.
        quantiles = frame([[1, 1, np.nan, np.nan]] + [[1, 1, 2, 2]] * 7, idx, "ABCD")
        returns = frame([[0.10, -0.10, 0.20, -0.20]] * 8, idx, "ABCD")
        spread = long_short_returns(quantiles, returns, holding=3, cost=0.01)
        # The spread starts at t2 and both legs trade at t1, t4 and t7 (shown a row later).
        assert spread.index.equals(idx[2:])
        for leg in ("Long Turnover", "Short Turnover"):
            assert spread.index[spread[leg] > 0].drop(idx[2], errors="ignore").tolist() == [idx[5]]
        # A leg alone keeps its own clock, from its own first date.
        alone = portfolio_returns(quantile_weights(quantiles, 1), returns, holding=3)
        assert alone.index[alone["Turnover"] > 0].tolist() == [idx[4], idx[7]]

    def test_internal_blank_row_raises(self, factor_df, asset_returns):
        quantiles = to_quantiles(factor_df, 3)
        asset_returns.iloc[5] = np.nan
        with pytest.raises(ValueError, match="no values on"):
            long_short_returns(quantiles, asset_returns)

    def test_bad_legs(self, factor_df, asset_returns):
        quantiles = to_quantiles(factor_df, 3)
        with pytest.raises(ValueError):
            long_short_returns(quantiles, asset_returns, long=2, short=2)
        with pytest.raises(ValueError):
            long_short_returns(quantiles, asset_returns, long=7)
        with pytest.raises(ValueError):
            long_short_returns(quantiles * np.nan, asset_returns)
        with pytest.raises(ValueError):
            long_short_returns(quantiles, asset_returns, holding=0)
        with pytest.raises(ValueError):
            long_short_returns(quantiles, asset_returns, cost=-0.01)


class TestDateOrder:
    def test_unsorted_or_repeated_dates_raise(self, idx):
        weights, returns = frame([[0.5, 0.5]] * 4, idx), frame([[0.01, 0.02]] * 4, idx)
        shuffled = idx[[0, 2, 1, 3]]
        with pytest.raises(ValueError, match="weights has dates out of order"):
            portfolio_returns(weights.set_axis(shuffled), returns.set_axis(shuffled))
        repeated = idx[[0, 1, 1, 3]]
        with pytest.raises(ValueError, match="more than one row for 2020-02-29"):
            portfolio_returns(weights.set_axis(repeated), returns.set_axis(repeated))
