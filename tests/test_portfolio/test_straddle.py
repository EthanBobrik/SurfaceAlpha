"""Tests for portfolio/straddle.py — the value of a straddle and what holding one, delta-hedged, pays."""

import numpy as np
import pytest

from volregime.portfolio.straddle import (
    hedge_turnover,
    hedged_straddle_pnl,
    implied_vol,
    straddle_delta,
    straddle_value,
    straddle_vega,
)

N_DAYS = 21
TAU = N_DAYS / 252.0


def _paths(n_paths, sigma, seed, spot=100.0, n_days=N_DAYS):
    """Daily closes of a driftless random walk with the given annual vol; row = path, first column = entry."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / 252.0
    steps = rng.normal(-0.5 * sigma ** 2 * dt, sigma * np.sqrt(dt), size=(n_paths, n_days))
    return spot * np.exp(np.c_[np.zeros(n_paths), np.cumsum(steps, axis=1)])


class TestValue:
    def test_known_value(self):
        """Call(100, 100, 20%, 1y, no rates) is 7.9656, and at the money the put is worth the same."""
        assert straddle_value(100.0, 100.0, 0.2, 1.0) == pytest.approx(15.9311, abs=1e-3)

    def test_at_expiry_it_is_the_payoff(self):
        np.testing.assert_allclose(straddle_value(np.array([90.0, 100.0, 113.0]), 100.0, 0.3, 0.0), [10.0, 0.0, 13.0])

    def test_never_below_the_payoff(self):
        spot = np.linspace(60, 160, 41)
        assert (straddle_value(spot, 100.0, 0.25, TAU) >= np.abs(spot - 100.0) - 1e-12).all()

    def test_rises_with_vol_and_with_time(self):
        assert straddle_value(100.0, 100.0, 0.3, TAU) > straddle_value(100.0, 100.0, 0.2, TAU)
        assert straddle_value(100.0, 100.0, 0.2, 2 * TAU) > straddle_value(100.0, 100.0, 0.2, TAU)

    def test_scales_with_the_price_level(self):
        """A split divides spot and strike by the same number; the value follows."""
        assert straddle_value(400.0, 420.0, 0.3, TAU) == pytest.approx(4 * straddle_value(100.0, 105.0, 0.3, TAU))


class TestGreeks:
    @pytest.mark.parametrize("spot", [85.0, 100.0, 118.0])
    def test_delta_is_the_slope_in_spot(self, spot):
        bump = 1e-3
        slope = (straddle_value(spot + bump, 100.0, 0.3, TAU) - straddle_value(spot - bump, 100.0, 0.3, TAU)) / (2 * bump)
        assert straddle_delta(spot, 100.0, 0.3, TAU) == pytest.approx(slope, abs=1e-6)

    def test_delta_at_expiry_is_the_side_of_the_strike(self):
        np.testing.assert_array_equal(straddle_delta(np.array([90.0, 100.0, 113.0]), 100.0, 0.3, 0.0), [-1.0, 0.0, 1.0])

    def test_delta_is_small_at_the_money_and_bounded(self):
        assert abs(straddle_delta(100.0, 100.0, 0.3, TAU)) < 0.05
        deltas = straddle_delta(np.linspace(50, 200, 31), 100.0, 0.3, TAU)
        assert (np.abs(deltas) <= 1.0).all() and (np.diff(deltas) >= 0).all()

    @pytest.mark.parametrize("spot", [90.0, 100.0, 110.0])
    def test_vega_is_the_slope_in_vol(self, spot):
        """Per 1.00 of vol (100 vol points), not per point."""
        bump = 1e-5
        slope = (straddle_value(spot, 100.0, 0.3 + bump, TAU) - straddle_value(spot, 100.0, 0.3 - bump, TAU)) / (2 * bump)
        assert straddle_vega(spot, 100.0, 0.3, TAU) == pytest.approx(slope, rel=1e-6)


class TestImpliedVol:
    @pytest.mark.parametrize("sigma", [0.08, 0.25, 0.9, 2.5])
    @pytest.mark.parametrize("strike", [97.5, 100.0, 104.0])
    def test_recovers_the_vol_behind_a_price(self, sigma, strike):
        price = straddle_value(100.0, strike, sigma, TAU)
        assert implied_vol(price, 100.0, strike, TAU) == pytest.approx(sigma, rel=1e-6)

    def test_one_vol_per_row(self):
        sigma = np.array([0.15, 0.4, 0.7])
        spot = np.array([50.0, 300.0, 1000.0])
        strike = np.array([50.5, 295.0, 1000.0])
        tau = np.array([20, 21, 23]) / 252.0
        np.testing.assert_allclose(implied_vol(straddle_value(spot, strike, sigma, tau), spot, strike, tau), sigma, rtol=1e-6)

    def test_a_price_at_or_below_the_payoff_has_no_vol(self):
        out = implied_vol(np.array([4.0, 3.9, 0.0]), 100.0, 96.0, TAU)
        assert np.isnan(out).all()

    def test_no_time_left_has_no_vol(self):
        assert np.isnan(implied_vol(5.0, 100.0, 100.0, 0.0))


class TestHedgedPnl:
    def test_a_price_that_never_moves_loses_the_whole_premium(self):
        premium = straddle_value(100.0, 100.0, 0.25, TAU)
        pnl = hedged_straddle_pnl(np.full(N_DAYS + 1, 100.0), 100.0, 0.25)
        assert len(pnl) == N_DAYS
        assert (pnl < 0).all()
        assert pnl.sum() == pytest.approx(-premium)

    def test_one_day_is_payoff_minus_premium_minus_the_hedge(self):
        premium = straddle_value(100.0, 102.0, 0.3, 1 / 252.0)
        delta = straddle_delta(100.0, 102.0, 0.3, 1 / 252.0)
        pnl = hedged_straddle_pnl(np.array([100.0, 107.0]), 102.0, 0.3)
        assert pnl == pytest.approx([5.0 - premium - delta * 7.0])

    def test_breaks_even_when_realised_vol_equals_implied(self):
        paths = _paths(3000, sigma=0.25, seed=0)
        totals = np.array([hedged_straddle_pnl(p, 100.0, 0.25).sum() for p in paths])
        assert abs(totals.mean()) < 4 * totals.std() / np.sqrt(len(totals))

    def test_hedging_removes_most_of_the_direction_risk(self):
        paths = _paths(3000, sigma=0.25, seed=1)
        hedged = np.array([hedged_straddle_pnl(p, 100.0, 0.25).sum() for p in paths])
        unhedged = np.abs(paths[:, -1] - 100.0) - straddle_value(100.0, 100.0, 0.25, TAU)
        assert hedged.std() < 0.5 * unhedged.std()

    def test_more_realised_vol_than_implied_pays_the_difference_in_value(self):
        """The hedge earns nothing on average, so the mean P&L is the straddle's value at the realised vol minus the price paid."""
        implied, realised = 0.25, 0.30
        paths = _paths(4000, sigma=realised, seed=2)
        totals = np.array([hedged_straddle_pnl(p, 100.0, implied).sum() for p in paths])
        expected = straddle_value(100.0, 100.0, realised, TAU) - straddle_value(100.0, 100.0, implied, TAU)
        assert totals.mean() == pytest.approx(expected, abs=4 * totals.std() / np.sqrt(len(totals)))
        # at the money that difference is vega times the gap in vol: the P&L per unit of vega reads in vol points
        assert expected == pytest.approx(straddle_vega(100.0, 100.0, implied, TAU) * (realised - implied), rel=0.01)

    def test_less_realised_vol_than_implied_loses(self):
        paths = _paths(2000, sigma=0.15, seed=3)
        assert np.mean([hedged_straddle_pnl(p, 100.0, 0.25).sum() for p in paths]) < 0

    def test_each_day_uses_the_hedge_set_the_evening_before(self):
        """A different last close changes the last day's P&L and nothing earlier."""
        path = _paths(1, sigma=0.3, seed=4)[0]
        moved = path.copy()
        moved[-1] *= 1.2
        a, b = hedged_straddle_pnl(path, 100.0, 0.3), hedged_straddle_pnl(moved, 100.0, 0.3)
        np.testing.assert_array_equal(a[:-1], b[:-1])
        assert a[-1] != b[-1]

    def test_a_split_changes_nothing_in_relative_terms(self):
        path = _paths(1, sigma=0.3, seed=5)[0]
        np.testing.assert_allclose(hedged_straddle_pnl(path / 4, 25.0, 0.3), hedged_straddle_pnl(path, 100.0, 0.3) / 4)

    def test_a_path_needs_two_closes(self):
        with pytest.raises(ValueError, match="two closes"):
            hedged_straddle_pnl(np.array([100.0]), 100.0, 0.3)


class TestHedgeTurnover:
    def test_first_trade_is_the_opening_hedge(self):
        path = _paths(1, sigma=0.3, seed=6)[0]
        turnover = hedge_turnover(path, 104.0, 0.3)
        assert len(turnover) == N_DAYS                       # one trade per close before expiry, none on expiry day
        assert turnover[0] == pytest.approx(abs(straddle_delta(100.0, 104.0, 0.3, TAU)) * 100.0)

    def test_later_trades_are_the_change_in_the_hedge(self):
        path = np.array([100.0, 103.0, 99.0])
        deltas = straddle_delta(path[:2], 100.0, 0.3, np.array([2, 1]) / 252.0)
        turnover = hedge_turnover(path, 100.0, 0.3)
        assert turnover[1] == pytest.approx(abs(deltas[1] - deltas[0]) * 103.0)

    def test_crossing_the_strike_trades_more_than_drifting_away(self):
        crossing = np.r_[100.0, np.tile([103.0, 97.0], 10), 103.0]
        drifting = np.linspace(100.0, 130.0, N_DAYS + 1)
        assert hedge_turnover(crossing, 100.0, 0.3).sum() > 3 * hedge_turnover(drifting, 100.0, 0.3).sum()


class TestHedgeEvery:
    """Rebalancing the hedge every k closes instead of every close."""

    def test_every_one_is_the_daily_hedge(self):
        spot = _paths(1, 0.3, seed=3)[0]
        assert np.array_equal(hedged_straddle_pnl(spot, 100.0, 0.3, every=1), hedged_straddle_pnl(spot, 100.0, 0.3))
        assert np.array_equal(hedge_turnover(spot, 100.0, 0.3, every=1), hedge_turnover(spot, 100.0, 0.3))

    def test_the_hedge_is_held_between_rebalances(self):
        spot = _paths(1, 0.3, seed=4)[0]
        tau = (len(spot) - 1 - np.arange(len(spot))) / 252.0
        delta = straddle_delta(spot, 100.0, 0.3, tau)
        held = delta[(np.arange(len(spot) - 1) // 5) * 5]
        value = straddle_value(spot, 100.0, 0.3, tau)
        expected = np.diff(value) - held * np.diff(spot)
        assert np.allclose(hedged_straddle_pnl(spot, 100.0, 0.3, every=5), expected)

    def test_stock_is_traded_only_on_rebalance_days(self):
        spot = _paths(1, 0.3, seed=5)[0]
        turnover = hedge_turnover(spot, 100.0, 0.3, every=5)
        days = np.arange(len(turnover))
        assert np.all(turnover[days % 5 != 0] == 0.0) and np.all(turnover[days % 5 == 0] > 0.0)

    def test_payoff_minus_premium_is_unchanged_without_a_hedge_move(self):
        flat = np.full(N_DAYS + 1, 100.0)
        assert hedged_straddle_pnl(flat, 100.0, 0.3, every=5).sum() == pytest.approx(hedged_straddle_pnl(flat, 100.0, 0.3).sum())
