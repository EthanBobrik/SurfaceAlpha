"""Tests for portfolio/variance_premium.py — which straddle is traded, when, and what a book of them earns."""

import numpy as np
import pandas as pd
import pytest

from volregime.portfolio.straddle import straddle_value
from volregime.portfolio.variance_premium import (
    build_trades,
    cohort_pnl,
    daily_pnl,
    positions,
    rank_ic,
    select_straddles,
    spot_path,
    trade_pnl,
)

DAY = pd.Timestamp("2021-03-01")


def _quotes(expiration, strike, call=(2.0, 2.2), put=(1.9, 2.1), date=DAY, symbol="AAA", spot=100.0):
    base = {"date": date, "symbol": symbol, "expiration": pd.Timestamp(expiration), "strike": float(strike), "spot": spot}
    return [{**base, "call_put": "C", "bid": call[0], "ask": call[1]},
            {**base, "call_put": "P", "bid": put[0], "ask": put[1]}]


def _chain(*groups):
    return pd.DataFrame([row for group in groups for row in group])


class TestSelectStraddles:
    def test_takes_the_expiry_closest_to_the_target(self):
        chain = _chain(_quotes("2021-03-19", 100), _quotes("2021-03-29", 100), _quotes("2021-04-09", 100))
        out = select_straddles(chain, target_days=30, tolerance_days=7)
        assert len(out) == 1 and out.loc[0, "expiration"] == pd.Timestamp("2021-03-29")      # 28 days, not 18 or 39

    def test_no_expiry_near_the_target_means_no_straddle(self):
        chain = _chain(_quotes("2021-03-19", 100), _quotes("2021-04-16", 100))               # 18 and 46 days
        assert select_straddles(chain, target_days=30, tolerance_days=7).empty

    def test_of_two_equally_close_expiries_the_shorter_wins(self):
        chain = _chain(_quotes("2021-04-02", 100), _quotes("2021-03-29", 100))               # 32 and 28 days
        assert select_straddles(chain).loc[0, "expiration"] == pd.Timestamp("2021-03-29")

    def test_takes_the_strike_closest_to_spot(self):
        chain = _chain(_quotes("2021-03-31", 95), _quotes("2021-03-31", 101), _quotes("2021-03-31", 102.5))
        assert select_straddles(chain).loc[0, "strike"] == 101.0

    def test_price_is_the_sum_of_the_two_legs(self):
        out = select_straddles(_chain(_quotes("2021-03-31", 100, call=(2.0, 2.2), put=(1.9, 2.1)))).loc[0]
        assert out["bid"] == pytest.approx(3.9) and out["ask"] == pytest.approx(4.3)
        assert out["spot"] == 100.0 and out["symbol"] == "AAA" and out["date"] == DAY

    @pytest.mark.parametrize("bad_leg", [
        {"call": (0.0, 2.2)},            # nobody bids for the call
        {"put": (2.3, 2.1)},             # crossed
        {"put": (np.nan, 2.1)},
    ])
    def test_a_strike_without_two_real_quotes_is_passed_over(self, bad_leg):
        chain = _chain(_quotes("2021-03-31", 100, **bad_leg), _quotes("2021-03-31", 101))
        assert select_straddles(chain).loc[0, "strike"] == 101.0

    def test_a_strike_with_one_leg_listed_is_passed_over(self):
        chain = _chain(_quotes("2021-03-31", 100)[:1], _quotes("2021-03-31", 101))
        assert select_straddles(chain).loc[0, "strike"] == 101.0

    def test_a_strike_far_from_spot_is_not_at_the_money(self):
        chain = _chain(_quotes("2021-03-31", 104))
        assert select_straddles(chain, max_strike_gap=0.025).empty
        assert len(select_straddles(chain, max_strike_gap=0.05)) == 1

    def test_an_expiry_with_no_usable_strike_gives_way_to_the_next_closest(self):
        chain = _chain(_quotes("2021-03-31", 100, call=(0.0, 0.1)), _quotes("2021-04-02", 100))
        assert select_straddles(chain).loc[0, "expiration"] == pd.Timestamp("2021-04-02")

    def test_one_straddle_per_symbol_and_day(self):
        next_day = DAY + pd.Timedelta(days=1)
        chain = _chain(
            _quotes("2021-03-31", 100), _quotes("2021-03-31", 101),
            _quotes("2021-03-31", 50, symbol="BBB", spot=50.2), _quotes("2021-03-31", 100, symbol="BBB", spot=50.2),
            _quotes("2021-03-31", 99, date=next_day, spot=99.2),
        )
        out = select_straddles(chain).set_index(["symbol", "date"])["strike"]
        assert len(out) == 3
        assert out["AAA", DAY] == 100.0 and out["BBB", DAY] == 50.0 and out["AAA", next_day] == 99.0


class TestSpotPath:
    def _close(self, n=40):
        days = pd.bdate_range("2021-03-01", periods=n)
        return pd.Series(np.linspace(50.0, 60.0, n), index=days)

    def test_runs_from_the_entry_close_to_the_expiry_close(self):
        close = self._close()
        days = close.index
        path = spot_path(close, days[3], days[24], entry_spot=close[days[3]])
        assert path.index[0] == days[3] and path.index[-1] == days[24] and len(path) == 22
        np.testing.assert_allclose(path.to_numpy(), close[days[3]:days[24]].to_numpy())

    def test_an_expiry_on_a_closed_day_settles_on_the_last_open_day_before(self):
        close = self._close()
        saturday = pd.Timestamp("2021-03-27")
        assert spot_path(close, close.index[0], saturday, entry_spot=50.0).index[-1] == pd.Timestamp("2021-03-26")

    def test_prices_are_put_in_the_units_of_the_entry_day(self):
        """The price file is adjusted for later splits; the option's spot and strike are not."""
        close = self._close()
        days = close.index
        path = spot_path(close, days[3], days[24], entry_spot=4 * close[days[3]])
        np.testing.assert_allclose(path.to_numpy(), 4 * close[days[3]:days[24]].to_numpy())

    def test_no_path_without_an_entry_close(self):
        close = self._close()
        assert spot_path(close, pd.Timestamp("2021-03-06"), close.index[30], entry_spot=50.0) is None    # a Saturday

    def test_no_path_when_prices_stop_before_expiry(self):
        close = self._close()
        assert spot_path(close, close.index[30], close.index[-1] + pd.Timedelta(days=5), entry_spot=50.0) is None

    def test_no_path_when_the_option_expires_on_the_entry_day(self):
        close = self._close()
        assert spot_path(close, close.index[5], close.index[5], entry_spot=50.0) is None


def _market(n_days=120, symbols=("AAA", "BBB"), sigma=0.3, seed=0):
    """Random-walk closes and, for every symbol and day, a 30-day straddle priced at `sigma` with a 4% spread."""
    days = pd.bdate_range("2020-01-01", periods=n_days)
    closes, rows = {}, []
    for k, symbol in enumerate(symbols):
        rng = np.random.default_rng(seed + k)
        close = pd.Series(100.0 * (k + 1) * np.exp(np.cumsum(rng.normal(0, sigma / np.sqrt(252), n_days))), index=days)
        closes[symbol] = close
        for day in days:
            expiration = day + pd.Timedelta(days=30)
            n = int(((days > day) & (days <= expiration)).sum())
            strike = float(round(close[day]))
            mid = straddle_value(close[day], strike, sigma, n / 252.0)
            rows.append({"date": day, "symbol": symbol, "expiration": expiration, "strike": strike,
                         "spot": close[day], "bid": 0.98 * mid, "ask": 1.02 * mid})
    return days, closes, pd.DataFrame(rows)


def _signals(days, symbols=("AAA", "BBB")):
    return pd.MultiIndex.from_product([days, symbols], names=["date", "symbol"]).to_frame(index=False)


class TestBuildTrades:
    def test_the_trade_is_opened_the_day_after_the_signal(self):
        days, closes, straddles = _market()
        trades, _ = build_trades(_signals(days[20:21]), straddles, closes)
        row = trades.set_index("symbol").loc["AAA"]
        quote = straddles.set_index(["symbol", "date"]).loc[("AAA", days[21])]
        assert row["signal_date"] == days[20] and row["entry_date"] == days[21]
        assert row["premium"] == pytest.approx((quote["bid"] + quote["ask"]) / 2)
        assert row["half_spread"] == pytest.approx((quote["ask"] - quote["bid"]) / 2)
        assert row["strike"] == quote["strike"] and row["spot"] == pytest.approx(quote["spot"])

    def test_quotes_of_the_signal_day_are_never_used(self):
        days, closes, straddles = _market()
        changed = straddles.copy()
        on_signal_day = changed["date"] == days[20]
        changed.loc[on_signal_day, ["bid", "ask"]] *= 3.0
        changed.loc[on_signal_day, "strike"] += 7.0
        a, daily_a = build_trades(_signals(days[20:21]), straddles, closes)
        b, daily_b = build_trades(_signals(days[20:21]), changed, closes)
        pd.testing.assert_frame_equal(a, b)
        pd.testing.assert_frame_equal(daily_a, daily_b)

    def test_no_quote_on_the_entry_day_means_no_trade(self):
        days, closes, straddles = _market()
        gap = straddles[~((straddles["date"] == days[21]) & (straddles["symbol"] == "AAA"))]
        trades, _ = build_trades(_signals(days[20:21]), gap, closes)
        assert list(trades["symbol"]) == ["BBB"]                      # AAA is skipped, not opened a day late

    def test_a_signal_on_the_last_price_day_cannot_be_traded(self):
        days, closes, straddles = _market()
        trades, daily = build_trades(_signals(days[-1:]), straddles, closes)
        assert trades.empty and daily.empty

    def test_a_straddle_that_expires_after_the_prices_end_is_skipped(self):
        days, closes, straddles = _market()
        trades, _ = build_trades(_signals(days[-10:-9]), straddles, closes)
        assert trades.empty

    def test_the_implied_vol_reprices_the_straddle(self):
        days, closes, straddles = _market(sigma=0.3)
        trades, _ = build_trades(_signals(days[20:25]), straddles, closes)
        for row in trades.itertuples():
            assert straddle_value(row.spot, row.strike, row.sigma, row.n_days / 252.0) == pytest.approx(row.premium)
            assert row.sigma == pytest.approx(0.3, rel=1e-5)

    def test_daily_rows_run_from_entry_to_expiry_and_add_up(self):
        days, closes, straddles = _market()
        trades, daily = build_trades(_signals(days[20:23]), straddles, closes, hedge_cost_bps=7.0)
        assert list(trades.index) == list(range(len(trades)))
        for trade_id, row in trades.iterrows():
            rows = daily[daily["trade"] == trade_id]
            assert rows["date"].iloc[0] == row["entry_date"] and rows["date"].iloc[-1] == row["expiry_date"]
            assert len(rows) == row["n_days"] + 1
            assert rows["gross"].iloc[0] == 0.0                      # nothing is earned on the day of entry
            assert rows["gross"].sum() == pytest.approx(row["gross"])
            assert rows["hedge_cost"].sum() == pytest.approx(row["hedge_cost"])
            assert rows["hedge_cost"].iloc[-1] == 0.0                # no hedge trade at expiry

    def test_gross_is_what_the_hedged_straddle_made(self):
        from volregime.portfolio.straddle import hedge_turnover, hedged_straddle_pnl
        days, closes, straddles = _market()
        trades, _ = build_trades(_signals(days[20:21]), straddles, closes, hedge_cost_bps=7.0)
        row = trades.set_index("symbol").loc["BBB"]
        path = closes["BBB"][row["entry_date"]:row["expiry_date"]].to_numpy()
        assert row["gross"] == pytest.approx(hedged_straddle_pnl(path, row["strike"], row["sigma"]).sum())
        assert row["hedge_cost"] == pytest.approx(7e-4 * hedge_turnover(path, row["strike"], row["sigma"]).sum())

    def test_only_prices_between_entry_and_expiry_matter(self):
        days, closes, straddles = _market()
        a, _ = build_trades(_signals(days[20:21]), straddles, closes)
        after = a["expiry_date"].max()
        moved = {s: c.where((c.index >= days[21]) & (c.index <= after), c * 1.5) for s, c in closes.items()}
        b, _ = build_trades(_signals(days[20:21]), straddles, moved)
        pd.testing.assert_frame_equal(a, b)

    def test_a_quote_below_the_payoff_is_skipped(self):
        days, closes, straddles = _market()
        broken = straddles.copy()
        hit = (broken["date"] == days[21]) & (broken["symbol"] == "AAA")
        broken.loc[hit, "strike"] = broken.loc[hit, "spot"] * 1.5      # payoff today is far above the quoted price
        trades, _ = build_trades(_signals(days[20:21]), broken, closes)
        assert list(trades["symbol"]) == ["BBB"]


class TestPositions:
    DATES = np.array(["2021-01-04"] * 5 + ["2021-01-05"] * 4, dtype="datetime64[ns]")
    GAP = np.array([0.3, -0.1, 0.05, -0.4, 0.2, -0.2, -0.3, -0.1, np.nan])

    def test_short_all_sells_every_straddle_equally(self):
        w = positions(self.DATES, self.GAP, "short_all")
        np.testing.assert_allclose(w[:5], -0.2)
        np.testing.assert_allclose(w[5:8], -1 / 3)
        assert w[8] == 0.0                                           # no signal, no position

    def test_sign_buys_where_the_forecast_is_above_implied(self):
        w = positions(self.DATES, self.GAP, "sign")
        np.testing.assert_allclose(w[:5], [0.2, -0.2, 0.2, -0.2, 0.2])
        np.testing.assert_allclose(w[5:], [-1 / 3, -1 / 3, -1 / 3, 0.0])

    def test_cross_section_buys_the_top_half_and_sells_the_bottom_half(self):
        w = positions(self.DATES, self.GAP, "cross_section")
        np.testing.assert_allclose(w[:5], [0.25, -0.25, 0.0, -0.25, 0.25])     # the middle name of five sits out
        np.testing.assert_allclose(w[5:], [0.0, -0.5, 0.5, 0.0])               # relative, even when every gap is negative

    def test_every_day_has_a_gross_weight_of_one(self):
        for rule in ("short_all", "sign", "cross_section"):
            w = positions(self.DATES, self.GAP, rule)
            assert np.abs(w[:5]).sum() == pytest.approx(1.0) and np.abs(w[5:]).sum() == pytest.approx(1.0)

    def test_cross_section_is_flat_in_total(self):
        w = positions(self.DATES, self.GAP, "cross_section")
        assert w[:5].sum() == pytest.approx(0.0) and w[5:].sum() == pytest.approx(0.0)

    def test_cross_section_needs_names_on_both_sides(self):
        dates = np.array(["2021-01-04"] * 3, dtype="datetime64[ns]")
        np.testing.assert_array_equal(positions(dates, np.array([0.1, 0.1, 0.1]), "cross_section"), 0.0)
        np.testing.assert_array_equal(positions(dates[:1], np.array([0.1]), "cross_section"), 0.0)

    def test_an_unknown_rule_is_refused(self):
        with pytest.raises(ValueError, match="rule"):
            positions(self.DATES, self.GAP, "momentum")


def _book():
    """Three trades: two opened for one signal day, one for the next."""
    d = pd.bdate_range("2021-01-04", periods=6)
    trades = pd.DataFrame({
        "signal_date": [d[0], d[0], d[1]], "symbol": ["AAA", "BBB", "AAA"],
        "entry_date": [d[1], d[1], d[2]], "expiry_date": [d[3], d[3], d[4]],
        "premium": [4.0, 10.0, 5.0], "half_spread": [0.1, 0.5, 0.2], "vega": [20.0, 40.0, 25.0],
        "gross": [1.0, -3.0, 0.5], "hedge_cost": [0.02, 0.05, 0.01],
    })
    daily = pd.DataFrame({
        "trade": [0, 0, 0, 1, 1, 1, 2, 2, 2],
        "date": [d[1], d[2], d[3], d[1], d[2], d[3], d[2], d[3], d[4]],
        "gross": [0.0, 0.4, 0.6, 0.0, -1.0, -2.0, 0.0, 0.2, 0.3],
        "hedge_cost": [0.01, 0.01, 0.0, 0.03, 0.02, 0.0, 0.01, 0.0, 0.0],
    })
    return d, trades, daily


class TestBookPnl:
    def test_a_trade_earns_its_gross_minus_costs_per_unit_of_premium(self):
        _, trades, _ = _book()
        long = trade_pnl(trades, np.array([1.0, 1.0, 1.0]), spread_fraction=1.0)
        np.testing.assert_allclose(long, [(1.0 - 0.1 - 0.02) / 4.0, (-3.0 - 0.5 - 0.05) / 10.0, (0.5 - 0.2 - 0.01) / 5.0])

    def test_costs_are_paid_on_both_sides(self):
        _, trades, _ = _book()
        short = trade_pnl(trades, np.array([-1.0, -1.0, -1.0]), spread_fraction=1.0)
        np.testing.assert_allclose(short, [(-1.0 - 0.1 - 0.02) / 4.0, (3.0 - 0.5 - 0.05) / 10.0, (-0.5 - 0.2 - 0.01) / 5.0])

    def test_spread_fraction_scales_the_spread_only(self):
        _, trades, _ = _book()
        np.testing.assert_allclose(trade_pnl(trades, np.ones(3), spread_fraction=0.0), [(1.0 - 0.02) / 4.0, (-3.0 - 0.05) / 10.0, (0.5 - 0.01) / 5.0])
        np.testing.assert_allclose(trade_pnl(trades, np.ones(3), spread_fraction=0.5)[0], (1.0 - 0.05 - 0.02) / 4.0)

    def test_weights_scale_the_position(self):
        _, trades, _ = _book()
        np.testing.assert_allclose(trade_pnl(trades, np.array([0.5, 0.0, -0.25])),
                                   [0.5 * (1.0 - 0.1 - 0.02) / 4.0, 0.0, 0.25 * (-0.5 - 0.2 - 0.01) / 5.0])

    def test_vega_unit_is_vol_points(self):
        _, trades, _ = _book()
        np.testing.assert_allclose(trade_pnl(trades, np.ones(3), spread_fraction=0.0, unit="vega")[0], (1.0 - 0.02) / (20.0 / 100))

    def test_an_unknown_unit_is_refused(self):
        _, trades, _ = _book()
        with pytest.raises(ValueError, match="unit"):
            trade_pnl(trades, np.ones(3), unit="shares")

    def test_cohorts_are_summed_by_signal_day(self):
        d, trades, _ = _book()
        weights = np.array([0.5, -0.5, 1.0])
        per_trade = trade_pnl(trades, weights)
        out = cohort_pnl(trades, weights)
        assert list(out.index) == [d[0], d[1]]
        np.testing.assert_allclose(out.to_numpy(), [per_trade[0] + per_trade[1], per_trade[2]])

    def test_the_daily_book_adds_up_to_the_trades(self):
        _, trades, daily = _book()
        weights = np.array([0.5, -0.5, 1.0])
        assert daily_pnl(trades, daily, weights).sum() == pytest.approx(trade_pnl(trades, weights).sum())

    def test_the_daily_book_puts_each_amount_on_its_day(self):
        d, trades, daily = _book()
        out = daily_pnl(trades, daily, np.array([1.0, 0.0, 0.0]), spread_fraction=1.0)
        assert out[d[1]] == pytest.approx(-(0.1 + 0.01) / 4.0)        # entry day: the spread and the opening hedge
        assert out[d[2]] == pytest.approx((0.4 - 0.01) / 4.0)
        assert out[d[3]] == pytest.approx(0.6 / 4.0)

    def test_the_daily_book_covers_every_day_a_trade_is_open(self):
        d, trades, daily = _book()
        out = daily_pnl(trades, daily, np.array([0.5, -0.5, 1.0]))
        assert list(out.index) == list(d[1:5])


class TestRankIc:
    def test_one_value_per_day(self):
        dates = np.array(["2021-01-04"] * 4 + ["2021-01-05"] * 4, dtype="datetime64[ns]")
        gap = np.array([0.1, 0.2, 0.3, 0.4, 0.1, 0.2, 0.3, 0.4])
        realised = np.array([1.0, 2.0, 5.0, 9.0, 4.0, 3.0, 2.0, 1.0])
        out = rank_ic(dates, gap, realised)
        np.testing.assert_allclose(out.to_numpy(), [1.0, -1.0])
        assert list(out.index) == [pd.Timestamp("2021-01-04"), pd.Timestamp("2021-01-05")]

    def test_missing_values_and_thin_days_are_left_out(self):
        dates = np.array(["2021-01-04"] * 4 + ["2021-01-05"] * 2, dtype="datetime64[ns]")
        gap = np.array([0.1, np.nan, 0.3, 0.4, 0.1, 0.2])
        realised = np.array([1.0, 50.0, 2.0, 3.0, 1.0, 2.0])
        out = rank_ic(dates, gap, realised, min_names=3)
        assert list(out.index) == [pd.Timestamp("2021-01-04")] and out.iloc[0] == pytest.approx(1.0)


class TestLongOnlyRules:
    DATES = np.array(["d1"] * 10 + ["d2"] * 4)

    def test_long_top_buys_the_top_share_equally_and_sells_nothing(self):
        score = np.r_[np.arange(10.0), [3.0, 1.0, 2.0, 0.0]]
        w = positions(self.DATES, score, "long_top", share=0.2)
        assert np.all(w >= 0)
        assert w[:10].sum() == pytest.approx(1.0) and w[10:].sum() == pytest.approx(1.0)
        assert np.flatnonzero(w[:10]).tolist() == [8, 9]            # ceil(0.2 * 10) = 2 names
        assert np.flatnonzero(w[10:]).tolist() == [0]               # ceil(0.2 * 4) = 1 name

    def test_long_top_leaves_rows_without_a_score_out(self):
        score = np.r_[np.arange(9.0), np.nan, [3.0, 1.0, 2.0, 0.0]]
        w = positions(self.DATES, score, "long_top", share=0.2)
        assert w[9] == 0.0 and np.count_nonzero(w[:10]) == 2       # ceil(0.2 * 9) = 2

    def test_long_all_buys_every_scored_row_equally(self):
        score = np.r_[np.arange(9.0), np.nan, [3.0, 1.0, 2.0, 0.0]]
        w = positions(self.DATES, score, "long_all")
        assert w[:9] == pytest.approx(np.full(9, 1 / 9)) and w[9] == 0.0 and w[10:] == pytest.approx(np.full(4, 0.25))

    def test_long_top_needs_a_share(self):
        with pytest.raises(ValueError):
            positions(self.DATES, np.arange(14.0), "long_top")


class TestHedgeEveryInTrades:
    def test_build_trades_passes_the_hedge_frequency_through(self):
        days = pd.bdate_range("2021-03-01", periods=30)
        rng = np.random.default_rng(0)
        close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 30))), index=days)
        straddles = pd.DataFrame({"date": [days[1]], "symbol": ["AAA"], "expiration": [days[22]], "strike": [close.iloc[1]],
                                  "spot": [close.iloc[1]], "bid": [6.0], "ask": [6.4]})
        signals = pd.DataFrame({"date": [days[0]], "symbol": ["AAA"]})
        daily, weekly = (build_trades(signals, straddles, {"AAA": close}, hedge_cost_bps=1.0, hedge_every=k)[0] for k in (1, 5))
        assert weekly["hedge_cost"].iloc[0] < daily["hedge_cost"].iloc[0]
        assert weekly["gross"].iloc[0] != daily["gross"].iloc[0]
