"""Tests for data/option_flow.py — volume and open-interest features, and the 7-day implied vol."""

import numpy as np
import pandas as pd
import pytest

from volregime.data import option_flow as of

FILTERS = {"min_bid": 0.05, "max_spread_pct": 0.50, "min_iv": 0.02, "max_iv": 5.0, "min_delta_abs": 0.02, "max_delta_abs": 0.98}


def _contract(date, days_out, kind, volume=0, open_interest=0, gamma=0.0, iv=0.30, delta=None, bid=1.0, ask=1.1):
    date = pd.Timestamp(date)
    delta = (0.5 if kind == "call" else -0.5) if delta is None else delta
    return {"date": date, "expiration": date + pd.Timedelta(days=days_out), "type": kind, "volume": volume,
            "open_interest": open_interest, "gamma": gamma, "implied_volatility": iv, "delta": delta, "bid": bid, "ask": ask}


def _chain(rows):
    return pd.DataFrame(rows)


class TestDailyTotals:
    def test_calls_and_puts_are_summed_apart(self):
        chain = _chain([_contract("2021-03-01", 10, "call", volume=100, open_interest=1000, gamma=0.02),
                        _contract("2021-03-01", 20, "call", volume=50, open_interest=500, gamma=0.04),
                        _contract("2021-03-01", 10, "put", volume=30, open_interest=400, gamma=0.05)])
        row = of.daily_totals(chain).loc[pd.Timestamp("2021-03-01")]
        assert (row["call_volume"], row["put_volume"]) == (150, 30)
        assert row["call_oi_gamma"] == pytest.approx(1000 * 0.02 + 500 * 0.04) and row["put_oi_gamma"] == pytest.approx(400 * 0.05)
        assert row["open_interest"] == 1900

    def test_only_contracts_one_to_sixty_days_from_expiry_count(self):
        chain = _chain([_contract("2021-03-01", 0, "call", volume=1000, open_interest=1000, gamma=1.0),
                        _contract("2021-03-01", 1, "call", volume=1, open_interest=10, gamma=0.1),
                        _contract("2021-03-01", 60, "call", volume=2, open_interest=20, gamma=0.1),
                        _contract("2021-03-01", 61, "call", volume=1000, open_interest=1000, gamma=1.0)])
        row = of.daily_totals(chain).loc[pd.Timestamp("2021-03-01")]
        assert (row["call_volume"], row["open_interest"]) == (3, 30) and row["call_oi_gamma"] == pytest.approx(3.0)

    def test_totals_of_two_pieces_add_up_to_the_totals_of_the_whole(self):
        rng = np.random.default_rng(0)
        rows = [_contract(day, int(rng.integers(1, 70)), kind, int(rng.integers(0, 500)), int(rng.integers(0, 5000)), float(rng.random()))
                for day in pd.bdate_range("2021-03-01", periods=6) for kind in ("call", "put") for _ in range(8)]
        chain = _chain(rows).sample(frac=1.0, random_state=1).reset_index(drop=True)
        whole = of.daily_totals(chain)
        pieces = of.daily_totals(chain.iloc[:37]).add(of.daily_totals(chain.iloc[37:]), fill_value=0.0)
        pd.testing.assert_frame_equal(whole, pieces[whole.columns], check_dtype=False)

    def test_a_day_with_no_near_dated_contract_has_no_row(self):
        chain = _chain([_contract("2021-03-01", 90, "call", volume=5, open_interest=5, gamma=0.1)])
        assert of.daily_totals(chain).empty


def _totals(n, call_volume=100.0, put_volume=100.0, call_oi_gamma=30.0, put_oi_gamma=10.0, open_interest=1000.0):
    days = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame({"call_volume": call_volume, "put_volume": put_volume, "call_oi_gamma": call_oi_gamma,
                         "put_oi_gamma": put_oi_gamma, "open_interest": open_interest}, index=days).rename_axis("date")


class TestFlowFeatures:
    def test_net_gamma_is_the_call_share_minus_the_put_share(self):
        out = of.flow_features(_totals(70)).set_index("date")
        assert out["net_gamma"].iloc[-1] == pytest.approx((30 - 10) / (30 + 10))

    def test_net_gamma_is_missing_when_nobody_holds_gamma(self):
        out = of.flow_features(_totals(70, call_oi_gamma=0.0, put_oi_gamma=0.0))
        assert out["net_gamma"].isna().all()

    def test_put_call_volume_uses_the_last_five_days(self):
        totals = _totals(70)
        totals.iloc[-5:, totals.columns.get_loc("put_volume")] = [10, 20, 30, 40, 50]
        totals.iloc[-6, totals.columns.get_loc("put_volume")] = 1e6                 # six days back: outside the window
        out = of.flow_features(totals)
        assert out["pc_volume"].iloc[-1] == pytest.approx(np.log((150 + 1) / (500 + 1)))

    def test_volume_surprise_compares_five_days_with_sixty_three(self):
        totals = _totals(70)
        totals.iloc[-5:, totals.columns.get_loc("call_volume")] = 300.0             # total volume 400 a day for 5 days
        out = of.flow_features(totals)
        mean63 = (58 * 200 + 5 * 400) / 63
        assert out["volume_surprise"].iloc[-1] == pytest.approx(np.log(400 / mean63))
        assert out["volume_surprise"].iloc[-6] == pytest.approx(0.0)

    def test_volume_over_open_interest_uses_the_five_day_mean_volume(self):
        totals = _totals(70, open_interest=5000.0)
        totals.iloc[-1, totals.columns.get_loc("call_volume")] = 1100.0            # today 1,200; the 5-day mean is 400
        out = of.flow_features(totals)
        assert out["volume_over_oi"].iloc[-1] == pytest.approx(np.log((400 + 1) / (5000 + 1)))

    def test_a_week_without_volume_gives_a_missing_surprise(self):
        totals = _totals(70)
        totals.iloc[-5:, [totals.columns.get_loc("call_volume"), totals.columns.get_loc("put_volume")]] = 0.0
        out = of.flow_features(totals)
        assert np.isnan(out["volume_surprise"].iloc[-1]) and np.isfinite(out["volume_surprise"].iloc[-6])

    def test_the_order_of_the_rows_does_not_matter(self):
        rng = np.random.default_rng(4)
        totals = _totals(80)
        for column in totals.columns:
            totals[column] = rng.integers(1, 1000, len(totals)).astype(float)
        pd.testing.assert_frame_equal(of.flow_features(totals.sample(frac=1.0, random_state=5)), of.flow_features(totals))

    def test_windows_must_be_full(self):
        out = of.flow_features(_totals(70))
        assert out["pc_volume"].iloc[:4].isna().all() and out["pc_volume"].iloc[4:].notna().all()
        assert out["volume_surprise"].iloc[:62].isna().all() and out["volume_surprise"].iloc[62:].notna().all()

    def test_no_volume_gives_a_missing_surprise_not_an_infinite_one(self):
        out = of.flow_features(_totals(70, call_volume=0.0, put_volume=0.0))
        assert out["volume_surprise"].isna().all() and np.isfinite(out["pc_volume"].iloc[-1])

    def test_deleting_later_days_changes_nothing_before_them(self):
        rng = np.random.default_rng(3)
        totals = _totals(120)
        for column in totals.columns:
            totals[column] = rng.integers(1, 1000, len(totals)).astype(float)
        full = of.flow_features(totals)
        cut = of.flow_features(totals.iloc[:90])
        pd.testing.assert_frame_equal(full.iloc[:90].reset_index(drop=True), cut.reset_index(drop=True))

    def test_windows_start_again_after_a_hole_in_the_file(self):
        before, after = _totals(70), _totals(70)
        after.index = after.index + pd.Timedelta(days=365)                         # a year with no rows
        out = of.flow_features(pd.concat([before, after]))
        restart = out.iloc[70:]
        assert restart["pc_volume"].iloc[:4].isna().all() and restart["pc_volume"].iloc[4:].notna().all()
        assert restart["volume_surprise"].iloc[:62].isna().all() and restart["volume_surprise"].iloc[62:].notna().all()

    def test_a_market_closure_is_not_a_hole(self):
        totals = _totals(70)
        monday = totals.index[totals.index.dayofweek == 0][-2]
        totals = totals.drop([monday, monday + pd.Timedelta(days=1)])                 # Friday to Wednesday, as after Sandy in 2012
        assert of.flow_features(totals)["volume_surprise"].iloc[-1] == pytest.approx(0.0)

    def test_the_columns_are_the_registered_four(self):
        assert of.FLOW_COLUMNS == ["net_gamma", "pc_volume", "volume_surprise", "volume_over_oi"]
        assert list(of.flow_features(_totals(70)).columns) == ["date"] + of.FLOW_COLUMNS


class TestAtmQuotes:
    def test_keeps_near_the_money_quotes_one_to_sixty_days_out(self):
        chain = _chain([_contract("2021-03-01", 5, "call", iv=0.31, delta=0.55),
                        _contract("2021-03-01", 5, "put", iv=0.33, delta=-0.45),
                        _contract("2021-03-01", 5, "call", iv=0.90, delta=0.20),       # not at the money
                        _contract("2021-03-01", 0, "call", iv=0.90, delta=0.50),       # expires today
                        _contract("2021-03-01", 61, "call", iv=0.90, delta=0.50)])     # too far out
        out = of.atm_quotes(chain, FILTERS)
        assert sorted(out["iv"].round(2).tolist()) == [0.31, 0.33] and list(out.columns) == ["date", "dte", "iv"]

    def test_bad_quotes_are_dropped_by_the_canonical_filters(self):
        chain = _chain([_contract("2021-03-01", 5, "call", iv=0.30),
                        _contract("2021-03-01", 5, "call", iv=0.91, bid=0.01, ask=0.02),   # bid below 0.05
                        _contract("2021-03-01", 5, "call", iv=0.92, bid=1.0, ask=0.9),     # ask below bid
                        _contract("2021-03-01", 5, "call", iv=0.93, bid=1.0, ask=2.0),     # spread above 50% of mid
                        _contract("2021-03-01", 5, "call", iv=0.015),                      # solver floor
                        _contract("2021-03-01", 5, "call", iv=6.0)])
        assert of.atm_quotes(chain, FILTERS)["iv"].round(2).tolist() == [0.30]


class TestShortAtmIv:
    def test_interpolates_to_seven_days_in_total_variance(self):
        quotes = pd.DataFrame({"date": pd.Timestamp("2021-03-01"), "dte": [3, 3, 10], "iv": [0.38, 0.42, 0.30]})
        low, high = 0.40 ** 2 * 3, 0.30 ** 2 * 10
        expected = np.sqrt((low + (7 - 3) / (10 - 3) * (high - low)) / 7)
        assert of.short_atm_iv(quotes).loc[pd.Timestamp("2021-03-01")] == pytest.approx(expected)

    def test_a_single_expiry_is_used_only_between_half_and_twice_the_target(self):
        day = pd.Timestamp("2021-03-01")
        near = of.short_atm_iv(pd.DataFrame({"date": [day], "dte": [10], "iv": [0.30]}))
        far = of.short_atm_iv(pd.DataFrame({"date": [day], "dte": [30], "iv": [0.30]}))
        assert near.loc[day] == pytest.approx(0.30) and far.empty

    def test_deleting_later_days_changes_nothing_before_them(self):
        rng = np.random.default_rng(5)
        days = pd.bdate_range("2021-03-01", periods=30)
        quotes = pd.DataFrame([{"date": d, "dte": int(dte), "iv": float(rng.uniform(0.2, 0.5))}
                               for d in days for dte in rng.choice(np.arange(1, 40), size=4, replace=False)])
        full = of.short_atm_iv(quotes)
        cut = of.short_atm_iv(quotes[quotes["date"] <= days[19]])
        pd.testing.assert_series_equal(full[full.index <= days[19]], cut)


class TestSymbolFeatures:
    def _chain(self, n_days=80):
        rng = np.random.default_rng(7)
        rows = []
        for day in pd.bdate_range("2021-01-04", periods=n_days):
            for days_out in (3, 10, 24, 45, 90):
                for kind in ("call", "put"):
                    rows.append(_contract(day, days_out, kind, volume=int(rng.integers(1, 900)), open_interest=int(rng.integers(1, 9000)),
                                          gamma=float(rng.uniform(0.01, 0.2)), iv=float(rng.uniform(0.2, 0.5))))
        return _chain(rows)

    def test_one_row_per_day_with_the_flow_columns_and_the_short_implied_vol(self):
        out = of.symbol_features([self._chain()], FILTERS)
        assert list(out.columns) == ["date", "iv7"] + of.FLOW_COLUMNS
        assert len(out) == 80 and out["date"].is_monotonic_increasing and out["iv7"].between(0.2, 0.5).all()

    def test_reading_the_chain_in_pieces_gives_the_same_features(self):
        chain = self._chain().sample(frac=1.0, random_state=2).reset_index(drop=True)
        whole = of.symbol_features([chain], FILTERS)
        pieces = of.symbol_features([chain.iloc[:211], chain.iloc[211:500], chain.iloc[500:]], FILTERS)
        pd.testing.assert_frame_equal(whole, pieces)

    def test_deleting_later_days_changes_nothing_before_them(self):
        chain = self._chain()
        cutoff = np.sort(chain["date"].unique())[69]
        full = of.symbol_features([chain], FILTERS)
        cut = of.symbol_features([chain[chain["date"] <= cutoff]], FILTERS)
        pd.testing.assert_frame_equal(full[full["date"] <= cutoff].reset_index(drop=True), cut)

    def test_a_day_without_a_usable_short_quote_keeps_its_flow_features(self):
        chain = self._chain()
        last = chain["date"].max()
        chain.loc[chain["date"] == last, "bid"] = 0.0                              # every quote of the last day fails the filters
        out = of.symbol_features([chain], FILTERS).set_index("date")
        assert np.isnan(out.loc[last, "iv7"]) and np.isfinite(out.loc[last, of.FLOW_COLUMNS]).all()

    def test_no_rows_at_all_gives_an_empty_table(self):
        assert of.symbol_features([], FILTERS).empty
