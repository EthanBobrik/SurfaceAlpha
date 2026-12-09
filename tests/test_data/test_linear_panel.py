"""Tests for data/linear_panel.py — the inputs of the linear forecasts, built the same way from either option source."""

import numpy as np
import pandas as pd

from volregime.data import linear_panel as lp
from volregime.data.surface_factors import TRAILING_RV_COLUMNS, delta_surface_factors, trailing_rv_features
from volregime.data.targets import forward_log_rv

FILTERS = {"min_bid": 0.05, "max_spread_pct": 0.50, "min_iv": 0.02, "max_iv": 5.0, "min_delta_abs": 0.02, "max_delta_abs": 0.98}


def _chain(days, days_out=(9, 16, 23, 37, 51, 79), seed=0, symbol="AAA", kind_names=("Call", "Put")):
    rng = np.random.default_rng(seed)
    rows = []
    for day in days:
        level = rng.uniform(0.2, 0.4)
        for out in days_out:
            for kind, delta in ((kind_names[0], 0.5), (kind_names[1], -0.5)):
                rows.append({"date": day, "act_symbol": symbol, "expiration": day + pd.Timedelta(days=out), "strike": 100.0, "call_put": kind,
                             "bid": 1.0, "ask": 1.1, "vol": level + 0.001 * out + rng.normal(0, 0.002), "delta": delta})
    return pd.DataFrame(rows)


DAYS = pd.bdate_range("2021-03-01", periods=12)


class TestThin:
    def test_keeps_only_expiries_inside_the_window(self):
        out = lp.thin(_chain(DAYS), 14, 53)
        dte = (pd.to_datetime(out["expiration"]) - pd.to_datetime(out["date"])).dt.days
        assert sorted(dte.unique()) == [16, 23, 37, 51]

    def test_both_ends_are_included(self):
        out = lp.thin(_chain(DAYS, days_out=(13, 14, 53, 54)), 14, 53)
        dte = (pd.to_datetime(out["expiration"]) - pd.to_datetime(out["date"])).dt.days
        assert sorted(dte.unique()) == [14, 53]

    def test_a_chain_already_inside_the_window_is_unchanged(self):
        chain = _chain(DAYS, days_out=(16, 23, 37, 51))
        pd.testing.assert_frame_equal(lp.thin(chain, 14, 53), chain)


def _dte(chain):
    return (pd.to_datetime(chain["expiration"]) - pd.to_datetime(chain["date"])).dt.days


BANDS = ((10, 20, 14), (21, 34, 28), (35, 45, 42), (46, 66, 56))


class TestOneExpiryPerBand:
    def test_the_expiry_closest_to_each_centre_is_kept(self):
        """Weekly expiries, as the first source lists them: one survives per band, the one nearest 14, 28, 42 and 56 days."""
        out = lp.one_expiry_per_band(_chain(DAYS, days_out=(2, 9, 16, 23, 30, 37, 44, 51, 58, 65, 79)), BANDS)
        assert sorted(_dte(out).unique()) == [16, 30, 44, 58]

    def test_expiries_outside_every_band_are_dropped(self):
        out = lp.one_expiry_per_band(_chain(DAYS, days_out=(9, 16, 67, 90)), BANDS)
        assert sorted(_dte(out).unique()) == [16]

    def test_the_band_edges_belong_to_the_band(self):
        out = lp.one_expiry_per_band(_chain(DAYS, days_out=(10, 34, 35, 66)), BANDS)
        assert sorted(_dte(out).unique()) == [10, 34, 35, 66]

    def test_on_a_tie_the_earlier_expiry_is_kept(self):
        out = lp.one_expiry_per_band(_chain(DAYS, days_out=(26, 30)), BANDS)        # both two days from 28
        assert sorted(_dte(out).unique()) == [26]

    def test_a_chain_with_one_expiry_per_band_is_unchanged(self):
        """What the second source lists already: the rule leaves it as it is."""
        chain = _chain(DAYS, days_out=(13, 30, 37, 58))
        pd.testing.assert_frame_equal(lp.one_expiry_per_band(chain, BANDS), chain)

    def test_every_row_of_a_kept_expiry_stays(self):
        chain = _chain(DAYS, days_out=(16, 23, 30))
        out = lp.one_expiry_per_band(chain, BANDS)
        assert len(out) == len(DAYS) * 2 * 2 and set(out["call_put"]) == {"Call", "Put"}      # two expiries, a call and a put each

    def test_each_day_is_decided_by_its_own_days_to_expiry(self):
        """The same two expiry dates seen on two days: 25 and 32 days out, then 24 and 31. The nearer to 28 changes."""
        monday = pd.Timestamp("2021-03-01")
        first, second = monday + pd.Timedelta(days=25), monday + pd.Timedelta(days=32)
        rows = [{"date": day, "act_symbol": "AAA", "expiration": expiry, "strike": 100.0, "call_put": "Call", "bid": 1.0, "ask": 1.1, "vol": 0.3, "delta": 0.5}
                for day in (monday, monday + pd.Timedelta(days=1)) for expiry in (first, second)]
        out = lp.one_expiry_per_band(pd.DataFrame(rows), BANDS)
        assert out.loc[out["date"] == monday, "expiration"].tolist() == [first]                              # 25 beats 32
        assert out.loc[out["date"] == monday + pd.Timedelta(days=1), "expiration"].tolist() == [second]        # 24 against 31: 31 is nearer

    def test_an_expiry_outside_the_band_does_not_decide_it(self):
        """9 days is nearer to 14 than 20 is, but it is outside the 10-20 band: 20 is still the band's expiry."""
        out = lp.one_expiry_per_band(_chain(DAYS, days_out=(9, 20)), BANDS)
        assert sorted(_dte(out).unique()) == [20]

    def test_a_day_keeps_its_own_nearest_even_if_another_day_has_a_nearer_one(self):
        monday = pd.Timestamp("2021-03-01")
        row = lambda day, out: {"date": day, "act_symbol": "AAA", "expiration": day + pd.Timedelta(days=out), "strike": 100.0, "call_put": "Call",
                                "bid": 1.0, "ask": 1.1, "vol": 0.3, "delta": 0.5}
        chain = pd.DataFrame([row(monday, 28), row(monday + pd.Timedelta(days=1), 25), row(monday + pd.Timedelta(days=1), 33)])
        out = lp.one_expiry_per_band(chain, BANDS)
        assert sorted(_dte(out)) == [25, 28]                            # 28 on the first day, 25 (not nothing) on the second

    def test_an_empty_chain_stays_empty(self):
        assert lp.one_expiry_per_band(_chain(DAYS).iloc[:0], BANDS).empty

    def test_the_default_bands_are_the_second_sources(self):
        assert lp.EXPIRY_BANDS == ((14, 20, 14), (21, 34, 28), (35, 45, 42), (46, 66, 56))

    def test_no_band_reaches_below_14_days(self):
        """The pre-registration makes no claim for anything that uses expiries under 14 days."""
        assert min(first for first, _, _ in lp.EXPIRY_BANDS) == 14


class TestImpliedVol:
    def test_it_is_the_canonical_thirty_day_factor_of_the_quality_filtered_chain(self):
        chain = _chain(DAYS)
        out = lp.implied_vol(chain, FILTERS)
        canonical = delta_surface_factors(chain.rename(columns={"vol": "iv"}).assign(call_put=chain["call_put"].str[0]))
        expected = canonical.set_index("date")["log_iv21"]
        assert list(out.index) == list(expected.index) and len(out) == len(DAYS)
        np.testing.assert_allclose(out.to_numpy(), expected.to_numpy())
        assert out.index.name == "date" and out.name == "log_iv21"

    def test_either_way_of_writing_call_and_put_gives_the_same_answer(self):
        a = lp.implied_vol(_chain(DAYS, kind_names=("Call", "Put")), FILTERS)
        b = lp.implied_vol(_chain(DAYS, kind_names=("call", "put")), FILTERS)
        pd.testing.assert_series_equal(a, b)

    def test_bad_quotes_do_not_move_it(self):
        chain = _chain(DAYS)
        junk = chain.assign(vol=4.9, bid=0.01, ask=0.02)                # fails the bid filter
        pd.testing.assert_series_equal(lp.implied_vol(pd.concat([chain, junk]), FILTERS), lp.implied_vol(chain, FILTERS))

    def test_excluded_days_have_no_value(self):
        out = lp.implied_vol(_chain(DAYS), FILTERS, exclude=[DAYS[3], DAYS[4]])
        assert DAYS[3] not in out.index and DAYS[4] not in out.index and len(out) == len(DAYS) - 2

    def test_deleting_later_days_changes_nothing_before_them(self):
        chain = _chain(DAYS)
        full = lp.implied_vol(chain, FILTERS)
        cut = lp.implied_vol(chain[chain["date"] <= DAYS[7]], FILTERS)
        pd.testing.assert_series_equal(full[full.index <= DAYS[7]], cut)

    def test_an_empty_chain_gives_an_empty_series(self):
        assert lp.implied_vol(_chain(DAYS).iloc[:0], FILTERS).empty


def _returns(n=140, seed=1):
    days = pd.bdate_range("2020-06-01", periods=n)
    return pd.Series(np.random.default_rng(seed).normal(0, 0.015, n), index=days)


class TestSymbolPanel:
    def test_the_columns_are_the_har_terms_the_implied_vol_and_the_target(self):
        returns = _returns()
        iv = pd.Series(-3.0, index=returns.index, name="log_iv21")
        out = lp.symbol_panel(returns, iv, horizon=21)
        assert list(out.columns) == ["date"] + TRAILING_RV_COLUMNS + ["log_iv21", "target_rv"]
        expected = trailing_rv_features(returns, horizon=21)
        np.testing.assert_allclose(out.set_index("date")[TRAILING_RV_COLUMNS].to_numpy(), expected.loc[out["date"]].to_numpy())
        np.testing.assert_allclose(out["target_rv"].to_numpy(), forward_log_rv(returns, 21).loc[out["date"]].to_numpy(), equal_nan=True)

    def test_rows_need_the_har_terms_and_the_implied_vol_but_not_the_target(self):
        returns = _returns()
        iv = pd.Series(-3.0, index=returns.index[:-10])                 # no implied vol on the last ten days
        out = lp.symbol_panel(returns, iv, horizon=21)
        assert out["date"].min() == returns.index[62]                   # the 63-day term needs 63 returns
        assert out["date"].max() == returns.index[-11]
        assert out[TRAILING_RV_COLUMNS + ["log_iv21"]].notna().all().all()
        assert out["target_rv"].isna().sum() == 11                      # 21 days without a full target, 10 of them without implied vol

    def test_the_har_terms_scale_with_the_horizon(self):
        returns = _returns()
        iv = pd.Series(-3.0, index=returns.index)
        five, month = lp.symbol_panel(returns, iv, horizon=5), lp.symbol_panel(returns, iv, horizon=21)
        np.testing.assert_allclose(month["log_rv21"] - five["log_rv21"], np.log(np.sqrt(21 / 5)))

    def test_deleting_later_days_changes_nothing_but_the_targets_that_needed_them(self):
        returns = _returns()
        iv = pd.Series(np.random.default_rng(2).normal(-3, 0.2, len(returns)), index=returns.index)
        full = lp.symbol_panel(returns, iv, horizon=21).set_index("date")
        cut = lp.symbol_panel(returns.iloc[:100], iv.iloc[:100], horizon=21).set_index("date")
        inputs = TRAILING_RV_COLUMNS + ["log_iv21"]
        pd.testing.assert_frame_equal(full.loc[cut.index, inputs], cut[inputs])
        known = cut["target_rv"].notna()
        pd.testing.assert_series_equal(full.loc[cut.index[known], "target_rv"], cut.loc[known, "target_rv"])


class TestBuildPanel:
    def _inputs(self):
        days = pd.bdate_range("2020-06-01", periods=140)
        returns = pd.concat([pd.DataFrame({"date": days, "symbol": s, "log_return": _returns(seed=k).to_numpy()})
                             for k, s in enumerate(("AAA", "BBB"))], ignore_index=True)
        # 26 and 33 days bracket 30 days; with one expiry per band only 26 survives of the two, and 44 takes 33's place
        chains = {s: _chain(days, days_out=(9, 16, 26, 33, 44, 79), seed=k, symbol=s) for k, s in enumerate(("AAA", "BBB"))}
        return returns, chains

    def test_one_block_per_symbol_sorted_by_date_then_symbol(self):
        returns, chains = self._inputs()
        out = lp.build_panel(["AAA", "BBB"], chains.__getitem__, returns, FILTERS, BANDS)
        assert list(out.columns) == ["date", "symbol"] + TRAILING_RV_COLUMNS + ["log_iv21", "target_rv"]
        assert out["symbol"].value_counts().to_dict() == {"AAA": 78, "BBB": 78}
        assert out[["date", "symbol"]].equals(out[["date", "symbol"]].sort_values(["date", "symbol"]).reset_index(drop=True))

    def test_each_symbol_is_built_from_its_own_thinned_chain(self):
        returns, chains = self._inputs()
        out = lp.build_panel(["AAA", "BBB"], chains.__getitem__, returns, FILTERS, BANDS)
        expected = lp.implied_vol(lp.one_expiry_per_band(chains["BBB"], BANDS), FILTERS)
        got = out[out["symbol"] == "BBB"].set_index("date")["log_iv21"]
        np.testing.assert_allclose(got.to_numpy(), expected.loc[got.index].to_numpy())
        unthinned = lp.implied_vol(chains["BBB"], FILTERS).loc[got.index]
        assert not np.allclose(got.to_numpy(), unthinned.to_numpy())    # without the 33-day expiry the 30-day value differs

    def test_excluded_symbol_days_are_dropped(self):
        returns, chains = self._inputs()
        day = pd.Timestamp("2020-10-01")
        out = lp.build_panel(["AAA", "BBB"], chains.__getitem__, returns, FILTERS, BANDS, exclude={"AAA": [day]})
        assert out[(out["symbol"] == "AAA") & (out["date"] == day)].empty
        assert len(out[(out["symbol"] == "BBB") & (out["date"] == day)]) == 1

    def test_rows_after_the_end_date_are_dropped(self):
        returns, chains = self._inputs()
        out = lp.build_panel(["AAA"], chains.__getitem__, returns, FILTERS, BANDS, end=pd.Timestamp("2020-10-30"))
        assert out["date"].max() == pd.Timestamp("2020-10-30")

    def test_days_before_a_ticker_became_this_security_are_dropped(self):
        """"META" was another fund's ticker until 2022-06-09: its earlier option rows are not this company's."""
        returns, chains = self._inputs()
        day = pd.Timestamp("2020-10-01")
        out = lp.build_panel(["AAA", "BBB"], chains.__getitem__, returns, FILTERS, BANDS, valid_from={"AAA": "2020-10-01"})
        full = lp.build_panel(["AAA", "BBB"], chains.__getitem__, returns, FILTERS, BANDS)
        assert out.loc[out["symbol"] == "AAA", "date"].min() == day and full.loc[full["symbol"] == "AAA", "date"].min() < day
        pd.testing.assert_frame_equal(out[out["symbol"] == "BBB"].reset_index(drop=True), full[full["symbol"] == "BBB"].reset_index(drop=True))
        pd.testing.assert_frame_equal(out[out["symbol"] == "AAA"].reset_index(drop=True),
                                      full[(full["symbol"] == "AAA") & (full["date"] >= day)].reset_index(drop=True))

    def test_each_symbol_gets_the_har_terms_of_its_own_returns(self):
        returns, chains = self._inputs()
        out = lp.build_panel(["AAA", "BBB"], chains.__getitem__, returns, FILTERS, BANDS)
        own = returns[returns["symbol"] == "BBB"].set_index("date")["log_return"]
        got = out[out["symbol"] == "BBB"].set_index("date")
        np.testing.assert_allclose(got[TRAILING_RV_COLUMNS].to_numpy(), trailing_rv_features(own, horizon=21).loc[got.index].to_numpy())
        other = out[out["symbol"] == "AAA"].set_index("date")
        assert not np.allclose(got["log_rv5"].to_numpy(), other["log_rv5"].to_numpy())


class TestSymbolPanelOrder:
    def test_returns_given_out_of_order_give_the_same_rows(self):
        returns = _returns()
        iv = pd.Series(-3.0, index=returns.index)
        shuffled = returns.sample(frac=1.0, random_state=4)
        pd.testing.assert_frame_equal(lp.symbol_panel(shuffled, iv, horizon=21), lp.symbol_panel(returns, iv, horizon=21))
