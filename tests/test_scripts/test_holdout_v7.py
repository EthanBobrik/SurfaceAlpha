"""Tests for scripts/holdout_v7.py — reading the chains, joining old and new prices, the lock, and the single run."""

import argparse
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "holdout_v7.py"


@pytest.fixture(scope="module")
def holdout():
    spec = importlib.util.spec_from_file_location("holdout_v7", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _chain_file(folder, symbol="AAA", n_days=30, group=40):
    days = pd.bdate_range("2021-01-04", periods=n_days)
    rows = [{"date": day.date(), "act_symbol": symbol, "expiration": (day + pd.Timedelta(days=out)).date(), "strike": 100.0, "call_put": kind,
             "bid": 1.0, "ask": 1.1, "vol": 0.3, "delta": d, "gamma": 0.01, "theta": -0.01, "vega": 0.1, "rho": 0.01}
            for day in days for out in (9, 16, 37, 79) for kind, d in (("call", 0.5), ("put", -0.5))]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{symbol}.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False, row_group_size=group)
    return path, days


class TestReadChain:
    def test_only_the_expiry_window_is_kept(self, holdout, tmp_path):
        path, days = _chain_file(tmp_path)
        out = holdout.read_chain(path, window=(14, 53))
        dte = (pd.to_datetime(out["expiration"]) - pd.to_datetime(out["date"])).dt.days
        assert sorted(dte.unique()) == [16, 37] and len(out) == len(days) * 4

    def test_no_row_after_the_end_date_is_read(self, holdout, tmp_path):
        path, days = _chain_file(tmp_path)
        out = holdout.read_chain(path, window=(14, 53), end=days[12])
        assert pd.to_datetime(out["date"]).max() == days[12] and pd.to_datetime(out["date"]).nunique() == 13

    def test_a_missing_file_is_an_error(self, holdout, tmp_path):
        with pytest.raises(FileNotFoundError, match="ZZZ"):
            holdout.read_chain(tmp_path / "ZZZ.parquet", window=(14, 53))


class TestRowsPerDay:
    def test_counts_every_row_of_every_day(self, holdout, tmp_path):
        path, days = _chain_file(tmp_path)
        counts = holdout.rows_per_day(path)
        assert len(counts) == len(days) and (counts == 8).all() and counts.index.max() == days[-1]

    def test_a_day_split_over_two_row_groups_is_counted_whole(self, holdout, tmp_path):
        path, days = _chain_file(tmp_path, group=12)                    # 8 rows a day, 12 a group
        counts = holdout.rows_per_day(path)
        assert len(counts) == len(days) and (counts == 8).all()

    def test_only_days_after_the_given_one(self, holdout, tmp_path):
        path, days = _chain_file(tmp_path)
        counts = holdout.rows_per_day(path, after=days[19])
        assert list(counts.index) == list(days[20:])


class TestJoinChains:
    def _recent(self, days, symbol="AAA"):
        return pd.DataFrame([{"date": day, "act_symbol": symbol, "expiration": day + pd.Timedelta(days=30), "strike": 100.0, "call_put": kind,
                              "bid": 2.0, "ask": 2.1, "vol": 0.4, "delta": d, "gamma": 0.02, "theta": -0.01, "vega": 0.1, "rho": 0.01}
                             for day in days for kind, d in (("Call", 0.5), ("Put", -0.5))])

    def test_new_days_follow_the_old_ones(self, holdout, tmp_path):
        path, days = _chain_file(tmp_path)
        old = holdout.read_chain(path, window=(14, 53))
        later = pd.bdate_range(days[-1] + pd.Timedelta(days=1), periods=5)
        out = holdout.join_chains(old, self._recent(later), "AAA")
        assert len(out) == len(old) + 10 and list(out.columns) == holdout.CHAIN_COLUMNS
        assert pd.to_datetime(out["date"]).max() == later[-1]

    def test_a_day_already_in_the_old_file_is_not_added_twice(self, holdout, tmp_path):
        path, days = _chain_file(tmp_path)
        old = holdout.read_chain(path, window=(14, 53))
        overlapping = pd.bdate_range(days[-2], periods=5)                    # the first two are already in the old file
        out = holdout.join_chains(old, self._recent(overlapping), "AAA")
        assert len(out) == len(old) + 6
        assert (out.loc[pd.to_datetime(out["date"]) == days[-1], "vol"] == 0.3).all()      # the old rows of that day, not the new ones

    def test_rows_of_other_symbols_are_left_out(self, holdout, tmp_path):
        path, days = _chain_file(tmp_path)
        old = holdout.read_chain(path, window=(14, 53))
        later = pd.bdate_range(days[-1] + pd.Timedelta(days=1), periods=5)
        recent = pd.concat([self._recent(later, "AAA"), self._recent(later, "BBB")], ignore_index=True)
        out = holdout.join_chains(old, recent, "AAA")
        assert len(out) == len(old) + 10 and set(out["act_symbol"]) == {"AAA"}


def _prices(days, symbol="AAA", seed=0, start=100.0):
    r = np.random.default_rng(seed).normal(0, 0.01, len(days))
    return pd.DataFrame({"date": days, "symbol": symbol, "adj_close": start * np.exp(np.cumsum(r))})


class TestSpliceReturns:
    def _old_and_new(self):
        days = pd.bdate_range("2026-01-05", periods=60)
        prices = _prices(days)
        old = prices.assign(log_return=np.log(prices["adj_close"] / prices["adj_close"].shift(1)))[["date", "symbol", "log_return"]].iloc[:40]
        new = prices.iloc[30:].assign(adj_close=prices["adj_close"].iloc[30:] * 0.97)       # re-adjusted for a later dividend
        return days, prices, old, new

    def test_old_days_keep_their_old_values_and_new_days_are_added(self, holdout):
        days, prices, old, new = self._old_and_new()
        out, _ = holdout.splice_returns(old, new)
        assert len(out) == 60 and out["date"].is_unique
        pd.testing.assert_frame_equal(out.iloc[:40].reset_index(drop=True), old.reset_index(drop=True))
        truth = np.log(prices["adj_close"] / prices["adj_close"].shift(1)).to_numpy()
        np.testing.assert_allclose(out["log_return"].to_numpy()[40:], truth[40:])

    def test_the_overlap_is_compared(self, holdout):
        _, _, old, new = self._old_and_new()
        _, check = holdout.splice_returns(old, new)
        assert check["overlap_days"] == 9 and check["largest_difference"] < 1e-9     # 10 shared days, the first has no return in the new download

    def test_a_disagreement_on_the_overlap_is_reported_not_hidden(self, holdout):
        _, _, old, new = self._old_and_new()
        new.loc[new.index[5]:, "adj_close"] *= 0.95                     # one return 5% lower in the new download, none higher
        _, check = holdout.splice_returns(old, new)
        assert check["largest_difference"] == pytest.approx(-np.log(0.95))

    def test_a_gap_between_old_and_new_is_an_error(self, holdout):
        days, prices, old, _ = self._old_and_new()
        with pytest.raises(ValueError, match="AAA"):
            holdout.splice_returns(old, prices.iloc[45:])                # the new download starts after the old data end

    @pytest.mark.parametrize("bad", [np.nan, 0.0, -1.0])
    def test_a_bad_adjusted_close_after_the_old_data_is_an_error(self, holdout, bad):
        """Dropping its two returns would stretch every 21-day window across the hole."""
        days, _, old, new = self._old_and_new()
        new.loc[new.index[15], "adj_close"] = bad                           # day 45, after the old data end on day 39
        with pytest.raises(ValueError, match=f"AAA.*{days[45].date()}"):
            holdout.splice_returns(old, new)

    def test_a_bad_adjusted_close_on_the_overlap_is_an_error_too(self, holdout):
        days, _, old, new = self._old_and_new()
        new.loc[new.index[3], "adj_close"] = np.nan                         # day 33, inside the overlap
        with pytest.raises(ValueError, match=f"AAA.*{days[33].date()}"):
            holdout.splice_returns(old, new)

    def test_each_symbol_is_joined_by_itself(self, holdout):
        days = pd.bdate_range("2026-01-05", periods=60)
        a, b = _prices(days, "AAA", 0), _prices(days, "BBB", 1)
        ret = lambda p: p.assign(log_return=np.log(p["adj_close"] / p["adj_close"].shift(1)))[["date", "symbol", "log_return"]]
        out, check = holdout.splice_returns(pd.concat([ret(a).iloc[:40], ret(b).iloc[:40]]), pd.concat([a.iloc[30:], b.iloc[30:]]))
        assert check["overlap_days"] == 18                              # 9 shared returns for each symbol
        got = out[out["symbol"] == "BBB"].sort_values("date")["log_return"].to_numpy()
        np.testing.assert_allclose(got[1:], ret(b)["log_return"].to_numpy()[1:])


class TestCalendar:
    def test_weekends_and_market_holidays_are_left_out(self, holdout):
        days = holdout.trading_days("2026-04-01", "2026-04-07")
        assert [str(d.date()) for d in days] == ["2026-04-01", "2026-04-02", "2026-04-06", "2026-04-07"]      # Good Friday, then a weekend

    def test_the_three_folds_are_fixed_by_the_calendar(self, holdout):
        """Counted by hand: 63 trading days each, with Presidents' Day, Good Friday, Memorial Day, Juneteenth, 3 July and Labor Day closed."""
        folds = holdout.holdout_folds()
        assert [(fold, str(days[0].date()), str(days[-1].date()), len(days)) for fold, days in folds] == [
            (31, "2026-01-23", "2026-04-23", 63), (32, "2026-04-24", "2026-07-24", 63), (33, "2026-07-27", "2026-10-22", 63)]

    def test_the_last_fold_day_needs_prices_21_trading_days_on(self, holdout):
        assert holdout.last_target_day(holdout.holdout_folds()) == pd.Timestamp("2026-11-20")

    @pytest.mark.parametrize("start, end", [("2025-12-16", "2026-01-05"), ("2026-12-01", "2027-01-04")])
    def test_days_the_holiday_list_does_not_cover_are_refused(self, holdout, start, end):
        """Outside the list a holiday would pass for a trading day."""
        with pytest.raises(ValueError, match="holiday list"):
            holdout.trading_days(start, end)

    def test_the_first_and_last_covered_days_are_allowed(self, holdout):
        assert len(holdout.trading_days("2025-12-17", "2026-12-31")) == 272 - 11       # weekdays less the 11 closures


def _daily(symbols, days):
    return pd.DataFrame([{"symbol": symbol, "date": day} for symbol in symbols for day in days])


class TestCheckDays:
    DAYS = pd.bdate_range("2026-11-02", "2026-11-13")

    def test_a_table_with_every_symbol_on_every_day_passes(self, holdout):
        holdout.check_days(_daily(["AAA", "BBB"], self.DAYS), "symbol", self.DAYS, ["AAA", "BBB"], "prices")

    def test_a_missing_day_in_the_middle_is_named(self, holdout):
        """A price missing inside the range would turn two daily returns into one two-day return."""
        table = _daily(["AAA", "BBB"], self.DAYS)
        table = table[~((table["symbol"] == "BBB") & (table["date"] == pd.Timestamp("2026-11-05")))]
        with pytest.raises(ValueError, match="prices.*BBB 2026-11-05"):
            holdout.check_days(table, "symbol", self.DAYS, ["AAA", "BBB"], "prices")

    def test_a_symbol_that_stops_early_is_named(self, holdout):
        table = pd.concat([_daily(["AAA"], self.DAYS), _daily(["BBB"], self.DAYS[:-2])])
        with pytest.raises(ValueError, match="BBB 2026-11-12"):
            holdout.check_days(table, "symbol", self.DAYS, ["AAA", "BBB"], "prices")

    def test_a_symbol_that_is_missing_altogether_is_named(self, holdout):
        with pytest.raises(ValueError, match="CCC"):
            holdout.check_days(_daily(["AAA", "BBB"], self.DAYS), "symbol", self.DAYS, ["AAA", "BBB", "CCC"], "prices")

    def test_a_row_on_a_day_the_market_was_closed_is_named(self, holdout):
        """A price dated on a holiday means the calendar the folds were fixed with is not the market's."""
        table = pd.concat([_daily(["AAA"], self.DAYS), _daily(["AAA"], [pd.Timestamp("2026-11-07")])])
        with pytest.raises(ValueError, match="AAA 2026-11-07"):
            holdout.check_days(table, "symbol", self.DAYS, ["AAA"], "prices")

    def test_rows_before_the_first_day_are_not_its_business(self, holdout):
        table = _daily(["AAA"], pd.bdate_range("2026-10-01", "2026-11-13"))
        holdout.check_days(table, "symbol", self.DAYS, ["AAA"], "prices")

    def test_holes_lists_every_missing_symbol_day(self, holdout):
        table = _daily(["AAA", "BBB"], self.DAYS)
        table = table[~((table["symbol"] == "AAA") & table["date"].isin(self.DAYS[[1, 4]]))]
        assert holdout.holes(table, "symbol", self.DAYS, ["AAA", "BBB"]) == [("AAA", "2026-11-03"), ("AAA", "2026-11-06")]


class TestExcludedDays:
    def test_days_are_grouped_by_symbol(self, holdout, tmp_path):
        path = tmp_path / "dropped_dates.csv"
        path.write_text("symbol,date,pinned_share\nAAA,2008-01-02,0.7\nAAA,2008-01-03,0.6\nBBB,2009-05-05,0.5\nCCC,2009-05-05,0.5\n")
        out = holdout.excluded_days(path, ["AAA", "BBB"])
        assert out == {"AAA": [pd.Timestamp("2008-01-02"), pd.Timestamp("2008-01-03")], "BBB": [pd.Timestamp("2009-05-05")]}


def _panel(n_days=700, names=("AAA", "BBB", "CCC", "DDD"), seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2024-01-02", periods=n_days)
    frame = pd.DataFrame({"date": np.repeat(days, len(names)), "symbol": np.tile(names, n_days)})
    level = np.repeat(np.cumsum(rng.normal(0, 0.03, n_days)), len(names)) - 3.0
    for column in ("log_rv5", "log_rv21", "log_rv63"):
        frame[column] = level + rng.normal(0, 0.15, len(frame))
    frame["abs_r1"] = np.abs(rng.normal(0, 0.05, len(frame)))
    frame["log_iv21"] = level + rng.normal(0, 0.05, len(frame))
    frame["target_rv"] = level + rng.normal(0, 0.10, len(frame)) - 0.05
    return frame, days


def _folds(days, first=500):
    return [(31 + k, days[first + 63 * k:first + 63 * (k + 1)]) for k in range(3)]


class TestRunOnce:
    NAMES = ["AAA", "BBB", "CCC", "DDD"]

    def _run(self, holdout, tmp_path, panel, days, **kw):
        return holdout.run_once(panel, _folds(days), tmp_path / "out", self.NAMES, **kw)

    def test_the_folds_given_are_scored_for_both_claims(self, holdout, tmp_path):
        panel, days = _panel()
        result = self._run(holdout, tmp_path, panel, days)
        assert result["folds"] == [[31, str(days[500].date()), str(days[562].date())], [32, str(days[563].date()), str(days[625].date())],
                                   [33, str(days[626].date()), str(days[688].date())]]
        assert set(result["claims"]) == {"G1", "G2"}
        g1 = result["claims"]["G1"]
        assert g1["outcome"] == "CONFIRMED" and g1["days"] == 189 and g1["folds"] == [31, 32, 33]      # implied vol is the better input by construction
        assert result["rows_per_fold"] == {"31": 252, "32": 252, "33": 252}

    def test_the_result_and_the_forecasts_are_written(self, holdout, tmp_path):
        panel, days = _panel()
        result = self._run(holdout, tmp_path, panel, days)
        assert json.loads((tmp_path / "out" / "result.json").read_text()) == result
        preds = pd.read_parquet(tmp_path / "out" / "predictions.parquet")
        assert sorted(preds["fold"].unique()) == [31, 32, 33] and {"har+static", "har_iv", "har_iv+static", "target_rv"} <= set(preds.columns)
        assert preds["date"].min() == days[500] and preds["date"].max() == days[688]
        assert sorted(f.name for f in (tmp_path / "out").iterdir()) == ["predictions.parquet", "result.json"]

    def test_a_second_run_is_refused_and_the_first_result_is_left_alone(self, holdout, tmp_path):
        panel, days = _panel()
        self._run(holdout, tmp_path, panel, days)
        before = (tmp_path / "out" / "result.json").read_bytes()
        with pytest.raises(FileExistsError, match="already been run"):
            self._run(holdout, tmp_path, _panel(seed=9)[0], days)
        assert (tmp_path / "out" / "result.json").read_bytes() == before

    def test_full_coverage_is_reported(self, holdout, tmp_path):
        panel, days = _panel()
        coverage = self._run(holdout, tmp_path, panel, days)["coverage"]
        assert coverage["symbol_days"] == 756 and coverage["scored"] == 756 and coverage["missing"] == []
        assert coverage["share_missing"] == 0.0 and coverage["fewest_symbols_on_a_day"] == 4 and coverage["days_without_any_row"] == []

    def test_a_missing_symbol_day_does_not_move_the_folds_and_is_counted(self, holdout, tmp_path):
        panel, days = _panel()
        panel = panel[~((panel["date"] == days[510]) & (panel["symbol"] == "AAA"))]
        result = self._run(holdout, tmp_path, panel, days)
        assert result["folds"][0] == [31, str(days[500].date()), str(days[562].date())]
        assert result["rows_per_fold"] == {"31": 251, "32": 252, "33": 252}
        assert result["coverage"]["missing"] == [["AAA", str(days[510].date())]] and result["coverage"]["fewest_symbols_on_a_day"] == 3
        assert result["coverage"]["share_missing"] == pytest.approx(1 / 756)

    def test_a_row_without_a_target_counts_as_missing(self, holdout, tmp_path):
        panel, days = _panel()
        panel.loc[(panel["date"] == days[600]) & (panel["symbol"] == "BBB"), "target_rv"] = np.nan
        assert self._run(holdout, tmp_path, panel, days)["coverage"]["missing"] == [["BBB", str(days[600].date())]]

    def test_a_fold_day_without_any_row_is_left_out_and_named(self, holdout, tmp_path):
        """A day the source lacks altogether: the folds keep their dates, the day is not scored, and the result says which it was."""
        panel, days = _panel()
        result = self._run(holdout, tmp_path, panel[panel["date"] != days[530]], days)
        assert result["folds"][0] == [31, str(days[500].date()), str(days[562].date())]
        assert result["rows_per_fold"] == {"31": 248, "32": 252, "33": 252} and result["claims"]["G1"]["days"] == 188
        cover = result["coverage"]
        assert cover["days_without_any_row"] == [str(days[530].date())] and len(cover["missing"]) == 4
        assert cover["fewest_symbols_on_a_day"] == 4                    # among the days that have rows

    def test_whole_days_left_out_still_count_against_the_allowance(self, holdout, tmp_path):
        """Ten days without any row are 40 of 756 symbol-days, 5.3%: over the 5% allowed."""
        panel, days = _panel()
        with pytest.raises(ValueError, match="5.3%.*Nothing was scored"):
            self._run(holdout, tmp_path, panel[~panel["date"].isin(days[520:530])], days)

    def test_a_fold_day_with_too_few_symbols_is_not_scored(self, holdout, tmp_path):
        panel, days = _panel()
        thin = panel[~((panel["date"] == days[530]) & panel["symbol"].isin(["AAA", "BBB", "CCC"]))]
        with pytest.raises(ValueError, match=f"{days[530].date()}.*Nothing was scored"):
            self._run(holdout, tmp_path, thin, days)

    def test_half_the_symbols_on_a_day_is_still_enough(self, holdout, tmp_path):
        panel, days = _panel()
        half = panel[~((panel["date"] == days[530]) & panel["symbol"].isin(["AAA", "BBB"]))]
        assert self._run(holdout, tmp_path, half, days)["coverage"]["fewest_symbols_on_a_day"] == 2

    def test_too_many_missing_symbol_days_are_not_scored(self, holdout, tmp_path):
        """One symbol gone on 40 days is 5.3% of 756 symbol-days: over the 5% allowed."""
        panel, days = _panel()
        with pytest.raises(ValueError, match="5.3%.*Nothing was scored"):
            self._run(holdout, tmp_path, panel[~(panel["date"].isin(days[500:540]) & (panel["symbol"] == "AAA"))], days)

    def test_missing_symbol_days_within_the_allowance_are_scored(self, holdout, tmp_path):
        """37 of 756 is 4.9%."""
        panel, days = _panel()
        result = self._run(holdout, tmp_path, panel[~(panel["date"].isin(days[500:537]) & (panel["symbol"] == "AAA"))], days)
        assert len(result["coverage"]["missing"]) == 37

    def test_the_folds_are_the_days_given_even_when_the_panel_holds_another(self, holdout, tmp_path):
        """A row on a day the calendar calls closed must not shift the folds by a day."""
        panel, days = _panel()
        calendar = days.delete(530)
        result = holdout.run_once(panel, _folds(calendar), tmp_path / "out", self.NAMES)
        assert result["folds"][0] == [31, str(days[500].date()), str(days[563].date())]

    def test_a_fold_the_models_cannot_be_fitted_for_is_an_error(self, holdout, tmp_path):
        """Fold 31 here has fewer than 500 training rows, so walk_forward skips it; two folds must not pass for three."""
        panel, days = _panel()
        with pytest.raises(ValueError, match="folds \\[32, 33\\]"):
            holdout.run_once(panel, _folds(days, first=100), tmp_path / "out", self.NAMES)
        assert not (tmp_path / "out" / "result.json").exists()

    def test_rows_of_other_symbols_are_not_scored(self, holdout, tmp_path):
        panel, days = _panel(names=("AAA", "BBB", "CCC", "DDD", "QQQ"))
        result = self._run(holdout, tmp_path, panel, days)
        assert result["rows_per_fold"] == {"31": 252, "32": 252, "33": 252}

    def test_anything_extra_is_stored_with_the_result(self, holdout, tmp_path):
        panel, days = _panel()
        assert self._run(holdout, tmp_path, panel, days, extra={"second_source_commit": "abc"})["second_source_commit"] == "abc"


class TestCheckFreeze:
    def test_unchanged_files_pass(self, holdout, tmp_path):
        (tmp_path / "a.py").write_text("x = 1\n")
        from volregime.evaluation.second_holdout import hash_files
        holdout.check_freeze({"hashes": {"code": hash_files(tmp_path, ["a.py"])}}, tmp_path)

    def test_a_changed_file_stops_the_run_and_is_named(self, holdout, tmp_path):
        (tmp_path / "a.py").write_text("x = 1\n")
        from volregime.evaluation.second_holdout import hash_files
        freeze = {"hashes": {"code": hash_files(tmp_path, ["a.py"])}}
        (tmp_path / "a.py").write_text("x = 2\n")
        with pytest.raises(RuntimeError, match="a.py"):
            holdout.check_freeze(freeze, tmp_path)


# ── end to end: freeze, then run, over small synthetic files ──────────────────

NAMES = ["AAA", "BBB", "CCC", "DDD"]
CLOSED_2025 = ["2025-05-26", "2025-06-19", "2025-07-04", "2025-09-01", "2025-11-27"]      # so that the first holdout ends on 2026-01-22
FILTERS = {"min_bid": 0.05, "max_spread_pct": 0.5, "min_iv": 0.02, "max_iv": 5.0, "min_delta_abs": 0.02, "max_delta_abs": 0.98,
           "max_pinned_iv_share": 0.10}
CALENDAR_FOLDS = [[31, "2026-01-23", "2026-04-23"], [32, "2026-04-24", "2026-07-24"], [33, "2026-07-27", "2026-10-22"]]


class _Market:
    """Made-up returns and implied vols of four names on the market's calendar, 2022 to the last day the run needs."""
    def __init__(self, closed):
        days = pd.bdate_range("2022-01-03", "2026-11-20")
        self.days = days[~days.isin(pd.to_datetime(list(closed) + CLOSED_2025))]
        rng = np.random.default_rng(0)
        self.returns, self.price, self.iv = {}, {}, {}
        for name in NAMES:
            sigma = np.exp(-4.3 + 0.5 * np.sin(np.arange(len(self.days)) / 40 + rng.uniform(0, 6)) + rng.normal(0, 0.05, len(self.days)))
            self.returns[name] = pd.Series(sigma * rng.normal(0, 1, len(self.days)), index=self.days)
            self.price[name] = 100 * np.exp(self.returns[name].cumsum())
            self.iv[name] = pd.Series(sigma * np.sqrt(252) * np.exp(rng.normal(0, 0.05, len(self.days))), index=self.days)

    def chain(self, names, days, far_expiry=False):
        rows = [{"date": day.date(), "act_symbol": name, "expiration": (day + pd.Timedelta(days=out)).date(), "strike": 100.0, "call_put": kind,
                 "bid": 2.0, "ask": 2.1, "vol": float(self.iv[name][day]), "delta": delta, "gamma": 0.01, "theta": -0.01, "vega": 0.1, "rho": 0.01}
                for name in names for day in days for out in ((28, 42, 80) if far_expiry else (28, 42))
                for kind, delta in (("Call", 0.5), ("Put", -0.5))]
        return pd.DataFrame(rows)


class _World:
    """The files V6 would have left of a market, and stand-ins for the two downloads that record what they were asked for."""
    def __init__(self, market, root):
        self.market, self.root, self.calls = market, Path(root), []
        self.no_price, self.no_chain, self.price_factor, self.commits = {}, set(), {}, ["commit-1"]
        self.failed, self.no_rows_at_all, self.no_adj_close = [], False, {}
        days = market.days
        self.windows = [(24 + k, days[days <= "2025-04-22"][-252 + 63 * k], days[days <= "2025-04-22"][-252 + 63 * (k + 1) - 1]) for k in range(4)]

    def write_files(self):
        days = self.market.days
        raw, canonical = self.root / "data" / "raw" / "option_chain.parquet", self.root / "data" / "canonical"
        raw.mkdir(parents=True), canonical.mkdir(parents=True)
        for name in NAMES:
            self.market.chain([name], days[days <= "2026-03-20"], far_expiry=True).to_parquet(raw / f"{name}.parquet", index=False, row_group_size=5000)
        returns = pd.concat([pd.DataFrame({"date": days, "symbol": name, "log_return": self.market.returns[name].to_numpy()}) for name in NAMES])
        returns[returns["date"] <= "2026-03-19"].to_parquet(canonical / "underlying_canonical.parquet", index=False)
        (canonical / "dropped_dates.csv").write_text("symbol,date,pinned_share\nAAA,2022-06-01,0.7\n")
        (self.root / "bridge.json").write_text(json.dumps({
            "second_minus_first": {"passes": True, "symbol_days": 100, "mean_difference": -0.006, "mean_absolute_difference": 0.014},
            "first_thinned_minus_first_whole": {"mean_absolute_difference": 0.006},
            "expiry_bands": [list(band) for band in self.bands], "share_of_second_source_expiries_kept_by_the_rule": 1.0}))

    def config(self):
        data = self.root / "data"
        return {"active_symbols_list": NAMES + ["QQQ"], "data": {"filters": FILTERS},
                "paths": {"raw_dir": str(data / "raw"), "canonical_dir": str(data / "canonical"), "data_dir": str(data)},
                "symbols": {"symbol_valid_from": {"DDD": "2022-02-01"}, "symbol_overrides": {}, "exclude": []}}

    def prices(self, tickers, start, end, cache_dir=None):
        self.calls.append("prices")
        days = self.market.days[(self.market.days >= pd.Timestamp(start)) & (self.market.days < pd.Timestamp(end))]
        out = {}
        for ticker in tickers:
            table = pd.DataFrame({"date": [d.date() for d in days], "adj_close": self.market.price[ticker].reindex(days).to_numpy() * 0.98})
            for day, factor in self.price_factor.get(ticker, {}).items():
                table.loc[table["date"] >= pd.Timestamp(day).date(), "adj_close"] *= factor
            table.loc[table["date"].isin([pd.Timestamp(d).date() for d in self.no_adj_close.get(ticker, [])]), "adj_close"] = np.nan
            out[ticker] = table[~table["date"].isin([pd.Timestamp(d).date() for d in self.no_price.get(ticker, [])])]
        return {t: table for t, table in out.items() if t not in self.failed}, list(self.failed)

    def chains(self, symbols, start, end, cache_dir, today=None, progress=None, workers=1, batch_days=1, expect_rows_on=(), **request):
        self.calls.append("chains")
        self.asked, self.expected = (str(start), str(end)), sorted(pd.Timestamp(day) for day in expect_rows_on)
        days = self.market.days[(self.market.days >= pd.Timestamp(start)) & (self.market.days <= pd.Timestamp(end))]
        rows = self.market.chain(symbols, days)
        if self.no_rows_at_all:
            return rows.iloc[:0]
        gone = {(name, pd.Timestamp(day).date()) for name, day in self.no_chain}
        return rows[[key not in gone for key in zip(rows["act_symbol"], rows["date"])]].reset_index(drop=True)

    def head_commit(self):
        return self.commits.pop(0) if len(self.commits) > 1 else self.commits[0]

    def use(self, monkeypatch, holdout):
        self.hv, self.out, self.ledger = holdout, self.root / "holdout", self.root / "ledger.json"
        for name, value in {"load_config": self.config, "fetch_underlying": self.prices, "fetch_chain_days": self.chains, "head_commit": self.head_commit,
                            "load_test_windows": lambda folder: self.windows, "OUT_DIR": self.out, "LEDGER": self.ledger,
                            "BRIDGE": self.root / "bridge.json"}.items():
            monkeypatch.setattr(holdout, name, value)
        return self

    bands = property(lambda self: self.market.bands)

    def freeze(self, refreeze=None):
        self.hv.freeze(argparse.Namespace(folds_dir="unused", refreeze=refreeze))
        return self.frozen()

    def run(self):
        self.hv.run(argparse.Namespace(workers=1, batch_days=1))
        return json.loads((self.out / "result.json").read_text())

    def frozen(self):
        return json.loads((self.out / "freeze.json").read_text())

    def rewrite_freeze(self, change, anchor=True):
        """Edit freeze.json by hand; with `anchor`, also the hash its ledger entry holds, so the run's later checks are reached."""
        frozen = self.frozen()
        change(frozen)
        (self.out / "freeze.json").write_text(json.dumps(frozen))
        if anchor:
            entries = json.loads(self.ledger.read_text())
            last = [e for e in entries if e["name"].startswith("second holdout frozen")][-1]
            last["freeze_sha256"] = hashlib.sha256((self.out / "freeze.json").read_bytes()).hexdigest()
            self.ledger.write_text(json.dumps(entries))

    def ledger_names(self):
        return [entry["name"] for entry in json.loads(self.ledger.read_text())]

    def log(self):
        path = self.out / "run_log.json"
        return [entry["name"] for entry in json.loads(path.read_text())] if path.exists() else []


@pytest.fixture(scope="module")
def frozen_template(holdout, tmp_path_factory):
    """A world whose files are written and frozen once; each test works on its own copy."""
    market = _Market(holdout.MARKET_HOLIDAYS)
    market.bands = holdout.EXPIRY_BANDS
    world = _World(market, tmp_path_factory.mktemp("frozen"))
    world.write_files()
    with pytest.MonkeyPatch.context() as patch:
        world.use(patch, holdout).freeze()
    return world


@pytest.fixture
def world(holdout, frozen_template, tmp_path, monkeypatch):
    shutil.copytree(frozen_template.root, tmp_path / "world")
    return _World(frozen_template.market, tmp_path / "world").use(monkeypatch, holdout)


class TestFreeze:
    def test_the_claims_the_calendar_and_the_rule_are_written(self, world):
        frozen = world.frozen()
        assert set(frozen["claims"]) == {"G1", "G2"} and frozen["pipeline"]["symbols"] == NAMES              # QQQ is not in the second source
        assert frozen["calendar"]["folds"] == CALENDAR_FOLDS
        assert frozen["calendar"]["chains_to"] == "2026-10-22" and frozen["calendar"]["prices_to"] == "2026-11-20"
        assert frozen["coverage_rule"]["most_symbol_days_missing"] == 0.05 and frozen["coverage_rule"]["smallest_share_of_symbols_on_a_fold_day"] == 0.5
        assert frozen["coverage_rule"]["fold_days_without_any_row"] == "left out"
        assert frozen["claims"]["G1"]["development"]["folds"] == 4 and frozen["deviations"]
        assert world.ledger_names() == ["second holdout frozen"]

    def test_the_inputs_and_the_code_are_hashed(self, world, holdout):
        hashes = world.frozen()["hashes"]
        assert set(hashes["inputs"]) == {f"raw/option_chain.parquet/{name}.parquet" for name in NAMES} | {
            "canonical/underlying_canonical.parquet", "canonical/dropped_dates.csv"}
        assert {"scripts/holdout_v7.py", "src/volregime/data/linear_panel.py", "src/volregime/data/dolt_days.py", "src/volregime/data/underlying.py",
                "src/volregime/utils/config.py", "configs/data.yaml", "runs/v7/preregistration.json"} <= set(hashes["code"])
        assert all(len(digest) == 64 for digest in list(hashes["code"].values()) + list(hashes["inputs"].values()) + [hashes["bridge"]])
        assert {"python", "numpy", "pandas", "pyarrow", "sklearn", "scipy", "statsmodels", "yfinance", "requests"} <= set(world.frozen()["versions"])

    def test_no_path_of_this_machine_is_written(self, world, frozen_template):
        text = (world.out / "freeze.json").read_text()
        assert str(frozen_template.root) not in text and str(Path.home()) not in text and str(holdout_root()) not in text

    def test_the_days_already_on_disk_are_counted(self, world):
        on_disk = world.frozen()["coverage_rule"]["measured_on_the_second_source_days_on_disk"]
        assert on_disk["from"] == "2025-12-17" and on_disk["to"] == "2026-03-19" and on_disk["symbol_days"] == 63 * 4 and on_disk["missing"] == 0

    def test_a_failed_bridge_freezes_nothing(self, world):
        bridge = json.loads((world.root / "bridge.json").read_text())
        bridge["second_minus_first"]["passes"] = False
        (world.root / "bridge.json").write_text(json.dumps(bridge))
        before = (world.out / "freeze.json").read_bytes()
        with pytest.raises(SystemExit, match="bridge"):
            world.freeze()
        assert (world.out / "freeze.json").read_bytes() == before

    def test_a_bridge_run_with_other_bands_freezes_nothing(self, world):
        bridge = json.loads((world.root / "bridge.json").read_text())
        bridge["expiry_bands"][0][0] -= 1
        (world.root / "bridge.json").write_text(json.dumps(bridge))
        with pytest.raises(SystemExit, match="bands"):
            world.freeze()

    def test_a_price_on_a_day_the_calendar_calls_closed_freezes_nothing(self, world):
        """The folds are fixed by the calendar; it has to agree with the trading days already on disk."""
        path = world.root / "data" / "canonical" / "underlying_canonical.parquet"
        table = pd.read_parquet(path)
        extra = pd.DataFrame({"date": pd.Timestamp("2026-02-16"), "symbol": NAMES, "log_return": 0.001})
        pd.concat([table, extra]).to_parquet(path, index=False)
        with pytest.raises(SystemExit, match="calendar.*2026-02-16"):
            world.freeze()

    def test_a_first_holdout_that_does_not_end_on_its_registered_day_freezes_nothing(self, world):
        path = world.root / "data" / "canonical" / "underlying_canonical.parquet"
        table = pd.read_parquet(path)
        table[table["date"] != pd.Timestamp("2025-06-02")].to_parquet(path, index=False)     # one 2025 trading day fewer
        with pytest.raises(SystemExit, match="first holdout ends 2026-01-23"):
            world.freeze()

    def test_before_any_run_the_freeze_can_be_written_again(self, world):
        world.freeze()
        assert world.ledger_names() == ["second holdout frozen", "second holdout frozen"] and "refrozen" not in world.frozen()


def holdout_root():
    return SCRIPT.parents[1]


class TestRun:
    def test_the_three_calendar_folds_are_scored(self, world):
        result = world.run()
        assert result["folds"] == CALENDAR_FOLDS and result["rows_per_fold"] == {"31": 252, "32": 252, "33": 252}
        assert result["coverage"]["share_missing"] == 0.0 and result["chains"]["missing_symbol_days"] == []
        assert set(result["claims"]) == {"G1", "G2"} and result["claims"]["G1"]["days"] == 189
        assert result["second_source_commit"] == {"before": "commit-1", "after": "commit-1", "every_attempt": [{"attempt": 1, "before": "commit-1", "after": "commit-1"}]}
        assert world.ledger_names() == ["second holdout frozen", "second holdout run started", "second holdout run"]
        assert world.log() == ["started", "prices", "chains", "scored"]

    def test_only_what_is_needed_is_asked_for(self, world):
        """Chains from the day after the files on disk end to the last fold day; rows are expected on every trading day in between."""
        world.run()
        assert world.calls == ["prices", "chains"] and world.asked == ("2026-03-21", "2026-10-22")
        assert world.expected[0] == pd.Timestamp("2026-03-23") and world.expected[-1] == pd.Timestamp("2026-10-22")
        assert pd.Timestamp("2026-04-03") not in world.expected and len(world.expected) == 149

    def test_a_second_run_is_refused_and_nothing_is_downloaded_again(self, world):
        world.run()
        before = (world.out / "result.json").read_bytes()
        with pytest.raises(SystemExit, match="already been run"):
            world.run()
        assert (world.out / "result.json").read_bytes() == before and world.calls == ["prices", "chains"]

    def test_the_ledger_locks_the_run_even_if_the_result_file_is_gone(self, world):
        world.run()
        (world.out / "result.json").unlink()
        with pytest.raises(SystemExit, match="already been run"):
            world.run()
        assert world.calls == ["prices", "chains"]

    def test_after_the_run_the_freeze_cannot_be_rewritten(self, world):
        world.run()
        with pytest.raises(SystemExit, match="already been run"):
            world.freeze(refreeze="a second look")

    def test_a_frozen_file_that_changed_stops_the_run_before_any_download(self, world):
        world.rewrite_freeze(lambda frozen: frozen["hashes"]["code"].update({"src/volregime/data/linear_panel.py": "0" * 64}))
        with pytest.raises(RuntimeError, match="linear_panel.py"):
            world.run()
        assert world.calls == [] and world.log() == [] and not (world.out / "result.json").exists()

    @pytest.mark.parametrize("name", ["canonical/dropped_dates.csv", "canonical/underlying_canonical.parquet", "raw/option_chain.parquet/BBB.parquet"])
    def test_input_data_that_changed_stops_the_run_before_any_download(self, world, name):
        path = world.root / "data" / name
        path.write_bytes(path.read_bytes() + b"\n")
        with pytest.raises(SystemExit, match=name.split("/")[-1]):
            world.run()
        assert world.calls == [] and world.log() == []

    def test_a_changed_bridge_report_stops_the_run(self, world):
        (world.root / "bridge.json").write_text((world.root / "bridge.json").read_text() + " ")
        with pytest.raises(SystemExit, match="bridge"):
            world.run()
        assert world.calls == []

    def test_other_package_versions_stop_the_run(self, world):
        world.rewrite_freeze(lambda frozen: frozen["versions"].update({"pandas": "0.0.1"}))
        with pytest.raises(SystemExit, match="pandas"):
            world.run()
        assert world.calls == []

    def test_other_expiry_bands_stop_the_run(self, world):
        world.rewrite_freeze(lambda frozen: frozen["pipeline"]["expiry_bands"]["bands"][0].__setitem__(0, 10))
        with pytest.raises(SystemExit, match="bands"):
            world.run()
        assert world.calls == []

    def test_a_price_missing_inside_the_download_is_not_scored(self, world):
        world.no_price = {"BBB": ["2026-06-10"]}
        with pytest.raises(SystemExit, match="BBB 2026-06-10"):
            world.run()
        assert not (world.out / "result.json").exists() and world.calls == ["prices"]
        assert world.log() == ["started", "stopped"] and world.ledger_names() == ["second holdout frozen", "second holdout run started"]

    def test_a_missing_price_on_the_last_old_day_is_not_scored(self, world):
        """Without it the first new return would span two days."""
        world.no_price = {"AAA": ["2026-03-19"]}
        with pytest.raises(SystemExit, match="AAA 2026-03-19"):
            world.run()

    def test_prices_that_disagree_with_the_old_ones_are_not_scored(self, world):
        world.price_factor = {"CCC": {"2026-02-10": 1.05}}
        with pytest.raises(SystemExit, match="differ"):
            world.run()
        assert not (world.out / "result.json").exists() and world.calls == ["prices"]

    def test_a_day_the_source_lacks_for_every_symbol_is_left_out(self, world):
        world.no_chain = {(name, "2026-06-10") for name in NAMES}
        result = world.run()
        assert result["coverage"]["days_without_any_row"] == ["2026-06-10"] and result["folds"] == CALENDAR_FOLDS
        assert result["rows_per_fold"] == {"31": 252, "32": 248, "33": 252}

    def test_a_day_with_too_few_symbols_is_not_scored(self, world):
        world.no_chain = {(name, "2026-06-10") for name in NAMES[:3]}
        with pytest.raises(SystemExit, match="2026-06-10.*Nothing was scored"):
            world.run()
        assert not (world.out / "result.json").exists() and world.log() == ["started", "prices", "chains", "stopped"]

    def test_a_few_missing_symbol_days_are_scored_and_listed(self, world):
        world.no_chain = {("AAA", "2026-06-10"), ("CCC", "2026-08-03")}
        result = world.run()
        assert result["coverage"]["missing"] == [["AAA", "2026-06-10"], ["CCC", "2026-08-03"]]
        assert result["chains"]["missing_symbol_days"] == [["AAA", "2026-06-10"], ["CCC", "2026-08-03"]]
        assert result["rows_per_fold"] == {"31": 252, "32": 251, "33": 251}

    def test_a_run_that_stopped_before_scoring_can_be_started_again(self, world):
        world.no_price = {"BBB": ["2026-06-10"]}
        with pytest.raises(SystemExit):
            world.run()
        world.no_price = {}
        result = world.run()
        assert result["attempt"] == 2 and world.log() == ["started", "stopped", "started", "prices", "chains", "scored"]

    def test_after_a_started_run_the_freeze_needs_a_stated_reason(self, world):
        world.no_price = {"BBB": ["2026-06-10"]}
        with pytest.raises(SystemExit):
            world.run()
        with pytest.raises(SystemExit, match="started"):
            world.freeze()
        frozen = world.freeze(refreeze="the price download was incomplete")
        assert frozen["refrozen"]["reason"] == "the price download was incomplete" and frozen["refrozen"]["run_attempts_before"] == 1
        assert world.ledger_names()[-1] == "second holdout frozen again"

    def test_the_run_panel_must_reproduce_the_frozen_development_panel(self, world):
        world.rewrite_freeze(lambda frozen: frozen["hashes"].update({"development_panel": "0" * 64}))
        with pytest.raises(SystemExit, match="development"):
            world.run()
        assert not (world.out / "result.json").exists() and world.log()[-1] == "stopped"

    def test_a_second_source_that_moved_during_the_download_is_recorded(self, world):
        world.commits = ["commit-1", "commit-2"]
        commit = world.run()["second_source_commit"]
        assert (commit["before"], commit["after"]) == ("commit-1", "commit-2")

    def test_the_commits_of_an_earlier_attempt_whose_days_are_reused_are_recorded(self, world):
        """Day files saved by a stopped attempt are read again; the result names every state of the source they came from."""
        world.no_chain = {(name, "2026-06-10") for name in NAMES[:3]}
        with pytest.raises(SystemExit):
            world.run()
        world.no_chain, world.commits = set(), ["commit-2"]
        assert world.run()["second_source_commit"]["every_attempt"] == [{"attempt": 1, "before": "commit-1", "after": "commit-1"},
                                                                         {"attempt": 2, "before": "commit-2", "after": "commit-2"}]

    def test_a_result_file_alone_locks_the_run_and_the_freeze(self, world):
        (world.out / "result.json").write_text("{}")
        with pytest.raises(SystemExit, match="already been run"):
            world.run()
        with pytest.raises(SystemExit, match="already been run"):
            world.freeze()
        assert world.calls == [] and world.ledger_names() == ["second holdout frozen"]

    def test_a_freeze_file_edited_by_hand_stops_the_run(self, world):
        """Its hash is in the ledger entry the freeze wrote; an edit that does not go through `freeze` does not match it."""
        world.rewrite_freeze(lambda frozen: frozen["coverage_rule"].update({"most_symbol_days_missing": 0.10}), anchor=False)
        with pytest.raises(SystemExit, match="freeze.json"):
            world.run()
        assert world.calls == [] and world.log() == []

    def test_a_freeze_written_again_before_any_run_is_the_one_run(self, world):
        world.freeze()
        assert world.run()["folds"] == CALENDAR_FOLDS

    def test_without_a_freeze_entry_in_the_ledger_nothing_runs(self, world):
        world.ledger.write_text("[]")
        with pytest.raises(SystemExit, match="freeze.json"):
            world.run()
        assert world.calls == []

    def test_the_freeze_hash_is_in_its_ledger_entry(self, world):
        entry = json.loads(world.ledger.read_text())[-1]
        assert entry["freeze_sha256"] == hashlib.sha256((world.out / "freeze.json").read_bytes()).hexdigest()

    @pytest.mark.parametrize("change, what", [(lambda f: f["coverage_rule"].update({"most_symbol_days_missing": 0.10}), "coverage rule"),
                                              (lambda f: f["coverage_rule"].update({"smallest_share_of_symbols_on_a_fold_day": 0.25}), "coverage rule"),
                                              (lambda f: f.update({"price_tolerance": 0.05}), "price tolerance")])
    def test_rules_other_than_the_codes_stop_the_run(self, world, change, what):
        """Even with the ledger hash rewritten too, the rules must be the ones in the hashed script."""
        world.rewrite_freeze(change)
        with pytest.raises(SystemExit, match=what):
            world.run()
        assert world.calls == []

    def test_a_price_without_an_adjusted_close_is_not_scored(self, world):
        world.no_adj_close = {"BBB": ["2026-06-10"]}
        with pytest.raises(SystemExit, match="BBB.*2026-06-10.*Nothing was scored"):
            world.run()
        assert not (world.out / "result.json").exists() and world.log() == ["started", "stopped"]

    def test_other_configured_symbols_stop_the_run(self, world):
        world.rewrite_freeze(lambda frozen: frozen["pipeline"].update({"symbols": NAMES[:3]}))
        with pytest.raises(SystemExit, match="symbols"):
            world.run()
        assert world.calls == []

    def test_folds_other_than_the_frozen_ones_stop_the_run(self, world):
        world.rewrite_freeze(lambda frozen: frozen["calendar"]["folds"][0].__setitem__(1, "2026-01-26"))
        with pytest.raises(SystemExit, match="folds"):
            world.run()
        assert world.calls == []

    def test_a_symbol_without_prices_is_not_scored(self, world):
        world.failed = ["CCC"]
        with pytest.raises(SystemExit, match="No prices.*CCC"):
            world.run()
        assert world.calls == ["prices"] and world.log() == ["started", "stopped"]

    def test_a_chain_download_without_any_row_is_not_scored(self, world):
        world.no_rows_at_all = True
        with pytest.raises(SystemExit, match="no rows"):
            world.run()
        assert not (world.out / "result.json").exists()

    def test_without_a_freeze_nothing_runs(self, world):
        (world.out / "freeze.json").unlink()
        with pytest.raises(SystemExit, match="freeze"):
            world.run()
        assert world.calls == []
