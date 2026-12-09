"""Tests for scripts/variance_premium_study.py — reading the chain, the forecast gap, and the summary numbers."""

import datetime as dt
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "variance_premium_study.py"


@pytest.fixture(scope="module")
def study():
    spec = importlib.util.spec_from_file_location("variance_premium_study", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _option(date, expiration, strike, spot=100.0, symbol="AAA", call_put="C"):
    return {"date": date, "act_symbol": symbol, "expiration": expiration, "strike": strike, "call_put": call_put,
            "bid": 2.0, "ask": 2.2, "iv": 0.3, "spot": spot, "moneyness": strike / spot,
            "tau": (expiration - date).days / 365.0}


class TestLoadChain:
    def _file(self, tmp_path, rows):
        path = tmp_path / "options.parquet"
        pd.DataFrame(rows).to_parquet(path, index=False)
        return path

    def test_keeps_the_days_expiries_and_strikes_a_straddle_could_use(self, study, tmp_path):
        day = dt.date(2021, 3, 1)
        path = self._file(tmp_path, [
            _option(day, dt.date(2021, 3, 31), 100.0),                       # kept
            _option(day, dt.date(2021, 3, 31), 102.5, call_put="P"),         # kept: the edge of the strike band
            _option(day, dt.date(2021, 3, 31), 110.0),                       # too far from spot
            _option(day, dt.date(2021, 3, 12), 100.0),                       # 11 days: too short
            _option(day, dt.date(2021, 5, 21), 100.0),                       # 81 days: too long
            _option(dt.date(2021, 2, 26), dt.date(2021, 3, 26), 100.0),      # before the window
            _option(dt.date(2021, 3, 9), dt.date(2021, 4, 9), 100.0),        # after the window
        ])
        out = study.load_chain(path, pd.Timestamp("2021-03-01"), pd.Timestamp("2021-03-05"),
                               target_days=30, tolerance_days=7, max_strike_gap=0.025)
        assert sorted(out["strike"]) == [100.0, 102.5]
        assert (out["date"] == pd.Timestamp("2021-03-01")).all()

    def test_columns_are_what_select_straddles_reads(self, study, tmp_path):
        from volregime.portfolio.variance_premium import select_straddles
        day, expiry = dt.date(2021, 3, 1), dt.date(2021, 3, 31)
        path = self._file(tmp_path, [_option(day, expiry, 100.0), _option(day, expiry, 100.0, call_put="P")])
        out = study.load_chain(path, pd.Timestamp("2021-03-01"), pd.Timestamp("2021-03-01"))
        assert out["date"].dtype.kind == "M" and out["expiration"].dtype.kind == "M"
        straddle = select_straddles(out).loc[0]
        assert straddle["symbol"] == "AAA" and straddle["bid"] == pytest.approx(4.0)


class TestForecastGaps:
    def _inputs(self, study):
        days = pd.to_datetime(["2021-03-01", "2021-03-01", "2021-03-02"])
        preds = pd.DataFrame({"date": days, "symbol": ["AAA", "BBB", "AAA"]})
        for k, column in enumerate(study.FORECASTS.values()):
            preds[column] = [-2.5 + 0.1 * k, -2.0, -2.6]
        factors = pd.DataFrame({"date": days[[2, 1, 0]], "symbol": ["AAA", "BBB", "AAA"], "log_iv21": [-2.4, -1.7, -2.3]})
        return preds, factors

    def test_gap_is_forecast_minus_implied_in_logs(self, study):
        preds, factors = self._inputs(study)
        gaps = study.forecast_gaps(preds, factors)
        assert list(gaps.columns) == ["date", "symbol"] + list(study.FORECASTS)
        for k, name in enumerate(study.FORECASTS):
            np.testing.assert_allclose(gaps[name], [-2.5 + 0.1 * k + 2.3, -2.0 + 1.7, -2.6 + 2.4])

    def test_a_row_missing_anything_has_no_gap_for_any_forecast(self, study):
        """Every forecast must be judged on the same trades."""
        preds, factors = self._inputs(study)
        first = next(iter(study.FORECASTS.values()))
        preds.loc[0, first] = np.nan                       # one forecast missing on row 0
        factors = factors[factors["symbol"] != "BBB"]      # no implied vol for row 1
        gaps = study.forecast_gaps(preds, factors)
        assert gaps.loc[[0, 1], list(study.FORECASTS)].isna().all().all()
        assert gaps.loc[2, list(study.FORECASTS)].notna().all()


class TestStrategyStats:
    def test_summary_numbers(self, study):
        days = pd.bdate_range("2021-01-01", periods=120)
        rng = np.random.default_rng(0)
        cohort = pd.Series(rng.normal(0.02, 0.05, 100), index=days[:100])
        daily = pd.Series(rng.normal(0.001, 0.01, 120), index=days)
        out = study.strategy_stats(cohort, daily)
        assert out["cohorts"] == 100
        assert out["mean_pct"] == pytest.approx(100 * cohort.mean())
        assert out["hit_rate"] == pytest.approx((cohort > 0).mean())
        assert out["worst_pct"] == pytest.approx(100 * cohort.min())
        assert out["sharpe"] == pytest.approx(daily.mean() / daily.std() * np.sqrt(252))
        assert out["t_stat"] > 0 and 0 <= out["p_value"] <= 1

    def test_t_stat_has_the_sign_of_the_mean(self, study):
        days = pd.bdate_range("2021-01-01", periods=100)
        rng = np.random.default_rng(1)
        cohort = pd.Series(rng.normal(-0.03, 0.05, 100), index=days)
        assert study.strategy_stats(cohort, cohort)["t_stat"] < 0

    def test_overlapping_trades_do_not_count_as_independent(self, study):
        """Cohorts opened on neighbouring days share most of their holding period: the t-stat must be HAC."""
        days = pd.bdate_range("2021-01-01", periods=600)
        rng = np.random.default_rng(2)
        shocks = rng.normal(0.004, 0.02, 600 + 20)
        overlapping = pd.Series(np.convolve(shocks, np.ones(21), mode="valid"), index=days)
        naive = overlapping.mean() / (overlapping.std() / np.sqrt(len(overlapping)))
        assert study.strategy_stats(overlapping, overlapping)["t_stat"] < 0.5 * naive


class TestRunBooks:
    def _inputs(self, study, n_days=40, n_blank=5):
        """Two trades per forecast day, each open for one day; the last `n_blank` days have no forecast gap."""
        days = pd.bdate_range("2021-01-04", periods=n_days + 1)
        rng = np.random.default_rng(0)
        trades = pd.DataFrame({
            "signal_date": np.repeat(days[:-1], 2), "symbol": np.tile(["AAA", "BBB"], n_days),
            "entry_date": np.repeat(days[:-1], 2), "expiry_date": np.repeat(days[1:], 2),
            "premium": 10.0, "half_spread": 0.2, "vega": 30.0,
            "gross": rng.normal(-0.3, 1.0, 2 * n_days), "hedge_cost": 0.01,       # the hedge cost at 1 bp
        })
        trade = np.arange(2 * n_days)
        daily = pd.concat([
            pd.DataFrame({"trade": trade, "date": trades["entry_date"], "gross": 0.0, "hedge_cost": 0.01}),
            pd.DataFrame({"trade": trade, "date": trades["expiry_date"], "gross": trades["gross"], "hedge_cost": 0.0}),
        ], ignore_index=True)
        gap = np.tile([0.2, -0.1], n_days)
        gap[-2 * n_blank:] = np.nan
        gaps = trades[["signal_date", "symbol"]].copy()
        for name in study.FORECASTS:
            gaps[name] = gap
        return trades, daily, gaps

    def test_one_book_per_forecast_and_rule_plus_the_plain_short(self, study):
        books, stats, series = study.run_books(*self._inputs(study))
        expected = {"short_all"} | {f"{name}/{rule}" for name in study.FORECASTS for rule in ("sign", "cross_section")}
        assert set(books) == set(stats) == expected
        assert set(series) == {(book, level) for book in expected for level in study.COSTS}

    def test_days_without_a_forecast_gap_hold_nothing_and_are_not_counted(self, study):
        trades, daily, gaps = self._inputs(study)
        books, stats, _ = study.run_books(trades, daily, gaps)
        for weights in books.values():
            assert (weights[-10:] == 0).all() and (weights[:-10] != 0).all()
        for by_level in stats.values():
            assert {level: s["cohorts"] for level, s in by_level.items()} == dict.fromkeys(study.COSTS, 35)

    def test_cost_levels(self, study):
        trades, daily, gaps = self._inputs(study)
        _, stats, series = study.run_books(trades, daily, gaps)
        short = (-trades["gross"] / 10.0)[:-10].groupby(trades["signal_date"][:-10]).mean()
        assert list(study.COSTS) == ["none", "low", "medium", "high"]
        assert stats["short_all"]["none"]["mean_pct"] == pytest.approx(100 * short.mean())               # mid price, free hedge
        assert stats["short_all"]["low"]["mean_pct"] == pytest.approx(100 * (short.mean() - (0.1 + 1 * 0.01) / 10.0))     # half the half-spread, 1 bp
        assert stats["short_all"]["medium"]["mean_pct"] == pytest.approx(100 * (short.mean() - (0.1 + 7 * 0.01) / 10.0))  # half the half-spread, 7 bps
        assert stats["short_all"]["high"]["mean_pct"] == pytest.approx(100 * (short.mean() - (0.2 + 7 * 0.01) / 10.0))    # all of it, 7 bps
        assert series[("short_all", "none")].sum() == pytest.approx(short.sum())

    def test_sign_book_follows_the_gap(self, study):
        trades, daily, gaps = self._inputs(study)
        books, stats, _ = study.run_books(trades, daily, gaps)
        name = next(iter(study.FORECASTS))
        np.testing.assert_allclose(books[f"{name}/sign"][:4], [0.5, -0.5, 0.5, -0.5])
        long_short = (np.tile([0.5, -0.5], 40) * trades["gross"] / 10.0)[:-10].groupby(trades["signal_date"][:-10]).sum()
        assert stats[f"{name}/sign"]["none"]["mean_pct"] == pytest.approx(100 * long_short.mean())
