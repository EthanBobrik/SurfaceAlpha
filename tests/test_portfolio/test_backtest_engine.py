"""
Tests for portfolio/backtest_engine.py: return accounting, costs, execution lag, saving.
"""

import numpy as np
import pandas as pd
import pytest

from volregime.evaluation.economic_metrics import compute_benchmark_metrics
from volregime.portfolio.backtest_engine import BacktestEngine

SIGMA_TARGET = 0.20
UNIT_LOG_RV = float(np.log(SIGMA_TARGET / np.sqrt(252.0 / 21.0)))   # makes the vol-target weight exactly 1


def _cfg(cost_bps=0.0, lag_days=1):
    one = {"position_size": 1.0}
    return {"backtest": {
        "vol_targeting": {"sigma_target": SIGMA_TARGET, "w_max": 1.5, "w_min": 0.0},
        "regime_gating": {"enabled": False},
        "adx_override": {"enabled": False},
        "regime_rules": {k: one for k in ("bull_quiet", "bull_volatile", "bear_quiet",
                                          "bear_volatile", "sideways_quiet", "sideways_volatile")},
        "costs": {"transaction_cost_bps": cost_bps, "slippage_bps": 0.0},
        "rebalance": {"min_trade_threshold": 0.0},
        "execution": {"lag_days": lag_days},
    }}


def _ohlcv(closes):
    idx = pd.bdate_range("2021-01-04", periods=len(closes))
    c = np.asarray(closes, dtype=float)
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c}, index=idx)


def _preds(ohlcv, n_days):
    rows = []
    for sym, df in ohlcv.items():
        for dt in df.index[:n_days]:
            rows.append({"date": dt, "symbol": sym, "rv_pred": UNIT_LOG_RV,
                         **{f"p_regime_{k}": 1.0 if k == 0 else 0.0 for k in range(6)}})
    return pd.DataFrame(rows)


def _run(ohlcv, n_days, tmp_path, **cfg_kw):
    engine = BacktestEngine(_cfg(**cfg_kw), output_dir=str(tmp_path))
    return engine.run(_preds(ohlcv, n_days), ohlcv, None, save_outputs=False)


class TestReturnAccounting:
    def test_round_trip_price_returns_equity_to_one(self, tmp_path):
        # +100% then -50% is a round trip; log returns compounded as simple would give 0.52
        res = _run({"SPY": _ohlcv([100, 200, 100, 100])}, 2, tmp_path, lag_days=0)
        assert np.isclose(res.equity_curve["equity"].iloc[-1], 1.0)

    def test_equity_matches_equal_weight_simple_returns(self, tmp_path):
        rng = np.random.default_rng(0)
        ohlcv = {"SPY": _ohlcv(100 * np.cumprod(1 + rng.normal(0, 0.02, 30))),
                 "AAA": _ohlcv(50 * np.cumprod(1 + rng.normal(0, 0.03, 30)))}
        res = _run(ohlcv, 20, tmp_path, lag_days=0)
        simple = np.mean([df["close"].pct_change().shift(-1).iloc[:20].values for df in ohlcv.values()], axis=0)
        assert np.allclose(res.equity_curve["strategy_ret"].values, simple)
        assert np.isclose(res.equity_curve["equity"].iloc[-1], np.prod(1 + simple))

    def test_underlying_ret_is_simple(self, tmp_path):
        res = _run({"SPY": _ohlcv([100, 110, 121])}, 2, tmp_path)
        assert np.allclose(res.equity_curve["underlying_ret"].values, [0.10, 0.10])


class TestExecutionLag:
    def test_lag_one_holds_yesterdays_weight(self, tmp_path):
        res = _run({"SPY": _ohlcv([100, 110, 121, 121])}, 3, tmp_path, lag_days=1)
        # day 1: weight was 0 before the first signal, so nothing is earned
        assert np.allclose(res.equity_curve["strategy_ret"].values, [0.0, 0.10, 0.0])

    def test_lag_zero_earns_from_first_day(self, tmp_path):
        res = _run({"SPY": _ohlcv([100, 110, 121, 121])}, 3, tmp_path, lag_days=0)
        assert np.allclose(res.equity_curve["strategy_ret"].values, [0.10, 0.10, 0.0])


class TestCosts:
    def test_cost_column_is_realised_cost(self, tmp_path):
        res = _run({"SPY": _ohlcv([100, 100, 100, 100])}, 3, tmp_path, cost_bps=10.0)
        ec = res.equity_curve
        # one trade from 0 to 1 on day 1 (10 bps), then no trading
        assert np.allclose(ec["cost"].values, [0.001, 0.0, 0.0])
        assert np.allclose(ec["strategy_ret"].values, [-0.001, 0.0, 0.0])
        assert np.isclose(res.summary["cost_drag_ann_pct"], 0.001 / 3 * 252 * 100, atol=1e-3)


class TestOutputs:
    def test_save_outputs_false_writes_nothing(self, tmp_path):
        _run({"SPY": _ohlcv([100, 101, 102, 103])}, 3, tmp_path)
        assert not (tmp_path / "outputs").exists()

    def test_save_outputs_true_writes_files(self, tmp_path):
        ohlcv = {"SPY": _ohlcv([100, 101, 102, 103])}
        BacktestEngine(_cfg(), output_dir=str(tmp_path)).run(_preds(ohlcv, 3), ohlcv, None)
        for name in ("equity_curve.csv", "position_history.csv", "summary.json", "benchmark_summary.json"):
            assert (tmp_path / "outputs" / "backtest" / name).exists()

    def test_spy_benchmark_present(self, tmp_path):
        res = _run({"SPY": _ohlcv([100, 110, 121, 121])}, 3, tmp_path)
        assert np.isclose(res.benchmark_summary["spy_buy_and_hold"]["total_return_pct"], 21.0)


class TestBenchmarks:
    def test_inverse_vol_holds_one_until_a_full_window_exists(self):
        # no trailing-vol estimate exists for the first 21 days, so the weight is 1.0;
        # the old code back-filled the first estimate, which used future returns
        r = np.random.default_rng(1).normal(0, 0.01, 21)
        out = compute_benchmark_metrics(r, sigma_target=0.2)["inverse_vol"]
        expected = (np.prod(1 + np.r_[0.0, r[1:]]) - 1) * 100   # day 0 earns nothing (weight set at its close)
        assert np.isclose(out["total_return_pct"], expected, atol=1e-3)

    def test_inverse_vol_cost_reduces_return(self):
        r = np.random.default_rng(2).normal(0.0005, 0.01, 300)
        free = compute_benchmark_metrics(r, sigma_target=0.2)["inverse_vol"]
        paid = compute_benchmark_metrics(r, sigma_target=0.2, cost_rate=0.001)["inverse_vol"]
        assert paid["total_return_pct"] < free["total_return_pct"]
