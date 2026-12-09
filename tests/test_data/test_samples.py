"""Tests for data/samples.py (stacked sample build) and data/dataset.py (stacked layout)."""

import numpy as np
import pandas as pd
import pytest

from volregime.data.dataset import SurfaceAlphaDataset
from volregime.data.samples import ARRAY_NAMES, build_symbol_samples
from volregime.data.surface_factors import ANCHOR_COLUMNS
from volregime.utils.config import load_config

L, H = 60, 21
N_DAYS = 200


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def inputs():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2019-01-01", periods=N_DAYS)
    log_return = rng.normal(0, 0.01, N_DAYS)
    log_return[0] = np.nan                                  # first return of a history is undefined
    close = 100 * np.exp(np.nancumsum(log_return))
    underlying = pd.DataFrame({
        "date": dates.date, "symbol": "XYZ", "open": close, "high": close * 1.01, "low": close * 0.99,
        "close": close, "adj_close": close, "volume": 1e6, "log_return": log_return,
    })
    market_state = pd.DataFrame({
        "date": dates.date, "vix": rng.uniform(12, 30, N_DAYS), "spy_return": rng.normal(0, 0.01, N_DAYS),
        "risk_free_rate": 0.02, "spy_pct_from_ma200": 0.03, "spy_adx14": 25.0, "spy_atr_ratio": 1.0,
    })

    def options_for(day, seed):
        r = np.random.default_rng(seed)
        m = r.uniform(0.82, 1.18, 80)
        return pd.DataFrame({
            "date": day, "call_put": np.where(m < 1, "P", "C"), "iv": r.uniform(0.15, 0.5, 80),
            "bid": r.uniform(0.5, 5, 80), "ask": r.uniform(5.1, 10, 80), "delta": r.uniform(-0.6, 0.6, 80),
            "vega": r.uniform(0.01, 0.1, 80), "spot": 100.0, "moneyness": m, "tau": r.uniform(7 / 365, 1.0, 80),
            "obs_frequency": "daily",
        })
    options = pd.concat([options_for(d, i) for i, d in enumerate(dates.date)], ignore_index=True)
    vol_history = pd.DataFrame({"date": dates.date, "act_symbol": "XYZ", "iv_rank": rng.uniform(0, 1, N_DAYS)})
    factors = pd.DataFrame({"date": dates, "symbol": "XYZ", "atm_iv": 0.2, "log_iv21": np.log(0.2 * np.sqrt(21 / 252)),
                            "term_slope": 0.01, "skew": 0.1, "fly": 0.02})
    return dict(options=options, underlying=underlying, market_state=market_state,
                vol_history=vol_history, surface_factors=factors)


@pytest.fixture(scope="module")
def built(inputs, config):
    return build_symbol_samples("XYZ", config=config, **inputs)


class TestBuildSymbolSamples:
    def test_shapes_and_alignment(self, built):
        arrays, index, _ = built
        n = len(index)
        assert n > 0 and list(index["row"]) == list(range(n))
        assert arrays["surface"].shape == (n, 6, 12, 20)
        assert arrays["returns"].shape == (n, L, 6)
        assert arrays["vol_history"].shape == (n, 11)
        assert arrays["market_state"].shape == (n, 5)       # the T-bill rate is switched off in data.yaml
        assert arrays["anchors"].shape == (n, len(ANCHOR_COLUMNS))
        assert arrays["targets"].shape == (n, 3)
        assert all(arrays[name].dtype == np.float32 for name in ARRAY_NAMES)

    def test_only_dates_with_full_history_and_full_target(self, built, inputs):
        _, index, skipped = built
        days = pd.to_datetime(inputs["underlying"]["date"])
        assert index["date"].iloc[0] == str(days.iloc[L].date())            # row 0 has no return, so L rows after it
        assert index["date"].iloc[-1] == str(days.iloc[N_DAYS - H - 1].date())
        assert skipped["no_returns_history"] == L and skipped["no_forward_returns"] == H

    def test_returns_window_ends_on_the_sample_date(self, built, inputs):
        arrays, index, _ = built
        und = inputs["underlying"].assign(date=lambda d: d["date"].astype(str)).set_index("date")
        for i in (0, len(index) // 2, len(index) - 1):
            day = index["date"].iloc[i]
            assert arrays["returns"][i, -1, 0] == pytest.approx(und.loc[day, "log_return"], rel=1e-5)

    def test_target_is_the_next_h_days_only(self, built, inputs):
        arrays, index, _ = built
        r = inputs["underlying"]["log_return"].to_numpy()
        days = inputs["underlying"]["date"].astype(str).tolist()
        for i in (0, len(index) - 1):
            t = days.index(index["date"].iloc[i])
            expected = np.log(np.sqrt(np.sum(r[t + 1: t + 1 + H] ** 2)))
            assert arrays["targets"][i, 0] == pytest.approx(expected, rel=1e-5)

    def test_inputs_do_not_change_when_the_future_changes(self, inputs, config, built):
        arrays, index, _ = built
        i = len(index) // 2
        t = inputs["underlying"]["date"].astype(str).tolist().index(index["date"].iloc[i])
        shocked = inputs["underlying"].copy()
        shocked.loc[t + 1:, "log_return"] = 0.2                       # everything after t becomes extreme
        new_arrays, new_index, _ = build_symbol_samples("XYZ", config=config, **{**inputs, "underlying": shocked})
        j = new_index["date"].tolist().index(index["date"].iloc[i])
        for name in ("surface", "returns", "vol_history", "market_state", "anchors"):
            np.testing.assert_array_equal(new_arrays[name][j], arrays[name][i])
        assert new_arrays["targets"][j, 0] != arrays["targets"][i, 0]

    def test_missing_vol_history_is_nan_not_dropped(self, built):
        arrays, _, _ = built
        assert np.isfinite(arrays["vol_history"][:, 0]).all()         # iv_rank was supplied
        assert np.isnan(arrays["vol_history"][:, 1]).all()            # hv_rank was not

    def test_sparse_surfaces_are_skipped(self, inputs, config):
        sparse_day = inputs["underlying"]["date"].iloc[100]
        options = inputs["options"]
        keep = (options["date"] != sparse_day) | (options.groupby("date").cumcount() < 3)
        _, index, skipped = build_symbol_samples("XYZ", config=config, **{**inputs, "options": options[keep]})
        assert skipped["sparse_surface"] == 1 and str(sparse_day) not in set(index["date"])


@pytest.fixture()
def dataset(built, tmp_path):
    arrays, index, _ = built
    (tmp_path / "arrays").mkdir()
    np.savez(tmp_path / "arrays" / "XYZ.npz", **arrays)
    index.to_parquet(tmp_path / "sample_index.parquet", index=False)
    return SurfaceAlphaDataset(tmp_path / "sample_index.parquet", tmp_path)


class TestStackedDataset:
    def test_item_matches_the_arrays(self, dataset, built):
        arrays, index, _ = built
        item = dataset[5]
        np.testing.assert_array_equal(item["surface"].numpy(), arrays["surface"][5])
        np.testing.assert_array_equal(item["returns"].numpy(), arrays["returns"][5])
        assert float(item["target_rv"]) == pytest.approx(float(arrays["targets"][5, 0]))
        assert item["meta"]["date"] == index["date"].iloc[5] and item["meta"]["symbol"] == "XYZ"

    def test_subset_selects_by_date_and_shares_memory(self, dataset, built):
        _, index, _ = built
        start, end = index["date"].iloc[10], index["date"].iloc[19]
        subset = dataset.get_subset(start, end)
        assert len(subset) == 10 and subset[0]["meta"]["date"] == start
        assert subset._store is dataset._store
        np.testing.assert_array_equal(subset.arrays("targets"), dataset.arrays("targets")[10:20])

    def test_regime_weights(self, dataset, built):
        arrays, _, _ = built
        weights = dataset.get_regime_weights()
        counts = np.bincount(arrays["targets"][:, 2].astype(int), minlength=6)
        assert weights.shape == (6,)
        assert all((w == 0) == (c == 0) for w, c in zip(weights.tolist(), counts))

    def test_old_layout_is_rejected_with_a_clear_message(self, tmp_path):
        pd.DataFrame({"date": ["2020-01-02"], "symbol": ["XYZ"], "surface_path": ["surfaces/XYZ/2020-01-02.pt"]}
                     ).to_parquet(tmp_path / "sample_index.parquet", index=False)
        with pytest.raises(ValueError, match="build_surface.py"):
            SurfaceAlphaDataset(tmp_path / "sample_index.parquet", tmp_path)
