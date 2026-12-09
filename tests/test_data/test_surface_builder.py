"""Tests for data/surface_builder.py."""

import numpy as np
import pandas as pd
import pytest

from volregime.data.surface_builder import build_surface, build_surfaces

SURFACE_CFG = {
    "n_moneyness_bins": 20,
    "n_maturity_bins":  12,
    "maturity_buckets": [7, 14, 21, 30, 45, 60, 90, 120, 150, 180, 270, 360],
    "put_call_mode":    "otm_only",
    "interpolation":    "none",
}


def _make_option_rows(n=40, seed=0):
    rng = np.random.default_rng(seed)
    moneyness = rng.uniform(0.82, 1.18, n)
    call_put  = np.where(moneyness < 1.0, "P", "C")
    return pd.DataFrame({
        "iv":        rng.uniform(0.10, 0.80, n),
        "bid":       rng.uniform(0.5,  5.0,  n),
        "ask":       rng.uniform(5.1, 10.0,  n),
        "delta":     rng.uniform(0.15, 0.65, n),
        "vega":      rng.uniform(0.01, 0.10, n),
        "moneyness": moneyness,
        "tau":       rng.uniform(0.05, 1.0,  n),
        "call_put":  call_put,
    })


class TestBuildSurface:
    def test_output_shape(self):
        assert build_surface(_make_option_rows(), SURFACE_CFG).shape == (6, 12, 20)

    def test_dtype_float32(self):
        assert build_surface(_make_option_rows(), SURFACE_CFG).dtype == np.float32

    def test_mask_channel_is_binary(self):
        grid = build_surface(_make_option_rows(), SURFACE_CFG)
        assert set(np.unique(grid[2])).issubset({0.0, 1.0})

    def test_staleness_zero_for_live_data(self):
        grid = build_surface(_make_option_rows(), SURFACE_CFG, is_gap_filled=False, gap_days=0)
        assert (grid[3] == 0.0).all()

    def test_staleness_equals_gap_days(self):
        grid = build_surface(_make_option_rows(), SURFACE_CFG, is_gap_filled=True, gap_days=3)
        assert (grid[3] == 3.0).all()

    def test_iv_non_negative_where_observed(self):
        grid = build_surface(_make_option_rows(), SURFACE_CFG)
        iv, mask = grid[0], grid[2]
        assert (iv[mask > 0] >= 0.0).all()

    def test_empty_rows_all_zero_mask(self):
        grid = build_surface(_make_option_rows(0), SURFACE_CFG)
        assert grid.shape == (6, 12, 20)
        assert (grid[2] == 0.0).all()


DATA_CFG = {"moneyness": {"min": 0.80, "max": 1.20}, "surface": {**SURFACE_CFG, "interpolation": "linear"}}


def _dated_rows(dates, n=60):
    frames = [_make_option_rows(n, seed=i).assign(date=pd.Timestamp(d)) for i, d in enumerate(dates)]
    return pd.concat(frames, ignore_index=True)


class TestBuildSurfaces:
    def test_one_surface_per_date_in_date_order(self):
        dates, surfaces, n_observed = build_surfaces(_dated_rows(["2020-01-03", "2020-01-02", "2020-01-06"]), DATA_CFG)
        assert surfaces.shape == (3, 6, 12, 20) and surfaces.dtype == np.float32
        assert list(dates.astype(str)) == ["2020-01-02", "2020-01-03", "2020-01-06"]
        assert (n_observed == surfaces[:, 2].reshape(3, -1).sum(axis=1)).all()

    def test_matches_single_date_builder(self):
        rows = _dated_rows(["2020-01-02", "2020-01-03"])
        _, surfaces, _ = build_surfaces(rows, DATA_CFG)
        for i, day in enumerate(["2020-01-02", "2020-01-03"]):
            single = build_surface(rows[rows["date"] == day].drop(columns="date"), DATA_CFG["surface"])
            np.testing.assert_allclose(surfaces[i], single, atol=1e-6)

    def test_observed_cells_hold_the_cell_mean(self):
        rows = pd.DataFrame({
            "date": pd.Timestamp("2020-01-02"), "iv": [0.20, 0.30], "bid": [1.0, 1.0], "ask": [1.2, 1.2],
            "delta": [0.4, 0.6], "vega": [0.1, 0.3], "moneyness": [1.05, 1.05], "tau": [30 / 365, 30 / 365],
            "call_put": ["C", "C"],
        })
        _, surfaces, n_observed = build_surfaces(rows, {**DATA_CFG, "surface": {**SURFACE_CFG, "interpolation": "none"}})
        assert n_observed[0] == 1
        cell = np.argwhere(surfaces[0, 2] > 0)[0]
        assert surfaces[0, 0, cell[0], cell[1]] == pytest.approx(0.25)
        assert surfaces[0, 5, cell[0], cell[1]] == pytest.approx(0.20)

    def test_vega_per_spot_removes_the_price_level(self):
        """The same option on a $50 and a $5,000 share must give the same vega cell."""
        def rows(spot):
            return pd.DataFrame({
                "date": pd.Timestamp("2020-01-02"), "iv": [0.20], "bid": [1.0], "ask": [1.2], "delta": [0.4],
                "vega": [0.002 * spot], "spot": [spot], "moneyness": [1.05], "tau": [30 / 365], "call_put": ["C"],
            })
        cfg = {**DATA_CFG, "surface": {**SURFACE_CFG, "interpolation": "none", "vega_per_spot": True}}
        cheap, dear = (build_surfaces(rows(spot), cfg)[1][0, 5] for spot in (50.0, 5000.0))
        np.testing.assert_allclose(cheap, dear, rtol=1e-6)
        assert cheap.max() == pytest.approx(0.002)

    def test_nearest_extrapolation_leaves_no_zero_vol(self):
        _, surfaces, n_observed = build_surfaces(_dated_rows(["2020-01-02"], n=25), DATA_CFG)
        assert n_observed[0] < 240                      # some cells are empty and outside the hull
        assert (surfaces[0, 0] > 0).all()               # ... yet every cell carries a real implied vol

    def test_zero_extrapolation_reproduces_the_old_behaviour(self):
        cfg = {**DATA_CFG, "surface": {**DATA_CFG["surface"], "extrapolation": "zero"}}
        _, surfaces, _ = build_surfaces(_dated_rows(["2020-01-02"], n=25), cfg)
        assert (surfaces[0, 0] == 0).any()

    def test_in_the_money_options_are_ignored(self):
        rows = _dated_rows(["2020-01-02"])
        rows["call_put"] = np.where(rows["moneyness"] < 1.0, "C", "P")     # every option in the money
        dates, surfaces, _ = build_surfaces(rows, DATA_CFG)
        assert len(dates) == 0 and surfaces.shape == (0, 6, 12, 20)
