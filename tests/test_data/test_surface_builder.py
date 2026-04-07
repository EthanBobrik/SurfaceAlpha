"""Tests for data/surface_builder.py.

surface_builder.py loads yaml files at module level using relative paths
('../configs/...'), so import fails unless run from the data/ directory.
We use pytest.importorskip to skip gracefully when that's not the case.
"""

import numpy as np
import pandas as pd
import pytest

from volregime.data.surface_builder import build_surface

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
