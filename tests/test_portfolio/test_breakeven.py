"""Tests for portfolio/breakeven.py — how much ranking skill the straddle book needs to cover its costs."""

import numpy as np
import pandas as pd
import pytest

from volregime.portfolio import breakeven as be

COSTS = {"none": (0.0, 0.0), "medium": (0.5, 7.0)}


def _trades(n_days=60, n_names=6, seed=0):
    """`n_names` straddles per day; the long straddle's return is `gross / premium`."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2021-01-04", periods=n_days)
    n = n_days * n_names
    return pd.DataFrame({
        "signal_date": np.repeat(days, n_names), "symbol": np.tile([f"S{i}" for i in range(n_names)], n_days),
        "premium": 10.0, "half_spread": 0.2, "gross": rng.normal(0.0, 1.0, n), "hedge_cost": 0.01,   # hedge cost at 1 bp
    })


class TestGaps:
    def test_blend_runs_from_the_base_forecast_to_the_perfect_one(self):
        base, perfect = np.array([0.0, 1.0]), np.array([2.0, -1.0])
        np.testing.assert_allclose(be.blended_gap(base, perfect, 0.0), base)
        np.testing.assert_allclose(be.blended_gap(base, perfect, 1.0), perfect)
        np.testing.assert_allclose(be.blended_gap(base, perfect, 0.25), [0.5, 0.5])

    def test_a_missing_gap_stays_missing(self):
        out = be.blended_gap(np.array([np.nan, 1.0]), np.array([2.0, 3.0]), 0.5)
        assert np.isnan(out[0]) and out[1] == pytest.approx(2.0)

    def test_noise_of_zero_is_the_perfect_forecast(self):
        perfect = np.array([0.3, -0.2, 0.1])
        np.testing.assert_allclose(be.noisy_gap(perfect, 0.0, np.random.default_rng(0)), perfect)

    def test_noise_has_the_size_asked_for_and_repeats_with_the_seed(self):
        perfect = np.zeros(20000)
        a = be.noisy_gap(perfect, 0.5, np.random.default_rng(1))
        b = be.noisy_gap(perfect, 0.5, np.random.default_rng(1))
        np.testing.assert_array_equal(a, b)
        assert a.std() == pytest.approx(0.5, rel=0.03)


class TestBookPoint:
    def test_a_perfect_ranking_has_rank_ic_one_and_earns_the_spread_between_halves(self):
        trades = _trades()
        realised = (trades["gross"] / trades["premium"]).to_numpy()
        point = be.book_point(trades, gap=realised, costs=COSTS)
        assert point["rank_ic"] == pytest.approx(1.0)
        by_day = pd.Series(realised).groupby(trades["signal_date"].to_numpy())
        expected = by_day.apply(lambda r: 0.5 * (r[r > r.median()].mean() - r[r < r.median()].mean())).mean()
        assert point["none"] == pytest.approx(100 * expected)

    def test_costs_come_off_every_position(self):
        """Each day's weights add up to 1 in absolute value, so the cost per day is that of one straddle."""
        trades = _trades()
        point = be.book_point(trades, gap=(trades["gross"] / trades["premium"]).to_numpy(), costs=COSTS)
        assert point["none"] - point["medium"] == pytest.approx(100 * (0.5 * 0.2 + 7 * 0.01) / 10.0)

    def test_a_reversed_ranking_loses_what_the_perfect_one_makes(self):
        trades = _trades()
        realised = (trades["gross"] / trades["premium"]).to_numpy()
        up, down = be.book_point(trades, realised, COSTS), be.book_point(trades, -realised, COSTS)
        assert down["rank_ic"] == pytest.approx(-1.0)
        assert down["none"] == pytest.approx(-up["none"])

    def test_days_the_book_holds_nothing_are_not_counted(self):
        trades = _trades(n_days=10)
        gap = (trades["gross"] / trades["premium"]).to_numpy()
        blank = gap.copy()
        blank[: 5 * 6] = np.nan                                   # no forecast on the first five days
        later = trades.iloc[5 * 6:].reset_index(drop=True)
        assert be.book_point(trades, blank, COSTS)["none"] == pytest.approx(be.book_point(later, gap[5 * 6:], COSTS)["none"])


class TestBreakEven:
    def test_interpolates_between_the_points_on_either_side_of_zero(self):
        assert be.break_even([0.05, 0.15, 0.30], [-1.0, 1.0, 4.0]) == pytest.approx(0.10)

    def test_the_crossing_is_nearer_the_point_that_is_closer_to_zero(self):
        assert be.break_even([0.0, 0.3], [-1.0, 2.0]) == pytest.approx(0.1)

    def test_points_may_come_in_any_order(self):
        assert be.break_even([0.30, 0.05, 0.15], [4.0, -1.0, 1.0]) == pytest.approx(0.10)

    def test_none_when_the_book_never_covers_its_costs(self):
        assert be.break_even([0.05, 0.70], [-5.0, -0.1]) is None

    def test_the_lowest_skill_tried_when_it_already_covers_them(self):
        assert be.break_even([0.05, 0.70], [0.2, 9.0]) == pytest.approx(0.05)

    def test_uses_the_first_crossing_when_the_curve_wobbles(self):
        assert be.break_even([0.0, 0.1, 0.2, 0.3], [-1.0, 1.0, -0.5, 2.0]) == pytest.approx(0.05)


class TestSkillPath:
    def test_one_row_per_gap_with_skill_and_each_cost_level(self):
        trades = _trades()
        realised = (trades["gross"] / trades["premium"]).to_numpy()
        noise = np.random.default_rng(3).normal(0.0, 1.0, len(trades))
        path = be.skill_path(trades, {"noise": noise, "half": be.blended_gap(noise, realised, 0.5), "perfect": realised}, COSTS)
        assert list(path.index) == ["noise", "half", "perfect"]
        assert list(path.columns) == ["rank_ic", "none", "medium"]
        assert path["rank_ic"].is_monotonic_increasing and path["none"].is_monotonic_increasing
