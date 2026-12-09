"""Tests for evaluation/verdict.py — the rules that decide whether a tested idea is kept."""

import numpy as np
import pandas as pd
import pytest

from volregime.evaluation import verdict as v
from volregime.evaluation.stat_tests import diebold_mariano_panel


class TestHolm:
    def test_known_example(self):
        out = v.holm_adjust({"a": 0.01, "b": 0.04, "c": 0.03})
        assert out == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06})

    def test_adjusted_values_never_fall_as_raw_values_rise(self):
        out = v.holm_adjust({"a": 0.001, "b": 0.02, "c": 0.021, "d": 0.5})
        assert out["a"] <= out["b"] <= out["c"] <= out["d"] <= 1.0

    def test_a_hypothesis_that_was_not_tested_counts_as_p_one(self):
        """The family is fixed in advance: a gated-out test still takes its place."""
        out = v.holm_adjust({"a": 0.01, "b": None})
        assert out["a"] == pytest.approx(0.02) and out["b"] == 1.0

    def test_family_size_can_exceed_the_tests_given(self):
        assert v.holm_adjust({"a": 0.01}, family_size=6)["a"] == pytest.approx(0.06)

    def test_family_smaller_than_the_tests_given_is_an_error(self):
        with pytest.raises(ValueError, match="family"):
            v.holm_adjust({"a": 0.01, "b": 0.02}, family_size=1)

    def test_bonferroni_is_never_below_holm(self):
        p = {"a": 0.004, "b": 0.02, "c": 0.3}
        holm = v.holm_adjust(p, family_size=6)
        assert all(v.bonferroni(p[k], 6) >= holm[k] for k in p)
        assert v.bonferroni(0.5, 6) == 1.0


class TestGain:
    def _losses(self, shift, n_days=300, n_names=5, seed=0):
        rng = np.random.default_rng(seed)
        dates = np.repeat(pd.bdate_range("2020-01-01", periods=n_days), n_names)
        reference = rng.normal(0.0, 1.0, n_days * n_names)
        return reference - shift + rng.normal(0.0, 0.2, n_days * n_names), reference, dates

    def test_gain_is_the_reference_loss_minus_the_candidate_loss_per_day(self):
        candidate, reference, dates = self._losses(0.1)
        gain, se, p = v.gain_and_error(candidate, reference, dates)
        daily = pd.Series(reference - candidate).groupby(dates).mean()
        assert gain == pytest.approx(daily.mean())
        assert gain > 0 and se > 0 and p < 0.001

    def test_error_and_p_value_are_the_panel_tests(self):
        candidate, reference, dates = self._losses(0.02, seed=1)
        gain, se, p = v.gain_and_error(candidate, reference, dates)
        stat, p_dm = diebold_mariano_panel(candidate, reference, dates)
        assert p == pytest.approx(p_dm)
        assert gain / se == pytest.approx(-stat)

    def test_floor_is_a_share_of_what_implied_vol_adds(self):
        assert v.gain_floor(0.131) == pytest.approx(0.00655)
        assert v.gain_floor(0.2, share=0.1) == pytest.approx(0.02)

    def test_a_floor_needs_implied_vol_to_have_helped(self):
        with pytest.raises(ValueError, match="implied vol"):
            v.gain_floor(-0.01)


class TestSplitGains:
    def test_gain_without_the_covid_fold_and_in_each_half(self):
        candidate = pd.Series([1.0, 1.0, 1.0, 1.0], index=[0, 1, 2, 3])
        reference = pd.Series([1.2, 5.0, 1.1, 1.3], index=[0, 1, 2, 3])
        out = v.split_gains(candidate, reference, covid_fold=1)
        assert out["ex_covid"] == pytest.approx((0.2 + 0.1 + 0.3) / 3)
        assert out["first_half"] == pytest.approx((0.2 + 4.0) / 2)
        assert out["second_half"] == pytest.approx((0.1 + 0.3) / 2)

    def test_folds_are_matched_by_number_and_halved_in_order(self):
        candidate = pd.Series([1.0, 2.0, 3.0], index=[2, 0, 1])
        reference = pd.Series([3.5, 1.5, 2.5], index=[1, 2, 0])      # gains by fold: 0 -> 0.5, 1 -> 0.5, 2 -> 0.5
        out = v.split_gains(candidate, reference, covid_fold=None)
        assert out == pytest.approx({"ex_covid": 0.5, "first_half": 0.5, "second_half": 0.5})


class TestDevelopmentVerdict:
    GOOD = dict(gain=0.02, se=0.004, p_adjusted=0.001, floor=0.007, ex_covid=0.015, first_half=0.02, second_half=0.02)

    def test_kept_when_every_condition_holds(self):
        assert v.development_verdict(**self.GOOD) == v.KEPT

    @pytest.mark.parametrize("change", [
        {"p_adjusted": 0.05},            # not below 0.05
        {"ex_covid": 0.0},               # the whole gain is the COVID fold
        {"first_half": -0.001},
        {"second_half": -0.001},
    ])
    def test_one_failed_condition_is_not_kept(self, change):
        assert v.development_verdict(**{**self.GOOD, **change}) == v.INCONCLUSIVE

    def test_a_significant_gain_below_the_floor_is_not_kept(self):
        """Significant and tiny is not an improvement worth keeping."""
        assert v.development_verdict(**{**self.GOOD, "gain": 0.006, "se": 0.001}) == v.INCONCLUSIVE   # upper bound 0.0080
        assert v.development_verdict(**{**self.GOOD, "gain": 0.004, "se": 0.001}) == v.NO_GAIN        # upper bound 0.0060

    def test_no_gain_when_even_the_upper_bound_is_below_the_floor(self):
        assert v.development_verdict(**{**self.GOOD, "gain": 0.001, "se": 0.002, "p_adjusted": 0.9}) == v.NO_GAIN

    def test_a_worse_candidate_is_no_gain(self):
        assert v.development_verdict(**{**self.GOOD, "gain": -0.01, "se": 0.002, "p_adjusted": 0.001}) == v.NO_GAIN

    def test_inconclusive_when_the_data_cannot_rule_a_real_gain_out(self):
        assert v.development_verdict(**{**self.GOOD, "gain": 0.004, "se": 0.006, "p_adjusted": 0.5}) == v.INCONCLUSIVE

    def test_kept_and_no_gain_cannot_both_hold(self):
        rng = np.random.default_rng(0)
        for _ in range(500):
            gain, se = rng.normal(0.007, 0.01), abs(rng.normal(0.0, 0.005)) + 1e-6
            kept = gain >= 0.007
            no_gain = gain + 1.96 * se < 0.007
            assert not (kept and no_gain)


class TestHoldoutOutcome:
    def test_critical_value_grows_with_the_share_of_lags(self):
        """Fixed-b: 20 lags on 189 days needs about 2.3, not 1.96."""
        assert v.fixed_b_critical_value(lags=0, n=100000) == pytest.approx(1.96, abs=0.001)
        assert v.fixed_b_critical_value(lags=20, n=189) == pytest.approx(2.295, abs=0.01)
        assert v.fixed_b_critical_value(lags=20, n=1700) < v.fixed_b_critical_value(lags=20, n=189)

    def test_confirmed_needs_the_right_sign_and_significance(self):
        assert v.holdout_outcome(gain=0.05, dm_stat=-3.0, folds_better=3, n_folds=3, critical_value=2.3) == v.CONFIRMED

    def test_consistent_is_the_right_sign_in_two_of_three_folds(self):
        assert v.holdout_outcome(gain=0.05, dm_stat=-1.5, folds_better=2, n_folds=3, critical_value=2.3) == v.CONSISTENT

    def test_not_confirmed_otherwise(self):
        assert v.holdout_outcome(gain=0.05, dm_stat=-1.5, folds_better=1, n_folds=3, critical_value=2.3) == v.NOT_CONFIRMED
        assert v.holdout_outcome(gain=-0.05, dm_stat=3.0, folds_better=3, n_folds=3, critical_value=2.3) == v.NOT_CONFIRMED
        assert v.holdout_outcome(gain=0.0, dm_stat=0.0, folds_better=2, n_folds=3, critical_value=2.3) == v.NOT_CONFIRMED


def _forecasts(candidate_noise, reference_noise, n_folds=28, days_per_fold=20, n_names=5, seed=0):
    """Forecasts in log vol for `n_folds` folds; a forecast with less noise has the lower QLIKE."""
    rng = np.random.default_rng(seed)
    n_days = n_folds * days_per_fold
    frame = pd.DataFrame({"date": np.repeat(pd.bdate_range("2018-01-01", periods=n_days), n_names),
                          "fold": np.repeat(np.arange(n_folds), days_per_fold * n_names)})
    frame["target_rv"] = rng.normal(-3.0, 0.4, len(frame))
    frame["candidate"] = frame["target_rv"] + rng.normal(0.0, candidate_noise, len(frame))
    frame["reference"] = frame["target_rv"] + rng.normal(0.0, reference_noise, len(frame))
    return frame


class TestAssess:
    def test_numbers_are_those_of_the_parts(self):
        from volregime.evaluation.stat_tests import per_sample_qlike
        preds = _forecasts(0.20, 0.30)
        out = v.assess(preds, "candidate", "reference", floor=0.001, covid_fold=7)
        target = preds["target_rv"].to_numpy()
        loss_c, loss_r = per_sample_qlike(preds["candidate"].to_numpy(), target), per_sample_qlike(preds["reference"].to_numpy(), target)
        gain, se, p = v.gain_and_error(loss_c, loss_r, preds["date"].to_numpy())
        per_fold_c, per_fold_r = pd.Series(loss_c).groupby(preds["fold"]).mean(), pd.Series(loss_r).groupby(preds["fold"]).mean()
        assert (out["gain"], out["se"], out["p"]) == pytest.approx((gain, se, p))
        assert out["p_bonferroni"] == pytest.approx(min(1.0, 6 * p))
        assert out["qlike_candidate"] == pytest.approx(per_fold_c.mean()) and out["qlike_reference"] == pytest.approx(per_fold_r.mean())
        assert out["folds_better"] == f"{int((per_fold_c < per_fold_r).sum())}/28"
        assert {k: out[k] for k in ("ex_covid", "first_half", "second_half")} == pytest.approx(v.split_gains(per_fold_c, per_fold_r, 7))
        assert out["floor"] == 0.001 and out["upper_bound"] == pytest.approx(gain + 1.96 * se)

    def test_the_reported_qlike_is_the_mean_over_folds_not_over_rows(self):
        preds = _forecasts(0.20, 0.30)
        small = preds[(preds["fold"] != 3) | (preds.index % 5 == 0)]              # fold 3 keeps a fifth of its rows
        from volregime.evaluation.stat_tests import per_sample_qlike
        loss = pd.Series(per_sample_qlike(small["candidate"].to_numpy(), small["target_rv"].to_numpy()))
        out = v.assess(small, "candidate", "reference", floor=0.001, covid_fold=7)
        assert out["qlike_candidate"] == pytest.approx(loss.groupby(small["fold"].to_numpy()).mean().mean())
        assert out["qlike_candidate"] != pytest.approx(loss.mean(), abs=1e-6)

    def test_a_clearly_better_candidate_is_kept(self):
        assert v.assess(_forecasts(0.20, 0.30), "candidate", "reference", floor=0.001, covid_fold=7)["verdict"] == v.KEPT

    def test_the_same_forecast_with_more_noise_is_no_gain(self):
        assert v.assess(_forecasts(0.30, 0.20), "candidate", "reference", floor=0.001, covid_fold=7)["verdict"] == v.NO_GAIN

    def test_a_high_floor_turns_a_real_but_small_gain_into_no_gain(self):
        assert v.assess(_forecasts(0.20, 0.21), "candidate", "reference", floor=0.5, covid_fold=7)["verdict"] == v.NO_GAIN

    def test_the_family_size_sets_the_correction(self):
        preds = _forecasts(0.20, 0.2005, seed=4)
        one, six = (v.assess(preds, "candidate", "reference", floor=1e-9, covid_fold=None, family_size=m) for m in (1, 6))
        assert six["p_bonferroni"] == pytest.approx(min(1.0, 6 * one["p_bonferroni"]))


class TestFinalVerdicts:
    def _row(self, gain, se, p, floor=0.008, **splits):
        return {"gain": gain, "se": se, "p": p, "floor": floor,
                **{"ex_covid": gain, "first_half": gain, "second_half": gain, **splits}}

    def test_holm_runs_over_the_whole_family_and_an_untested_hypothesis_counts_as_p_one(self):
        out = v.final_verdicts({"A": self._row(0.02, 0.005, 0.009), "B": self._row(0.0, 0.001, 0.9), "C": None})
        assert out["A"]["p_holm"] == pytest.approx(3 * 0.009) and out["A"]["verdict"] == v.KEPT
        assert out["B"]["p_holm"] == pytest.approx(1.0)
        assert out["C"] == {"verdict": v.NOT_RUN, "p_holm": 1.0}

    def test_a_result_significant_by_itself_can_fail_the_correction(self):
        family = {"A": self._row(0.0125, 0.005, 0.012), **{name: None for name in "BCDEF"}}
        out = v.final_verdicts(family)
        assert out["A"]["p_holm"] == pytest.approx(0.072) and out["A"]["verdict"] == v.INCONCLUSIVE

    def test_two_smaller_p_values_elsewhere_lower_the_multiplier(self):
        family = {"A": self._row(0.0125, 0.005, 0.012), "B": self._row(0.03, 0.005, 1e-6), "C": self._row(0.03, 0.005, 1e-5),
                  "D": None, "E": None, "F": None}
        out = v.final_verdicts(family)
        assert out["A"]["p_holm"] == pytest.approx(4 * 0.012) and out["A"]["verdict"] == v.KEPT

    def test_no_gain_does_not_depend_on_the_p_value(self):
        out = v.final_verdicts({"A": self._row(0.001, 0.001, 0.0001), "B": None})
        assert out["A"]["verdict"] == v.NO_GAIN

    def test_a_negative_half_blocks_a_keep(self):
        out = v.final_verdicts({"A": self._row(0.02, 0.005, 0.0001, second_half=-0.001)})
        assert out["A"]["verdict"] == v.INCONCLUSIVE

    def test_the_numbers_given_are_passed_through(self):
        row = {**self._row(0.02, 0.005, 0.009), "folds_better": "20/28"}
        out = v.final_verdicts({"A": row})
        assert out["A"]["folds_better"] == "20/28" and out["A"]["gain"] == 0.02
