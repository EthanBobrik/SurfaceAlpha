"""Tests for evaluation/second_holdout.py — the frozen claims, their windows, their scoring and the hash check."""

import numpy as np
import pandas as pd
import pytest

from volregime.evaluation import second_holdout as sh
from volregime.evaluation.power import outcome_rates, triple_outcomes
from volregime.evaluation.stat_tests import per_sample_qlike
from volregime.evaluation.verdict import CONFIRMED, NOT_CONFIRMED

DATES = pd.bdate_range("2025-01-02", periods=400).to_numpy()


class TestLaterWindows:
    def test_back_to_back_windows_start_on_the_first_day_after_the_given_one(self):
        windows = sh.later_windows(DATES, after=pd.Timestamp(DATES[99]), test_size=63, first_fold=31, count=3)
        assert [w[0] for w in windows] == [31, 32, 33]
        assert windows[0][1] == pd.Timestamp(DATES[100]) and windows[0][2] == pd.Timestamp(DATES[162])
        assert windows[1][1] == pd.Timestamp(DATES[163]) and windows[2][2] == pd.Timestamp(DATES[100 + 189 - 1])

    def test_the_given_day_need_not_be_a_trading_day(self):
        k = next(i for i in range(90, 100) if pd.Timestamp(DATES[i]).weekday() == 4)          # a Friday
        saturday = pd.Timestamp(DATES[k]) + pd.Timedelta(days=1)
        assert sh.later_windows(DATES, saturday, 63, 31, 1)[0][1] == pd.Timestamp(DATES[k + 1])

    def test_too_few_days_is_an_error_not_a_short_window(self):
        with pytest.raises(ValueError, match="189 trading days.*100"):
            sh.later_windows(DATES, after=pd.Timestamp(DATES[299]), test_size=63, first_fold=31, count=3)


def _preds(candidate_sd, reference_sd, folds=(31, 32, 33), seed=0, days_per_fold=63, names=6):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2026-01-23", periods=days_per_fold * len(folds))
    frame = pd.DataFrame({"date": np.repeat(days, names), "fold": np.repeat(np.repeat(folds, days_per_fold), names)})
    frame["target_rv"] = rng.normal(-3.0, 0.3, len(frame))
    frame["candidate"] = frame["target_rv"] + rng.normal(0, candidate_sd, len(frame))
    frame["reference"] = frame["target_rv"] + rng.normal(0, reference_sd, len(frame))
    return frame


class TestScoreClaim:
    def test_it_is_the_three_fold_rule_applied_to_the_folds_given(self):
        preds = _preds(0.20, 0.30)
        out = sh.score_claim(preds, "candidate", "reference")
        truth = preds["target_rv"].to_numpy()
        rule = triple_outcomes(per_sample_qlike(preds["candidate"].to_numpy(), truth), per_sample_qlike(preds["reference"].to_numpy(), truth),
                               preds["date"].to_numpy(), preds["fold"].to_numpy(), size=3, lags=20).iloc[0]
        assert out["outcome"] == rule["outcome"] == CONFIRMED
        assert (out["gain"], out["dm_stat"], out["critical_value"]) == pytest.approx((rule["gain"], rule["dm_stat"], rule["critical_value"]))
        assert out["folds_better"] == "3/3" and out["days"] == 189 and out["rows"] == len(preds) and out["folds"] == [31, 32, 33]

    def test_a_worse_candidate_is_not_confirmed(self):
        assert sh.score_claim(_preds(0.30, 0.20), "candidate", "reference")["outcome"] == NOT_CONFIRMED

    def test_the_fold_mean_qlike_of_both_sides_is_reported(self):
        preds = _preds(0.20, 0.30)
        preds = preds[(preds["fold"] != 32) | (preds.index % 3 == 0)].reset_index(drop=True)      # fold 32 keeps a third of its rows
        out = sh.score_claim(preds, "candidate", "reference")
        loss = pd.Series(per_sample_qlike(preds["reference"].to_numpy(), preds["target_rv"].to_numpy()))
        assert out["qlike_reference"] == pytest.approx(loss.groupby(preds["fold"].to_numpy()).mean().mean())
        assert out["qlike_reference"] != pytest.approx(loss.mean(), abs=1e-6)
        assert out["qlike_candidate"] < out["qlike_reference"]

    def test_all_folds_given_form_one_run(self):
        out = sh.score_claim(_preds(0.20, 0.30, folds=(5, 6)), "candidate", "reference")
        assert out["folds"] == [5, 6] and out["days"] == 126


class TestPassRates:
    def test_rates_of_every_run_of_three_as_is_and_with_the_effect_removed(self):
        preds = _preds(0.25, 0.30, folds=tuple(range(8)), days_per_fold=30)
        truth = preds["target_rv"].to_numpy()
        c, r = per_sample_qlike(preds["candidate"].to_numpy(), truth), per_sample_qlike(preds["reference"].to_numpy(), truth)
        out = sh.pass_rates(preds, "candidate", "reference")
        args = (c, r, preds["date"].to_numpy(), preds["fold"].to_numpy())
        assert out["runs"] == 6
        assert out["as_is"] == outcome_rates(triple_outcomes(*args, size=3, lags=20))
        assert out["if_no_effect"] == outcome_rates(triple_outcomes(*args, size=3, lags=20, centred=True))
        assert out["as_is"][CONFIRMED] >= out["if_no_effect"][CONFIRMED]


class TestHashes:
    def test_a_changed_file_is_named(self, tmp_path):
        (tmp_path / "a.py").write_text("x = 1\n")
        (tmp_path / "b.py").write_text("y = 2\n")
        frozen = sh.hash_files(tmp_path, ["a.py", "b.py"])
        assert sh.changed_files(frozen, tmp_path) == []
        (tmp_path / "b.py").write_text("y = 3\n")
        assert sh.changed_files(frozen, tmp_path) == ["b.py"]

    def test_a_missing_file_is_named(self, tmp_path):
        (tmp_path / "a.py").write_text("x = 1\n")
        frozen = sh.hash_files(tmp_path, ["a.py"])
        (tmp_path / "a.py").unlink()
        assert sh.changed_files(frozen, tmp_path) == ["a.py"]

    def test_hashing_a_file_that_is_not_there_is_an_error(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            sh.hash_files(tmp_path, ["nope.py"])

    def test_a_large_file_is_hashed_whole(self, tmp_path):
        """Read in pieces of 4 MB: the hash is still that of every byte."""
        import hashlib
        data = bytes(range(256)) * (5 * 4096 + 1)                       # a little over 5 MB
        (tmp_path / "big.bin").write_bytes(data)
        assert sh.hash_file(tmp_path / "big.bin") == hashlib.sha256(data).hexdigest()

    def test_a_table_with_dates_is_hashed_without_a_warning(self, recwarn):
        table = pd.DataFrame({"date": pd.to_datetime(["2020-01-02", "2020-01-03"]), "symbol": ["A", "B"], "x": [np.nan, 1.23456789012345]})
        digest = sh.hash_table(table)
        assert not [w for w in recwarn.list if "round" in str(w.message)]
        assert len(digest) == 64

    def test_the_hash_of_a_table_is_unchanged_by_the_warning_fix(self):
        """Rounding only the number columns gives the same text, hence the same hash, as before."""
        table = pd.DataFrame({"date": pd.to_datetime(["2020-01-03", "2020-01-02"]), "symbol": ["B", "A"], "x": [1.23456789012345, np.nan]})
        ordered = table.sort_values(["date", "symbol"]).reset_index(drop=True)
        import hashlib, warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            before = hashlib.sha256(ordered.round(10).to_csv(index=False).encode()).hexdigest()
        assert sh.hash_table(table) == before

    def test_a_table_hash_follows_its_values_not_its_row_order(self):
        table = pd.DataFrame({"date": pd.bdate_range("2025-01-02", periods=4), "symbol": ["B", "A", "B", "A"], "x": [1.0, 2.0, 3.0, 4.0]})
        same = table.sample(frac=1.0, random_state=1)
        other = table.assign(x=[1.0, 2.0, 3.0, 4.5])
        assert sh.hash_table(table) == sh.hash_table(same) and sh.hash_table(table) != sh.hash_table(other)


class TestClaims:
    def test_the_two_claims_are_the_registered_ones(self):
        assert sh.CLAIMS["G1"]["candidate"] == "har_iv+static" and sh.CLAIMS["G1"]["reference"] == "har+static"
        assert sh.CLAIMS["G2"]["candidate"] == "har_iv+static" and sh.CLAIMS["G2"]["reference"] == "har_iv"
        assert sh.MODELS == {"har": ["log_rv5", "log_rv21", "log_rv63", "abs_r1"],
                             "har_iv": ["log_rv5", "log_rv21", "log_rv63", "abs_r1", "log_iv21"]}
