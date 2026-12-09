"""Tests for data/dolt_days.py — one request per symbol-day, retried, checked and saved before the next."""

import datetime
import re
import threading
import time

import pandas as pd
import pytest
import requests

from volregime.data import dolt_days as dd


class _Response:
    def __init__(self, body=None, status=200, text=None):
        self._body, self.status_code, self._text = body, status, text

    def json(self):
        if self._text is not None:
            raise ValueError("not JSON")
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")


def _ok(rows):
    return _Response({"query_execution_status": "Success", "query_execution_message": "", "rows": rows})


def _row(symbol="AAA", day="2026-03-02", strike="100.00", kind="Call"):
    return {"date": day, "act_symbol": symbol, "expiration": "2026-03-20", "strike": strike, "call_put": kind, "bid": "1.00",
            "ask": "1.10", "vol": "0.3000", "delta": "0.5000", "gamma": "0.0100", "theta": "-0.01", "vega": "0.10", "rho": "0.01"}


class _Api:
    """A scripted stand-in for requests.get: replies in order, records every query."""
    def __init__(self, replies):
        self.replies, self.queries = list(replies), []

    def __call__(self, url, params=None, timeout=None):
        self.queries.append(params["q"])
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def _no_sleep(_seconds):
    return None


class TestApiRows:
    def test_a_successful_query_returns_its_rows(self):
        api = _Api([_ok([{"head": "abc"}])])
        assert dd.api_rows("SELECT 1", get=api, sleep=_no_sleep) == [{"head": "abc"}]
        assert api.queries == ["SELECT 1"]

    def test_a_query_with_no_rows_returns_an_empty_list(self):
        assert dd.api_rows("SELECT 1", get=_Api([_ok([])]), sleep=_no_sleep) == []

    @pytest.mark.parametrize("failure", [requests.ConnectionError("down"), requests.Timeout("slow"), _Response(status=503),
                                         _Response(status=429), _Response(text="<html>busy</html>"),
                                         _Response({"query_execution_status": "Error", "query_execution_message": "context deadline exceeded"})])
    def test_a_passing_failure_is_retried(self, failure):
        api = _Api([failure, _ok([{"n": "1"}])])
        assert dd.api_rows("SELECT 1", get=api, sleep=_no_sleep) == [{"n": "1"}]
        assert len(api.queries) == 2

    def test_it_gives_up_after_the_allowed_attempts_and_says_why(self):
        api = _Api([_Response(status=503)] * 3)
        with pytest.raises(dd.DoltHubError, match="3 attempts.*503"):
            dd.api_rows("SELECT 1", get=api, retries=3, sleep=_no_sleep)

    def test_waits_grow_between_attempts(self):
        waits = []
        api = _Api([_Response(status=503), _Response(status=503), _ok([])])
        dd.api_rows("SELECT 1", get=api, pause=2.0, sleep=waits.append)
        assert waits == [2.0, 4.0]

    def test_a_truncated_answer_is_an_error_not_a_short_table(self):
        api = _Api([_Response({"query_execution_status": "RowLimit", "query_execution_message": "", "rows": [{"n": "1"}]})])
        with pytest.raises(dd.DoltHubError, match="RowLimit"):
            dd.api_rows("SELECT 1", get=api, sleep=_no_sleep)
        assert len(api.queries) == 1                                    # asking again would truncate again

    def test_a_client_error_is_not_retried(self):
        api = _Api([_Response(status=400)])
        with pytest.raises(dd.DoltHubError, match="400"):
            dd.api_rows("SELECT nonsense", get=api, sleep=_no_sleep)
        assert len(api.queries) == 1

    @pytest.mark.parametrize("body", [{"query_execution_status": "Success"}, {"query_execution_status": "Success", "rows": None}])
    def test_a_success_without_a_list_of_rows_is_asked_again(self, body):
        """The real API answers an empty day with "rows": []; no list at all is a broken answer, not an empty day."""
        api = _Api([_Response(body), _ok([{"n": "1"}])])
        assert dd.api_rows("SELECT 1", get=api, sleep=_no_sleep) == [{"n": "1"}]
        assert len(api.queries) == 2

    def test_a_success_that_never_carries_rows_is_an_error(self):
        api = _Api([_Response({"query_execution_status": "Success"})] * 2)
        with pytest.raises(dd.DoltHubError, match="2 attempts.*no list of rows"):
            dd.api_rows("SELECT 1", get=api, retries=2, sleep=_no_sleep)


class TestHeadCommit:
    def test_returns_the_hash_of_the_branch(self):
        api = _Api([_ok([{"head": "57nc856"}])])
        assert dd.head_commit(get=api, sleep=_no_sleep) == "57nc856"
        assert "DOLT_HASHOF('master')" in api.queries[0]


class TestWeekdays:
    def test_weekends_are_left_out(self):
        days = dd.weekdays("2026-03-06", "2026-03-10")
        assert [d.isoformat() for d in days] == ["2026-03-06", "2026-03-09", "2026-03-10"]


class TestFetchChainDays:
    TODAY = datetime.date(2026, 12, 6)

    def _fetch(self, tmp_path, api, symbols=("AAA",), start="2026-03-02", end="2026-03-03", **kw):
        return dd.fetch_chain_days(list(symbols), start, end, tmp_path, today=self.TODAY, get=api, sleep=_no_sleep, **kw)

    def test_one_request_per_symbol_and_weekday(self, tmp_path):
        api = _Api([_ok([_row("AAA", "2026-03-02")]), _ok([_row("AAA", "2026-03-03")]),
                    _ok([_row("BBB", "2026-03-02")]), _ok([_row("BBB", "2026-03-03")])])
        out = self._fetch(tmp_path, api, symbols=("AAA", "BBB"))
        assert len(api.queries) == 4 and len(out) == 4
        assert "act_symbol = 'AAA'" in api.queries[0] and "date = '2026-03-02'" in api.queries[0]

    def test_values_come_back_typed(self, tmp_path):
        out = self._fetch(tmp_path, _Api([_ok([_row()]), _ok([])]))
        assert out["strike"].iloc[0] == 100.0 and out["vol"].iloc[0] == pytest.approx(0.30)
        assert out["date"].iloc[0] == datetime.date(2026, 3, 2) and out["call_put"].iloc[0] == "Call"

    def test_a_second_run_asks_for_nothing(self, tmp_path):
        self._fetch(tmp_path, _Api([_ok([_row("AAA", "2026-03-02")]), _ok([_row("AAA", "2026-03-03")])]))
        again = _Api([])
        out = self._fetch(tmp_path, again)
        assert again.queries == [] and len(out) == 2

    def test_a_day_is_saved_before_the_next_is_asked_for(self, tmp_path):
        """A failure on day two must not lose day one."""
        api = _Api([_ok([_row("AAA", "2026-03-02")])] + [_Response(status=503)] * 4)
        with pytest.raises(dd.DoltHubError):
            self._fetch(tmp_path, api)
        resumed = _Api([_ok([_row("AAA", "2026-03-03")])])
        out = self._fetch(tmp_path, resumed)
        assert len(resumed.queries) == 1 and "2026-03-03" in resumed.queries[0] and len(out) == 2

    def test_an_old_day_without_rows_is_remembered_as_empty(self, tmp_path):
        self._fetch(tmp_path, _Api([_ok([]), _ok([_row("AAA", "2026-03-03")])]))
        again = _Api([])
        assert len(self._fetch(tmp_path, again)) == 1 and again.queries == []

    def test_a_recent_day_without_rows_is_asked_for_again(self, tmp_path):
        """The source may simply not have published it yet."""
        recent = dict(start="2026-12-03", end="2026-12-03")
        self._fetch(tmp_path, _Api([_ok([])]), **recent)
        again = _Api([_ok([_row("AAA", "2026-12-03")])])
        assert len(self._fetch(tmp_path, again, **recent)) == 1 and len(again.queries) == 1

    def test_a_day_at_the_row_limit_is_refused(self, tmp_path):
        api = _Api([_ok([_row(strike=f"{k}.00") for k in range(dd.ROW_LIMIT)])])
        with pytest.raises(dd.DoltHubError, match="row limit"):
            self._fetch(tmp_path, api, end="2026-03-02")

    def test_rows_of_another_day_or_symbol_are_refused(self, tmp_path):
        with pytest.raises(dd.DoltHubError, match="asked for"):
            self._fetch(tmp_path, _Api([_ok([_row("ZZZ", "2026-03-02")])]), end="2026-03-02")

    def test_nothing_at_all_gives_an_empty_table_with_the_columns(self, tmp_path):
        out = self._fetch(tmp_path, _Api([_ok([]), _ok([])]))
        assert out.empty and list(out.columns) == dd.CHAIN_COLUMNS

    def test_a_contract_listed_twice_is_refused(self, tmp_path):
        with pytest.raises(dd.DoltHubError, match="twice"):
            self._fetch(tmp_path, _Api([_ok([_row(), _row(strike="105.00"), _row()])]), end="2026-03-02")
        assert list(tmp_path.rglob("*.parquet")) == []                  # nothing of a refused answer is kept

    def test_another_strike_or_the_other_side_is_another_contract(self, tmp_path):
        out = self._fetch(tmp_path, _Api([_ok([_row(kind="Call"), _row(kind="Put"), _row(strike="105.00")])]), end="2026-03-02")
        assert len(out) == 3

    def test_the_days_that_should_have_rows_may_be_given_as_timestamps(self, tmp_path):
        day = dict(end="2026-03-02", expect_rows_on=[pd.Timestamp("2026-03-02")])
        self._fetch(tmp_path, _Api([_ok([])]), **day)
        again = _Api([_ok([])])
        self._fetch(tmp_path, again, **day)
        assert len(again.queries) == 1

    def test_an_empty_answer_on_a_day_that_should_have_rows_is_not_remembered(self, tmp_path):
        """A trading day without rows is a hole to count, and to ask for again if the download is resumed."""
        day = dict(end="2026-03-02", expect_rows_on={datetime.date(2026, 3, 2)})
        assert self._fetch(tmp_path, _Api([_ok([])]), **day).empty
        again = _Api([_ok([_row()])])
        assert len(self._fetch(tmp_path, again, **day)) == 1 and len(again.queries) == 1

    def test_an_empty_answer_on_any_other_old_day_is_still_remembered(self, tmp_path):
        self._fetch(tmp_path, _Api([_ok([]), _ok([])]), expect_rows_on={datetime.date(2026, 3, 2)})
        again = _Api([_ok([])])
        self._fetch(tmp_path, again, expect_rows_on={datetime.date(2026, 3, 2)})
        assert len(again.queries) == 1 and "2026-03-02" in again.queries[0]      # only the expected day is asked for again


class _KeyedApi:
    """Answers by what was asked, from any thread: {(symbol, day): reply}. Records every query."""
    def __init__(self, replies, meet=None, delay=0.0):
        self.replies, self.queries, self.meet, self.delay, self._lock = dict(replies), [], meet, delay, threading.Lock()

    def __call__(self, url, params=None, timeout=None):
        query = params["q"]
        with self._lock:
            self.queries.append(query)
        if self.meet is not None:
            self.meet.wait()                                   # returns only when another request is in flight too
        reply = next(r for (symbol, day), r in self.replies.items() if f"'{symbol}'" in query and f"'{day}'" in query)
        if isinstance(reply, Exception):
            raise reply
        if reply.status_code == 200:
            time.sleep(self.delay)                             # a good answer takes this long to arrive
        return reply


class TestSeveralWorkers:
    TODAY = datetime.date(2026, 12, 6)
    DAYS = ("2026-03-02", "2026-03-03", "2026-03-04", "2026-03-05")

    def _replies(self):
        return {(s, d): _ok([_row(s, d, strike=f"{100 + i}.00")]) for s in ("AAA", "BBB") for i, d in enumerate(self.DAYS)}

    def _fetch(self, tmp_path, api, **kw):
        return dd.fetch_chain_days(["AAA", "BBB"], self.DAYS[0], self.DAYS[-1], tmp_path, today=self.TODAY, get=api, sleep=_no_sleep, **kw)

    def test_the_table_is_the_same_as_with_one_worker(self, tmp_path):
        serial = self._fetch(tmp_path / "one", _KeyedApi(self._replies()))
        api = _KeyedApi(self._replies())
        pooled = self._fetch(tmp_path / "four", api, workers=4)
        pd.testing.assert_frame_equal(pooled, serial)                   # same rows in the same order
        assert len(api.queries) == 8 and len(set(api.queries)) == 8     # each symbol-day asked for once

    def test_requests_overlap(self, tmp_path):
        """Each request waits for a second one to be in flight; one worker would never get past the first."""
        api = _KeyedApi(self._replies(), meet=threading.Barrier(2, timeout=5))
        assert len(self._fetch(tmp_path, api, workers=2)) == 8

    def test_one_worker_asks_for_one_day_at_a_time(self, tmp_path):
        api = _KeyedApi(self._replies(), meet=threading.Barrier(2, timeout=0.2))
        with pytest.raises(threading.BrokenBarrierError):
            self._fetch(tmp_path, api)

    def test_a_failed_day_stops_the_download_and_keeps_the_days_that_arrived(self, tmp_path):
        replies = self._replies()
        replies[("AAA", "2026-03-03")] = _Response(status=400)
        with pytest.raises(dd.DoltHubError, match="400"):
            self._fetch(tmp_path, _KeyedApi(replies), workers=3)
        saved = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*.parquet"))
        assert "AAA/2026-03-02.parquet" in saved and "AAA/2026-03-03.parquet" not in saved
        resumed = _KeyedApi(self._replies())
        out = self._fetch(tmp_path, resumed, workers=3)
        assert len(out) == 8 and len(resumed.queries) == 8 - len(saved)   # only what was missing is asked for

    def test_after_a_failed_day_nothing_new_is_sent(self, tmp_path):
        """The first day fails at once while good answers are still on their way: the six days not yet sent stay unsent."""
        replies = self._replies()
        replies[("AAA", "2026-03-02")] = _Response(status=400)
        api = _KeyedApi(replies, delay=0.3)
        with pytest.raises(dd.DoltHubError, match="400"):
            self._fetch(tmp_path, api, workers=2)
        assert len(api.queries) <= 4

    def test_with_one_worker_a_failed_day_is_the_last_one_asked_for(self, tmp_path):
        replies = self._replies()
        replies[("AAA", "2026-03-03")] = _Response(status=400)
        api = _KeyedApi(replies)
        with pytest.raises(dd.DoltHubError, match="400"):
            self._fetch(tmp_path, api)
        assert len(api.queries) == 2

    def test_progress_says_which_days_came_from_the_cache(self, tmp_path):
        first, second = [], []
        self._fetch(tmp_path, _KeyedApi(self._replies()), workers=2, progress=lambda *a: first.append(a[4]))
        self._fetch(tmp_path, _KeyedApi({}), workers=2, progress=lambda *a: second.append(a[4]))
        assert first == [False] * 8 and second == [True] * 8

    def test_progress_is_reported_in_order(self, tmp_path):
        seen = []
        self._fetch(tmp_path, _KeyedApi(self._replies()), workers=4, progress=lambda done, total, s, d, cached: seen.append((done, total, s, str(d))))
        assert seen == [(i + 1, 8, s, d) for i, (s, d) in enumerate((s, d) for s in ("AAA", "BBB") for d in self.DAYS)]


class _TableApi:
    """Answers like the real table: every row of the symbol on the days asked for, cut short at `limit` rows."""
    def __init__(self, rows_by_day, limit=None, stray=None, left_out_of_batches=()):
        self.rows_by_day, self.limit, self.stray, self.queries = rows_by_day, limit, stray, []
        self.left_out_of_batches = set(left_out_of_batches)            # (symbol, day) answered only when asked for alone

    def __call__(self, url, params=None, timeout=None):
        query = params["q"]
        self.queries.append(query)
        symbol = re.search(r"act_symbol = '(\w+)'", query).group(1)
        asked = re.findall(r"'(\d{4}-\d{2}-\d{2})'", query)
        rows = [row for day in asked for row in self.rows_by_day.get((symbol, day), [])
                if len(asked) == 1 or (symbol, day) not in self.left_out_of_batches]
        rows = rows + (self.stray or [])
        if self.limit is not None and len(rows) >= self.limit:
            return _Response({"query_execution_status": "RowLimit", "query_execution_message": "", "rows": rows[:self.limit]})
        return _ok(rows)


class TestSeveralDaysPerRequest:
    TODAY = datetime.date(2026, 12, 6)
    DAYS = ("2026-03-02", "2026-03-03", "2026-03-04", "2026-03-05", "2026-03-06", "2026-03-09")

    def _table(self, empty=()):
        return {(s, d): [_row(s, d, strike=f"{100 + i}.00", kind=k) for k in ("Call", "Put")]
                for s in ("AAA", "BBB") for i, d in enumerate(self.DAYS) if d not in empty}

    def _fetch(self, tmp_path, api, start=None, end=None, **kw):
        return dd.fetch_chain_days(["AAA", "BBB"], start or self.DAYS[0], end or self.DAYS[-1], tmp_path, today=self.TODAY, get=api, sleep=_no_sleep, **kw)

    def test_the_days_of_a_batch_go_out_in_one_request(self, tmp_path):
        api = _TableApi(self._table())
        out = self._fetch(tmp_path, api, batch_days=4)
        assert len(api.queries) == 4                                    # per symbol: four days, then the last two
        assert all(day in api.queries[0] for day in self.DAYS[:4]) and self.DAYS[4] not in api.queries[0]
        assert "act_symbol = 'AAA'" in api.queries[0] and "act_symbol = 'BBB'" in api.queries[2]
        assert len(out) == 24

    def test_the_table_is_the_same_as_day_by_day(self, tmp_path):
        by_day = self._fetch(tmp_path / "one", _TableApi(self._table()))
        batched = self._fetch(tmp_path / "four", _TableApi(self._table()), batch_days=4)
        pooled = self._fetch(tmp_path / "pool", _TableApi(self._table()), batch_days=4, workers=3)
        pd.testing.assert_frame_equal(batched, by_day)
        pd.testing.assert_frame_equal(pooled, by_day)

    def test_every_day_of_a_batch_gets_its_own_file(self, tmp_path):
        """So a later run, batched or not, asks for nothing; a day without rows (a holiday) is remembered too."""
        self._fetch(tmp_path, _TableApi(self._table(empty=("2026-03-04",))), batch_days=4)
        again = _TableApi({})
        out = self._fetch(tmp_path, again)
        assert again.queries == [] and len(out) == 20

    def test_only_the_missing_days_of_a_batch_are_asked_for(self, tmp_path):
        self._fetch(tmp_path, _TableApi(self._table()), start="2026-03-03", end="2026-03-03")
        api = _TableApi(self._table())
        out = self._fetch(tmp_path, api, end="2026-03-05", batch_days=4)
        assert len(api.queries) == 2 and "2026-03-03" not in api.queries[0] and "2026-03-02" in api.queries[0] and "2026-03-04" in api.queries[0]
        assert len(out) == 16

    def test_a_batch_that_is_all_in_the_cache_sends_nothing(self, tmp_path):
        self._fetch(tmp_path, _TableApi(self._table()), end="2026-03-05")
        api = _TableApi(self._table())
        self._fetch(tmp_path, api, batch_days=4)
        assert len(api.queries) == 2 and all("2026-03-02" not in q for q in api.queries)      # only the last two days of each symbol

    def test_a_batch_cut_short_by_the_row_limit_is_asked_for_day_by_day(self, tmp_path):
        """Four days of two rows reach a limit of 8; each day alone does not."""
        api = _TableApi(self._table(), limit=8)
        out = self._fetch(tmp_path, api, end="2026-03-05", batch_days=4)
        assert len(out) == 16 and len(api.queries) == 2 * (1 + 4)
        by_day = self._fetch(tmp_path / "one", _TableApi(self._table()), end="2026-03-05")
        pd.testing.assert_frame_equal(out, by_day)

    def test_a_batch_with_exactly_the_limit_of_rows_is_not_trusted(self, tmp_path, monkeypatch):
        """The server may answer "Success" with the limit's worth of rows; that answer may still be short."""
        monkeypatch.setattr(dd, "ROW_LIMIT", 8)
        api = _TableApi(self._table())
        out = self._fetch(tmp_path, api, end="2026-03-05", batch_days=4)
        assert len(out) == 16 and len(api.queries) == 2 * (1 + 4)

    def test_a_single_day_at_the_limit_is_still_refused(self, tmp_path):
        api = _TableApi(self._table(), limit=2)
        with pytest.raises(dd.DoltHubError, match="RowLimit|row limit"):
            self._fetch(tmp_path, api, end="2026-03-05", batch_days=4)

    def test_rows_of_a_day_outside_the_batch_are_refused(self, tmp_path):
        api = _TableApi(self._table(), stray=[_row("AAA", "2026-04-01")])
        with pytest.raises(dd.DoltHubError, match="asked for"):
            self._fetch(tmp_path, api, batch_days=4)
        assert list(tmp_path.rglob("*.parquet")) == []                  # nothing of a refused answer is kept

    def test_a_recent_day_without_rows_in_a_batch_is_asked_for_again(self, tmp_path):
        recent = dict(start="2026-12-01", end="2026-12-03", batch_days=4)
        table = {("AAA", "2026-12-01"): [_row("AAA", "2026-12-01")], ("BBB", "2026-12-01"): [_row("BBB", "2026-12-01")]}
        self._fetch(tmp_path, _TableApi(table), **recent)
        again = _TableApi(table)
        self._fetch(tmp_path, again, **recent)
        assert all("2026-12-01" not in q for q in again.queries)
        assert [q for q in again.queries if "IN (" in q] and all("2026-12-02" in q and "2026-12-03" in q for q in again.queries if "IN (" in q)

    def test_a_day_a_batch_answer_leaves_out_is_asked_for_by_itself(self, tmp_path):
        """A batch answer without one of its days is not proof that the day is empty."""
        api = _TableApi(self._table(), left_out_of_batches={("AAA", "2026-03-03")})
        out = self._fetch(tmp_path, api, end="2026-03-05", batch_days=4)
        by_day = self._fetch(tmp_path / "one", _TableApi(self._table()), end="2026-03-05")
        pd.testing.assert_frame_equal(out, by_day)
        alone = [q for q in api.queries if "date = '2026-03-03'" in q]
        assert len(alone) == 1 and "'AAA'" in alone[0] and len(api.queries) == 3

    def test_a_day_that_is_empty_in_a_batch_and_alone_is_empty(self, tmp_path):
        api = _TableApi(self._table(empty=("2026-03-03",)))
        out = self._fetch(tmp_path, api, end="2026-03-05", batch_days=4)
        assert len(out) == 12 and len(api.queries) == 2 * (1 + 1)       # per symbol: the batch, then the empty day alone
        again = _TableApi({})
        self._fetch(tmp_path, again, end="2026-03-05")
        assert again.queries == []                                      # and it is remembered as empty

    def test_a_day_left_out_of_a_batch_of_two_is_asked_for_by_itself(self, tmp_path):
        api = _TableApi(self._table(), left_out_of_batches={("AAA", "2026-03-03")})
        out = self._fetch(tmp_path, api, end="2026-03-03", batch_days=2)
        assert len(out) == 8 and len(api.queries) == 3

    @pytest.mark.parametrize("how", [dict(batch_days=4), dict(batch_days=4, workers=2), dict(batch_days=4, limit=6)])
    def test_an_expected_day_that_stays_empty_is_not_remembered_however_it_was_asked_for(self, tmp_path, how):
        """In a list answer, through the pool, or day by day after the row limit: the hole is asked for again next time."""
        how = dict(how)
        limit = how.pop("limit", None)
        expected = {datetime.date(2026, 3, 3)}
        self._fetch(tmp_path, _TableApi(self._table(empty=("2026-03-03",)), limit=limit), end="2026-03-05", expect_rows_on=expected, **how)
        again = _TableApi(self._table())
        out = self._fetch(tmp_path, again, end="2026-03-05", expect_rows_on=expected)
        assert len(again.queries) == 2 and all("2026-03-03" in q for q in again.queries) and len(out) == 16

    def test_a_contract_listed_twice_in_a_batch_is_refused(self, tmp_path):
        api = _TableApi(self._table(), stray=[_row("AAA", "2026-03-02", strike="100.00", kind="Call")])
        with pytest.raises(dd.DoltHubError, match="twice"):
            self._fetch(tmp_path, api, batch_days=4)
        assert list(tmp_path.rglob("*.parquet")) == []

    def test_progress_counts_days_not_requests(self, tmp_path):
        seen = []
        self._fetch(tmp_path, _TableApi(self._table()), batch_days=4, progress=lambda done, total, s, d, cached: seen.append((done, total, s, str(d))))
        assert seen == [(i + 1, 12, s, d) for i, (s, d) in enumerate((s, d) for s in ("AAA", "BBB") for d in self.DAYS)]
