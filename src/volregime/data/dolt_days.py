"""
Option chains from the public DoltHub SQL API, one symbol and a few named days at a time.

A range query on the option_chain table runs into the server's deadline, so the
table is read with equality queries: one symbol and one day, or one symbol and a
short list of days (a request takes seconds whatever it returns, and an answer
holds at most 1,000 rows). A long download is then hundreds of requests, and
three things must hold for it to be trusted:

    a passing failure (timeout, 5xx, a busy page instead of JSON) is retried
    a truncated or mismatched answer is never a silently short table: a list of
    days that reaches the row limit is asked for again day by day, and a single
    day that reaches it is an error; so is a contract listed twice, and a
    "Success" that carries no list of rows is asked for again
    a day is believed to be empty only when it was asked for by itself: a day
    that a list answer leaves out is asked for again alone
    each day is saved to its own file as soon as it arrives, so a failed run
    resumes where it stopped and a second run asks for nothing. An empty day is
    saved only if it is old and the caller did not expect rows on it

What this cannot see is a day that comes back with some of its rows missing below
the row limit; the caller counts rows per day for that.

Only ticker symbols and dates are sent.
"""

from __future__ import annotations

import datetime
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

API = "https://www.dolthub.com/api/v1alpha1"
REPO = "post-no-preference/options"
BRANCH = "master"
CHAIN_COLUMNS = ["date", "act_symbol", "expiration", "strike", "call_put", "bid", "ask", "vol", "delta", "gamma", "theta", "vega", "rho"]
ROW_LIMIT = 1000                 # the API returns at most this many rows; a day that reaches it may be cut short
RECENT_DAYS = 7                  # an empty answer this close to today may only mean "not published yet"
_RETRY_STATUS = {429, 500, 502, 503, 504}
_NUMERIC = ["strike", "bid", "ask", "vol", "delta", "gamma", "theta", "vega", "rho"]
_CONTRACT = ["date", "act_symbol", "expiration", "strike", "call_put"]     # one row per contract and day


class DoltHubError(RuntimeError):
    """The API did not give a complete, successful answer."""


class RowLimitError(DoltHubError):
    """The answer reached the row limit, so rows may be missing."""


def api_rows(sql: str, repo: str = REPO, branch: str = BRANCH, get=requests.get, retries: int = 4,
             pause: float = 2.0, sleep=time.sleep, timeout: float = 60.0) -> list[dict]:
    """
    Run one SQL query and return its rows.

    Passing failures are retried up to `retries` attempts, waiting pause, 2*pause, ...
    between them. A truncated answer ("RowLimit") or a client error is raised at once:
    asking again would give the same answer.
    """
    url = f"{API}/{repo}/{branch}"
    last = "no attempt was made"
    for attempt in range(retries):
        if attempt:
            sleep(pause * 2 ** (attempt - 1))
        try:
            response = get(url, params={"q": sql}, timeout=timeout)
        except requests.RequestException as error:
            last = f"{type(error).__name__}: {error}"
            continue
        if response.status_code in _RETRY_STATUS:
            last = f"HTTP {response.status_code}"
            continue
        if response.status_code >= 400:
            raise DoltHubError(f"HTTP {response.status_code} for: {sql}")
        try:
            body = response.json()
        except ValueError:
            last = "the answer was not JSON"
            continue
        status = body.get("query_execution_status")
        if status == "Success":
            if isinstance(body.get("rows"), list):       # an empty day is "rows": []; no list is a broken answer
                return body["rows"]
            last = "Success with no list of rows"
            continue
        if status == "RowLimit":
            raise RowLimitError(f"RowLimit: the answer was cut short for: {sql}")
        last = f"{status}: {body.get('query_execution_message', '')}"
    raise DoltHubError(f"No answer after {retries} attempts ({last}) for: {sql}")


def head_commit(repo: str = REPO, branch: str = BRANCH, **request) -> str:
    """The commit the branch points at, so a download can be tied to one state of the database."""
    return str(api_rows(f"SELECT DOLT_HASHOF('{branch}') AS head", repo=repo, branch=branch, **request)[0]["head"])


def weekdays(start, end) -> list[datetime.date]:
    """Monday to Friday between two dates, both included. Holidays stay in: they answer with no rows."""
    return [d.date() for d in pd.date_range(start=start, end=end, freq="D") if d.weekday() < 5]


def typed(rows: pd.DataFrame) -> pd.DataFrame:
    """API rows (all strings) with dates as dates and prices and Greeks as numbers, in CHAIN_COLUMNS order."""
    out = pd.DataFrame(rows, columns=CHAIN_COLUMNS).copy()
    out["date"] = pd.to_datetime(out["date"]).dt.date
    out["expiration"] = pd.to_datetime(out["expiration"]).dt.date
    for column in _NUMERIC:
        out[column] = pd.to_numeric(out[column], errors="coerce")
    out["act_symbol"] = out["act_symbol"].astype(str).str.strip()
    out["call_put"] = out["call_put"].astype(str).str.strip()
    return out


def _day_file(cache_dir: Path, symbol: str, day: datetime.date) -> Path:
    return Path(cache_dir) / symbol / f"{day.isoformat()}.parquet"


def _save(table: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    table.to_parquet(partial, index=False)
    partial.replace(path)                         # only a complete file gets the final name


def _ask(symbol: str, days: list[datetime.date], cache_dir: Path, today: datetime.date, request: dict,
         expect_rows_on: frozenset = frozenset()) -> dict:
    """Ask for the given days of one symbol in one request, check the answer, save each day. Returns {day: rows}."""
    listed = ", ".join(f"'{day.isoformat()}'" for day in days)
    where = f"date = {listed}" if len(days) == 1 else f"date IN ({listed})"
    try:
        rows = api_rows(f"SELECT {', '.join(CHAIN_COLUMNS)} FROM option_chain WHERE act_symbol = '{symbol}' AND {where}", **request)
        if len(rows) >= ROW_LIMIT:
            raise RowLimitError(f"{symbol} {days[0]}: {len(rows)} rows reaches the row limit of {ROW_LIMIT}; the day may be cut short.")
    except RowLimitError:
        if len(days) == 1:
            raise
        answers = {}
        for day in days:                              # too many rows for one answer: one day at a time
            answers.update(_ask(symbol, [day], cache_dir, today, request, expect_rows_on))
        return answers
    table = typed(pd.DataFrame(rows))
    if len(table) and not ((table["act_symbol"] == symbol) & table["date"].isin(days)).all():
        raise DoltHubError(f"{symbol} {days[0]} to {days[-1]}: the answer holds rows that were not asked for.")
    if table.duplicated(_CONTRACT).any():
        raise DoltHubError(f"{symbol} {days[0]} to {days[-1]}: the answer lists a contract twice.")
    answers = {}
    for day in days:
        answers[day] = table[table["date"] == day].reset_index(drop=True)
        if answers[day].empty and len(days) > 1:      # left out of a list answer: only its own answer says it is empty
            answers.update(_ask(symbol, [day], cache_dir, today, request, expect_rows_on))
        elif len(answers[day]) or ((today - day).days > RECENT_DAYS and day not in expect_rows_on):
            _save(answers[day], _day_file(cache_dir, symbol, day))
    return answers


def _some_days(symbol: str, days: list[datetime.date], cache_dir: Path, today: datetime.date, request: dict,
               expect_rows_on: frozenset = frozenset()) -> list[tuple]:
    """The given days of one symbol: from their files where they exist, the rest in one request. Returns [(day, rows, was_cached)]."""
    missing = [day for day in days if not _day_file(cache_dir, symbol, day).exists()]
    asked = _ask(symbol, missing, cache_dir, today, request, expect_rows_on) if missing else {}
    return [(day, asked[day], False) if day in asked else (day, pd.read_parquet(_day_file(cache_dir, symbol, day)), True) for day in days]


def fetch_chain_days(symbols: list[str], start, end, cache_dir: Path, today: datetime.date | None = None,
                     progress=None, workers: int = 1, batch_days: int = 1, expect_rows_on=(), **request) -> pd.DataFrame:
    """
    The option chain of every symbol on every weekday from `start` to `end`.

    Args:
        cache_dir: one parquet per (symbol, day) is kept here; a day found there is not asked for
        today: an empty answer is remembered only for days more than RECENT_DAYS before it
        progress: called with (done, total, symbol, day, was_cached) after each day, in order
        workers: requests in flight at once
        batch_days: weekdays of one symbol asked for in one request. The table is the same for
            any `workers` and `batch_days`; with more than one worker, a failure stops the
            download once the requests already sent have come back
        expect_rows_on: days (trading days, say) on which an empty answer is a hole, not a fact: it is
            returned as empty but never saved, so a later run asks for it again
        request: passed to api_rows (get, sleep, retries, pause, timeout)

    Returns:
        typed rows in CHAIN_COLUMNS order
    """
    today = today or datetime.date.today()
    days = weekdays(start, end)
    expected = frozenset(pd.Timestamp(day).date() for day in expect_rows_on)
    jobs = [(symbol, days[i:i + batch_days]) for symbol in symbols for i in range(0, len(days), batch_days)]
    tables, total = [], len(symbols) * len(days)

    def collect(symbol: str, answers: list[tuple]) -> None:
        for day, table, cached in answers:
            if len(table):
                tables.append(table)
            collect.done += 1
            if progress:
                progress(collect.done, total, symbol, day, cached)
    collect.done = 0

    if workers <= 1:
        for symbol, some in jobs:
            collect(symbol, _some_days(symbol, some, cache_dir, today, request, expected))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_some_days, symbol, some, cache_dir, today, request, expected) for symbol, some in jobs]
            try:
                for (symbol, _), future in zip(jobs, futures):
                    collect(symbol, future.result())
            finally:
                for future in futures:
                    future.cancel()                # after a failure: nothing new is sent; requests in flight finish and save
    if not tables:
        return pd.DataFrame(columns=CHAIN_COLUMNS)
    return pd.concat(tables, ignore_index=True)[CHAIN_COLUMNS]
