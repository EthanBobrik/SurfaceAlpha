"""Tests for utils/ledger.py — the record of every variant tried."""

import json

import pytest

from volregime.utils import ledger


def test_first_entry_creates_the_file_and_its_folder(tmp_path):
    path = tmp_path / "v7" / "ledger.json"
    ledger.record(path, {"name": "har_iv_earn+static", "what": "earnings flags at 5 days", "hypothesis": "H1"})
    assert [e["name"] for e in ledger.read(path)] == ["har_iv_earn+static"]


def test_entries_are_kept_in_the_order_they_were_made(tmp_path):
    path = tmp_path / "ledger.json"
    for name in ("first", "second", "third"):
        ledger.record(path, {"name": name, "what": "x"})
    assert [e["name"] for e in ledger.read(path)] == ["first", "second", "third"]


def test_every_entry_is_dated_and_keeps_its_fields(tmp_path):
    path = tmp_path / "ledger.json"
    made = ledger.record(path, {"name": "a", "what": "x", "numbers": {"gain": 0.01}}, now="2026-12-06T12:00:00")
    assert made["at"] == "2026-12-06T12:00:00"
    assert ledger.read(path)[0] == {"at": "2026-12-06T12:00:00", "name": "a", "what": "x", "numbers": {"gain": 0.01}}


def test_the_time_is_filled_in_when_not_given(tmp_path):
    path = tmp_path / "ledger.json"
    assert ledger.record(path, {"name": "a", "what": "x"})["at"][:2] == "20"


@pytest.mark.parametrize("entry", [{"what": "no name"}, {"name": "no description"}, {"name": "", "what": "x"}])
def test_an_entry_must_say_what_was_tried(tmp_path, entry):
    with pytest.raises(ValueError, match="name.*what"):
        ledger.record(tmp_path / "ledger.json", entry)


def test_a_file_that_cannot_be_read_is_never_overwritten(tmp_path):
    path = tmp_path / "ledger.json"
    path.write_text("{not json")
    with pytest.raises(ValueError, match="ledger"):
        ledger.record(path, {"name": "a", "what": "x"})
    assert path.read_text() == "{not json"


def test_a_missing_ledger_reads_as_empty(tmp_path):
    assert ledger.read(tmp_path / "none.json") == []


def test_the_file_is_plain_json(tmp_path):
    path = tmp_path / "ledger.json"
    ledger.record(path, {"name": "a", "what": "x"})
    assert isinstance(json.loads(path.read_text()), list)


def test_a_write_that_fails_halfway_leaves_the_old_ledger_whole(tmp_path, monkeypatch):
    path = tmp_path / "ledger.json"
    ledger.record(path, {"name": "kept", "what": "x"})

    def dies(self, text, *args, **kwargs):
        self.open("w").close()  # the file is emptied, then the disk fills up
        raise OSError("disk full")

    monkeypatch.setattr(ledger.Path, "write_text", dies)
    with pytest.raises(OSError):
        ledger.record(path, {"name": "lost", "what": "x"})
    assert [e["name"] for e in ledger.read(path)] == ["kept"]
