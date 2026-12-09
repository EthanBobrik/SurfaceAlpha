"""Tests for scripts/check_v7_report.py — a number is found only as a whole number."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_v7_report.py"


@pytest.fixture(scope="module")
def check():
    spec = importlib.util.spec_from_file_location("check_v7_report", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("text, report", [("0.012", "p = 0.0120"), ("0.02", "| 0.020 |"), ("103", "1,103 tests"),
                                          ("0.85", "−0.85"), ("12", "0.12"), ("2.8", "2.85")])
def test_a_number_is_not_found_inside_a_longer_one(check, text, report):
    assert not check.found(text, report)


@pytest.mark.parametrize("text, report", [("0.012", "p = 0.012."), ("−2.85", "| −2.85 |"), ("(2.8% missing)", "x (2.8% missing)"),
                                          ("| G1 | 3/3 | CONFIRMED |", "| G1 | 3/3 | CONFIRMED |")])
def test_a_whole_number_is_found(check, text, report):
    assert check.found(text, report)


ROWS = "| H2 | shape | NO GAIN |\n| H2 | shape vs IV | 23,601 | NO GAIN |\n| H3 | flags | 23,601 | NO GAIN |"


@pytest.mark.parametrize("fact, ok", [(("rows", "23,601", "| H2 |"), True), (("rows", "23,610", "| H2 |"), False),
                                      (("verdict", "NO GAIN", "| H2 |", True), True), (("verdict", "KEPT", "| H2 |", True), False),
                                      (("no such row", "23,601", "| H4 |"), False)])
def test_a_fact_tied_to_a_row_is_looked_for_in_that_row_only(check, fact, ok):
    assert check.holds(fact, ROWS) is ok


def test_a_verdict_must_be_in_every_row_of_its_label(check):
    assert not check.holds(("verdict", "NO GAIN", "| H2 |", True), ROWS.replace("| H2 | shape | NO GAIN |", "| H2 | shape | KEPT |"))
