"""Tests for scripts/v7_verdicts.py — the family of six from the saved reports, and the two gates."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "v7_verdicts.py"


@pytest.fixture(scope="module")
def verdicts():
    spec = importlib.util.spec_from_file_location("v7_verdicts", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _primary(verdict, p=0.5, gain=0.0):
    return {"gain": gain, "se": 0.001, "p": p, "floor": 0.008, "ex_covid": gain, "first_half": gain, "second_half": gain, "verdict": verdict}


def _tested(h2="NO GAIN", h4="NO GAIN"):
    return {"H1": _primary("INCONCLUSIVE", 0.012, 0.0125), "H2": _primary(h2), "H3": _primary("NO GAIN"), "H4": _primary(h4)}


class TestFamily:
    def test_closed_gates_leave_h5_and_h6_untested(self, verdicts):
        family, gates = verdicts.family(_tested())
        assert list(family) == ["H1", "H2", "H3", "H4", "H5", "H6"]
        assert family["H5"] is None and family["H6"] is None
        assert "H2" in gates["H5"] and "H4" in gates["H6"]

    def test_h5_must_have_a_result_when_h2_is_not_no_gain(self, verdicts):
        with pytest.raises(ValueError, match="H5"):
            verdicts.family(_tested(h2="INCONCLUSIVE"))

    def test_h6_must_have_a_result_when_h4_is_kept(self, verdicts):
        with pytest.raises(ValueError, match="H6"):
            verdicts.family(_tested(h4="KEPT"))

    def test_an_inconclusive_h4_keeps_h6_closed(self, verdicts):
        family, _ = verdicts.family(_tested(h4="INCONCLUSIVE"))
        assert family["H6"] is None

    def test_results_given_for_open_gates_are_used(self, verdicts):
        tested = {**_tested(h2="KEPT", h4="KEPT"), "H5": _primary("NO GAIN"), "H6": _primary("NO GAIN")}
        family, gates = verdicts.family(tested)
        assert family["H5"] == tested["H5"] and family["H6"] == tested["H6"] and gates == {}

    def test_a_missing_tested_hypothesis_is_an_error(self, verdicts):
        tested = _tested()
        del tested["H3"]
        with pytest.raises(ValueError, match="H3"):
            verdicts.family(tested)
