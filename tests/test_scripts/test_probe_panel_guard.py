"""Tests for the date guard in scripts/probe_surface_factors.py::build_panel — no row after the development window reaches a probe."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "probe_surface_factors.py"
DAYS = pd.to_datetime(["2025-04-21", "2025-04-22", "2025-04-23", "2026-01-05"])   # the last two are holdout days


class _Samples:
    """Stands in for the samples on disk: two symbols on each of DAYS."""

    def __init__(self, index_path, processed_dir):
        self.index = pd.DataFrame({"date": np.repeat(DAYS, 2), "symbol": ["AAA", "BBB"] * len(DAYS)})

    def arrays(self, name):
        n = len(self.index)
        return {"anchors": np.zeros((n, 8)), "market_state": np.full((n, 5), 20.0),
                "targets": np.arange(3 * n, dtype=float).reshape(n, 3)}[name]


@pytest.fixture()
def probe(monkeypatch):
    spec = importlib.util.spec_from_file_location("probe_surface_factors", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "SurfaceAlphaDataset", _Samples)
    return module


CONFIG = {"paths": {"processed_dir": "unused"}}


def test_the_development_window_ends_with_the_last_development_fold(probe):
    assert probe.DEVELOPMENT_END == pd.Timestamp("2025-04-22")


def test_rows_after_the_development_window_do_not_reach_a_probe(probe):
    panel = probe.build_panel(CONFIG)
    assert panel["date"].max() == pd.Timestamp("2025-04-22")
    assert len(panel) == 4                                      # two days, two symbols


def test_kept_rows_keep_their_own_values(probe):
    panel = probe.build_panel(CONFIG)
    np.testing.assert_array_equal(panel["target_rv"], [0.0, 3.0, 6.0, 9.0])     # the first four samples' targets


def test_an_earlier_end_can_be_asked_for(probe):
    assert probe.build_panel(CONFIG, end=pd.Timestamp("2025-04-21"))["date"].nunique() == 1


def test_later_rows_come_only_when_asked_for_by_name(probe):
    """The holdout scripts pass end=None; nothing gets later rows by default."""
    assert probe.build_panel(CONFIG, end=None)["date"].max() == pd.Timestamp("2026-01-05")
