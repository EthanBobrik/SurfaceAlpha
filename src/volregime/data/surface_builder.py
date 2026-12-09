"""
Turn cleaned option rows into fixed-grid surface tensors.

Grid: n_maturity_bins (rows) x n_moneyness_bins (columns). Moneyness bins are evenly
spaced in log-moneyness; maturity bins sit on the configured day buckets.

Channels (fixed order, see CHANNELS):
    0 iv            mean implied vol of the options in the cell
    1 spread_norm   mean (ask - bid) / mid
    2 obs_mask      1 where at least one option was observed, else 0
    3 staleness     days since the last real observation (0 unless the date is gap-filled)
    4 delta         mean delta
    5 vega          mean vega, divided by the spot price when surface.vega_per_spot is set

Empty cells of the value channels (0, 1, 4, 5) are filled within the date only:
linear interpolation between observed cells, and for cells outside their hull the
nearest observed cell ("extrapolation: nearest"). Before V6 those outside cells were
left at 0, i.e. an implied vol of zero in the wings.
"""

import logging
from functools import lru_cache

import numpy as np
import pandas as pd
import yaml
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import QhullError, cKDTree

from volregime.utils.config import get_project_root

logger = logging.getLogger(__name__)

CHANNELS = ("iv", "spread_norm", "obs_mask", "staleness", "delta", "vega")
_VALUE_CHANNELS = (0, 1, 4, 5)


@lru_cache(maxsize=1)
def _default_data_cfg() -> dict:
    """configs/data.yaml, for callers that only pass the surface section."""
    with open(get_project_root() / "configs" / "data.yaml", "r") as f:
        return yaml.safe_load(f)


def _nearest_bin(values: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Index of the nearest center for each value (centers ascending; ties go to the lower bin)."""
    midpoints = (centers[:-1] + centers[1:]) / 2.0
    return np.searchsorted(midpoints, values, side="left")


def _fill_empty_cells(grid: np.ndarray, method: str, extrapolation: str) -> None:
    """Fill the unobserved cells of the value channels of one (C, n_t, n_m) grid, in place."""
    mask = grid[2] > 0
    if method == "none" or not mask.any() or mask.all():
        return
    observed = np.argwhere(mask)       # (n_obs, 2) as [t_idx, m_idx]
    empty = np.argwhere(~mask)
    values = np.stack([grid[c][mask] for c in _VALUE_CHANNELS], axis=1).astype(np.float64)

    filled = np.full((len(empty), len(_VALUE_CHANNELS)), np.nan)
    if method == "linear" and len(observed) >= 4:
        try:
            filled = LinearNDInterpolator(observed, values)(empty)   # NaN outside the hull
        except QhullError:
            pass    # collinear / degenerate points: everything goes to the fallback below

    missing = np.isnan(filled).any(axis=1)
    if missing.any():
        if method == "nearest" or extrapolation == "nearest":
            _, nearest = cKDTree(observed).query(empty[missing])
            filled[missing] = values[nearest]
        else:
            filled[missing] = 0.0

    for j, c in enumerate(_VALUE_CHANNELS):
        grid[c, empty[:, 0], empty[:, 1]] = filled[:, j]


def build_surfaces(rows: pd.DataFrame, data_cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build the surface tensors for every date of ONE symbol in one pass.

    Args:
        rows: cleaned option rows with [date, call_put, iv, bid, ask, delta, vega, moneyness, tau]
              (moneyness = strike / spot, tau in years; both already computed),
              plus [spot] when surface.vega_per_spot is set
        data_cfg: the data.yaml config (uses 'surface' and 'moneyness')

    Returns:
        dates:      (N,) datetime64[D], ascending, one per date that has usable options
        surfaces:   (N, 6, n_maturity_bins, n_moneyness_bins) float32
        n_observed: (N,) number of grid cells with at least one option
    """
    surface_cfg = data_cfg["surface"]
    n_m, n_t = int(surface_cfg["n_moneyness_bins"]), int(surface_cfg["n_maturity_bins"])
    method = surface_cfg.get("interpolation", "linear")
    extrapolation = surface_cfg.get("extrapolation", "nearest")

    # moneyness axis: evenly spaced in log-moneyness; maturity axis: bucket days -> years
    m_edges = np.linspace(np.log(data_cfg["moneyness"]["min"]), np.log(data_cfg["moneyness"]["max"]), n_m + 1)
    m_centers = (m_edges[:-1] + m_edges[1:]) / 2.0
    t_centers = np.asarray(surface_cfg["maturity_buckets"], dtype=np.float64) / 365.0

    moneyness = rows["moneyness"].to_numpy(dtype=np.float64)
    keep = np.isfinite(moneyness) & (moneyness > 0)
    if surface_cfg.get("put_call_mode", "otm_only") == "otm_only":
        # OTM puts (moneyness < 1) and OTM calls (moneyness >= 1): the standard smile
        is_put = (rows["call_put"] == "P").to_numpy(dtype=bool, na_value=False)
        is_call = (rows["call_put"] == "C").to_numpy(dtype=bool, na_value=False)
        keep &= (is_put & (moneyness < 1.0)) | (is_call & (moneyness >= 1.0))
    rows, moneyness = rows[keep], moneyness[keep]

    empty = (np.empty(0, dtype="datetime64[D]"),
             np.zeros((0, len(CHANNELS), n_t, n_m), dtype=np.float32),
             np.zeros(0, dtype=np.int64))
    if len(rows) == 0:
        return empty

    dates, date_idx = np.unique(pd.to_datetime(rows["date"]).to_numpy().astype("datetime64[D]"), return_inverse=True)
    m_idx = _nearest_bin(np.log(moneyness), m_centers)
    t_idx = _nearest_bin(rows["tau"].to_numpy(dtype=np.float64), t_centers)
    cell = (date_idx * n_t + t_idx) * n_m + m_idx
    n_cells = len(dates) * n_t * n_m

    bid, ask = rows["bid"].to_numpy(dtype=np.float64), rows["ask"].to_numpy(dtype=np.float64)
    mid = (ask + bid) / 2.0
    spread_norm = np.divide(ask - bid, mid, out=np.zeros_like(mid), where=mid > 0)

    counts = np.bincount(cell, minlength=n_cells).astype(np.float64)
    safe = np.where(counts > 0, counts, 1.0)
    shape = (len(dates), n_t, n_m)

    vega = rows["vega"].to_numpy(dtype=np.float64)
    if surface_cfg.get("vega_per_spot", False):
        vega = vega / rows["spot"].to_numpy(dtype=np.float64)

    surfaces = np.zeros((len(dates), len(CHANNELS), n_t, n_m), dtype=np.float32)
    for c, values in ((0, rows["iv"].to_numpy(dtype=np.float64)), (1, spread_norm),
                      (4, rows["delta"].to_numpy(dtype=np.float64)), (5, vega)):
        surfaces[:, c] = (np.bincount(cell, weights=values, minlength=n_cells) / safe).reshape(shape)
    surfaces[:, 2] = (counts > 0).reshape(shape)

    n_observed = (counts > 0).reshape(len(dates), -1).sum(axis=1)
    for i in range(len(dates)):
        _fill_empty_cells(surfaces[i], method, extrapolation)
    return dates, surfaces, n_observed


def build_surface(option_rows, surface_config, is_gap_filled=False, gap_days=0):
    """
    Convert a single (date, symbol) batch of option rows into a fixed-grid surface tensor.

    Args:
        option_rows: DataFrame for one (date, symbol) with columns:
            [iv, bid, ask, delta, vega, moneyness, tau, call_put]
        surface_config: the data.yaml surface section
        is_gap_filled: whether this date has no real data (carried forward)
        gap_days: how many days since last real observation

    Returns:
        surface_tensor: numpy array of shape (6, n_maturity_bins, n_moneyness_bins)
    """
    data_cfg = {**_default_data_cfg(), "surface": surface_config}
    rows = option_rows.assign(date=np.datetime64("1970-01-01"))
    _, surfaces, _ = build_surfaces(rows, data_cfg)

    n_m, n_t = int(surface_config["n_moneyness_bins"]), int(surface_config["n_maturity_bins"])
    grid = surfaces[0] if len(surfaces) else np.zeros((len(CHANNELS), n_t, n_m), dtype=np.float32)
    grid[3] = float(gap_days) if is_gap_filled else 0.0
    return grid
