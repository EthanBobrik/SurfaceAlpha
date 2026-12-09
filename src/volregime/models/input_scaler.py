"""
InputScaler — standardises the raw model inputs with training-fold statistics.

Why it lives inside the model:
    - the statistics are buffers, so they are saved in the checkpoint and a trained
      model always scales its inputs exactly as it was trained;
    - they are fitted on the training fold only, so nothing from validation or test
      data leaks into the features;
    - the dataset and the baselines keep working with raw, interpretable values.

What it does once fitted, feature by feature (surface channel, returns feature,
vol-history feature, market-state feature):
    - z-score with the training mean and standard deviation;
    - implied vol (surface channel 0) and VIX (market-state feature 0) are taken in
      logs first, provided every training value is positive;
    - 0/1 features (observation mask, jump flag) and constant features are left untouched;
    - standardised values are clipped to +/- `clip` (default 6). A value that far from the
      training distribution is one the network has never seen anything like: the 3-month
      T-bill rate was ~0 in every training year before 2022 and 5% in 2023, i.e. +14 sigma;
    - missing values become 0, i.e. the training mean.

Before fit() it passes everything through unchanged.

Up to V5 the only normalisation was a LayerNorm across the raw context features of
each sample. That removes the level of whichever feature is largest: VIX = 12 and
VIX = 80 came out nearly identical.
"""

import numpy as np
import torch
import torch.nn as nn

# features taken in logs before z-scoring (positions in the raw inputs, see
# data/surface_builder.py::CHANNELS and data/feature_eng.py::build_market_state_vector)
SURFACE_LOG_CHANNELS = (0,)        # iv
MARKET_LOG_FEATURES = (0,)         # vix
_EPS = 1e-4


def _stats(values: np.ndarray, feature_axis: int, log: tuple[int, ...] = ()):
    """
    Mean, std and log flag of every feature along `feature_axis` (NaN ignored).

    A feature keeps mean 0 / std 1 (i.e. is passed through) when it is constant or 0/1.
    The log is used only for features listed in `log` whose values are all positive.
    """
    n = values.shape[feature_axis]
    mean, std, use_log = np.zeros(n), np.ones(n), np.zeros(n, dtype=bool)
    for i in range(n):
        x = np.take(values, i, axis=feature_axis).astype(np.float64).ravel()
        x = x[np.isfinite(x)]
        if x.size == 0 or np.isin(x, (0.0, 1.0)).all():
            continue
        if i in log and x.min() > 0:
            use_log[i] = True
            x = np.log(np.maximum(x, _EPS))
        if x.std() > 1e-8:
            mean[i], std[i] = x.mean(), x.std()
    return (torch.tensor(mean, dtype=torch.float32), torch.tensor(std, dtype=torch.float32),
            torch.tensor(use_log))


class InputScaler(nn.Module):
    def __init__(self, surface_channels: int = 6, returns_dim: int = 6, vol_history_dim: int = 11, macro_dim: int = 6,
                 clip: float | None = 6.0):
        super().__init__()
        self.clip = clip
        self.register_buffer("fitted", torch.tensor(False))
        for name, n in (("surface", surface_channels), ("returns", returns_dim),
                        ("vol_history", vol_history_dim), ("market_state", macro_dim)):
            self.register_buffer(f"{name}_mean", torch.zeros(n))
            self.register_buffer(f"{name}_std", torch.ones(n))
            self.register_buffer(f"{name}_log", torch.zeros(n, dtype=torch.bool))

    @torch.no_grad()
    def fit(self, surface: np.ndarray, returns: np.ndarray, vol_history: np.ndarray, market_state: np.ndarray) -> None:
        """
        Compute the statistics from TRAINING-fold arrays (raw values):
            surface (N, C, H, W), returns (N, L, F), vol_history (N, V), market_state (N, M)
        """
        fitted = {
            "surface": _stats(surface, feature_axis=1, log=SURFACE_LOG_CHANNELS),
            "returns": _stats(returns, feature_axis=2),
            "vol_history": _stats(vol_history, feature_axis=1),
            "market_state": _stats(market_state, feature_axis=1, log=MARKET_LOG_FEATURES),
        }
        for name, (mean, std, use_log) in fitted.items():
            getattr(self, f"{name}_mean").copy_(mean)
            getattr(self, f"{name}_std").copy_(std)
            getattr(self, f"{name}_log").copy_(use_log)
        self.fitted.fill_(True)

    def _scale(self, x: torch.Tensor, name: str, shape: tuple[int, ...]) -> torch.Tensor:
        mean, std, use_log = (getattr(self, f"{name}_{part}").view(shape) for part in ("mean", "std", "log"))
        x = torch.where(use_log, torch.log(x.clamp_min(_EPS)), x)
        z = (x - mean) / std
        if self.clip is not None:
            # 0/1 and constant features have mean 0 / std 1 and stay inside the bound anyway
            z = z.clamp(-self.clip, self.clip)
        return torch.nan_to_num(z, nan=0.0)

    def neutral(self, name: str) -> torch.Tensor:
        """
        Raw values of one input's features that scale to 0, i.e. what a missing value stands for.

        name: 'surface' | 'returns' | 'vol_history' | 'market_state'. The training mean, or
        exp(mean of the logs) for a feature scaled in logs. Code that must fill holes before
        the model sees them (explain/pipeline.py) uses these so the fill means what the model means.
        """
        mean, use_log = getattr(self, f"{name}_mean"), getattr(self, f"{name}_log")
        return torch.where(use_log, torch.exp(mean), mean)

    def scale_surface(self, surface: torch.Tensor) -> torch.Tensor:
        """The surface as the encoder sees it (for code that calls the surface encoder directly)."""
        return self._scale(surface, "surface", (1, -1, 1, 1)) if bool(self.fitted) else surface

    def forward(self, surface, returns, vol_history, market_state):
        if not bool(self.fitted):
            return surface, returns, vol_history, market_state
        return (
            self._scale(surface, "surface", (1, -1, 1, 1)),
            self._scale(returns, "returns", (1, 1, -1)),
            self._scale(vol_history, "vol_history", (1, -1)),
            self._scale(market_state, "market_state", (1, -1)),
        )
