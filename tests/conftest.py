"""Shared pytest fixtures for the SurfaceAlpha test suite."""

import json

import numpy as np
import pandas as pd
import pytest
import torch


# random seed

@pytest.fixture(scope="session")
def rng() -> np.random.Generator:
    """Seeded RNG — use in tests that need reproducible arrays."""
    return np.random.default_rng(42)


# Time-series arrays 

@pytest.fixture(scope="session")
def n() -> int:
    """Default sample size for metric tests (one year of daily obs)."""
    return 252


@pytest.fixture(scope="session")
def log_rv_true(rng, n) -> np.ndarray:
    """Synthetic log(RV) ground truth: centred around log(0.15) ≈ -1.9."""
    return rng.normal(loc=-1.9, scale=0.4, size=n)


@pytest.fixture(scope="session")
def log_rv_pred_good(log_rv_true, rng) -> np.ndarray:
    """Good forecast: truth + small Gaussian noise."""
    return log_rv_true + rng.normal(0.0, 0.05, size=len(log_rv_true))


@pytest.fixture(scope="session")
def log_rv_pred_bad(rng, n) -> np.ndarray:
    """Bad forecast: pure noise unrelated to truth."""
    return rng.normal(loc=-1.9, scale=0.8, size=n)


@pytest.fixture(scope="session")
def daily_returns(rng, n) -> np.ndarray:
    """Synthetic daily log-returns with mild positive drift."""
    return rng.normal(loc=0.0004, scale=0.012, size=n)


@pytest.fixture(scope="session")
def equity_curve(daily_returns) -> np.ndarray:
    """Cumulative product equity starting at 1.0."""
    return np.cumprod(1 + daily_returns)


@pytest.fixture(scope="session")
def weights(rng, n) -> np.ndarray:
    """Synthetic position weights in [0, 1.5]."""
    return np.clip(rng.normal(0.8, 0.3, size=n), 0.0, 1.5)


# Classification arrays 

@pytest.fixture(scope="session")
def tail_true(rng, n) -> np.ndarray:
    """Binary tail-risk labels (~15% positive rate)."""
    return rng.binomial(1, 0.15, size=n).astype(np.float64)


@pytest.fixture(scope="session")
def tail_prob_good(tail_true, rng) -> np.ndarray:
    """Calibrated tail probabilities — noisy version of the true labels."""
    base = tail_true * 0.6 + 0.07
    noise = rng.normal(0.0, 0.05, size=len(tail_true))
    return np.clip(base + noise, 0.0, 1.0)


@pytest.fixture(scope="session")
def regime_true(rng, n) -> np.ndarray:
    """Synthetic regime labels in {0,..,5} with realistic frequencies."""
    probs = [0.30, 0.15, 0.15, 0.10, 0.20, 0.10]
    return rng.choice(6, size=n, p=probs)


@pytest.fixture(scope="session")
def regime_probs(regime_true, rng) -> np.ndarray:
    """Softmax-like regime probabilities — concentrated near the true regime."""
    n = len(regime_true)
    logits = rng.normal(-1.0, 0.3, size=(n, 6))
    # Boost the true class
    for i, k in enumerate(regime_true):
        logits[i, k] += 2.0
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


# A small V6 run on disk: synthetic samples, saved ensemble members, fold summaries
# (used by the explain and figure tests)

TINY_MODEL = {
    "surface_encoder": {"num_input_channels": 6, "patch_size_h": 3, "patch_size_w": 4, "embed_dim": 16,
                        "num_heads": 2, "num_layers": 1, "mlp_ratio": 2.0, "dropout": 0.0},
    "returns_encoder": {"backbone": "gru", "input_dim": 6, "hidden_dim": 8, "num_layers": 1, "dropout": 0.0},
    "context_encoder": {"vol_history_dim": 11, "macro_dim": 5, "vol_hidden_dim": 8, "macro_hidden_dim": 8,
                        "output_dim": 8, "dropout": 0.0},
    "fusion": {"method": "concat_mlp", "hidden_dim": 16, "dropout": 0.0},
    "output_heads": {"tail_head": {"hidden_dim": 8, "num_layers": 1}},
    # experts start at zero by default: an untrained member would then have nothing to explain
    "regime_moe": {"num_experts": 6, "expert_hidden_dim": 8, "expert_num_layers": 1, "zero_init": False},
}
TINY_DATA = {"market_state": {"vix": True, "spy_return": True, "risk_free_rate": False,
                              "spy_pct_from_ma200": True, "spy_adx14": True, "spy_atr_ratio": True}}
SYMBOLS = ("AAA", "BBB")
N_DAYS = 120


def _write_samples(processed):
    (processed / "arrays").mkdir(parents=True)
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2020-01-01", periods=N_DAYS).strftime("%Y-%m-%d")
    frames = []
    for symbol in SYMBOLS:
        anchors = rng.normal(size=(N_DAYS, 8)).astype(np.float32)
        anchors[:, :3] = anchors[:, :3] * 0.3 - 3.0
        anchors[:, 4] = anchors[:, 4] * 0.3 - 2.9
        anchors[rng.random(N_DAYS) < 0.05, 4] = np.nan                 # some days without implied vol
        log_rv = 0.3 * anchors[:, 1] + 0.6 * np.nan_to_num(anchors[:, 4], nan=-2.9) - 0.3 + rng.normal(0, 0.2, N_DAYS)
        targets = np.stack([log_rv, rng.random(N_DAYS) < 0.1, rng.integers(0, 6, N_DAYS)], axis=1).astype(np.float32)
        vol_history = rng.normal(size=(N_DAYS, 11)).astype(np.float32)
        vol_history[rng.random(N_DAYS) < 0.05, 2] = np.nan             # a missing context value now and then
        np.savez(processed / "arrays" / f"{symbol}.npz",
                 surface=np.abs(rng.normal(0.3, 0.05, size=(N_DAYS, 6, 12, 20))).astype(np.float32),
                 returns=rng.normal(0, 0.01, size=(N_DAYS, 60, 6)).astype(np.float32),
                 vol_history=vol_history,
                 market_state=np.abs(rng.normal(1, 0.2, size=(N_DAYS, 5))).astype(np.float32),
                 anchors=anchors, targets=targets)
        frames.append(pd.DataFrame({"date": days, "symbol": symbol, "row": np.arange(N_DAYS)}))
    pd.concat(frames).sort_values(["date", "symbol"]).to_parquet(processed / "sample_index.parquet", index=False)
    return list(days)


def _save_member(path, cfg, train, seed):
    from volregime.models.full_model import SurfaceAlphaModel
    torch.manual_seed(seed)
    member = SurfaceAlphaModel(cfg)
    with torch.no_grad():                                              # give every member its own gate table
        member.regime_gate.logits.add_(torch.randn(6, 6))
    member.input_scaler.fit(*[train.arrays(name) for name in ("surface", "returns", "vol_history", "market_state")])
    member.anchor.fit(train.arrays("anchors"), train.arrays("targets")[:, 0])
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": member.state_dict(), "epoch": 0, "val_loss": 0.0}, path)


@pytest.fixture(scope="session")
def tiny_run(tmp_path_factory):
    """
    Two folds of a two-member 'trained' run. The last five dates lie after every fold's
    test window: they stand in for a holdout that the explain code must never read.
    """
    from volregime.data.dataset import SurfaceAlphaDataset

    root = tmp_path_factory.mktemp("explain_run")
    days = _write_samples(root / "processed")
    dataset = SurfaceAlphaDataset(root / "processed" / "sample_index.parquet", root / "processed")
    cfg = {"model": TINY_MODEL, "data": TINY_DATA}
    run = root / "run"
    windows = {}
    for fold, train_end in ((0, 59), (1, 79)):
        window = {"fold_idx": fold, "train_start": days[0], "train_end": days[train_end],
                  "val_start": days[train_end + 5], "val_end": days[train_end + 12],
                  "test_start": days[train_end + 16], "test_end": days[train_end + 35]}
        windows[fold] = window
        train = dataset.get_subset(window["train_start"], window["train_end"])
        folder = run / "outputs" / "checkpoints" / f"fold_{fold}"
        _save_member(folder / "best.pt", cfg, train, seed=10 * fold)
        _save_member(folder / "best_seed7.pt", cfg, train, seed=10 * fold + 1)
        (run / "outputs" / f"fold_{fold}_summary.json").write_text(
            json.dumps({**window, "members": [{"seed": 10 * fold}, {"seed": 10 * fold + 1}]}))
    return {"run": run, "dataset": dataset, "cfg": cfg, "windows": windows, "days": days}
