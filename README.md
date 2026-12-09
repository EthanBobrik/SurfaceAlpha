# SurfaceAlpha

SurfaceAlpha is a research-grade quantitative finance project that models equity option markets by treating implied volatility (IV) surfaces as structured images. It fuses a Vision Transformer over the IV surface with a temporal returns encoder and a macro context encoder, then routes predictions through a regime-conditional Mixture of Experts to produce three simultaneous outputs: a forward realized-volatility forecast, a tail-risk probability, and a market-regime classification. These outputs drive a live portfolio overlay with per-regime position sizing, vol targeting, and short overlays.

---

## Where the project stands

The description above is the original design. Two audits later, the results are these (full reports in `reports/`):

| Version | What it did | Result |
|---|---|---|
| V6 (`reports/V6_Research_Report.md`) | Rebuilt the data, made the forecast "linear anchor + network correction", added significance tests and a one-time holdout | The forecast beats HAR-RV in development (27 of 28 folds) and on the holdout. The credit belongs to the 30-day implied volatility; the network's correction is not distinguishable from zero. |
| V7 (`reports/V7_Research_Report.md`) | Six hypotheses written down before they were run: a 5-day horizon, the surface's shape, a 7-day implied vol, option flow; then a second unseen window in 2026 | None of the six was kept. At 5 days a 7-day implied vol improves the forecast and already contains the earnings calendar. On 2026 data frozen in advance, the 30-day implied vol beats HAR again (CONFIRMED); the level constant is only CONSISTENT. |
| V8 (moved to the `straddle-trading` repository) | OptionMetrics through WRDS, about 1,000 names, 1996-2025 | Implied vol beats HAR on blind 1996-2007 data (CONFIRMED, 38 of 38 folds). A LightGBM ranker picks better straddles (CONFIRMED twice) but no book clears trading costs. That work, its code, data rules and report now live in the sibling repository `straddle-trading`. |

V7's rules are in `runs/v7/preregistration.json` and every variant tried is in `runs/v7/ledger.json`. Its steps are the `*-liquid-v7` targets of the Makefile (`make help`); `make check-report-liquid-v7` checks every number in the V7 report against those files.

---

## Table of Contents

- [Architecture](#architecture)
  - [SurfaceEncoder (ViT)](#surfaceencoder-vit)
  - [ReturnsEncoder (Temporal)](#returnsencoder-temporal)
  - [ContextEncoder (Macro + Vol History)](#contextencoder-macro--vol-history)
  - [FusionModule](#fusionmodule)
  - [Output Heads](#output-heads)
  - [RegimeMoE](#regimemoe)
- [Data Pipeline](#data-pipeline)
- [Training](#training)
- [Baselines](#baselines)
- [Portfolio & Backtesting](#portfolio--backtesting)
- [Evaluation](#evaluation)
- [Explainability](#explainability)
- [Configuration](#configuration)
- [CLI Entry Points](#cli-entry-points)
- [Symbol Universe](#symbol-universe)
- [Setup & Installation](#setup--installation)
- [Running the Full Pipeline](#running-the-full-pipeline)
- [Testing](#testing)
- [Code Quality](#code-quality)
- [Project Structure](#project-structure)

---

## Architecture

The core model (`src/volregime/models/full_model.py`) is a multimodal `nn.Module` named `SurfaceAlphaModel`. It fuses three heterogeneous encoders before passing the combined representation through output heads and a regime-gated MoE.

```
surface  (B, 6, 12, 20)  ──►  SurfaceEncoder  ──►  z_surf (B, 128)
returns  (B, 60, 6)      ──►  ReturnsEncoder  ──►  z_ret  (B,  64)
vol_hist (B, 11)         ──┐
                            ├──►  ContextEncoder ──►  z_ctx  (B,  32)
mkt_state (B, 6)         ──┘

z_surf + z_ret + z_ctx  ──►  FusionModule  ──►  z  (B, fusion_dim)

z  ──►  RegimeHead    ──►  regime_logits (B, 6)  →  regime_probs (B, 6)
z  ──►  TailRiskHead  ──►  tail_prob     (B,)
z  ──►  RegimeMoE     ──►  rv_forecast   (B,)      [gated by regime_probs]
```

### SurfaceEncoder (ViT)

`src/volregime/models/surface_encoder.py`

Treats each day's IV surface as a multi-channel image and encodes it with a Vision Transformer.

| Parameter | Value | Notes |
|---|---|---|
| Input shape | `(B, 6, 12, 20)` | 6 channels, 12 maturity bins × 20 moneyness bins |
| Channels | iv, spread\_norm, obs\_mask, staleness, delta, vega | OTM-only (puts left, calls right) |
| Patch size | 3 (H) × 4 (W) | yields 4×5 = 20 patches |
| Embed dim | 128 | transformer hidden dimension |
| Attention heads | 4 | multi-head self-attention |
| Transformer layers | 2 | |
| MLP ratio | 4.0 | FFN hidden = 512 |
| Positional encoding | Learnable | |
| Output | `z_surf` — CLS token, shape `(B, 128)` | |

### ReturnsEncoder (Temporal)

`src/volregime/models/returns_encoder.py`

Encodes 60 days of return features with a configurable temporal backbone.

| Parameter | Value | Notes |
|---|---|---|
| Input shape | `(B, 60, 6)` | 60-day lookback, 6 features per day |
| Features | log\_ret, rv\_5, rv\_10, rv\_21, jump\_indicator, rolling\_beta | |
| Backbone | GRU (default) | also supports TCN, Transformer |
| Hidden dim | 64 | |
| Layers | 2 | |
| Output | `z_ret` — last hidden state, shape `(B, 64)` | |

### ContextEncoder (Macro + Vol History)

`src/volregime/models/context_encoder.py`

Dual-stream MLP: one branch for vol-history features, one for macro signals. Each branch has its own LayerNorm to prevent large vol-history magnitudes from drowning out macro signals.

| Stream | Features | Hidden dim |
|---|---|---|
| Vol history | iv\_rank, hv\_rank, vol\_risk\_premium, iv/hv momentum (short+med), days since iv/hv highs/lows (11 features) | 64 |
| Macro | VIX, SPY log-return, risk-free rate, SPY % from MA200, ADX(14), ATR\_ratio (6 features) | 16 |
| Output | `z_ctx` — concatenated projection, shape `(B, 32)` | |

### FusionModule

`src/volregime/models/fusion.py`

Combines `[z_surf ‖ z_ret ‖ z_ctx]` into a single latent vector `z`.

- **concat\_mlp** (default): concatenate → 2-layer MLP → `z`
- **cross\_attention**: `z_ret` attends over `z_surf` patches, then concat with `z_ctx`

### Output Heads

`src/volregime/models/output_heads.py`

| Head | Input | Output | Loss |
|---|---|---|---|
| `VolatilityHead` | `z` | scalar `log(RV)` | Huber (δ=0.5) |
| `TailRiskHead` | `z` | `P(tail event)` ∈ [0,1] | Binary Cross-Entropy |
| `RegimeHead` | `z` | logits over 6 regimes | Cross-Entropy |

### RegimeMoE

`src/volregime/models/regime_moe.py`

Six expert MLPs (one per regime) each produce an independent `log(RV)` prediction. The final forecast is a soft-weighted blend gated by `regime_probs`:

```
rv_forecast = sum_k  regime_probs[k] * expert_k(z)
```

An entropy regularization term (`lambda_smooth`) encourages all experts to receive meaningful routing weight over a batch, preventing expert collapse.

---

## Data Pipeline

```
Raw data (DoltHub options + yfinance OHLCV + VIX)
    │
    ├── sa-fetch-options     → data/raw/options/
    ├── sa-fetch-underlying  → data/raw/underlying/
    └── sa-fetch-market-state → data/raw/market_state/
            │
            ▼
    sa-build-canonical       → data/canonical/
        (clean, join, filter by liquidity/IV bounds)
            │
            ▼
    sa-build-surfaces        → data/processed/
        (IV surface grids, vol-history features, return tensors, targets)
            │
            ▼
    SurfaceAlphaDataset      (PyTorch Dataset — dataset.py)
```

**Surface construction** (`surface_builder.py`): options are filtered to OTM-only (puts for K/S < 1, calls for K/S > 1), then interpolated onto a fixed 12 × 20 grid (12 maturity buckets × 20 log-moneyness bins). Missing cells use linear interpolation within a date; cross-date forward-fill increments the `staleness` channel. Gaps > 5 calendar days are dropped.

**Targets** (`targets.py`):
- Forward realized volatility over 21 trading days (primary regression target)
- Binary tail-risk indicator: forward RV exceeds 90th percentile of historical distribution
- Rule-based regime labels (6 classes: bull/bear/sideways × quiet/volatile) for supervising the regime head

**Normalization**: expanding-window z-score (uses only backward-looking statistics to prevent leakage). Min 30 observations before normalization engages.

**Observation weighting**: older data sampled at MWF or weekly frequency is down-weighted (1.0 / 0.8 / 0.5) to account for irregular DoltHub coverage in older history.

---

## Training

**Walk-forward cross-validation** (`training/walk_forward.py`):

| Setting | Value |
|---|---|
| Folds | 28 quarterly folds (2018-Q2 → 2025-Q1) |
| Mode | Expanding window |
| Train window | 756 days (~3 years) base, grows each fold |
| Val window | 63 days (~3 months) |
| Test window | 63 days (~3 months) |
| Embargo | 5 days between train end and val start |
| Step | 63 days between fold starts |

**Multi-task loss**:

```
L = λ_vol * L_huber(log_rv) + λ_tail * L_bce(tail) + λ_reg * L_ce(regime) + λ_smooth * L_entropy(routing)
```

Default weights: `λ_vol=1.0`, `λ_tail=0.1`, `λ_reg=0.30`, `λ_smooth=0.1`

**Optimizer**: AdamW (`lr=3e-4`, `weight_decay=0.03`)

**Scheduler**: Cosine annealing with 3-epoch linear warmup, `T_max=300`, `η_min=1e-6`

**Early stopping**: patience 50 epochs on `val_loss`, `min_delta=1e-4`

**Gradient clipping**: norm 1.0

**Ensemble** (Phase 7): 5 members with different seeds; confidence scaling by `1/(1 + ensemble_std)`.

---

## Baselines

All baselines are trained on the same walk-forward folds for fair comparison.

| Baseline | Module |
|---|---|
| Persistence (yesterday's RV) | `baselines/persistence.py` |
| GARCH / EGARCH | `baselines/garch.py` |
| HAR-RV (heterogeneous autoregression) | `baselines/har_rv.py` |
| LightGBM / XGBoost boosting | `baselines/boosting.py` |
| Deep time-series (LSTM, GRU, TCN) | `baselines/deep_ts.py` |

Residual learning is supported: train the deep model on `y_residual = y_true - y_HAR-RV`.

---

## Portfolio & Backtesting

### Six-Regime Position Sizing

`portfolio/regime_rules.py`, `configs/backtest.yaml`

| Regime | Base position | Strategy |
|---|---|---|
| bull\_quiet | 100% | trend-following, let profits run |
| bull\_volatile | 37.5% | momentum; reduce to survive swings |
| bear\_quiet | 25% | slow decline; cut leverage |
| bear\_volatile | −20% short (beta-scaled) | short equity; VIX circuit breaker |
| sideways\_quiet | 100% | mean-reversion, fade extremes |
| sideways\_volatile | 0% | step aside entirely — no edge |

### Volatility Targeting

`portfolio/overlay.py`

```
w_t = min(w_max, σ_target / σ̂_t)
```

- `σ_target = 30%` annualized, `w_max = 1.5`, `w_min = -0.5`
- Allows leverage in quiet regimes (e.g., bull\_quiet σ̂ ~21% → w ~1.42)
- Prevents excessive leverage in volatile regimes

### Risk Controls

- **VIX circuit breaker**: force flat (`w=0`) when VIX ≥ 40 (COVID-style events)
- **Short gate**: bear\_volatile shorts require `P(bear_volatile) ≥ 0.40` or model argmax = bear\_volatile
- **Beta-weighted shorts**: per-symbol scaling by 60-day rolling beta vs SPY; skip symbols with β < 1.0
- **ADX override**: reduce position 50% when ADX < 20 and volatility is expanding
- **Tail-probability hedge** (optional): continuous short overlay when `tail_prob > 0.50`

### Transaction Costs

- 5 bps per side (commission) + 2 bps slippage = 14 bps round-trip
- Skip rebalance when |Δw| < 2%

### Benchmarks

- Buy-and-hold (equal weight, w=1.0 always)
- Inverse-vol targeting (1/trailing RV, no model)
- Constant vol-target (vol-targeting using trailing RV only, no regime)

### Outputs

```
outputs/backtest/equity_curve.csv
outputs/backtest/position_history.csv
outputs/backtest/summary.json
outputs/backtest/benchmark_summary.json
```

---

## Evaluation

`src/volregime/evaluation/`

| Module | Metrics |
|---|---|
| `forecast_metrics.py` | MSE, MAE, QLIKE, directional accuracy, MZ regression (unbiasedness test) |
| `economic_metrics.py` | Sharpe ratio, Sortino, max drawdown, Calmar, annualized return/vol |
| `stat_tests.py` | Diebold-Mariano test, model confidence sets |

---

## Explainability

`src/volregime/explain/`

| Module | Purpose |
|---|---|
| `anchor_explain.py` | The anchor forecast's coefficients and exact per-feature contributions; the regime → expert gate table |
| `shap_tabular.py` | SHAP values of the network's correction for the context features and the known regime |
| `vit_attribution.py` | Attention rollout and gradient-based attribution over IV surface patches |
| `pipeline.py` | Runs all of the above for one fold of a run (`scripts/explain.py`) |

Since V6 the regime is an input of the model, so the explanations of a *predicted* regime
(`regime_importance.py`, `gating_analysis.py`, the regime confusion matrix) were removed.
`scripts/explain.py` refuses checkpoints trained before V6.

---

## Configuration

All configuration is managed via Hydra-style YAML files in `configs/`. Override any value from the CLI:

```bash
python scripts/train.py training.optimizer.learning_rate=0.0005
python scripts/train.py active_symbols=liquid_core
```

| File | Controls |
|---|---|
| `default.yaml` | Master config (composes all sub-configs), paths, logging, active symbol set |
| `data.yaml` | Date ranges, DoltHub source, filters, surface grid, features, targets |
| `model.yaml` | All encoder/fusion/head/MoE hyperparameters |
| `training.yaml` | Optimizer, scheduler, loss weights, walk-forward CV settings, baselines |
| `backtest.yaml` | Position sizing, risk controls, transaction costs |
| `symbols.yaml` | Symbol universe definitions (pilot → full) |

**Environment variable overrides**:

```bash
DATA_DIR=/data/surfacealpha          # override data directory
ACTIVE_SYMBOLS=liquid_core           # pilot | liquid_core | medium_universe | full_universe
DOLTHUB_REPO=post-no-preference/options
WANDB_PROJECT=SurfaceAlpha
WANDB_ENTITY=your-entity
WANDB_MODE=online                    # or "offline"
```

---

## CLI Entry Points

Nine `sa-*` commands are registered as console scripts (see `pyproject.toml`):

| Command | Script | Purpose |
|---|---|---|
| `sa-fetch-options` | `scripts/fetch_options.py` | Pull raw option chains from DoltHub |
| `sa-fetch-underlying` | `scripts/fetch_underlying.py` | Pull OHLCV from yfinance |
| `sa-fetch-market-state` | `scripts/fetch_market_state.py` | Pull VIX, T-bill rate, SPY indicators |
| `sa-build-canonical` | `scripts/build_canonical.py` | Clean, join, and filter raw data |
| `sa-build-surfaces` | `scripts/build_surface.py` | Build IV surface grids and feature tensors |
| `sa-train` | `scripts/train.py` | Walk-forward training across all folds |
| `sa-evaluate` | `scripts/evaluate.py` | Forecast metrics across folds vs baselines |
| `sa-backtest` | `scripts/backtest.py` | Portfolio simulation and performance attribution |
| `sa-explain` | `scripts/explain.py` | Anchor coefficients, gate table, SHAP and ViT attribution |

**Makefile shortcuts**:

```bash
make install      # pip install -e .[dev]
make data         # fetch → canonical → surfaces (full data pipeline)
make train        # walk-forward training
make all          # data → train → evaluate → backtest → explain
make test         # full test suite
make test-fast    # fast tests only (excludes slow and integration)
make lint         # ruff check + mypy
make format       # ruff format + isort
```

---

## Symbol Universe

Controlled by `active_symbols` in `default.yaml` (or `ACTIVE_SYMBOLS` env var):

| Level | Description |
|---|---|
| `pilot` | SPY only — single symbol for pipeline development |
| `liquid_core` | 14 highly liquid ETFs and mega-cap equities (SPY, QQQ, IWM, AAPL, MSFT, AMZN, GOOGL, TSLA, NVDA, META, JPM, GS, XOM, AVGO) |
| `medium_universe` | Auto-filtered ~100–200 symbols (min 1000 daily option volume, ≥20 strikes/date, ≥1000 days history) |
| `full_universe` | All ~2000 DoltHub symbols passing minimal quality filters |

---

## Setup & Installation

**Requirements**: Python 3.12+, PyTorch, a DoltHub API token for options data.

```bash
git clone <repo-url>
cd SurfaceAlpha

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate

# Install with development dependencies
make install
# or: pip install -e .[dev]
```

**Optional environment setup** (add to `.env` or shell profile):

```bash
export DATA_DIR=./data
export ACTIVE_SYMBOLS=pilot
export DOLTHUB_REPO=post-no-preference/options
# For experiment tracking (optional):
export WANDB_PROJECT=SurfaceAlpha
export WANDB_ENTITY=your-entity
export WANDB_MODE=online
```

---

## Running the Full Pipeline

```bash
# 1. Fetch raw data
sa-fetch-options
sa-fetch-underlying
sa-fetch-market-state

# 2. Build canonical dataset
sa-build-canonical

# 3. Build surface tensors and features
sa-build-surfaces

# 4. Train (walk-forward, all folds)
sa-train

# 5. Evaluate forecast metrics
sa-evaluate

# 6. Run portfolio backtest
sa-backtest

# 7. Explain model decisions
sa-explain

# Or run everything in sequence:
make all
```

**Single fold or quick debug run**:

```bash
python scripts/train.py walk_forward.num_folds=1 batch_size=32
```

---

## Testing

Tests live in `tests/` and mirror the `src/` structure. Shared fixtures (seeded RNG, synthetic data tensors) are in `tests/conftest.py`.

```bash
make test                    # full suite
make test-fast               # exclude slow and integration tests

# Single file
pytest tests/test_models/test_full_model.py -v

# Single test
pytest tests/test_models/test_surface_encoder.py::test_output_shape -v
```

**Test markers**:
- `slow` — full model training tests
- `integration` — requires external data (DoltHub, yfinance)

---

## Code Quality

```bash
make lint      # ruff check (pycodestyle + isort + pyupgrade + bugbear + simplify) + mypy
make format    # ruff format + isort (in-place)
```

- **Line length**: 100 characters
- **Mypy**: basic checking, `ignore_missing_imports=true`

---

## Project Structure

```
SurfaceAlpha/
├── configs/
│   ├── default.yaml          # master config (composes sub-configs)
│   ├── data.yaml             # data pipeline settings
│   ├── model.yaml            # model hyperparameters
│   ├── training.yaml         # training loop, walk-forward CV
│   ├── backtest.yaml         # portfolio overlay and backtesting
│   └── symbols.yaml          # symbol universe definitions
│
├── scripts/                  # CLI entry points (sa-* commands)
│
├── src/volregime/
│   ├── models/
│   │   ├── full_model.py     # SurfaceAlphaModel (top-level nn.Module)
│   │   ├── surface_encoder.py# Vision Transformer over IV surface
│   │   ├── returns_encoder.py# GRU/TCN/Transformer over return sequence
│   │   ├── context_encoder.py# Dual-stream MLP (vol-history + macro)
│   │   ├── fusion.py         # concat_mlp or cross_attention fusion
│   │   ├── output_heads.py   # vol, tail, regime heads
│   │   └── regime_moe.py     # regime-conditional mixture of experts
│   │
│   ├── data/
│   │   ├── dolt_client.py    # DoltHub HTTP SQL access
│   │   ├── cleaning.py       # liquidity and quality filters
│   │   ├── surface_builder.py# IV surface interpolation and gridding
│   │   ├── feature_eng.py    # returns, RV, jump, beta computation
│   │   ├── vol_history.py    # vol-history feature extraction
│   │   ├── market_state.py   # macro feature pipeline
│   │   ├── targets.py        # forward RV, tail, regime label construction
│   │   └── dataset.py        # SurfaceAlphaDataset (PyTorch Dataset)
│   │
│   ├── training/
│   │   ├── trainer.py        # single-fold training with early stopping
│   │   ├── walk_forward.py   # walk-forward cross-validation loop
│   │   ├── losses.py         # multi-task loss function
│   │   └── ensemble.py       # deep ensemble management
│   │
│   ├── baselines/
│   │   ├── persistence.py
│   │   ├── garch.py          # GARCH / EGARCH
│   │   ├── har_rv.py         # HAR-RV
│   │   ├── boosting.py       # LightGBM / XGBoost
│   │   └── deep_ts.py        # LSTM / GRU / TCN baselines
│   │
│   ├── portfolio/
│   │   ├── overlay.py        # PortfolioOverlay (vol targeting + regime rules)
│   │   ├── regime_rules.py   # rule-based regime identification
│   │   └── backtest_engine.py# multi-asset daily simulation
│   │
│   ├── evaluation/
│   │   ├── forecast_metrics.py  # MSE, QLIKE, MZ regression
│   │   ├── economic_metrics.py  # Sharpe, drawdown, Calmar
│   │   └── stat_tests.py        # Diebold-Mariano, model confidence sets
│   │
│   ├── explain/
│   │   ├── anchor_explain.py    # anchor coefficients + gate table
│   │   ├── shap_tabular.py      # SHAP for context features and the regime
│   │   ├── vit_attribution.py   # attention rollout + gradient attribution
│   │   └── pipeline.py          # explain one fold of a run
│   │
│   └── utils/
│       ├── config.py
│       ├── io.py
│       ├── logging.py
│       └── reproductibility.py
│
├── tests/                    # pytest suite mirroring src structure
├── data/                     # raw → canonical → processed (gitignored)
├── outputs/                  # model predictions, backtest results
├── checkpoints/              # fold model weights
└── Makefile
```
