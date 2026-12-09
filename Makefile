# SurfaceAlpha — Makefile
# Run the full pipeline with short commands

.DEFAULT_GOAL := help
PYTHON  := python
SCRIPTS := scripts

# Per-core directory roots
PILOT_DATA  := ./data/pilot
PILOT_OUT   := ./runs/pilot
LIQUID_DATA   := ./data/liquid_core
LIQUID_OUT    := ./runs/liquid_core_v4
LIQUID_OUT_V5 := ./runs/liquid_core_v5
LIQUID_OUT_V1 := ./runs/liquid_core_v1
LIQUID_OUT_V3 := ./runs/liquid_core_v3

# V6 data: corrected spot price, history from 2008, one stacked file per symbol.
# It is written beside the V5 data and reuses V5's downloaded option files.
LIQUID_DATA_V6 := ./data/liquid_core_v6
LIQUID_OUT_V6  := ./runs/liquid_core_v6
LIQUID_SOURCE_CACHE ?= $(LIQUID_DATA)/raw
V6_ENV := ACTIVE_SYMBOLS=liquid_core DATA_DIR=$(LIQUID_DATA_V6) SOURCE_CACHE_DIR=$(LIQUID_SOURCE_CACHE)

# Full per-core pipelines

.PHONY: run-pilot
run-pilot: data-pilot train-pilot evaluate-pilot backtest-pilot explain-pilot ## Full pipeline for pilot core

.PHONY: run-liquid
run-liquid: data-liquid train-liquid evaluate-liquid backtest-liquid diagnose-liquid explain-liquid ## Full pipeline for liquid_core

# Data Pipeline

.PHONY: fetch-options
fetch-options:  ## Fetch the option chain (philippdubach CDN, DoltHub after 2025-12) → raw/option_chain.parquet/
	$(PYTHON) $(SCRIPTS)/fetch_options.py

.PHONY: fetch-underlying
fetch-underlying:  ## Fetch underlying OHLCV from yfinance
	$(PYTHON) $(SCRIPTS)/fetch_underlying.py

.PHONY: fetch-market
fetch-market:  ## Fetch VIX, SPY returns, risk-free rate
	$(PYTHON) $(SCRIPTS)/fetch_market_state.py

.PHONY: fetch
fetch: fetch-options fetch-underlying fetch-market  ## Fetch all raw data

.PHONY: canonical
canonical:  ## Clean, join, and build canonical tables
	$(PYTHON) $(SCRIPTS)/build_canonical.py

.PHONY: surfaces
surfaces:  ## Build model-ready surface tensors + feature arrays
	$(PYTHON) $(SCRIPTS)/build_surface.py

.PHONY: data
data: fetch canonical surfaces  ## Full data pipeline: fetch → clean → surfaces

.PHONY: data-pilot
data-pilot:  ## Full data pipeline for pilot core (SPY only) → data/pilot/
	ACTIVE_SYMBOLS=pilot DATA_DIR=$(PILOT_DATA) $(PYTHON) $(SCRIPTS)/fetch_options.py
	ACTIVE_SYMBOLS=pilot DATA_DIR=$(PILOT_DATA) $(PYTHON) $(SCRIPTS)/fetch_underlying.py
	ACTIVE_SYMBOLS=pilot DATA_DIR=$(PILOT_DATA) $(PYTHON) $(SCRIPTS)/fetch_market_state.py
	ACTIVE_SYMBOLS=pilot DATA_DIR=$(PILOT_DATA) $(PYTHON) $(SCRIPTS)/build_canonical.py
	ACTIVE_SYMBOLS=pilot DATA_DIR=$(PILOT_DATA) $(PYTHON) $(SCRIPTS)/build_surface.py

.PHONY: data-liquid
data-liquid:  ## Full data pipeline for liquid_core → data/liquid_core/
	ACTIVE_SYMBOLS=liquid_core DATA_DIR=$(LIQUID_DATA) $(PYTHON) $(SCRIPTS)/fetch_options.py
	ACTIVE_SYMBOLS=liquid_core DATA_DIR=$(LIQUID_DATA) $(PYTHON) $(SCRIPTS)/fetch_underlying.py
	ACTIVE_SYMBOLS=liquid_core DATA_DIR=$(LIQUID_DATA) $(PYTHON) $(SCRIPTS)/fetch_market_state.py
	ACTIVE_SYMBOLS=liquid_core DATA_DIR=$(LIQUID_DATA) $(PYTHON) $(SCRIPTS)/build_canonical.py
	ACTIVE_SYMBOLS=liquid_core DATA_DIR=$(LIQUID_DATA) $(PYTHON) $(SCRIPTS)/build_surface.py

.PHONY: data-liquid-v6
data-liquid-v6:  ## Full data pipeline for liquid_core, V6 layout → data/liquid_core_v6/ (V5 data untouched)
	$(V6_ENV) $(PYTHON) $(SCRIPTS)/fetch_options.py
	$(V6_ENV) $(PYTHON) $(SCRIPTS)/fetch_underlying.py
	$(V6_ENV) $(PYTHON) $(SCRIPTS)/fetch_market_state.py
	$(V6_ENV) $(PYTHON) $(SCRIPTS)/build_canonical.py
	$(V6_ENV) $(PYTHON) $(SCRIPTS)/build_surface.py

.PHONY: rebuild-liquid-v6
rebuild-liquid-v6:  ## Rebuild V6 canonical tables + samples from the raw files already fetched (minutes)
	$(V6_ENV) $(PYTHON) $(SCRIPTS)/build_canonical.py
	$(V6_ENV) $(PYTHON) $(SCRIPTS)/build_surface.py

.PHONY: prep-liquid-v5
prep-liquid-v5:  ## Rebuild market state tensors only for V5 (skips options/underlying/surfaces/targets)
	rm -f $(LIQUID_DATA)/raw/market_state.parquet $(LIQUID_DATA)/raw/fetch_market_meta.json
	ACTIVE_SYMBOLS=liquid_core DATA_DIR=$(LIQUID_DATA) $(PYTHON) $(SCRIPTS)/fetch_market_state.py
	cp $(LIQUID_DATA)/raw/market_state.parquet $(LIQUID_DATA)/canonical/market_state_canonical.parquet
	ACTIVE_SYMBOLS=liquid_core DATA_DIR=$(LIQUID_DATA) $(PYTHON) $(SCRIPTS)/rebuild_market_state_tensors.py

# Training

.PHONY: train
train:  ## Train all models (baselines + multimodal) via walk-forward
	$(PYTHON) $(SCRIPTS)/train.py

.PHONY: train-pilot
train-pilot:  ## Train pilot core (SPY only) → runs/pilot/
	ACTIVE_SYMBOLS=pilot DATA_DIR=$(PILOT_DATA) \
	$(PYTHON) $(SCRIPTS)/train.py --output $(PILOT_OUT)

.PHONY: train-liquid
train-liquid:  ## Train liquid_core → runs/liquid_core/
	ACTIVE_SYMBOLS=liquid_core DATA_DIR=$(LIQUID_DATA) \
	$(PYTHON) $(SCRIPTS)/train.py --output $(LIQUID_OUT)

.PHONY: train-liquid-v5
train-liquid-v5:  ## Train liquid_core V5 → runs/liquid_core_v5/
	ACTIVE_SYMBOLS=liquid_core DATA_DIR=$(LIQUID_DATA) \
	$(PYTHON) $(SCRIPTS)/train.py --output $(LIQUID_OUT_V5)

.PHONY: train-liquid-v6
train-liquid-v6:  ## Train liquid_core on the V6 data → runs/liquid_core_v6/
	$(V6_ENV) $(PYTHON) $(SCRIPTS)/train.py --output $(LIQUID_OUT_V6)

.PHONY: evaluate
evaluate:  ## Evaluate trained models: forecast + economic metrics
	$(PYTHON) $(SCRIPTS)/evaluate.py

.PHONY: evaluate-pilot
evaluate-pilot:  ## Evaluate pilot run
	$(PYTHON) $(SCRIPTS)/evaluate.py \
		--predictions-dir $(PILOT_OUT)/outputs/predictions \
		--output-dir $(PILOT_OUT)/outputs/evaluation

.PHONY: evaluate-liquid
evaluate-liquid:  ## Evaluate liquid_core run
	$(PYTHON) $(SCRIPTS)/evaluate.py \
		--predictions-dir $(LIQUID_OUT)/outputs/predictions \
		--output-dir $(LIQUID_OUT)/outputs/evaluation

.PHONY: evaluate-liquid-v5
evaluate-liquid-v5:  ## Evaluate liquid_core V5 run
	$(PYTHON) $(SCRIPTS)/evaluate.py \
		--predictions-dir $(LIQUID_OUT_V5)/outputs/predictions \
		--output-dir $(LIQUID_OUT_V5)/outputs/evaluation

# Backtesting

.PHONY: backtest
backtest:  ## Run portfolio overlay backtest
	$(PYTHON) $(SCRIPTS)/backtest.py

.PHONY: backtest-pilot
backtest-pilot:  ## Backtest pilot core
	ACTIVE_SYMBOLS=pilot DATA_DIR=$(PILOT_DATA) \
	$(PYTHON) $(SCRIPTS)/backtest.py \
		--predictions-dir $(PILOT_OUT)/outputs/predictions \
		--output $(PILOT_OUT)

.PHONY: backtest-liquid
backtest-liquid:  ## Backtest liquid_core
	ACTIVE_SYMBOLS=liquid_core DATA_DIR=$(LIQUID_DATA) \
	$(PYTHON) $(SCRIPTS)/backtest.py \
		--predictions-dir $(LIQUID_OUT)/outputs/predictions \
		--output $(LIQUID_OUT)

.PHONY: backtest-liquid-v5
backtest-liquid-v5:  ## Backtest liquid_core V5
	ACTIVE_SYMBOLS=liquid_core DATA_DIR=$(LIQUID_DATA) \
	$(PYTHON) $(SCRIPTS)/backtest.py \
		--predictions-dir $(LIQUID_OUT_V5)/outputs/predictions \
		--output $(LIQUID_OUT_V5)

.PHONY: backtest-liquid-v6
backtest-liquid-v6:  ## Overlay backtest on the V6 forecasts (test window only: 2018-04 to 2025-04-22)
	$(V6_ENV) $(PYTHON) $(SCRIPTS)/backtest.py \
		--predictions-dir $(LIQUID_OUT_V6)/outputs/predictions \
		--output $(LIQUID_OUT_V6)

.PHONY: ablate-liquid-v5
ablate-liquid-v5:  ## Same overlay, different vol forecasts (model / HAR / trailing RV / oracle) + bootstrap
	ACTIVE_SYMBOLS=liquid_core DATA_DIR=$(LIQUID_DATA) \
	$(PYTHON) $(SCRIPTS)/ablate_overlay.py \
		--predictions-dir $(LIQUID_OUT_V5)/outputs/predictions \
		--output-dir $(LIQUID_OUT_V5)/outputs/ablation

.PHONY: combine-liquid-v5
combine-liquid-v5:  ## Equal-weight forecast combinations + Diebold-Mariano tests
	$(PYTHON) $(SCRIPTS)/combine_forecasts.py \
		--predictions-dir $(LIQUID_OUT_V5)/outputs/predictions \
		--output-dir $(LIQUID_OUT_V5)/outputs/evaluation

.PHONY: evaluate-liquid-v6
evaluate-liquid-v6:  ## Evaluate the V6 run (forecast metrics, Diebold-Mariano vs every baseline)
	$(PYTHON) $(SCRIPTS)/evaluate.py \
		--predictions-dir $(LIQUID_OUT_V6)/outputs/predictions \
		--output-dir $(LIQUID_OUT_V6)/outputs/evaluation
	$(PYTHON) $(SCRIPTS)/combine_forecasts.py \
		--predictions-dir $(LIQUID_OUT_V6)/outputs/predictions \
		--output-dir $(LIQUID_OUT_V6)/outputs/evaluation

.PHONY: ablate-liquid-v6
ablate-liquid-v6:  ## V6: same overlay, different vol forecasts; bootstrap vs three references (the held-out window is not touched)
	# har_iv_adj is the model's own anchor (same level), har_rv_adj is HAR at that level, har_rv is HAR as fitted
	for ref in har_iv_adj har_rv_adj har_rv; do \
		$(V6_ENV) $(PYTHON) $(SCRIPTS)/ablate_overlay.py \
			--predictions-dir $(LIQUID_OUT_V6)/outputs/predictions \
			--output-dir $(LIQUID_OUT_V6)/outputs/ablation_vs_$$ref --reference $$ref || exit 1; \
	done

# ── V6 holdout (the window after the last development fold) ──
# The same walk-forward carried on past fold 27: same windows, seeds, loss and early stopping, each
# member warm-started from its fold-27 checkpoint. It goes to its own folder so the development
# results never mix with it, and --no-overwrite makes a second run fail instead of replacing the first.
HOLDOUT_OUT_V6   := ./runs/liquid_core_v6_holdout
HOLDOUT_FIRST_V6 := 28

.PHONY: holdout-liquid-v6
holdout-liquid-v6:  ## Run the V6 holdout ONCE: every whole test window after fold 27 → runs/liquid_core_v6_holdout/
	mkdir -p $(HOLDOUT_OUT_V6)/outputs/checkpoints/fold_27
	cp $(LIQUID_OUT_V6)/outputs/checkpoints/fold_27/best*.pt $(HOLDOUT_OUT_V6)/outputs/checkpoints/fold_27/
	$(V6_ENV) $(PYTHON) $(SCRIPTS)/train.py --start-fold $(HOLDOUT_FIRST_V6) --num-folds 99 --no-overwrite \
		--output $(HOLDOUT_OUT_V6)

.PHONY: holdout-score-liquid-v6
holdout-score-liquid-v6:  ## Score the holdout forecasts with the scripts used on the development folds
	$(PYTHON) $(SCRIPTS)/evaluate.py \
		--predictions-dir $(HOLDOUT_OUT_V6)/outputs/predictions \
		--output-dir $(HOLDOUT_OUT_V6)/outputs/evaluation
	$(PYTHON) $(SCRIPTS)/combine_forecasts.py \
		--predictions-dir $(HOLDOUT_OUT_V6)/outputs/predictions \
		--output-dir $(HOLDOUT_OUT_V6)/outputs/evaluation
	for ref in har_iv_adj har_rv_adj har_rv; do \
		$(V6_ENV) $(PYTHON) $(SCRIPTS)/ablate_overlay.py \
			--predictions-dir $(HOLDOUT_OUT_V6)/outputs/predictions \
			--output-dir $(HOLDOUT_OUT_V6)/outputs/ablation_vs_$$ref --reference $$ref || exit 1; \
	done
	$(V6_ENV) $(PYTHON) $(SCRIPTS)/backtest.py \
		--predictions-dir $(HOLDOUT_OUT_V6)/outputs/predictions \
		--output $(HOLDOUT_OUT_V6)

.PHONY: probe-liquid-v6
probe-liquid-v6:  ## HAR vs HAR + implied vol on the V6 samples and the V5 test windows (seconds, no GPU)
	$(V6_ENV) $(PYTHON) $(SCRIPTS)/probe_surface_factors.py \
		--folds-dir $(LIQUID_OUT_V5)/outputs \
		--predictions-dir $(LIQUID_OUT_V5)/outputs/predictions \
		--output-dir runs/probe_surface_factors_v6

# ── V6 follow-up studies (development forecasts only; the holdout folder is never read) ──
.PHONY: probe-improvements-liquid-v6
probe-improvements-liquid-v6:  ## V6 follow-up: range-based vol, change in implied vol, online level correction (seconds, no GPU)
	$(V6_ENV) $(PYTHON) $(SCRIPTS)/probe_improvements.py \
		--folds-dir $(LIQUID_OUT_V6)/outputs \
		--predictions-dir $(LIQUID_OUT_V6)/outputs/predictions \
		--output-dir runs/probe_improvements

.PHONY: variance-premium-liquid-v6
variance-premium-liquid-v6:  ## V6 follow-up: hedged straddles on forecast minus implied vol, with real bid/ask
	$(V6_ENV) $(PYTHON) $(SCRIPTS)/variance_premium_study.py \
		--predictions-dir $(LIQUID_OUT_V6)/outputs/predictions \
		--output-dir runs/variance_premium

.PHONY: probe-earnings-liquid-v6
probe-earnings-liquid-v6:  ## V6 follow-up: earnings-calendar flags on HAR and HAR + implied vol (seconds, no GPU)
	# reads runs/probe_earnings/earnings_dates.parquet (not in git); FETCH=1 downloads the dates from Yahoo Finance first
	$(V6_ENV) $(PYTHON) $(SCRIPTS)/probe_earnings.py \
		--folds-dir $(LIQUID_OUT_V6)/outputs \
		--output-dir runs/probe_earnings $(if $(FETCH),--fetch)

# ── V7: a shorter horizon, option flow, and a second holdout ──
# Every step reads development forecasts only, except holdout-run-liquid-v7. Each appends to
# runs/v7/ledger.json; the rules they are judged by were written to runs/v7/preregistration.json first.
V7_OUT         := ./runs/v7
HOLDOUT_OUT_V7 := ./runs/liquid_core_v7_holdout

.PHONY: power-liquid-v7
power-liquid-v7:  ## V7: the smallest gain 28 folds can detect, and how often three folds pass by luck
	$(PYTHON) $(SCRIPTS)/power_table.py --predictions-dir $(LIQUID_OUT_V6)/outputs/predictions --output-dir $(V7_OUT)

.PHONY: breakeven-liquid-v7
breakeven-liquid-v7:  ## V7: how much ranking skill the straddle trade needs to cover its costs
	$(PYTHON) $(SCRIPTS)/breakeven_curve.py --output-dir $(V7_OUT)

.PHONY: probe-horizons-liquid-v7
probe-horizons-liquid-v7:  ## V7 H1, H2: earnings flags and surface shape at a 5-day horizon (seconds, no GPU)
	$(V6_ENV) $(PYTHON) $(SCRIPTS)/probe_horizons.py --folds-dir $(LIQUID_OUT_V6)/outputs --horizon 5 \
		--output-dir $(V7_OUT)/probe_horizons_h5

.PHONY: probe-flow-liquid-v7
probe-flow-liquid-v7:  ## V7 H3, H4: a 7-day implied vol and option-flow features (REBUILD=1 rereads the raw option files)
	$(V6_ENV) $(PYTHON) $(SCRIPTS)/probe_flow.py --folds-dir $(LIQUID_OUT_V6)/outputs \
		--output-dir $(V7_OUT)/probe_flow $(if $(REBUILD),--rebuild)

.PHONY: verdicts-liquid-v7
verdicts-liquid-v7:  ## V7: the six hypotheses judged together (Holm over six, the two gates) → runs/v7/verdicts.json
	$(PYTHON) $(SCRIPTS)/v7_verdicts.py --runs-dir $(V7_OUT)

.PHONY: tail-head-liquid-v7
tail-head-liquid-v7:  ## V7: does the tail head rank tail events better than the forecast itself?
	$(PYTHON) $(SCRIPTS)/tail_head_check.py --predictions-dir $(LIQUID_OUT_V6)/outputs/predictions

.PHONY: bridge-liquid-v7
bridge-liquid-v7:  ## V7: implied vol from the second option source against the first, on the last development quarter (downloads ~200 requests)
	$(V6_ENV) $(PYTHON) $(SCRIPTS)/bridge_check.py --folds-dir $(LIQUID_OUT_V6)/outputs

.PHONY: holdout-freeze-liquid-v7
holdout-freeze-liquid-v7:  ## V7: fix the claims, the pipeline and its hashes before any 2026 forecast is scored (development data only)
	$(V6_ENV) $(PYTHON) $(SCRIPTS)/holdout_v7.py freeze --folds-dir $(LIQUID_OUT_V6)/outputs

.PHONY: check-report-liquid-v7
check-report-liquid-v7:  ## V7: every number in reports/V7_Research_Report.md, checked against the saved results
	$(PYTHON) $(SCRIPTS)/check_v7_report.py

.PHONY: holdout-run-liquid-v7
holdout-run-liquid-v7:  ## V7: download the 2026 data and score the frozen claims ONCE (refuses if anything frozen changed or a result exists)
	$(V6_ENV) $(PYTHON) $(SCRIPTS)/holdout_v7.py run

# Explainability

# scripts/explain.py explains V6 models (forecast = anchor + correction). Checkpoints trained
# before V6 (the V4 and V5 runs) are refused with a message: check out the commit they were
# trained with to explain them. The V5-only targets explain-liquid-v5 and explain-regimes-v5
# (SHAP of the predicted regime) are gone with the regime head.

.PHONY: explain
explain:  ## Explain the last fold of the run in ./outputs (anchor, gate table, SHAP, surface maps)
	$(PYTHON) $(SCRIPTS)/explain.py

.PHONY: explain-pilot
explain-pilot:  ## Explain the pilot run (last trained fold)
	ACTIVE_SYMBOLS=pilot DATA_DIR=$(PILOT_DATA) \
	$(PYTHON) $(SCRIPTS)/explain.py --run-dir $(PILOT_OUT)

.PHONY: explain-liquid
explain-liquid:  ## Explain runs/liquid_core (needs a V6 retrain there: the stored V4 checkpoints are refused)
	ACTIVE_SYMBOLS=liquid_core DATA_DIR=$(LIQUID_DATA) \
	$(PYTHON) $(SCRIPTS)/explain.py --run-dir $(LIQUID_OUT)

.PHONY: explain-liquid-v6
explain-liquid-v6:  ## Explain the V6 run: anchor and gate table of every fold, SHAP and surface maps of the last fold
	$(V6_ENV) $(PYTHON) $(SCRIPTS)/explain.py --run-dir $(LIQUID_OUT_V6)

.PHONY: figures-liquid-v6
figures-liquid-v6:  ## Write the V6 figure set to figs/v6/ from what the run saved (needs explain-liquid-v6 and backtest-liquid-v6)
	$(V6_ENV) $(PYTHON) $(SCRIPTS)/make_figures.py --run-dir $(LIQUID_OUT_V6)

.PHONY: compare-shorts-v5
compare-shorts-v5:  ## Compare all short overlay strategies on V5 predictions
	ACTIVE_SYMBOLS=liquid_core DATA_DIR=$(LIQUID_DATA) \
	$(PYTHON) $(SCRIPTS)/compare_short_strategies.py \
		--predictions-dir $(LIQUID_OUT_V5)/outputs/predictions \
		--output $(LIQUID_OUT_V5)/outputs/short_comparison

.PHONY: diagnose-liquid
diagnose-liquid:  ## Run diagnostics: MoE diversity, bull_quiet, fold stability
	ACTIVE_SYMBOLS=liquid_core DATA_DIR=$(LIQUID_DATA) \
	$(PYTHON) $(SCRIPTS)/diagnose.py \
		--predictions-dir $(LIQUID_OUT)/outputs/predictions \
		--equity-curve $(LIQUID_OUT)/outputs/backtest/equity_curve.csv \
		--run-dir $(LIQUID_OUT)/outputs \
		--output $(LIQUID_OUT)/outputs/diagnostics

# Full Pipeline

.PHONY: all
all: data train evaluate backtest explain  ## Run everything end-to-end

# Development

.PHONY: install
install:  ## Install package in editable mode with dev dependencies
	pip install -e ".[dev]"

.PHONY: test
test:  ## Run all tests
	pytest tests/ -v

.PHONY: test-fast
test-fast:  ## Run tests excluding slow/integration
	pytest tests/ -v -m "not slow and not integration"

.PHONY: lint
lint:  ## Lint and type-check
	ruff check src/ scripts/ tests/
	ruff format --check src/ scripts/ tests/
	mypy src/volregime/

.PHONY: format
format:  ## Auto-format code
	ruff check --fix src/ scripts/ tests/
	ruff format src/ scripts/ tests/

.PHONY: clean-data
clean-data:  ## Delete all generated data (keeps DoltHub clone + philippdubach download cache)
	rm -f data/raw/option_chain.parquet
	rm -f data/raw/volatility_history.parquet
	rm -f data/raw/underlying.parquet
	rm -f data/raw/underlying_all.parquet
	rm -f data/raw/market_state.parquet
	rm -f data/raw/fetch_*.json
	rm -f data/raw/dubach_provenance.json
	rm -rf data/raw/dolt_cache
	rm -f data/canonical/*.parquet data/canonical/*.json
	rm -f data/processed/sample_index.parquet data/processed/build_surface_meta.json
	rm -rf data/processed/surfaces data/processed/returns data/processed/vol_history data/processed/market_state
	@echo "Data cleaned. Download caches preserved (data/raw/dolt_clone, data/raw/dubach_cache)."

.PHONY: clean-data-all
clean-data-all:  ## Delete all generated data AND download caches (full reset, slow re-fetch)
	$(MAKE) clean-data
	rm -rf data/raw/dolt_clone data/raw/dubach_cache
	@echo "Full data reset complete."

.PHONY: clean
clean:  ## Remove build artifacts and caches
	rm -rf build/ dist/ *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .mypy_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .ruff_cache -exec rm -rf {} + 2>/dev/null || true

# Help

.PHONY: help
help:  ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'
