# SurfaceAlpha V6 — Research Report
**liquid_core universe | Walk-forward development April 2018 – April 2025 | One-time holdout April 2025 – January 2026 | December 2026**

---

## Abstract

V6 started as an audit of V5. The audit found that V5's inputs were built from the wrong spot price, that half of the universe was missing from the first two years of the test window, that the backtest compounded returns incorrectly, and that several statements in the V5 report do not match the saved outputs (Section 10). V6 rebuilds the data from 2008 with the correct spot price, replaces the network's free-standing forecast with a linear anchor (HAR terms plus 21-day implied volatility) that the network can only correct, trains on the loss the forecasts are scored on, and adds significance tests to every comparison.

On 28 walk-forward folds (23,623 test rows) the V6 forecast has a QLIKE of −3.810, against −3.622 for HAR-RV (better in 27 of 28 folds, Diebold-Mariano p = 0.004) and −3.717 for HAR-RV raised to the same level (26 of 28 folds, p < 0.0001). On the rows V5 also forecast, V6 scores −3.981 against the V5 network's −3.594. The version was then frozen and run once on a window never used before (2025-04-23 to 2026-01-22, 2,590 rows). Both claims stated in advance held: V6 beat both forms of HAR-RV in all three holdout folds (p = 0.0007 and p = 0.0001).

The credit belongs to implied volatility and the corrected data, not to the neural network. The network's correction to its anchor is indistinguishable from zero in development (p = 0.48) and in the holdout (p = 0.72). In the holdout a plain regression on HAR terms and implied volatility, without V6's level adjustment, beat the full model in all three folds. The vol-targeting overlay does not earn more with the V6 forecast than with HAR-RV or trailing volatility, in either window. The report states these negative results as plainly as the positive one.

Three follow-up studies on the development window, run after the holdout, agree with that picture (Section 9). Range-based volatility, the recent change in implied volatility, and a level adjustment that follows the forecast's own past errors each leave the anchor's accuracy unchanged. The earnings calendar improves a forecast built on price history alone but adds nothing to the anchor: option prices already contain it. Traded against implied volatility with delta-hedged straddles, the forecasts earn about 1% of the option premium per trade before costs and lose money at every cost level tried; the network's version of the trade does no better than its anchor's.

---

## 1. From V5 to V6

### 1.1 What the audit of V5 found

| Problem | Evidence | Effect |
|---|---|---|
| Moneyness used a split- and dividend-adjusted price | Raw strikes were divided by yfinance's adjusted close. At-the-money SPY options sat at "moneyness" 1.19 in 2015, drifting to 1.03 by 2025. AAPL's 180 strike on 2019-06-03 was divided by 43.33 (moneyness 4.3) and filtered out. | The surface grid showed a different part of the smile every year. Symbols with a later split had no samples before it. |
| Half the universe was missing early | V5 test rows per fold: 7 symbols in folds 0–8, 9 in folds 9–15, 12 in folds 16–23, all 14 only from fold 24 (mid-2024). | The 2018–2020 results describe a 7-name study. |
| The same price picked the "at-the-money" implied vol | All 11 vol-history features were built from it. | The context features were mis-measured as well. |
| The model could not see the VIX level | A LayerNorm was applied across six raw macro features of very different scale. VIX = 12 and VIX = 80 normalised to almost the same value (2.230 vs 2.235). | Likely part of the COVID-fold failure. |
| The regime head predicted something already known | The label is a rule on trailing prices and VIX on the forecast date. Accuracy 37.7%; always guessing the largest class scores 38.3%. | Capacity and loss weight spent on nothing. |
| Loss and metric disagreed | Trained with Huber loss on log RV, early-stopped on the multi-task total, scored on QLIKE. | Systematic under-forecast, worst in spikes. |
| One unseeded run, short purge | No seed was set; 5-day embargo against 21-day labels; no gap between validation and test. | Results not reproducible; mild label leakage into early stopping. |
| Backtest arithmetic | Daily log returns were compounded as if they were simple returns, and the weight was applied to the same day's close that produced it. | Reported Sharpe and total return were wrong for the strategy and the benchmarks (Section 10). |

### 1.2 What V6 changes

| Area | V5 | V6 |
|---|---|---|
| Spot price | adjusted close | unadjusted close, with a check that at-the-money options sit near moneyness 1 |
| History | from 2015 | from 2008 (51,728 samples, 2008-01-02 to 2026-02-18) |
| Bad quotes | none screened | implied vols under 2% dropped; a symbol-date is dropped when more than 10% of its near-the-money quotes sit at the source solver's floor |
| Surface | empty wing cells filled with 0, dollar vega | nearest observed cell, vega divided by spot |
| Forecast | network output | anchor (HAR + implied vol, OLS per training fold) + network correction that starts at zero |
| Input scaling | LayerNorm on raw features | z-scores from the training fold, stored in the checkpoint; implied vol and VIX in logs |
| Regime | predicted by a head, used as the expert gate | known input; routes six experts through a learned 6×6 table |
| Loss | Huber on log RV | QLIKE; early stopping on the validation volatility loss alone |
| Walk-forward | 5-day embargo, no validation-test gap, one unseeded run | 21-day embargo and 21-day gap, three seeds averaged, each fold warm-started from the previous one |
| Network size | about 641,000 parameters | 123,387 parameters |
| Significance | none | panel Diebold-Mariano test (21-lag HAC, one observation per date); block bootstrap for Sharpe differences |
| Backtest | log returns compounded as simple, same-day execution | simple returns, one-day execution lag, realised costs, SPY and fixed-basket benchmarks |

---

## 2. Data

**Universe.** Fourteen liquid names: AAPL, AMZN, AVGO, GOOGL, GS, IWM, JPM, META, MSFT, NVDA, QQQ, SPY, TSLA, XOM. Option chains come from the same public source as V1–V5, now read from 2008-01-02; prices and VIX come from yfinance.

**Target.** For each (date, symbol): the log of realised volatility over the next 21 trading days, where realised volatility is the square root of the sum of squared daily log returns. It is not annualised. A tail flag and the rule-based regime of the date are stored with it.

**Coverage.** A symbol enters when its option quotes pass the screens. Six names start in 2008 (GS, IWM, JPM, NVDA, SPY, XOM), five in 2010 (AAPL, AMZN, AVGO, MSFT, TSLA), QQQ in 2011 and GOOGL in 2014. META starts on 2022-06-09, because before that date the ticker META belonged to a different security. In the development test window V6 has 13 symbols in folds 0–15 and 14 from fold 16, against V5's 7 at the start.

| | V5 | V6 |
|---|---|---|
| Samples | 25,783 | 51,728 |
| First sample | 2015 | 2008-01-02 |
| Test rows, 28 folds | 17,211 | 23,623 |
| Symbols in the first test fold | 7 | 13 |

**Inputs per sample.** A surface of 6 channels (implied vol, bid-ask spread, observation mask, staleness, delta, vega) on a 12-maturity × 20-moneyness grid; 60 days of 6 return features; 11 vol-history features; 5 market-state features (VIX, SPY return, SPY distance from its 200-day average, ADX, ATR ratio); and 8 anchor features. The T-bill rate was removed: it is about 0 in every training year before 2022 and about 5% in 2023, so it marks the calendar period more than anything else.

**Anchor features.** Trailing realised vol over 5, 21 and 63 days, the last absolute return, the 30-day at-the-money implied vol in 21-day units, and term slope, skew and butterfly. They are selected by option delta, never by strike divided by spot, so a wrong underlying price cannot corrupt them.

---

## 3. Model and training

### 3.1 Forecast = anchor + correction

```
log RV forecast  =  anchor(HAR terms, implied vol)  +  correction(surface, returns, context, regime)
```

The **anchor** is an ordinary least-squares regression fitted on each training fold and then fixed. With `qlike_level` on, its intercept is raised by a constant so that its variance forecast is unbiased in the training data. A regression on logs targets the average log, which sits below the level QLIKE rewards; the constant was between 0.098 and 0.135 across folds. Rows without implied vol fall back to a tier that uses fewer features.

The **correction** is the neural network. Its experts are initialised at zero, so an untrained model is exactly the anchor, and training can only move away from the anchor where the data supports it.

| Module | Design | Parameters |
|---|---|---|
| Surface encoder | ViT, 3×4 patches (20 patches), embedding 64, 2 layers, 4 heads | 73,152 |
| Returns encoder | GRU, hidden 32, 1 layer, 60-day window | 9,760 |
| Context encoder | two MLP branches (11 vol-history, 5 market-state features), output 32 | 4,784 |
| Fusion | concatenation + MLP, hidden 64 | 12,416 |
| Experts | 6 MLPs, hidden 32, 2 layers, zero-initialised | 19,014 |
| Regime gate | learned 6×6 table; a regime's own expert starts at weight 0.75 | 36 |
| Tail head | MLP, hidden 32 | 4,225 |
| **Total** | | **123,387** |

### 3.2 Training protocol

| Setting | Value |
|---|---|
| Loss | QLIKE on the volatility forecast (linear beyond a log ratio of 2) + 0.1 × BCE on the tail flag |
| Optimiser | AdamW, learning rate 1×10⁻⁴ (3×10⁻⁵ when warm-started), weight decay 0.03 |
| Epochs | up to 30 from scratch (first fold), up to 8 when warm-started; patience 5 and 3 |
| Early stopping | validation volatility loss only |
| Ensemble | 3 members (seeds 42, 123, 456), forecasts averaged |
| Walk-forward | 28 folds, expanding training window, 63-day validation and test windows, 21-day embargo, 21-day validation-test gap, first test day pinned to 2018-04-12 |
| Standardisation | input z-scores and the anchor are fitted on the training fold only |

The learning rates were chosen on data dated before 2018-03 only, so no test window was involved. The whole run (28 folds × 3 seeds, plus baselines) takes 63 minutes on an Apple-silicon laptop.

**The network barely trains.** In the first fold, every member's best validation loss came after its first epoch. In the 27 warm-started folds, 56 of 81 members kept the weights they came in with because no fine-tuning epoch improved on them.

---

## 4. Evaluation protocol

**QLIKE.** For a forecast variance *h* and realised variance *RV*, QLIKE = log *h* + *RV*/*h*, averaged over rows. **Lower is better.** It is the loss the model is trained on, and it penalises under-forecasting more than over-forecasting. The headline number is the mean of the per-fold values; pooled values differ only in the third decimal.

**Secondary metrics.** Log-MSE (mean squared error of the log forecast) and R² on raw 21-day volatility, pooled over rows.

**Significance.** The Diebold-Mariano test is run on one loss difference per date (averaged across symbols) with a 21-lag HAC variance, because the symbols share market shocks and the 21-day labels overlap. Overlay Sharpe differences use a paired block bootstrap on daily returns.

**Baselines**, all fitted on the same folds: persistence (trailing 21-day RV), GARCH, HAR-RV per symbol, HAR + implied vol, LightGBM, and an LSTM. HAR-RV and HAR + implied vol are also reported **level-adjusted** (suffix "adj" in the files): the same forecast plus the constant described in Section 3.1. The level-adjusted HAR + implied vol *is* the model's anchor. Comparing the model with level-adjusted HAR-RV is the like-for-like comparison; comparing it with plain HAR-RV mixes in the level effect.

---

## 5. Development results (28 folds, 2018-04-12 to 2025-04-22)

### 5.1 Forecast accuracy

| Forecast | QLIKE | QLIKE excl. COVID fold | Log-MSE | R² | Folds model better | DM p (QLIKE) |
|---|---|---|---|---|---|---|
| **V6 model** | **−3.810** | **−3.980** | 0.103 | 0.558 | | |
| Anchor (HAR + implied vol, level-adjusted) | −3.809 | −3.978 | 0.104 | 0.559 | 18 of 28 | 0.48 |
| HAR + implied vol | −3.752 | −3.954 | **0.099** | 0.545 | 15 of 28 | 0.045 |
| HAR-RV, level-adjusted | −3.717 | −3.911 | 0.151 | 0.410 | 26 of 28 | < 0.0001 |
| LightGBM | −3.715 | −3.927 | 0.119 | 0.468 | 24 of 28 | 0.008 |
| Persistence | −3.625 | −3.807 | 0.165 | 0.268 | 27 of 28 | < 0.0001 |
| HAR-RV | −3.622 | −3.873 | 0.138 | 0.403 | 27 of 28 | 0.004 |
| LSTM | −3.575 | −3.865 | 0.145 | 0.373 | 27 of 28 | 0.012 |
| GARCH | −3.282 | −3.471 | 0.343 | −0.152 | 28 of 28 | < 0.0001 |

The COVID fold (fold 7) is excluded for every forecast in the third column, not for the model alone.

![Forecast loss by fold](../figs/v6/fold_stability.png)

### 5.2 Where the gain comes from

Each row changes one thing. Negative differences mean the second forecast is better.

| Step | ΔQLIKE | Folds better | DM p | ΔLog-MSE |
|---|---|---|---|---|
| HAR-RV → HAR + implied vol | −0.130 | 27 of 28 | 0.0009 | −0.039 |
| HAR + implied vol → level-adjusted (the anchor) | −0.057 | 15 of 28 | 0.054 | +0.005 |
| Anchor → V6 model (the network's correction) | −0.001 | 18 of 28 | 0.48 | −0.001 |

- **Implied volatility is the gain.** It improves QLIKE in 27 of 28 folds and log-MSE in all 28.
- **The level adjustment is insurance.** Outside the COVID fold it is worth −0.024; inside it, −0.951. It makes log-MSE slightly worse. It helps in 15 of 28 folds, so it pays when volatility spikes and costs a little otherwise.
- **The network adds nothing measurable.** The mean absolute correction is 0.020 log points, against a within-fold spread of the target of 0.44, and its correlation with the anchor's error is 0.06.

The three ensemble members score −3.809, −3.810 and −3.810 individually, so the result does not depend on the seed.

### 5.3 The same rows as V5

On the 17,205 rows that both versions forecast:

| Forecast | QLIKE | Log-MSE |
|---|---|---|
| V6 model | −3.981 | 0.109 |
| V5 network | −3.594 | 0.170 |
| V5's HAR-RV | −3.703 | 0.152 |

V6 is better than the V5 network in 26 of 28 folds (DM p = 0.018 on QLIKE, p = 0.002 on log-MSE).

### 5.4 Calibration and the tail probability

The Mincer-Zarnowitz regression in logs has slope 0.969 and intercept −0.149. The joint test of slope 1 and intercept 0 rejects (F = 656, p ≈ 0): with 23,623 rows even a small departure is detected, and the level adjustment deliberately places the forecast above the average log outcome (mean log error +0.07). The binned picture is below.

![Forecast against realised volatility](../figs/v6/forecast_calibration.png)

The tail head's AUC is 0.709 pooled (base rate 15.3%) and 0.649 as a mean of per-fold values. Using the volatility forecast itself as the score gives 0.719 per fold, so the tail head carries no information beyond the forecast.

### 5.5 The cheap probe

Before any network was trained, linear models were fitted on the anchor features over the same folds (`scripts/probe_surface_factors.py`, 23,601 rows):

| Forecast | QLIKE | Log-MSE | Better than HAR in |
|---|---|---|---|
| HAR | −3.613 | 0.139 | |
| HAR + VIX | −3.624 | 0.139 | 14 of 28 |
| HAR + implied vol | −3.747 | 0.100 | 27 of 28 |
| HAR + implied vol + slope, skew, butterfly, VIX | −3.747 | 0.100 | 26 of 28 |
| LightGBM on all of the above | −3.733 | 0.104 | 25 of 28 |
| Implied vol itself, nothing fitted | −3.806 | 0.099 | 27 of 28 |

The symbol's own at-the-money implied vol carries the information. The shape of the surface (slope, skew, butterfly) adds nothing on top of it, and neither does a non-linear model. Implied vol used directly as the forecast scores within 0.004 of the full V6 model. This set the expectation for the network, and the network met it.

---

## 6. What the model learned

Explanations are computed on the ensemble of the last development fold (fold 27), with every baseline taken from that fold's training window (`scripts/explain.py`).

**The anchor is mostly implied vol.** Its weight on log implied vol is between 0.90 and 0.99 in every fold; in fold 27 implied vol accounts for 87% of the anchor's contributions and 21-day realised vol for 9%.

![Anchor weights by fold](../figs/v6/anchor_weights.png)

**The correction is small.** In fold 27 the anchor forecast has a standard deviation of 0.444 across test rows and the correction 0.025.

![Size of the correction](../figs/v6/correction_size.png)

**The regime gate did not move.** Each regime's own expert keeps a weight between 0.745 and 0.753 in all 28 folds; it started at 0.75. The experts learned nothing regime-specific.

**Inputs behind the correction.** Replacing one input block by its training average changes the correction by 0.015 (vol history), 0.012 (surface), 0.007 (returns), 0.007 (regime) and 0.001 (market state). By SHAP, the leading features are IV rank (0.0191), the regime (0.0085) and HV rank (0.0079). These are rankings of a quantity that is itself close to zero.

![Effect of each input block](../figs/v6/input_block_effect.png)

---

## 7. Overlay backtest (development window)

The overlay holds each symbol with weight target volatility ÷ forecast volatility, capped, with rule-based regime adjustments, costs, and a one-day execution lag. The table runs the same engine and rules with different volatility forecasts (`scripts/ablate_overlay.py`, 1,764 days).

| Position sizing | Sharpe | Total return | Max drawdown | Avg weight |
|---|---|---|---|---|
| V6 model | 0.885 | +119.3% | −26.6% | 0.72 |
| Anchor (HAR + implied vol, level-adjusted) | 0.884 | +118.7% | −26.7% | 0.71 |
| HAR-RV, level-adjusted | 0.943 | +130.6% | −25.1% | 0.69 |
| HAR-RV | 0.965 | +160.2% | −28.4% | 0.77 |
| Trailing 21-day volatility | 0.998 | +163.8% | −27.3% | 0.76 |
| Regime rules only, no forecast | 1.023 | +149.1% | −27.4% | 0.60 |
| True future volatility (oracle) | 1.368 | +252.2% | −22.7% | 0.76 |
| Equal-weight basket | 0.953 | +347.6% | −35.8% | |
| SPY buy and hold | 0.594 | +100.0% | −34.1% | |

- The model's overlay Sharpe is 0.058 below the level-adjusted HAR-RV overlay (bootstrap interval −0.142 to +0.027, p = 0.18) and equal to the anchor's (difference +0.001, p = 0.93). **A better forecast did not produce a better overlay.**
- The oracle row shows the overlay would benefit from a much better forecast, so the rule is not insensitive to forecast quality; the available improvement is simply too small.
- The overlay's value is a smaller drawdown than the basket (−26.6% against −35.8%), paid for with about a third of the basket's return.
- The overlay's parameters (target volatility, regime sizes, calibration constants, short variant) were tuned on this window during V4 and V5 and were not re-tuned, so these figures are optimistic. The holdout figures in Section 8 are not affected.

![Equity curve](../figs/v6/equity_curve.png)

---

## 8. Holdout (2025-04-23 to 2026-01-22)

### 8.1 Protocol

The data after 2025-04-22 was never used in V1–V6 development. The holdout is the same walk-forward carried on past fold 27 with no setting changed: three more quarterly folds (28, 29, 30), each member warm-started from its fold-27 checkpoint. Before the run:

- A rehearsal re-ran fold 27 from the fold-26 checkpoints with the same command and reproduced the saved forecast exactly.
- The claims and the pass rule below were written to `runs/liquid_core_v6_holdout/freeze.json`, together with hashes of the code, configs, data and checkpoints.
- The run was made once, into its own folder, with a guard that refuses a second run.

**Stated in advance.** Claim 1: the model has lower QLIKE than level-adjusted HAR-RV. Claim 2: the model has lower QLIKE than plain HAR-RV. A claim *holds* if the fold-mean QLIKE is lower and it is lower in at least 2 of the 3 folds. Nothing was claimed for the network against its anchor or for the overlay.

### 8.2 Forecast accuracy (3 folds, 2,590 rows, 14 symbols in every fold)

| Forecast | QLIKE | Log-MSE | R² | Folds model better | DM p (QLIKE) |
|---|---|---|---|---|---|
| **V6 model** | −4.241 | 0.094 | 0.543 | | |
| Anchor (HAR + implied vol, level-adjusted) | −4.242 | 0.093 | 0.548 | 1 of 3 | 0.72 |
| HAR + implied vol | **−4.282** | **0.059** | **0.718** | 0 of 3 | 0.0015 (reference better) |
| LightGBM | −4.258 | 0.075 | 0.656 | 1 of 3 | 0.28 |
| HAR-RV | −4.130 | 0.134 | 0.342 | 3 of 3 | 0.0001 |
| LSTM | −4.123 | 0.132 | 0.302 | 3 of 3 | 0.0001 |
| HAR-RV, level-adjusted | −4.110 | 0.184 | 0.032 | 3 of 3 | 0.0007 |
| Persistence | −4.020 | 0.173 | −0.223 | 3 of 3 | 0.0010 |
| GARCH | −3.947 | 0.309 | −0.327 | 3 of 3 | < 0.0001 |

| Fold | Test window | V6 model | Anchor | HAR-RV, level-adjusted | HAR-RV |
|---|---|---|---|---|---|
| 28 | 2025-04-23 – 2025-07-23 | −4.310 | −4.316 | −4.040 | −4.184 |
| 29 | 2025-07-24 – 2025-10-21 | −4.299 | −4.308 | −4.261 | −4.223 |
| 30 | 2025-10-22 – 2026-01-22 | −4.113 | −4.103 | −4.029 | −3.983 |

| Stated in advance | Difference | Folds | DM p | Outcome |
|---|---|---|---|---|
| Claim 1: model vs level-adjusted HAR-RV | −0.131 | 3 of 3 | 0.0007 | **Holds** |
| Claim 2: model vs HAR-RV | −0.110 | 3 of 3 | 0.0001 | **Holds** |
| No claim: model vs its anchor | +0.002 | 1 of 3 | 0.72 | No difference |

### 8.3 What the holdout showed that was not predicted

- **Plain HAR + implied vol was the best forecast.** It beat the full model in all three folds on QLIKE (p = 0.0015) and by a wide margin on log-MSE (0.059 against 0.094).
- **The level adjustment hurt.** Realised volatility came in below every forecast: the mean log error was +0.21 for the model and +0.09 for HAR + implied vol without the adjustment. The difference is the constant fitted on the training data. This matches Section 5.2: the adjustment pays in spikes, and this window had none.
- **The network added nothing**, as in development.
- **LightGBM was level with the model** on QLIKE and better on log-MSE (p = 0.011).

What carried over to unseen data is the value of implied volatility over realised-volatility history. The V6 model is a correct but unnecessarily complicated way of using it.

### 8.4 Overlay on the holdout (189 days, no claim)

| Position sizing | Sharpe | Total return | Max drawdown |
|---|---|---|---|
| V6 model | 2.25 | +21.0% | −4.7% |
| HAR-RV, level-adjusted | 2.02 | +20.1% | −5.2% |
| HAR + implied vol | 2.32 | +24.0% | −5.1% |
| Trailing 21-day volatility | 2.20 | +25.0% | −6.3% |
| Regime rules only | 2.29 | +21.5% | −5.0% |
| Equal-weight basket | 3.27 | +48.4% | −6.8% |
| SPY buy and hold | 3.13 | +30.5% | −5.1% |

The model's overlay Sharpe is 0.23 above the level-adjusted HAR-RV overlay, with a bootstrap interval of −0.07 to +0.51 (p = 0.16): no detectable difference. Nine months of a rising market cannot separate these variants. The overlay held an average weight of 0.79 and earned less than half the basket's return.

### 8.5 Caveats

- Three quarters is a short window; the forecast comparisons are significant, the overlay comparisons are not.
- The option source changes inside the window (from 2025-12), and IWM and QQQ have no samples after 2025-12-15. All 14 symbols are present in each fold.
- The last 18 trading days of data (to 2026-02-18) do not fill a whole test window and were not scored.
- Folds 29 and 30 train and validate on holdout dates that precede their own test windows, as any walk-forward does.

---

## 9. Follow-up studies on the development window

Sections 5 to 8 leave two questions open. Can the anchor be improved cheaply, by rearranging its inputs, by letting its level adjustment follow conditions (Section 9.1), or by adding the earnings calendar (Section 9.3)? And is the forecast worth anything where the payoff is direct, against the options market (Section 9.2)? The three studies below were run after the holdout was scored. They use the 28 development folds only, the holdout window was not read again, and the frozen model was not changed. Like everything else on the development window, they are evidence and not a clean test (Section 11).

### 9.1 Three changes to the anchor

Linear models were refitted on every fold with the same purge as the anchor (`scripts/probe_improvements.py`). The comparison uses 23,551 of the 23,623 development rows; the other 72 lack the 5-day change in implied vol.

| Change | What it is |
|---|---|
| Range-based volatility | Garman-Klass variance from each day's open, high, low and close, plus the squared overnight return, averaged over 5, 21 and 63 days. A less noisy reading of a day's variance than its squared return. |
| Change in implied vol | The change in 21-day implied vol over the last 5 trading days. |
| Online level correction | The constant of Section 3.1 replaced by a running average of the forecast's own errors. It uses only errors already known on the forecast day: those of forecasts made at least 21 trading days earlier. |

**Inputs.** The reference is HAR + implied vol with no level adjustment.

| Forecast | QLIKE | Log-MSE | Folds better | DM p |
|---|---|---|---|---|
| HAR + implied vol | −3.749 | 0.0997 | | |
| + range-based volatility | −3.750 | 0.0996 | 14 of 28 | 0.64 |
| Range-based terms instead of the squared-return terms | −3.750 | 0.0995 | 14 of 28 | 0.67 |
| + 5-day change in implied vol | −3.749 | 0.0997 | 10 of 28 | 0.72 |
| + both | −3.750 | 0.0996 | 10 of 28 | 0.60 |

**Level.** The reference is HAR + implied vol with the fixed constant, refitted here.

| Forecast | QLIKE | QLIKE excl. COVID fold | Folds better | DM p |
|---|---|---|---|---|
| HAR + implied vol + fixed constant | −3.805 | −3.976 | | |
| HAR + implied vol + online correction | −3.806 | −3.975 | 10 of 28 | 0.84 |
| All inputs + fixed constant | −3.806 | −3.976 | 13 of 28 | 0.51 |
| All inputs + online correction | −3.807 | −3.974 | 9 of 28 | 0.64 |

The online correction has two settings: what it averages (the log error, or the variance ratio that QLIKE rewards) and how fast old errors fade. Both were chosen on 32 earlier 63-day windows (2010-04-09 to 2018-04-11) and applied to the development folds unchanged.

- **None of the three changes helps.** Every difference is 0.002 or less and no test comes near significance.
- **The online correction chose to be the constant.** On the earlier windows the best setting was the variance ratio with no fading, which is the long-run average. Faster settings were worse on the earlier windows and on the development folds: a 21-day half-life scores −3.769, 252 days −3.788, no fading −3.806. Averaging the log error instead is better than no adjustment (−3.762, 18 of 28 folds, p = 0.012) but worse than the constant.
- **Errors are known too late.** A forecast's error is known 21 trading days after it is made. The forecast's daily average error has an autocorrelation of 0.95 at one day and 0.77 at five days, and 0.06 at 21 days.
- **The level error is real, and past errors do not predict it.** Giving each test fold its own best constant would score −3.925, 0.120 better than the fixed constant. That uses the fold's outcomes, so it is a bound and not a forecast. The best constant has a correlation of −0.05 with the previous fold's. Its median is 0.06; the largest values are 0.92 in the COVID fold and 0.43 in fold 27 (January to April 2025).

With price history and implied vol as inputs, HAR + implied vol + a constant is what a linear forecast can do. What remains is the level in shock quarters.

### 9.2 Trading the forecast against implied volatility

The overlay of Section 7 uses the forecast only to scale a long stock position. A more direct test trades the forecast against the volatility that options already price: buy options where the forecast is above implied vol, sell them where it is below (`scripts/variance_premium_study.py`).

**The trade.** For each development forecast, one at-the-money straddle (a call and a put on the strike nearest the stock price) on the expiry closest to 30 calendar days. It is opened at the close of the next trading day and held to expiry, delta-hedged at every close. The forecast's own day is not traded, because its quotes are inputs to the forecast and a stale quote would look like a bargain. The hedge uses Black-Scholes deltas at the vol implied by the entry price, with no interest and no dividends. A long hedged straddle earns about its vega times (realised vol − implied vol), so its return on the premium is close to realised vol ÷ implied vol − 1.

| | |
|---|---|
| Trades | 23,540, on 1,761 days (83 of the 23,623 forecasts have no usable straddle the next day or no implied vol) |
| Life of a trade | median 30 calendar days, 21 trading days |
| Implied vol at entry | median 27% |
| Premium | median 6.3% of the stock price |
| Quoted half-spread | median 1.7% of the premium, mean 2.7%; by name the median runs from 0.4% (SPY) to 4.0% (AVGO) |
| Stock traded by the hedge | 2.7 times the stock price over the life of a trade |

**Books.** *Sell all* sells every straddle with equal premium and uses no forecast. *Long/short* buys, each day, the names whose forecast is above the day's median relative to implied vol and sells those below it, half the premium on each side. *Timing* buys a name when its forecast is above its implied vol and sells it otherwise. Implied vol is the 21-day at-the-money level on the forecast day, the number the forecasts themselves see.

**Costs.** A straddle held to expiry pays the option spread once, and the hedge pays on every dollar of stock it trades.

| Level | Option spread paid | Hedge cost | Mean cost per trade |
|---|---|---|---|
| Low | half of the quoted half-spread | 1 bp | 1.8% of the premium |
| Medium | half of the quoted half-spread | 7 bps (the overlay backtest's stock cost) | 4.5% |
| High | the whole quoted half-spread | 7 bps | 5.9% |

**Result.** Mean profit of a day's trades, in % of the premium traded. The t-statistic is for the figure before costs (HAC with 27 lags, because the trades of neighbouring days overlap).

| Book | Before costs | t | Low | Medium | High |
|---|---|---|---|---|---|
| Sell all | −0.32 | −0.2 | −2.14 | −4.85 | −6.22 |
| Long/short, V6 model | +0.75 | 1.4 | −1.08 | −3.77 | −5.15 |
| Long/short, anchor | +1.34 | 2.5 | −0.49 | −3.18 | −4.56 |
| Long/short, HAR-RV, level-adjusted | +0.63 | 1.3 | −1.20 | −3.90 | −5.28 |
| Long/short, trailing 21-day volatility | +1.11 | 2.0 | −0.72 | −3.42 | −4.81 |
| Timing, V6 model | −0.48 | −0.4 | −2.30 | −5.01 | −6.38 |
| Timing, anchor | −0.86 | −0.6 | −2.69 | −5.39 | −6.77 |
| Long/short, true future volatility (oracle) | +12.90 | 23.1 | +11.07 | +8.37 | +6.99 |

- **Before costs there is a small edge in ranking names.** Only the anchor and trailing volatility are distinguishable from zero. The daily rank correlation across names between forecast minus implied vol and the straddle's return is 0.025 for the model (p = 0.29), 0.053 for the anchor (p = 0.02), 0.055 for HAR-RV and for trailing volatility, and 0.70 for the oracle.
- **No cost level leaves a profit.** The best book earns 1.3% of the premium before costs, and the cheapest level costs 1.8%.
- **The network is worse than its anchor here.** The Sharpe ratio of the daily profit before costs is 0.55 for the model's long/short book and 1.04 for the anchor's; the paired bootstrap interval for the difference is −0.99 to −0.03 (p = 0.03). This is one of five such comparisons, and at low costs the interval includes zero (−0.96 to +0.08), so it is weak evidence. It points the same way as Sections 5.2 and 8.
- **Timing does not help.** The model's forecast is above implied vol on 77% of trades and the anchor's on 88%, while realised vol ended above implied vol on 40%. The level adjustment aims at the average variance, which sits above the typical outcome, so as a trading signal it leans towards buying.
- **Selling volatility earned nothing in this window.** The median trade paid the seller 4.0% of the premium, but the mean is slightly against the seller. By year of the forecast, before costs: +6.0% (2019), +7.0% (2021) and +5.6% (2023), against −5.9% (2018), −0.9% (2020), −5.5% (2022), −2.6% (2024) and −25.9% for January to April 2025. Sellers were paid on IWM (5.1% per trade), AMZN (3.8%), META, QQQ and SPY; buyers on AVGO (5.9%), NVDA (3.5%) and GOOGL (2.7%).
- **The test is sensitive to forecast quality.** A perfect forecast earns 12.9% per trade before costs and 7.0% at the highest costs, and is profitable on 98% of days. The best real forecast captures about a tenth of that. The overlay, by comparison, moves from a Sharpe of 0.89 to 1.37 with a perfect forecast.

Two checks on the mechanics: across all trades the long straddle's return has a rank correlation of 0.82 with realised vol ÷ implied vol − 1 (means +0.4% and +1.1%), and sizing by vega instead of premium gives the same picture (long/short before costs: model +0.27 vol points, anchor +0.55, oracle +3.95; at low costs −0.30, −0.03 and +3.38).

**Caveats.**

- The pricing has no interest, dividends or early exercise. Financing the premium at 5% would cost about 0.4% of it over a month.
- Quotes are end-of-day. The daily profit values each open straddle at its entry vol, so the Sharpe ratios are approximate; the per-trade totals do not depend on that.
- With 14 names, a long/short book holds six or seven a side.
- The rules, the contract choice and the medium and high cost levels were fixed before the first run. The low level was added after it, when the 7 bps stock cost turned out to make the hedge alone cost 3% of the premium, more than the option spread.
- Trades opened for the last month of forecasts expire as late as 2025-05-23, so they use stock prices after the development window, as the forecast targets do. No holdout forecast is used.

### 9.3 The earnings calendar

Sections 9.1 and 9.2 use price history and implied vol only. The earnings calendar is information of a different kind: a single stock's largest move of the quarter falls on a day that is known in advance, and price history cannot say whether that day lies inside the next 21 (`scripts/probe_earnings.py`). Announcement times for the 11 single stocks come from Yahoo Finance; the three ETFs have none. Three flags are added to the linear models of Section 9.1: an earnings reaction day in the next 21 sessions, in the last 5, and in the last 21. The reaction day is the announcement day for a release before the close and the next session otherwise. The flags use the dates the announcements were actually made on, which a forecaster knows only approximately three weeks ahead. That favours the flags.

On single stocks, earnings are ahead on 34% of the 18,337 development rows, and realised vol is then 16% higher (mean log target −2.330 against −2.474). The comparison uses 23,622 of the 23,623 development rows, so the references differ from those of Sections 5.5 and 9.1 in the third decimal. Each model with flags is compared with the row above it.

| Forecast | QLIKE, all rows | Folds better | DM p | QLIKE, single stocks | Folds better | DM p |
|---|---|---|---|---|---|---|
| HAR (price history only) | −3.619 | | | −3.410 | | |
| HAR + earnings flags | −3.635 | 21 of 28 | 0.03 | −3.436 | 21 of 28 | 0.002 |
| HAR + implied vol | −3.750 | | | −3.550 | | |
| HAR + implied vol + earnings flags | −3.749 | 9 of 28 | 0.16 | −3.552 | 12 of 28 | 0.40 |
| HAR + implied vol + fixed constant | −3.806 | | | −3.602 | | |
| HAR + implied vol + earnings flags + fixed constant | −3.805 | 9 of 28 | 0.23 | −3.603 | 9 of 28 | 0.83 |

- **The calendar is real information.** Without implied vol the flags improve the forecast in 21 of 28 folds. The price-only model is 0.16 log points too low when earnings are ahead and 0.11 too high in the five sessions after an announcement; with the flags those errors are −0.02 and −0.03.
- **Option prices already contain it.** With implied vol in the model the flags add nothing, on all rows or on single stocks alone. The fitted weight on "earnings ahead" is 0.19 without implied vol and 0.01 with it. Letting the weights on implied vol and on trailing vol differ around earnings does not help either (−3.748 on all rows, −3.551 on single stocks).
- **What is left is small.** With implied vol the mean log error is −0.023 when earnings are ahead and −0.060 when they are not, a difference of 0.04 log points, against 0.16 in the other direction for the price-only model. The flags leave it almost unchanged (−0.025 and −0.056).

This is the finding of Sections 5.5 and 9.1 from a third direction: what is publicly known on the forecast day about the next 21 days is already in the at-the-money implied vol.

---

## 10. Corrections to the V5 report

Each row quotes or paraphrases `reports/V5_Research_Report.md` and gives what the saved V5 outputs show. The V5 report itself is left as written, with a notice at its top.

| V5 report | What the outputs show |
|---|---|
| §3.3, §8: excluding the COVID fold, V5's QLIKE of −4.02 is "comfortably ahead of all baselines" | The fold was excluded for the model only. Excluding it for every forecast: HAR-RV −4.050, LightGBM −4.037, persistence −4.036, **V5 −4.022**, LSTM −3.919, GARCH −3.761. V5 is fourth of six. |
| §3.1: "HAR-RV is the strongest univariate baseline" on QLIKE | Over all folds persistence (−3.775) and the LSTM (−3.818) both have lower QLIKE than HAR-RV (−3.703). V5 (−3.594) is ahead of GARCH only. V5 beats HAR-RV in 15 of 28 folds on QLIKE and 14 of 28 on log-MSE. |
| §3.2, §8: Mincer-Zarnowitz slope 1.035 is "near-perfect calibration", and F = 727.9 "confirms the forecast carries statistically significant information" | The F-test's null hypothesis is intercept 0 and slope 1. F = 727.9 with p ≈ 0 **rejects** calibration. |
| Abstract: V5 removes V4's "over-forecast bias" | §1.1 of the same report calls it an under-forecast, and the reported bias (−0.012) is an under-forecast. |
| Abstract: max drawdown −27.4%, return 9.0% | Those belong to the flat variant of the short overlay. The reported run (model-argmax short) has −26.4% and 9.1% (§6.2 and `summary.json`). |
| §6.4 text: bull_volatile Sharpe "+0.202, from 0.451 to 0.653" | The table above it and `summary.json` say 0.763 (+0.312). |
| §6.2: Sharpe 0.555 against 0.423 for buy and hold (+31%); total return 71.9% against 67.9% | The engine compounded log returns as simple returns and traded on the signal's own close. Corrected, same rules: overlay Sharpe 0.727, +108.9%, max drawdown −24.4%; equal-weight basket 0.649, +149.2%, −37.9%. The overlay returned less than the basket, with a smaller drawdown. |
| §6: the model's forecast drives the overlay's edge | The same overlay sized by HAR-RV scores 0.794 and by trailing volatility 0.801, against 0.727 with the V5 forecast (bootstrap p = 0.31 against HAR-RV). The forecast did not help. |
| §6.5: the model-argmax short "strictly dominates" | With the corrected engine the overlay scores 0.743 without the short and 0.727 with it. The variant was also chosen among five on the test window. |
| §4.1: regime accuracy 37.7% | The report's own table shows the largest class is 38.3% of rows; always guessing it scores higher. The label is also known on the forecast date. |
| §4.1: tail AUC 0.560 | Undefined in 7 of 28 folds (one class only); the figure is the mean of the other 21. |
| §5.4: expert_0 (bull_quiet) at −2.495 is the "lowest vol forecast", expert_3 (bear_volatile) at −3.232 the "highest" | These are logs: −2.495 is the highest forecast and −3.232 the lowest. The ordering is the reverse of the one described. |
| §5.3: the T-bill rate is "the dominant gating signal" and reflects the rate environment | The rate is about 0 in every training year before 2022 and about 5% in 2023. It separates calendar periods; V6 removes it. |
| §2.1: six surface channels are "put/call IV at 1M, 3M, 6M" | The channels are implied vol, bid-ask spread, observation mask, staleness, delta and vega on a 12 × 20 grid. |
| Abstract, §3: 14-symbol universe from April 2018 | Seven symbols until mid-2020, nine until mid-2022, twelve until mid-2024 (Section 1.1). |

The spot-price and compounding errors are in code shared with V4, so the V4 report's inputs and backtest figures are affected in the same way.

---

## 11. Limitations

- **The development window is not clean.** It was the test window of V1–V5, and V6's design came out of an audit of results on it. That is why the holdout was kept and run once.
- **The network is not justified by these results.** A 123,387-parameter model reproduces a five-coefficient regression. Nothing here shows that the surface beyond the at-the-money level contains forecastable information at a 21-day horizon; nothing rules it out either.
- **The level adjustment is a constant.** It is fitted on the whole training history and applied in all conditions. It helped in the development window because of one quarter and hurt in the holdout. Replacing it with a running average of the forecast's past errors did not help (Section 9.1).
- **The overlay is not shown to benefit from forecasting.** Its parameters were tuned on the development window in earlier versions, and regime rules alone do as well as any forecast.
- **The follow-up studies are not clean tests.** They were run on the development window after the holdout had been seen, and the holdout was not used for them. The trade study prices options without interest, dividends or early exercise, uses end-of-day quotes, and ranks only 14 names (Section 9.2). The earnings flags use actual announcement dates from a single source (Section 9.3).
- **One universe, one horizon.** Fourteen large US names, 21 trading days.
- **Uneven history.** Symbols enter between 2008 and 2022; the earliest training years contain six of the fourteen names.

---

## 12. Conclusions

| Question | Answer |
|---|---|
| Does V6 forecast better than V5? | Yes: −3.981 against −3.594 on the same rows, 26 of 28 folds, p = 0.018. |
| Does V6 beat HAR-RV? | Yes, in development (27 of 28 folds) and in the holdout (3 of 3), significant in both. |
| Why? | Implied volatility and corrected data. HAR + implied vol alone gives nearly all of it. |
| Does the neural network help? | No. Its correction is not distinguishable from zero in either window. |
| Does the level adjustment help? | In volatility spikes. It cost accuracy in the calm holdout, where plain HAR + implied vol was best. |
| Does a better forecast improve the overlay? | No evidence in either window. |
| Do range-based volatility, the change in implied vol or an online level correction improve the anchor? | No. All three tie with HAR + implied vol + a constant (Section 9.1). |
| Does the earnings calendar improve the anchor? | No. It improves HAR on price history in 21 of 28 folds and adds nothing once implied vol is in the model (Section 9.3). |
| Is the forecast worth trading against implied volatility? | Not after costs. Ranking names earns about 1% of the premium per trade before costs; the cheapest cost level is 1.8% (Section 9.2). |
| Did the frozen claims survive the holdout? | Both did. |

**What came next.** V7 (`reports/V7_Research_Report.md`) changed the question instead of the inputs: a 5-day horizon, option volume and open interest, and a second unseen window in 2026, with every test and decision rule written down before it was run.

**Next steps, as ideas rather than results.** Rearranging price history and implied vol gives nothing more (Section 9.1), and the earnings calendar is already in option prices (Section 9.3). A better forecast therefore needs information that options do not already price, which is a high bar. Candidates are realised measures from intraday prices, or a surface encoder pretrained on unlabelled surfaces from many more tickers. Each should have to beat the anchor on validation before it is used. The straddle trade of Section 9.2 pays a perfect forecast 13% of the premium per trade, so it is a more sensitive test for such a forecast than the overlay. For trading, the level of the forecast should target the average of volatility, not of variance.

---

## Appendix: reproducing the numbers

| Step | Command | Output |
|---|---|---|
| Build the data | `make data-liquid-v6` | `data/liquid_core_v6/` |
| Probe | `make probe-liquid-v6` | `runs/probe_surface_factors_v6/` |
| Train 28 folds | `make train-liquid-v6` | `runs/liquid_core_v6/` |
| Forecast metrics and tests | `make evaluate-liquid-v6` | `outputs/evaluation/` |
| Overlay comparison | `make ablate-liquid-v6`, `make backtest-liquid-v6` | `outputs/ablation_vs_*/`, `outputs/backtest/` |
| Explanations and figures | `make explain-liquid-v6`, `make figures-liquid-v6` | `outputs/explain/`, `figs/v6/` |
| Holdout (runs once) | `make holdout-liquid-v6`, `make holdout-score-liquid-v6` | `runs/liquid_core_v6_holdout/` |
| Three changes to the anchor (Section 9.1) | `make probe-improvements-liquid-v6` | `runs/probe_improvements/` |
| Straddle trade (Section 9.2) | `make variance-premium-liquid-v6` | `runs/variance_premium/` |
| Earnings calendar (Section 9.3) | `make probe-earnings-liquid-v6` | `runs/probe_earnings/` |

The earnings dates are saved in `runs/probe_earnings/earnings_dates.parquet`. Parquet files are not in git, so on a fresh clone `make probe-earnings-liquid-v6 FETCH=1` downloads them again, and Yahoo Finance may have revised its history since the run reported here.

The holdout's protocol and file hashes are in `runs/liquid_core_v6_holdout/freeze.json`, and its outcome in `result.json` beside it.

*Report written December 2026. Development window 2018-04-12 to 2025-04-22; holdout 2025-04-23 to 2026-01-22. Universe: liquid_core (14 symbols).*
