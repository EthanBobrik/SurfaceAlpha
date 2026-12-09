# SurfaceAlpha V7 — Research Report
**liquid_core universe | Six pre-registered hypotheses on the development folds (2018-04-12 to 2025-04-22) | A second unseen window in 2026 | December 2026**

---

## Abstract

V6 ended with a forecast that beats HAR-RV and a clear reason why: the 30-day implied volatility. Everything tried on top of it at the 21-day horizon tied with it, and the straddle trade built on it lost money after costs. V7 does not add more inputs to that question. It asks a different one (a 5-day horizon), uses data that are not prices (option volume and open interest), and tests the two V6 results that matter on a second window no forecast had been scored on.

Before any experiment, the hypotheses, the tests, the decision rule and the budget were written to `runs/v7/preregistration.json`. Six hypotheses were allowed; every variant that was run is listed in `runs/v7/ledger.json`.

| | Question | Verdict |
|---|---|---|
| H1 | Do earnings flags improve a 5-day forecast that already has the 30-day implied vol? | INCONCLUSIVE (gain 0.012, corrected p = 0.07) |
| H2 | Does the shape of the surface (skew, butterfly, slope) improve it? | NO GAIN |
| H3 | Do the flags still help once a 7-day implied vol is in the model? | NO GAIN |
| H4 | Do four option-flow features (volume, open interest, gamma) improve it? | NO GAIN |
| H5 | Does the network beat its anchor at 5 days? | NOT RUN (gated on H2) |
| H6 | Does a model trained to rank names beat the anchor's ranking? | NOT RUN (gated on H4) |

No hypothesis was kept. The one positive finding is a comparison that was pre-registered as a side result of H3, not as one of the six: at 5 days a 7-day implied vol improves the forecast by 0.036 in QLIKE over HAR plus the 30-day implied vol (26 of 28 folds, p < 0.0001), and once it is in the model the earnings flags add nothing. The earnings effect that H1 measures is real, and option prices of the matching maturity already contain it.

<!-- SECOND-HOLDOUT-ABSTRACT -->
On the second holdout, three folds from 2026-01-23 to 2026-10-22 frozen before their data were scored, the 30-day implied vol beats HAR again: CONFIRMED, better in all three folds. The anchor's level constant is CONSISTENT (right sign, 2 of 3 folds, not significant), which is weak evidence. One departure from the frozen plan is reported in Section 4.4: the second source lacks four trading days altogether, and those days were left out by a rule changed before any 2026 forecast was scored.

---

## 1. What was fixed before anything was run

### 1.1 Three layers of data

| Layer | Dates | Used for |
|---|---|---|
| Earlier windows | 32 windows of 63 trading days, 2010-04 to 2018-04 | Every choice and refinement |
| Development folds | The 28 V6 folds, 2018-04-12 to 2025-04-22 | One test per hypothesis |
| Second holdout | Folds 31 to 33, the 189 trading days after 2026-01-22 | One run of the frozen claims |

The first holdout (2025-04-23 to 2026-01-22) was spent by V6 and is not scored or used for any choice here. A guard in the shared loader drops every sample dated after 2025-04-22 unless a later end is passed by name, and each new feature builder has a test that deleting later data does not change its earlier values.

### 1.2 The decision rule

Every comparison uses per-sample QLIKE on the same rows for both sides, each side with its own level constant fitted on its training rows. The gain is the mean over days of reference loss minus candidate loss. Its p-value is the panel Diebold-Mariano test with 20 lags, Holm-corrected over the six hypotheses (one that is not run counts as p = 1).

| Verdict | Condition |
|---|---|
| KEPT | Corrected p < 0.05 with the candidate better; gain at least the floor; gain still positive without the COVID fold and in each half of the folds |
| NO GAIN | Gain plus 1.96 standard errors is below the floor |
| INCONCLUSIVE | Anything else |

The floor is 5% of what the 30-day implied vol itself adds over HAR at the same horizon and on the same rows. The number of folds won is reported and decides nothing: in V6 the network's null result won 18 of 28 folds and the level constant, the largest gain, won 14.

### 1.3 Budget

Six hypotheses, at most two network retrains, one run on the 2026 data. Two of the six were gated: the network is retrained at 5 days only if the surface's shape is not NO GAIN (H2), and the ranking model is run only if the flow features are KEPT (H4). Both gates closed, so no network was trained for V7.

---

## 2. Two measuring sticks

Both were computed from saved V6 forecasts before the first V7 experiment.

### 2.1 What 28 folds can detect

The smallest gain that a two-sided 5% test finds with 80% power, from the standard error of each V6 comparison at 21 days. The last column uses 5%/6, the level a hypothesis faces after correction.

| Comparison (21 days) | Gain | Detectable at 5% | Detectable at 5%/6 |
|---|---|---|---|
| Implied vol over HAR | 0.132 | 0.113 | 0.140 |
| The level constant | 0.056 | 0.082 | 0.102 |
| Earnings flags on a price-only model | 0.016 | 0.020 | 0.025 |
| Earnings flags on top of implied vol | −0.001 | 0.0025 | 0.0031 |

An input added to the implied-vol model is measured about thirty times more precisely than the level constant, because both sides of that comparison share most of their error. That is why a NO GAIN verdict is possible at all: the tests of Section 3 can rule out gains above the floor.

### 2.2 How often three folds pass by luck

The second holdout has three folds. The rule for it (CONFIRMED: right sign and significant; CONSISTENT: right sign and better in 2 of 3 folds) was applied to all 26 runs of three consecutive development folds, as they are and with each comparison's mean difference removed (no effect).

| Comparison | CONFIRMED | CONSISTENT | NOT CONFIRMED |
|---|---|---|---|
| G1 anchor vs level-adjusted HAR-RV | 58% | 42% | 0% |
| G1 with no effect | 0% | 23% | 77% |
| G2 level constant on HAR + implied vol | 8% | 50% | 42% |
| G2 with no effect | 0% | 15% | 85% |
| Known null: network vs its anchor | 8% | 38% | 54% |

Three folds confirm only large effects. CONSISTENT is weak evidence: a comparison with no effect reaches it in 15 to 23% of runs.

### 2.3 The break-even band of the straddle trade

V6's straddle study left a question open: how much better would a forecast have to rank names before the trade covers its costs? The saved trades (23,541) were re-priced with forecasts of known skill, made two ways: by blending the anchor's signal toward the perfect forecast's, and by adding noise to the perfect forecast's.

| Cost level | Rank IC needed to break even |
|---|---|
| None | below 0.03 (every forecast tried covers it) |
| Low (half the quoted half-spread, 1 bp per hedge trade) | 0.08 to 0.09 |
| **Medium (half the quoted half-spread, 7 bps per hedge trade)** | **0.22** |
| High (the full half-spread, 7 bps) | 0.29 |

The anchor's rank IC is 0.053, HAR-RV's 0.055 and the V6 model's 0.025. At the medium cost level, which was fixed as the primary one, the trade needs about four times the ranking skill that any of these forecasts has. This is the bar H6 would have had to clear.

---

## 3. Results on the development folds

All four tested hypotheses are at 5 days. The 5-day target is the log of realised volatility over the next 5 trading days; it reproduces the stored 21-day target to 2 × 10⁻⁷ when computed at 21 days, and the probe reproduces V6's earnings study exactly at that horizon. At 5 days the 30-day implied vol adds 0.163 in QLIKE over HAR, so the floor is 0.008.

### 3.1 The verdicts

| | Candidate vs reference | Rows | Gain (s.e.) | p | Holm p | Gain + 1.96 s.e. | Floor | Folds better | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| H1 | flags + group constants vs HAR + IV | 23,622 | 0.0125 (0.0050) | 0.012 | 0.072 | 0.0222 | 0.0082 | 22/28 | INCONCLUSIVE |
| H2 | slope, skew, butterfly vs HAR + IV | 23,601 | 0.0002 (0.0019) | 0.91 | 1 | 0.0040 | 0.0082 | 13/28 | NO GAIN |
| H3 | flags vs HAR + IV + 7-day IV | 23,601 | −0.0007 (0.0011) | 0.50 | 1 | 0.0014 | 0.0085 | 15/28 | NO GAIN |
| H4 | four flow features vs HAR + IV | 23,559 | 0.0026 (0.0028) | 0.35 | 1 | 0.0081 | 0.0082 | 17/28 | NO GAIN |
| H5 | network vs its anchor at 5 days | | | | 1 | | | | NOT RUN |
| H6 | ranking model vs the anchor's ranking | | | | 1 | | | | NOT RUN |

### 3.2 H1: earnings flags at 5 days

The candidate adds three flags (earnings in the next 5 trading days, in the last 5, in the last 21) and, by the one refinement allowed, separate level constants for rows with and without earnings ahead. That refinement was chosen on the earlier windows, where it lowered the candidate's QLIKE by a hair (−5.87486 against −5.87447).

- Gain 0.0125, positive without the COVID fold (0.0156) and in both halves of the folds (0.0051 and 0.0200), above the floor. The uncorrected p-value is 0.012; corrected for six hypotheses it is 0.072. The verdict is INCONCLUSIVE.
- The variant with a single level constant has p = 0.0074, which survives the correction (0.044), and it meets every other KEPT condition too. It is not the registered candidate, because the rule fixed in advance picked the other one on the earlier windows. It is recorded in the ledger as descriptive and not switched to.
- On a model without implied vol the flags are worth far more: 0.048 (p < 0.0001). As at 21 days, most of what the calendar knows is already in option prices; unlike at 21 days, the 30-day implied vol leaves a remainder.

The pre-registration said in advance that this remainder would not be evidence against the options market: a 30-day implied vol spreads an earnings day over a month, and a 5-day target concentrates it. H3 is the test of that reading.

### 3.3 H2: the shape of the surface

Term slope, skew and butterfly together change QLIKE by 0.0002 (s.e. 0.0019). The upper bound, 0.0040, is below the floor: NO GAIN. Skew and butterfly without the slope give the same 0.0002. The shape of the surface carries no forecast of 5-day realised volatility beyond the level of implied vol, which closes the gate on H5: there was no reason to expect a network reading the whole surface to beat a linear model that gains nothing from its three main shape factors.

### 3.4 H3: a 7-day implied vol answers H1

A constant-maturity 7-day at-the-money implied vol was built from the raw option files (expiries 1 to 60 days out, the canonical quote filters). It exists for 99.9% of development rows.

| Model (5 days, 23,601 rows) | QLIKE |
|---|---|
| HAR | −5.2993 |
| HAR + 30-day IV | −5.4024 |
| HAR + 30-day IV + earnings flags | −5.4145 |
| HAR + 30-day IV + 7-day IV | −5.4380 |
| HAR + 30-day IV + 7-day IV + earnings flags | −5.4373 |

- With the 7-day implied vol in the model the flags change QLIKE by −0.0007 (s.e. 0.0011); the upper bound 0.0014 is below the floor 0.0085. NO GAIN.
- The 7-day implied vol itself adds 0.0355 (s.e. 0.0052, p < 0.0001) over HAR + 30-day IV, positive without the COVID fold (0.0346) and in both halves (0.0280 and 0.0432), better in 26 of 28 folds. This comparison was pre-registered as a side result of H3. It is outside the family of six, so it carries no KEPT verdict, but its p-value would survive any correction used here.
- Where the gain comes from (descriptive, from the saved forecasts): the 6.2% of rows with earnings in the next 5 days carry 45% of it. On those rows the 7-day implied vol is worth 0.259 per row and the flags 0.241; on the other 93.8% it is worth 0.021 and the flags −0.003. The short-dated options price the announcement about as well as knowing its date does, and they also carry information on ordinary days, which the calendar cannot.

This input cannot be taken to the 2026 window: the second option source lists no expiry under 10 days.

### 3.5 H4: option flow

Four features, fixed in advance and tested as one block: net gamma share (call minus put open-interest gamma over their sum), put/call volume over 5 days, option volume against its 63-day average, and volume over open interest. Open interest on a day already reflects trading up to the day before, so every feature is known on the forecast day. The horizon was chosen on the earlier windows, where the block lost at both (−0.0009 at 5 days, −0.0031 at 21); 5 days was the less bad.

On the development folds the gain is 0.0026 (s.e. 0.0028, p = 0.35). It is positive in the first half of the folds (0.0084) and negative in the second (−0.0030). The upper bound, 0.0081, is under the floor of 0.0082 by a margin that should not be read as decisive; the plain statement is that nothing was found. No development row has a flow feature more than 5 standard deviations from its mean, so the result is not driven by outliers. With H4 not KEPT, the gate on the ranking model (H6) closed: a ranking model on the anchor's own inputs is nearly the anchor.

One flaw was found after scoring. Option volume is counted in contracts and was not adjusted for stock splits. The development folds hold eight splits (AAPL 2020, TSLA 2020 and 2022, NVDA 2021 and 2024, AMZN and GOOGL 2022, AVGO 2024). After each, the volume-against-its-63-day-average feature shows a surge for up to 63 trading days that is only the split. Volume over open interest is off for about 5 trading days, while its 5-day volume window mixes counts from before and after the split, and net gamma share jumps on the split day itself. Put/call volume shows no visible effect. The verdict stands as scored under the registered rule. The flaw adds noise to one feature, which works against finding a gain.

A second flaw was also found after scoring. The 5- and 63-day windows counted rows of the raw file, not trading days, so in the early years they reached across holes in the file (GOOGL from 2009 to 2014, AAPL from 2012 to 2013). That changed 124 feature rows, all before July 2014. The code now starts a window again after a hole. Rerun that way (`runs/v7/probe_flow_holes_fixed/report.json`, a ledger entry of its own), H4 stays NO GAIN: the gain is 0.0026, the upper bound 0.0081 against a floor of 0.0082, and 5 days is still the less bad horizon. Every number printed above rounds the same or moves by one in its last digit (the first-half gain becomes 0.0083; p becomes 0.353, still printed 0.35). The numbers above are the registered run's.

### 3.6 What the four results say together

At 21 days V6 found that the 30-day implied vol contains everything tried on top of it. At 5 days the same holds with the maturity matched: the 7-day implied vol contains the earnings calendar, the surface's shape adds nothing, and four measures of option flow add nothing detectable. The only inputs that improved a forecast in either version are implied vols of the right maturity.

---

## 4. The second holdout

Three folds of 63 trading days after the first holdout had never been scored. The two V6 results that matter were frozen before any of their 2026 forecasts existed, and are run once.

### 4.1 A second option source, and a bridge to it

The first option source went offline in 2026. The 2026 chains come from a second, public one (DoltHub, `post-no-preference/options`). It carries 12 of the 14 symbols (not QQQ or IWM), three expiries a day until December 2025 and four after, 10 to 66 days out, and no volume or open interest. A claim is fair only if its inputs are built by one function from data both periods have, so both sources go through the same steps:

- **One expiry per band.** Each day keeps the expiry closest to 14, 28, 42 and 56 calendar days out, within 14–20, 21–34, 35–45 and 46–66 days; every other expiry is dropped. The bands were read off the expiry dates the second source lists, with no price or implied vol looked at. In the bridge quarter the rule keeps 92.5% of the second source's expiries; what it drops is its 10–13-day expiries, as no claim uses expiries under 14 days.
- **The same implied vol.** `log_iv21` is built by the function the canonical tables use, after the canonical quote filters.

The bridge check fetched the last development quarter (2025-01-22 to 2025-04-22) from the second source and compared its `log_iv21` with the first source's on the 755 symbol-days both have. The second source is lower by −0.0063 on average, with a mean absolute difference of 0.0138; 89% of symbol-days agree within 0.03, the tolerance registered for the mean. It passes. Cutting the first source to the bands moves its own value by 0.0060 in mean absolute terms, so the cut costs little.

### 4.2 What is claimed

Both claims are linear models at 21 days, refit per fold on every row dated at least 22 trading days before the test window, scored by per-sample QLIKE on the rows both sides have.

| Claim | Candidate | Reference | Development gain | Folds better |
|---|---|---|---|---|
| G1 | HAR + 30-day IV + level constant | HAR + its own level constant | 0.0919 (s.e. 0.0205) | 26 of 28 |
| G2 | HAR + 30-day IV + level constant | HAR + 30-day IV | 0.0530 (s.e. 0.0269) | 16 of 28 |

G1 is a replication. V6's "level-adjusted HAR-RV" is, here, the four HAR terms with their own QLIKE level constant, refit per fold; the claim is that the 30-day implied vol beats it. G2 is the first stated test of the level constant on the anchor: the first holdout showed the constant hurting there, which was noticed after the fact. G3 (earnings flags at 5 days) was registered only if H1 was KEPT, so it is not tested. Nothing is claimed for the network or the trade.

The development evidence was recomputed the way the 2026 data will be built: 12 symbols, one expiry per band. The rule for three folds (CONFIRMED: right sign and |DM| above the fixed-b critical value, about 2.29; CONSISTENT: right sign and better in 2 of 3 folds) was applied to every run of three consecutive development folds:

| Claim | CONFIRMED | CONSISTENT | NOT CONFIRMED |
|---|---|---|---|
| G1 as it is | 73% | 27% | 0% |
| G1 with no effect | 0% | 23% | 77% |
| G2 as it is | 12% | 46% | 42% |
| G2 with no effect | 0% | 15% | 85% |

If G1's effect holds at its development size, three folds should confirm it. G2's development gain is only just significant (p = 0.0485) and small against three folds of noise: NOT CONFIRMED would be unsurprising even if it were real, and CONSISTENT is reached 15% of the time by a comparison with no effect.

### 4.3 Folds, coverage and the lock

The folds are fixed by the market calendar, whatever days a download holds:

| Fold | Test days |
|---|---|
| 31 | 2026-01-23 to 2026-04-23 |
| 32 | 2026-04-24 to 2026-07-24 |
| 33 | 2026-07-27 to 2026-10-22 |

The chains are downloaded to the last fold day and the prices to 2026-11-20, the last day the 21-day target of 2026-10-22 needs. Before any forecast is scored the run stops if a symbol lacks a price on a trading day or has one on a closed day, if an adjusted close is missing or not positive, if the two price downloads disagree by more than 0.002 in log return on a shared day, if a fold day has rows for fewer than half the symbols, or if more than 5% of the folds' symbol-days have no row. On the days of the second source already on disk, 12 of 756 symbol-days have no row (1.6%), never a whole day.

`runs/liquid_core_v7_holdout/freeze.json` holds the claims, the folds, the rules, the package versions and the hashes of every project module the run loads, the configs, the pre-registration, the bridge report and the 14 input files. Its own hash is in its ledger entry. The run refuses to start if any of these differ, if the freeze file was edited by hand, or if a result already exists (as a file or in the ledger). Every attempt is logged before its first download; an attempt that stops before scoring may be repeated, and only one can be scored. Four hashed files changed after the run, in a code review: `src/volregime/utils/ledger.py` now writes to a temporary file and swaps it in, so a failed write cannot empty the ledger; `scripts/holdout_v7.py`, `scripts/bridge_check.py` and `src/volregime/data/linear_panel.py` were tidied (shared constants moved into one place, an unused option removed). None changes a number, but their hashes no longer match `freeze.json`. The versions that ran are kept in `runs/liquid_core_v7_holdout/frozen_code/`, and each matches its frozen hash.

### 4.4 Departures from the pre-registration

1. The pre-registration said the 2026 data would not be downloaded until the candidates were frozen. Chains to 2026-03-20 and prices to 2026-03-19 were already on disk from the V6 download of March 2026. Before the freeze, three things were read from that segment: the days to expiry of the listed expiries (to set the bands), the rows per day (against the API's limit of 1,000) and which symbol-days are missing (to set the coverage rule). No price, implied vol or forecast dated after 2026-01-22 entered any number or choice.
2. "Thinned to that source's expiries" is implemented as one expiry per band, from 14 days.
3. The coverage rule and the calendar folds are additions.
4. G3 is not tested, so two claims remain.
5. A stopped attempt may be repeated; only one can be scored.
6. The bridge check was run three times while the expiry rule was fixed. It passed each time; all three are in the ledger.
7. **The coverage rule was changed after attempt 1.** Attempt 1 downloaded everything and stopped before scoring: the second source has no rows, for any ticker (AMD, IBM and KO were checked too), on four trading days in the folds. The frozen rule refused any fold day with fewer than half the symbols. With your agreement the rule was changed so that a day without any row is left out and named, while the 5% allowance and the half-the-symbols rule for partly missing days stay. The freeze was written again with that reason (ledger: "second holdout frozen again"). The change was decided on which days are missing; no price, implied vol or forecast of the folds had been looked at.

### 4.5 Result

<!-- SECOND-HOLDOUT-RESULT -->
Frozen on 2026-12-07 and scored once, on attempt 2. Attempt 1 stopped before any forecast was scored (item 7 of 4.4). Both attempts read the same state of the second source.

| Claim | QLIKE candidate | QLIKE reference | Gain | DM | Critical value | Folds better | Outcome |
|---|---|---|---|---|---|---|---|
| G1 | −3.7435 | −3.6848 | +0.0582 | −2.85 | 2.30 | 3/3 | CONFIRMED |
| G2 | −3.7435 | −3.7286 | +0.0140 | −0.76 | 2.30 | 2/3 | CONSISTENT |

2,204 of 2,268 fold symbol-days were scored (2.8% missing): the four days the source lacks, 2026-05-01, 05-13, 05-14 and 09-29, and 16 single symbol-days. That leaves 185 of 189 fold days. The prices of the two downloads agree to 3 × 10⁻⁷ in log return on the 888 shared symbol-days.

- **G1 is confirmed.** The 30-day implied vol beats HAR with its own level constant in all three folds, and the panel DM statistic clears the fixed-b critical value. The gain, 0.058, is smaller than on the development folds (0.092) but of the same order. That is the third window in which this holds: the development folds, the first holdout and now a window chosen and frozen before its data were scored.
- **G2 is consistent, not confirmed.** The level constant helps by 0.014, in two of three folds, far from significance. In the first holdout it hurt. A comparison with no effect reaches CONSISTENT in 15% of runs (Section 4.2), so this is weak evidence that the constant helps, and it leaves the first holdout's reversal unexplained rather than repeated.

---

## 5. Housekeeping

- **The tail head is redundant.** Since V6 the tail probability is trained beside a forecast that is already scored on QLIKE. Ranking tail events (15.3% of rows) by the forecast itself gives an AUC of 0.733 pooled and 0.719 per fold; the tail head gives 0.709 and 0.649; the linear anchor 0.726 and 0.716. The head stays in the model so that saved checkpoints still load, and the overlay's tail hedge is off.
- **Explanations.** The anchor explanation now reports the richest tier that was fitted in each fold, with that tier's weights, instead of always the first. The SHAP summary states what it explains (the correction, not the forecast) and how closely the explained quantity tracks the correction.
- **Notebooks.** Notebook 05 (backtest) now reads the V6 run. Notebook 06 is kept as the record of V5, with a note at its top. A new notebook 07 analyses V6. None of them reads a holdout folder.
- **A correction to the V6 report.** Its Section 7 gave the bootstrap p-value of the model overlay against the level-adjusted HAR-RV overlay as 0.19; the saved value is 0.1848, so 0.18. The sentence it supports is unchanged.

---

## 6. Limitations

- **One horizon was added, not a family.** The 1-day target is a single absolute return and the 10-day horizon needs projected earnings dates; both were left out before the start.
- **The 7-day implied vol result is in-sample evidence only.** It rests on the development folds and on a comparison outside the family of six. The option source it was built from went offline in 2026, and the second source has no short expiries, so it could not be carried to unseen data.
- **H4's verdict sits on the boundary.** The upper bound misses the floor by 0.00004. A different, equally reasonable floor would have made it INCONCLUSIVE. Either way no gain was found.
- **Twelve symbols, not fourteen, in the 2026 test.** The second option source does not carry QQQ and IWM.
- **Three folds.** The second holdout can confirm only effects of the size of G1's. Section 2.2 gives the rates.

---

## 7. Conclusions

1. **At 5 days, as at 21, the information is in implied vol of the matching maturity.** The 30-day implied vol leaves an earnings remainder at 5 days; a 7-day implied vol removes it and improves the forecast by 0.036 on top. The surface's shape and four measures of option flow add nothing detectable. Across V6 and V7, every input that improved a linear forecast was an implied vol.
2. **No hypothesis was kept, and the one near miss is reported as it fell.** H1's registered candidate is INCONCLUSIVE (Holm p 0.072). The variant with one level constant would have been KEPT (0.044), but the rule fixed beforehand chose the other on the earlier windows. Switching after seeing both is the choice the pre-registration exists to rule out, so the verdict stands, and both are in the ledger.
3. **The network was not retrained.** Both gates closed on the evidence they were set on: the surface's shape adds nothing to a linear model at 5 days (H2), so there was no case for a network reading the whole surface.
4. **The trade stays shut.** At the primary cost level a forecast needs a rank IC of about 0.22 to break even; the best forecast here has 0.055.
5. **The 21-day result holds on unseen data.** The 30-day implied vol beats HAR in the second holdout as it did in development and in the first holdout. Whether the anchor's level constant helps is still open: consistent here, harmful in the first holdout.
6. **The strongest V7 finding is the least tested.** The 7-day implied vol result rests on development folds alone and sits outside the family of six. The second option source lists no expiry short enough to rebuild it, so it could not be taken to the 2026 window.

### Future work

These came up after the freeze and are not part of V7's budget.

- **Take the 7-day implied vol out of sample.** It needs a source with weekly expiries for the same names. It is the one V7 result that has not met unseen data.
- **H1 with one level constant, as its own test.** Pre-registered on new data, not chosen from this run.
- **A less noisy 5-day target.** Realised vol from intraday returns would shrink the error of every 5-day comparison; it needs an intraday vendor.
- **Keep a copy of the first option source's cache** (`data/liquid_core/raw/dubach_cache/`, about 3 GB). The source is offline and H3 and H4 cannot be rerun without it.

---

The ledger (`runs/v7/ledger.json`) holds 25 entries: every variant run, kept or not, and every check.

## Appendix: reproducing the numbers

| Step | Command | Output |
|---|---|---|
| Power table (Section 2.1, 2.2) | `make power-liquid-v7` | `runs/v7/power.json` |
| Break-even band (Section 2.3) | `make breakeven-liquid-v7` | `runs/v7/breakeven.json` |
| H1, H2 | `make probe-horizons-liquid-v7` | `runs/v7/probe_horizons_h5/` |
| H3, H4 | `make probe-flow-liquid-v7` | `runs/v7/probe_flow/` |
| The six verdicts | `make verdicts-liquid-v7` | `runs/v7/verdicts.json` |
| Tail head (Section 5) | `make tail-head-liquid-v7` | `runs/v7/tail_head.json` |
| Bridge between the option sources | `make bridge-liquid-v7` | `runs/v7/bridge.json` |
| Freeze the second holdout | `make holdout-freeze-liquid-v7` | `runs/liquid_core_v7_holdout/freeze.json` |
| Run it (once) | `make holdout-run-liquid-v7` | `runs/liquid_core_v7_holdout/result.json` |
| Check every number in this report | `make check-report-liquid-v7` | |

H3 and H4 read the raw option files of the first source (`data/liquid_core/raw/dubach_cache/`). That source is offline; the cached files are the only copy. The earnings dates are in `runs/probe_earnings/earnings_dates.parquet` (not in git).

*Report written December 2026. Development window 2018-04-12 to 2025-04-22. Universe: liquid_core (14 symbols; 12 in the second holdout).*
