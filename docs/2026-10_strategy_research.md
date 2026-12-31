# Strategy research: does the weekly momentum basket have an edge?

October 2026. Full tables: `research/results/report.md`. Reproduce:
`python research/run_experiments.py --data <research-data branch checkout>`.

## Setup

- **Data:** Alpaca SIP daily bars, Jan 2016 – Oct 2, 2026, condensed to weekly.
  14,406 symbols including 2,040 delisted names. 417 delisted names were
  unavailable, so a little survivorship bias remains.
- **Universe each week:**
  - Unadjusted price ≥ $5 and average daily dollar volume ≥ $2M.
  - At least one year of history.
  - No funds or ETFs.
  - No reverse split in the past 52 weeks.
  - About 2,400 stocks.
- **Test period:** 508 weeks, Jan 2017 – Sep 2026.
- **Default trade:** Friday signal, buy Monday close, sell Friday close,
  top-10 equal weight, 15 bps per side.
- **Signals:** only price-based. Catalyst, fundamental and sentiment
  signals have no history to test against. The live momentum score is
  reproduced from its RS, trend and 52-week-high parts, covering 80% of
  its weight.

## Benchmarks

| | CAGR | Vol | Sharpe | Max DD |
|---|---|---|---|---|
| SPY, held | 15.0% | 17.5% | 0.89 | −33% |
| SPY, Mon close → Fri close only | 12.0% | 14.9% | 0.83 | −18% |
| Equal-weight universe, same timing | 9.8% | 18.2% | 0.61 | −23% |

## Findings

**1. The signals are real but tiny.** The 12-1 momentum, live-RS and
52-week-high signals rank next week's returns with weekly IC of
0.015–0.02 (t ≈ 1.7–2.5). Last week's and last month's winners
underperform, which is the short-term reversal effect.

**2. Weekly full turnover destroys the edge.** The live-momentum proxy
(top-10, weekly) by trading cost per side:

| Cost per side | CAGR |
|---|---|
| 5 bps | +1.2% |
| 15 bps | −8.8% |
| 30 bps | −22.0% |

Selling everything Friday and rebuying Monday costs about 1 point of
annual return per bp of cost, before any signal. Sitting in cash from
Friday close to Monday close also gives up about 3%/yr (SPY: 15.0% held
vs 12.0% with the system's timing).

**3. A top-10 basket is too concentrated.** The highest-momentum names
run 40–45% annualized volatility with drawdowns of 70–80%. Volatility
drag turns a slightly positive average week into a negative compounded
return.

**4. Holding longer helps the most.** Live-momentum proxy at 15 bps:

| Rebalance every | CAGR | Sharpe | Max DD |
|---|---|---|---|
| 1 week | −9.0% | −0.22 | −72% |
| **4 weeks** | **+14.6%** | **0.62** | **−42%** |
| 13 weeks | +5.3% | 0.31 | −52% |

Keeping any holding that stays in the top 30 instead of selling
everything weekly: 12-1 momentum +8.2% at 15 bps (Sharpe 0.41).

**5. Some fixes that seem obvious don't help:**
- 7% hard stop: worse (−10.4% vs −8.8%).
- Going to cash when SPY is below its 40-week average: no meaningful change.
- $1 minimum price (the live setting) instead of $5: worse (−17.2%).
- Top-30 instead of top-10: about the same CAGR, lower volatility.

**6. Last 12 months:** every momentum variant collapsed (−50% to −63%)
except the blended live proxy (about flat). This was a historically bad
year for momentum, not a defect peculiar to your system.

## What this changes in the Oct 2026 post-mortem

- The after-hours timing bug **did not hurt**. Tuesday-open-in,
  Monday-open-out did slightly *better* than the designed timing
  (−4.1% vs −8.8% CAGR), because it holds through the weekend.
- The missing stops **did not hurt on average** (finding 5).
- The losses came from the strategy itself: weekly full turnover, a
  10-name basket, and a momentum-hostile year.

## Bottom line

No variant tested beats simply holding SPY on a risk-adjusted basis over
2017–2026. The best one (monthly rebalance, +14.6%, Sharpe 0.62) roughly
matches SPY's return with about 1.6× the volatility and a deeper drawdown.
It was also the best of roughly 40 variants tried, so its result is
optimistic.

## Caveats

- Costs are a flat assumption, not a fill model.
- About 417 delisted names are missing.
- Catalyst, fundamental and sentiment signals are untested (their 17 live
  weeks showed IC ≈ 0).
- Monday-close fills are assumed to be at the closing print.

---

# Round 2 (same day): restructured core + new data

**Rule:** every design was chosen on 2017–2023 data and scored once on
2024–2026 (insiders: through Jun 2026, when the SEC data ends).

| Family (best of grid) | Designs tried | Dev Sharpe | Dev SPY | Holdout CAGR | Holdout SPY |
|---|---|---|---|---|---|
| Momentum v3 (RS, 20 names, monthly, inv-vol) | 144 | 0.74 | 0.76 | 8.9% | 20.6% |
| Earnings drift (SEC 8-K 2.02, gap-up reactions, 13-wk window) | 144 | 0.77 | 0.76 | 19.1% | 20.6% |
| Insider purchases (Form 4 $/volume + 12-1 momentum) | 120 | 0.66 | 0.76 | 9.7% | 21.3% |

**Event studies (dev years):**
- Earnings drift: the best-reaction fifth trails SPY by 0.7% over 12 weeks;
  the worst fifth trails by 0.8%. There is no meaningful spread.
- Insiders: cluster buys show +1.2–1.6% at 12 weeks, but negative at 8 and
  26 weeks. The sign flips, so this is noise (no t-stat above 2).

**Company size explains part of the gap to SPY.** The equal-weight
universe trailed SPY by 3.7%/yr in dev and 7.2%/yr in the holdout
(mega-caps dominated the decade). Measured against the universe the
strategies actually pick from, holdout alphas are momentum −7.0%/yr,
earnings drift +4.6%/yr and insiders −6.7%/yr. None of the t-stats
exceeds 1, so there is no detectable stock-picking skill.

Data added to the `research-data` branch:
- `earnings_events.parquet`: 126k events, 4,165 companies.
- `insider_buys.parquet`: 293k purchases, 8,585 tickers.

---

# Round 3: large caps, simulator fix, AI news test

## Simulator fix (applies to every portfolio search)

Holdings whose next-week price was missing had been booked at −50%.
Checking showed these were almost all **acquisitions** (Acceleron, Pivotal,
Genesee & Wyoming, Ellie Mae and others), which stop trading near the deal
price. They now book 0%. Dev results rose (momentum best dev Sharpe 0.74 →
0.85), but every pre-chosen design and its holdout score was unchanged.

## Large caps only (500 most-traded names each week)

| Family | Dev Sharpe (SPY 0.76) | Holdout CAGR | SPY | Beta | Alpha vs SPY, beta-adjusted |
|---|---|---|---|---|---|
| Momentum (live proxy, 30 names, monthly) | 0.81 | **33.2%** | 20.6% | 1.46 | +5.2%/yr (t 0.34) |
| Insider $ + 12-1 momentum (20 names) | 0.81 | 24.2% | 21.3% | 1.25 | −1.1%/yr (t −0.12) |
| Earnings drift (gap-up reactions) | 0.68 | 15.8% | 20.6% | 1.08 | −3.9%/yr (t −0.59) |

- **Large-cap momentum** beat SPY in raw return every holdout year (56.5% /
  17.8% / 18.7% vs 27.1% / 16.9% / 12.2%). However, SPY held at the same
  1.46× exposure would have made 30.3%. It is mostly amplified market
  exposure. Gains were spread across rotating leaders (APP, PLTR, MSTR in
  2024; BE, KGC, HOOD in 2025; WDC, LITE, CIEN in 2026), not one lucky name.
- **Large-cap insider pick:** the first pick (officer buys) was investable
  in only 199 of 365 dev weeks. A rule requiring ≥90% of weeks invested
  was added before any holdout return existed, and the pick was redone.
- **Large-cap event studies:** no earnings drift. Officer purchases were
  followed by *under*performance (8 weeks, t = −2.3).

## AI news classification: partial

Sample: 2,200 events chosen at random in advance. Claude Sonnet 5.5 read
anonymized headlines and summaries.

- **Status:** 1,458 events labeled for $5.20 before the Anthropic account ran
  out of credit. Dev is complete; 169 of 500 holdout and 0 of 300
  post-cutoff events are done. The run resumes from where it stopped.
- **Dev results** (can be inflated by the model remembering outcomes):
  - H1, the fundamental score: +0.61% per point at 8 weeks (t 1.89).
  - H2, "under-reacted" plus a strong score: −2.2% vs −0.35% for the rest.
    This is the wrong direction.
  - H3, raised vs lowered guidance: +0.2% vs −1.9%.
- **Partial holdout** (n = 168): the H1 coefficient flips to −1.33 (t −1.31).
- Not conclusive until the post-cutoff group runs.

## Holdout looks so far

Six designs have been scored on the holdout (3 families × 2 universes). With
that many looks, one beating SPY on raw return by luck is expected. None
shows beta-adjusted alpha with t > 1.

---

# Round 4: your manual trades, intraday rules, AI news (complete)

## Your manual trade log (69 trades, Apr 7 – Jun 5, 2026)

- **Verified:** +4.52% average per trade, 65% win rate. These were the live
  model's top ranks (mostly 1–15), not discretionary picks. Compounded over
  7 trading weeks: **+35.8%**, vs SPY +8.4% and the price-only proxy +5.3%.
  The full live model (catalyst, fundamentals, sentiment, LLM) did something
  in that window that price signals alone did not.
- **What followed:** over the next 10 weeks the live model's top 10 lost
  19.9% while SPY gained 0.7% (performance_log). Weekly excess vs SPY across
  all 16 logged weeks: −0.9%/wk (t −0.7).
- **Stops and trails in your own trades:** the same 67 entries held to
  Friday close would have averaged +5.38% per trade, vs +4.72% actual.
  Stops filled at −10.2% on average against 7–10% settings, because stocks
  gapped through them.

## Intraday rules on 5-minute bars (2017–2026)

- **Data:** 2.66M bars, the price-only proxy's top-10 picks each week.
  5,004 paths; matches daily data with correlation 0.9986.
- **Test:** 135 rule sets, covering entry timing, hard stops (5–15%),
  trailing stops (8–25% trigger / 4–10% trail) and selling half at the
  trigger. Gap-through fills use the bar's open. Costs 15 bps per side.

| Rule | Dev per trade | Holdout per trade |
|---|---|---|
| Hold Mon close → Fri close (baseline) | −0.39% | −0.10% |
| Best dev: trail on at +8%, trails 4%, sell half at trigger | −0.24% | −0.12% |
| Live-style: 10% stop, trail on at +17% / 8%, sell half | −0.46% | −0.09% |
| Enter Tue open (hold) | −0.55% | — |
| Enter Mon open (hold) | −0.68% | — |

Intraday management moves results by about 0.1–0.2% per trade and does not
help on the holdout. Monday close is the best entry time. **Which stocks get
picked decides the outcome; intraday handling barely changes it.**

## AI news classification (complete: 2,200 events, about $7.50)

| | Dev | Holdout | Post-cutoff (clean) |
|---|---|---|---|
| Fundamental score, return per point | +0.61% (t 1.9) | −0.56% (t −1.0) | −0.12% (t −0.3) |
| Guidance raised vs lowered | +0.2 / −1.9% | +1.5 / −3.0% | −3.4 / +0.9% |

The only positive result is in the period the model may remember. It
disappears on events after its training cutoff.

## Running now

`shadow_lc.yml` / `automation/shadow_lc_momentum.py` runs a shadow of the
large-cap monthly momentum design with no orders. It writes one row per week
to `data/shadow_lc_ledger.jsonl`: shadow value, live Alpaca equity and SPY,
all indexed to 100 from Oct 5, 2026.

---

# Round 5: market regime

## What the live system does today

`02_regime.py` labels each week (risk_on … risk_off_severe). `config/weights.json`
then multiplies the signal weights by that label.

**`self_refine.py` has rewritten those weights about weekly since June**, each
time from a few recent weeks of results per regime:

- Catalyst weight: 0.38 (Jun) → 0.60 (Jul) → 0.05 (Aug).
- Fundamentals weight: 0.10 → 0.43.
- Momentum now makes up just 9% of the score.

The system that produced the April–May trades no longer exists in its
original form.

## Regime replica, 2016–2026

The classifier was rebuilt on weekly ETF closes. VIX is approximated by SPY
realized volatility + 3 points. It tracks the live classifier with composite
correlation 0.83 and 61% label agreement over 23 overlapping weeks.

## Stage 1: do the labels predict which stock types win? (dev 2017–2023)

No. Across six stock types and five labels, every t-stat is below 1.8. The
live momentum blend's excess return is about zero in every label. The
momentum-crash rule (SPY 2-year return < 0) had only 10 dev weeks and no
effect.

Factor momentum ran the **opposite** way for momentum stocks. After 8 weeks
of beating the universe, 12-1 momentum underperformed the next week
(−0.13%). After 8 weeks of lagging, it outperformed (+0.54%, t 2.6, dev).

## Stage 2: regime-aware strategies (dev pick, holdout once)

| Design | Dev Sharpe | Holdout CAGR | Holdout Sharpe | Holdout maxDD |
|---|---|---|---|---|
| SPY | 0.76 | 20.6% | 1.31 | −17% |
| Large-cap momentum, always on | 0.42 | 33.5% | 1.06 | −28% |
| **Large-cap momentum only after an 8-wk momentum lag, else SPY** (added after Stage 1) | 0.76 | **33.7%** | **1.43** | −23% |
| Your labels as on/off | 0.30 | — | — | — |
| Your labels choose the stock type | 0.42 | — | — | — |
| Rotate to best trailing stock type | 0.16 | — | — | — |

The contrarian switch is the first design with a holdout Sharpe above SPY's.
Robustness is mixed:

- **Replication:** after-lag beat after-run in the holdout for the broad
  universe (t 1.8), but not within large caps (t −1.0).
- **Lookbacks:** switching on the large-cap factor itself underperformed SPY
  in dev at every lookback from 4 to 26 weeks, and outperformed in holdout at
  every one. That looks like a good 2024–26 for large-cap momentum, not a
  stable rule.
- **Beta-adjusted alpha:** +10.2%/yr, t 1.1.
- It was chosen after many holdout looks across this research.

**Conclusion:** promising enough to track live, not proven enough to trade.
The regime labels as currently built do not carry predictive information for
stock selection. Weekly re-tuning of regime multipliers fits noise.

---

# Actions taken (Oct 6, 2026)

1. **Weights frozen** (on `main`). `self_refine.py` now only logs proposals
   to `refinements/`. Switch back with `_meta.self_refine_mode: "apply"`.
2. **Shadow #2 live:** the contrarian regime switch
   (`automation/shadow_regime_switch.py`), running beside shadow #1
   (large-cap monthly momentum) in `shadow_lc.yml`. It reuses the research
   code exactly (verified to match on 6 historical weeks). Ledgers:
   `data/shadow_regime_ledger.jsonl` and `data/shadow_lc_ledger.jsonl`.
   First reading (Oct 5): **OFF / in SPY** (momentum factor +5.0% over the
   trailing 8 weeks).
3. **PR #2, pending approval:**
   - Regime multipliers set to neutral.
   - The four `*_adj` inputs removed from LightGBM.
   - One-time retrain on 14 stable signals, then retraining is report-only.

   Walk-forward IC is about zero for both old and new models; the change
   removes a distortion rather than adding an edge.

**Review date:** after about 12 weeks (early January 2027), compare the live
system, both shadows and SPY on the same Monday closes. Any regime rule that
gets promoted must also hold up in the 10-year history.

---

# Pass 3b: richer regime diagnosis (Oct 7, 2026)

**Script:** `research/regime_v2.py`.

**Features (12):** dispersion, breadth, breadth change, average correlation,
market volatility and its trend, SPY trend, SPY 52-week return, credit
(HYG−TLT), size (IWM−SPY), momentum crowding, and trailing momentum-factor
return. Each is z-scored using only past data.

**Choices:** six top-500 baskets (live proxy, 12-1 momentum, near 52-week
high, low vol, high vol, last week's losers) or SPY.

**Stage A (dev 2017–2023):** 10 of 72 feature/basket links had |t| > 2,
against about 3.6 expected by chance. There was a coherent "stress" cluster:
high dispersion, volatility and correlation, or weak credit, was followed by
high-vol stocks and last week's losers beating SPY.

**Stability check** (Newey-West t by period):

| Link | 2017–20 | 2021–23 | 2024–26 |
|---|---|---|---|
| dispersion → high-vol | +3.4 | −0.9 | −1.6 |
| dispersion → last week's losers | +3.3 | −0.4 | −1.9 |
| dispersion → 12-1 momentum | +2.7 | −0.4 | −1.9 |
| market vol → high-vol | +2.6 | −0.3 | +5.1 |
| credit → low-vol | +3.3 | +0.2 | +1.7 |
| trailing momentum factor → live proxy (shadow #2's input) | −1.9 | +0.3 | +0.0 |

The cluster comes almost entirely from the 2020 crash and rebound. It flips
sign or disappears afterward.

**Stage B** (dev comparison 2020–2023, holdout scored once):
- Ridge on all 12 features: Sharpe 0.31, worse than always-on (0.49).
- The best-single-feature rule changed its feature between refits
  (credit → dispersion), a sign of instability.
- Holdout: 13.2% CAGR (Sharpe 0.52), vs always-on large-cap momentum
  33.5% (1.06) and SPY 20.6% (1.31).

**Conclusion:** none of these 12 price- and market-based diagnoses gives a
stable regime signal for choosing what to hold. **Shadow #2's input also
looks weak:** its relationship came from 2017–20 and has been flat since.
Shadow #2 keeps running as cheap live evidence, but expectations should be
low.

---

# Pass 3c: macro, options and flow data (Oct 7, 2026)

**Data** (`research/fetch_macro.py`, all free):
- **FRED:** rates and yield curve, Baa/Aaa credit spreads, CPI,
  unemployment, industrial production, initial claims, Chicago Fed NFCI,
  real yields, fed funds.
- **CBOE:** VIX, VIX3M, VIX9D, SKEW; put/call ratios, 2006–2019 only.
- **Ken French daily momentum factor (UMD)**, from 1926.
- **FINRA daily short-sale volume**, from 2009. This is the off-exchange
  ("dark pool") data that DIX-style indexes are built from.

Publication lags are applied: CPI, unemployment and IP lag one month;
claims and NFCI lag 7 days. The NBER recession flag is excluded because
it is only declared after the fact.

## 60 years of momentum vs macro regime (`research/macro_regime.py`)

**Setup:** next-month momentum-factor return. Fit 1972–2004, choose on
2005–2016, score the holdout (2017–2026) once.

**No single macro measure predicts momentum.** 0 of 16 were significant in
1972–2004; none carried into 2005–2016. Macro quadrants (growth ×
inflation) were not stable either: "deflation" was the best quadrant in
1972–2004 (+1.6%/month) and the worst in 2005–2016 (−1.1%).

**Strategies on the momentum factor:**

| | 1972–2004 Sharpe | 2005–2016 Sharpe | Holdout 2017–2026 |
|---|---|---|---|
| Always on | 0.72 | 0.04 | Sharpe 0.27, max DD −35% |
| Volatility-managed (size down when momentum is volatile) | 1.03 | 0.59 | *diagnostic only:* 0.53, −12% |
| **Vol-managed + 16-feature macro on/off (pre-registered pick)** | 1.03 | 0.78 | **Sharpe 0.74, max DD −5.6%** |

**Attribution** (diagnostic only; the pick was already scored):
- The macro model was "on" in 90% of holdout months.
- Next-month momentum averaged **+0.55%** in the 102 "on" months and
  **−2.28%** in the 11 "off" months.
- The macro inputs add something on top of volatility management, but
  the evidence rests on only 11 "off" months.

**Translated to the long-only top-500 momentum basket** (exposure = rule
weight, rest in SPY):

| | 2017–2023 Sharpe | 2024–2026 Sharpe | Max DD (24–26) |
|---|---|---|---|
| Always in momentum basket | 0.42 | 1.05 | −28% |
| Rule-sized momentum + SPY | 0.64 | 1.15 | −22% |
| SPY | 0.76 | 1.32 | −17% |

The rule improves the basket's risk-adjusted return in both periods but
does not beat SPY.

**Live-use caveat:** Ken French data posts about a month late. A live
version needs our own momentum-factor volatility, which the weekly
panel already computes.

## Options, credit, macro and short volume on our baskets (`research/flow_regime.py`)

**Setup:** next-4-week (basket − SPY) on each input. An input must hold
with |t| > 2 and the same sign in both 2017–2020 and 2021–2023.

**Result (without short volume):** 19 of 54 links were significant in
2017–2020, but 7 in 2021–2023 and **0 in both**. VIX, VIX term structure,
SKEW, put/call, credit, curve, claims and NFCI all fall into the same
COVID-driven pattern seen in pass 3b.

**FINRA short volume.** The public archive starts Dec 29, 2017, so the
2017–2020 half could not be tested. In 2021–2023, a rising off-exchange
short ratio (vs its 26-week mean) preceded momentum beating SPY:
t 4.3 (live proxy) and t 3.6 (12-1 momentum). Both pairs were fixed in
advance and scored once on 2024–2026:

| Pair | 2021–23 t | Holdout t |
|---|---|---|
| Short-ratio change → live-proxy basket | 4.33 | −0.11 |
| Short-ratio change → 12-1 momentum basket | 3.59 | 1.46 (same sign, +2.2% per sd over 4 wks) |

Neither pair cleared |t| > 2 out of sample. The 12-1 link kept its sign,
so it goes on the watch list; it is not a rule.

## Pass 3c conclusion

- **Combining macro inputs works modestly; no single input does.**
  Volatility-managed momentum plus a 16-input macro on/off model passed a
  60-year fit / 12-year selection / 10-year holdout test.
- **On the long-only basket** it raises the Sharpe (0.42 → 0.64 in
  2017–23; 1.05 → 1.15 in 2024–26) and cuts drawdowns, but stays below
  SPY.
- **Options, credit and short-volume measures** give no stable
  short-horizon regime signal 2017–2026.

## Shadow #3 live (Oct 7, 2026)

`automation/shadow_macro_sized.py` (in `shadow_lc.yml`) runs the pass-3c rule
with no orders:
- **Monthly:** momentum weight = vol scale × macro on/off, capped at 1.
- **Weekly:** that share of NAV goes in the top-20 large-cap momentum
  basket; the rest is in SPY.

**Verification:**
- `research/macro_signal.py` reproduces the research weights exactly
  (549 months).
- With Ken French data at its real 1–2 month publication lag, the holdout
  Sharpe is 0.69–0.77 vs 0.27 always-on.

**Bug fixed during the build:** monthly FRED series lost their newest value
when lagged, and the Oct-2025 shutdown gap blanked some months. The
research holdout moved 0.74 → 0.77 (n 112 → 115); the pick did not change.

**First reading (Oct 5):** macro **ON**. Momentum volatility is high (24%),
so exposure is **27% momentum basket / 73% SPY**. The ledger is
`data/shadow_macro_ledger.jsonl`. You get a phone alert when the macro
switch flips.

**Three shadows now run beside the live system**, all indexed to Oct 5 = 100:
1. Large-cap monthly momentum (always on).
2. Contrarian regime switch (currently in SPY).
3. Macro + vol-sized momentum (currently 27/73).

Review in early January 2027.

## Kalshi daily-high temperature markets (Oct 8, 2026) — `research/kalshi/`

**Question:** does a free public forecast beat Kalshi's prices after fees?

**Data** (`research_data/kalshi/` on the research-data branch):
- 54,276 settled markets, 9,569 city-days, 14 cities, Aug 2021 – Oct 2026.
- Hourly bid/ask for 54,090 of them.
- GFS MOS and NBM text forecasts from the Iowa Environmental Mesonet.

**Model:**
- high ~ Normal(a + b·forecast, σ(season)).
- Fitted per station on dev (pre-2025) by interval-censored maximum likelihood.
- Uses only forecast runs that were public at the decision time: 9pm local the night before, or 9am local on the day.
- Only NYC, Chicago, Austin and Miami have enough dev history.
- Forecast error (NBM vs actual high): about 2°F (1.4°F Miami, 2.7°F Chicago).
- Buckets are 2°F wide.

**Results.** Dev = 2021–24, holdout = 2025–26, ~15k quoted markets each. Taker fills at bid/ask plus the fee.

| | Market log loss | Model | Market+model blend |
|---|---|---|---|
| 9pm, dev | 0.415 | 0.440 | 0.410 |
| 9pm, holdout | **0.333** | 0.379 | 0.333 |
| 9am, dev | 0.374 | 0.432 | 0.370 |
| 9am, holdout | **0.289** | 0.369 | 0.291 |

- **The market is well calibrated.** At every price bucket, outcomes land within about 2–4 percentage points of the price.
- **The market got sharper over time:** holdout log loss is about 20% lower than dev.
- **Trading on the model loses** in the holdout, −2 to −2.5¢ per contract (t −4 to −8).
- **The blend made 2.5–3.8¢ per contract in dev** (in-sample, weights fit on dev), but −2¢ to +0.1¢ in the holdout. It does not survive.
- **Longshot bias** (buy NO on markets priced under 5¢): −1 to −1.5¢ per contract in dev, +0.4¢ in the holdout (t 1.9). This is noise after the spread.
- The Aug–Oct 2026 slice of the holdout was seen once in a debug run; nothing was tuned on it.

**Conclusion:** no edge from public point forecasts. Traders already price NBM/GFS and do better. If the Kalshi idea continues, the only plausible paths are:
- (a) trading the same day on live station readings: the max so far plus the HRRR model. The edge there is speed, and the window is short.
- (b) market making (posting quotes, earning the spread), which needs order-book data and an API account.

Both are a different kind of system from "many small bets on a forecast".

## Rank tranches and hold length (Oct 10, 2026)

Scripts:
- `research/rank_tranches_live.py`
- `research/rank_tranches.py`
- `research/hold_conditions.py`

Results: `research/results/hold_conditions.csv`.

### Does rank 1–3 underperform rank 4–13?

**Live history:** 21 weeks with composite ranks (Apr 17 – Oct 2, 2026). Excess return is measured vs. the universe, Tue open → Fri close.

| Ranks | All 21 wks | First 7 wks | Last 14 wks (after the Jun 5 scoring fix) |
|---|---|---|---|
| 1–3 | −1.00% (t −0.8) | −2.36% | −0.32% |
| 4–6 | +0.51% (t 0.3) | +3.44% | −0.95% |
| 7–10 | −0.04% | +3.14% | −1.64% |
| 11–13 | −1.69% (t −1.6) | −0.02% | −2.53% |

- The June observation (1–3 bad, 4–10 good) came from the first 7 weeks.
- In the 14 weeks since, every bucket in the top 20 trailed the universe.
- Nothing is significant.

**10 years (2017–2026) on the momentum proxy, 12-1 momentum, and the live RS blend:**
- The 1–3 vs 4–6 vs 7–13 differences are all |t| < 1.5.
- The sign flips between dev and holdout, and between signals.
- **There is no robust "skip the top 3" effect.**
- What the very top does carry is the biggest recent spike. Median last-week return is +7.0% for ranks 1–3, +5.2% for 4–13, and +0.2% for the rest. Short-term reversal is real (decile table).

### Hold length

Staggered tranches, 15 bps per side. Momentum proxy, top 20.

| Hold | 1 wk | 2 wk | 4 wk | 8 wk | 13 wk |
|---|---|---|---|---|---|
| Dev CAGR | −1.6% | 3.7% | 7.6% | 12.1% | 14.1% |
| Dev Sharpe | 0.07 | 0.27 | 0.42 | 0.57 | 0.64 |
| Holdout CAGR | 6.8% | 12.7% | 23.5% | 16.8% | 16.2% |

The live score's edge is slow, and weekly turnover throws it away. This is the most consistent result of the whole review.

### Condition-based exits and entries

106 designs. Dev 2017–23 picks, holdout 2024–26 once.

- **Hold while the stock stays in the top-B by rank** (exit on a condition, not a date).
  - 12-1 momentum, top 10, hold while in the top 100:
    - Dev: 26.4%/yr, Sharpe 0.75, max DD −46%.
    - Holdout: 38.1%/yr, Sharpe 0.85, max DD −42%.
    - SPY: dev 13.0% / 0.76; holdout 20.6% / 1.31.
  - Median hold is 21 weeks. It beat SPY in 7 of 10 years and lagged in 2021, 2023 and 2026 YTD.
  - Neighbouring designs agree: 12-1 with a top-50 to top-200 exit gives holdout 11–38%/yr.
  - The live proxy and the live RS blend do worse under the same rules.
  - It was best of 106 designs, so treat the level as optimistic. The direction (slow momentum, rank-based exit) is robust.
- **Trailing stops** (10–20% off the peak weekly close): dev 15–21%, holdout −13% to +6%. They don't help.
- **Entry filters:**
  - Skip last week's top-10% movers: dev 19.5%, holdout 20.9% (12-1, n20).
  - Buy only after a down week: similar.
  - Modest help, not a standalone edge.

**Conclusion:** the tranche idea is noise. The N-length idea is the real lead:
- Buy 12-1 momentum.
- Hold until the name falls out of the top ~100.
- Accept −40% drawdowns.

Candidate for shadow #4.

## Full-spectrum rank bands, earnings weeks, large-cap reversal (Oct 10, 2026)

Scripts:
- `research/rank_bands.py`
- `research/earnings_week.py`
- `research/reversal_lc.py`

Results:
- `research/results/rank_bands*.csv`
- `research/results/reversal_lc.csv`

### Rank bands

**Setup:**
- 10 scores: live proxy, 12-1, 6-1, 3-1, RS blend, 52-week high, trend, last week, last month, low vol.
- 61 bands each: 11 fine bands over ranks 1–500, plus 50 two-percent bins over the whole list.
- Horizons of 1/2/4/8/13 weeks.
- Plus size, market-trend and dispersion cuts.
- 3,050 band tests in all; Newey-West t-stats.

**Results:**
- **Fewer bands were significant than chance.** 3% had |t| > 2 in dev, versus 5% expected by luck.
  - Of those, 22% kept the sign with |t| > 1 in the holdout, versus about 16% by chance.
  - Bands at the head of the list carry essentially no information.
- **No stable sweet spot at the top.**
  - For every momentum score, the profile over ranks 1–500 has near-zero or negative rank correlation between dev and holdout.
  - The "skip 1–3, buy 4–13" shape does not exist in 10 years of data.
  - Live proxy at 13 weeks: dev ranks 1–50 all earn +1.2 to +1.8% excess; holdout is mixed.
- **The broad, coarse momentum profile is stable only at long horizons.**
  - Dev/holdout correlation of the 50-bin profile: RS blend 0.74–0.80 at 8–13 weeks, versus 0.13 at 1 week.
  - Live proxy: 0.61–0.69 versus −0.01.
  - This is the same message as the hold-length test.
- **One band effect is robust: the extreme top of recent gainers.** The 5 biggest gainers of the past week, out of ~2,400:

| Horizon | 2 wk | 4 wk | 8 wk | 13 wk |
|---|---|---|---|---|
| Dev excess | −2.7% (t −4.8) | −2.5% | −3.7% | −3.8% |
| Holdout excess | −2.4% (t −2.1) | −3.7% | −7.7% | −9.2% |

- Ranks 6–10 show about half the effect, and ranks 11+ are flat.
- Last month's top 5 gainers behave the same way: −3.8% to −14.1% over 2–13 weeks in the holdout.
- The effect holds in large and small names and in most market states.
- Only about 7% of the live system's top-10 picks fall in that zone, so filtering them helps a little.

### Earnings weeks

The live system excludes holding through an earnings report.

| Group | Dev | Holdout |
|---|---|---|
| All stocks reporting | −0.06%/wk (t −0.5) | −0.04%/wk |
| Top-2% momentum, reporting | **+1.06%/wk** (t 1.9) | **+1.52%/wk** (t 1.4) |
| Top-2% momentum, not reporting | −0.07% | −0.05% |
| Large caps (top 500), reporting | −0.19% | −0.66% (t −2.0) |

- No general earnings premium.
- Strong-momentum names, however, beat the universe in the weeks they report, in both periods.
- Single-stock risk doubles: the weekly return spread is 9.6% versus 4.5%.
- Effect on the weekly top-20 proxy basket of excluding earnings:
  - Dev: −9.6% CAGR with the exclusion, −7.1% without.
  - Holdout: −11.0% with, −3.3% without.
- **The exclusion rule has cost money on average.** It reduces single-name blow-ups (FSLY), not losses.

### Large-cap short-term reversal

Buy last week's biggest losers among the most-traded names. 48 designs.

- Best dev design: 1,000 names, 20 losers, skip earnings-driven drops, 5 bps.
  - Dev: 30.4%/yr, Sharpe 0.84.
  - Holdout: **−8.5%**.
- No design holds up in the holdout at 15 bps.
- **Dead.** The effect has decayed since 2024.

## Post-scoring filters (Oct 10, 2026)

V1 filtered the scored list on prior-week return and Monday's move, and bought at Tuesday's open.

Scripts: `research/post_filters.py` and `research/post_filters_portfolio.py`. Results: `research/results/post_filters.csv`.

**Setup:**
- Each week, take the top 50 by score. Split them into fifths by a factor and measure each fifth against the pool average.
- 23 factors, all known at decision time:
  - **Recent moves:** prior week, prior 4 weeks, Monday's return, Monday's open gap, Monday intraday, Tuesday open gap, stretch above the 10-week average, close vs. the week's high.
  - **Trend and momentum:** 52-week-high distance, trend count, 12-1, 3-1.
  - **Risk:** 12-week vol, lottery (max week), 52-week beta, idiosyncratic vol.
  - **Size and liquidity:** dollar volume, volume surge, price level.
  - **Events:** earnings last week, earnings this week, insider buying in the last 4 weeks.
- Four pools:
  - Live proxy, bought Tue open (V1 timing).
  - Live proxy, bought Mon close.
  - 12-1 momentum held 4 weeks.
  - 12-1 momentum held 13 weeks.

**Result: filters are noise, with one exception.**
- 80 top-minus-bottom tests. 5 had |t| > 2 in dev, about what chance gives (4).
- Only one held up in both periods: **reporting earnings during the hold week is GOOD.** It beats the pool by +1.0% (t 2.0) in dev and +2.3% (t 2.2) in the holdout, per week. The live rule removes exactly these names.
- **V1's Monday filter has the right sign in both periods but is weak.** The fifth that ran most on Monday trails the pool, Tue open → Fri close: −0.14% dev, −0.30% holdout per week. The fifth that fell most on Monday leads: +0.08%, +0.26%.
- Tuesday-gap and prior-week filters point the same way, with smaller and less consistent effects.
- **Size, price level and beta look strong in the holdout only.** Big, high-priced, high-beta names won in 2024–26, the mega-cap era. They show nothing in dev, so they are a regime effect, not a filter.

**Top-10 weekly portfolios** (live proxy, Tue open → Fri close, 15 bps):

| Variant | Dev CAGR / Sharpe | Holdout CAGR / Sharpe |
|---|---|---|
| No filter | −17.0% / −0.68 | −2.3% / 0.09 |
| Skip top-20% Monday runners | −11.8% / −0.45 | −1.3% / 0.11 |
| Skip Monday + prior-week runners | −13.6% / −0.62 | +8.4% / 0.44 |
| Skip top-20% Tuesday gap | −12.3% / −0.49 | −0.5% / 0.13 |
| Current rule: skip earnings in hold week | −19.5% / −0.83 | −8.3% / −0.13 |

The Monday filter helps a few points a year, but cannot rescue a weekly-turnover strategy.

**Live-only factors** (21 weeks of the live top 50): catalyst, fundamentals and sentiment sub-signals, conviction, EV, predicted vol, sector. Nothing reaches |t| > 1.2; there is too little history.

Factors with no history here (short interest, options flow, analyst revisions, news) can only be tested forward.

## Novel-angle program, part 1 (Oct 10–11, 2026)

**New data on the research-data branch:**
- `sec/filings_<yr>.parquet`: 4.16M filings, 7,860 current issuers, 2016+, with 8-K item codes.
- `sec/fundamentals_<yr>.parquet`: 10.2M XBRL values, 13,144 companies including delisted ones, with acceptance times.
- `alt/*`: FINRA per-stock short volume, SEC fails-to-deliver, Wikipedia page views. Queued.

**Timestamp caveat (verified with `research/probes/sec_time*.py`):**
- The SEC submissions API's `acceptanceDateTime` is sometimes true UTC and sometimes UTC plus one extra Eastern offset.
- The stored Eastern value is therefore either right or 4–5 hours late, never early. That is safe to use: it can delay a signal but never leaks the future.
- Studies that need the exact time read the filing's index page instead.

### Forced flows (`research/forced_flows.py`)

Weekly data. Excess vs the equal-weight universe. Dev = events before 2023, holdout = 2023 on.

**Follow-on offerings** (424B4/424B5 from companies listed more than 6 months; first prospectus per 30 days):

| Week vs. filing | 424B5 dev | 424B5 holdout | 424B4 dev | 424B4 holdout |
|---|---|---|---|---|
| −1 | +1.61% (t 8.5) | +1.04% (t 4.3) | −2.0% | −7.1% |
| 0 | −1.74% (t −11.4) | −2.38% (t −9.6) | −7.5% | −12.8% |
| +1 to +4, per week | −0.03 to −0.27% | −0.29 to −0.75% (t −2 to −4.5) | mixed | mixed |

- Companies raise money right after a run-up, then lag for weeks.
- **This is the first new effect that is robust in both periods.** Use it as a hard filter (never hold a recent issuer) and as a candidate short signal.
- The next step is predicting issuance before it happens: a shelf registration, cash burn and a recent rally.

**IPO lock-up expiry:**
- 1,477 IPOs identified (first trade plus a 424B4 within 3 weeks).
- There is no clean lock-up-week effect.
- Recent IPOs drift lower generally, about −0.5 to −1%/week around month 6, in both periods.

**Tax-loss / January** (YTD-loser decile, bought around Dec 20):
- Dev: +2.8% to +3.2% over 4 weeks (t ≈ 0.9, 6 years).
- Holdout: −0.3% to −0.5% (3 years).
- Not reliable.

### LLM filing reader (`research/llm_sample.py`, `research/llm_filings.py`)

**Sample:**
- Small-cap 8-Ks: $30M–$2B market cap, ≥ $300k/day traded, price ≥ $1.
- Items 1.01–8.01, excluding earnings (2.02).
- 5,000 dev filings (2023 – Mar 2025) and 12,000 holdout filings (Apr 2025 – Sep 2026, after the model's training cutoff, so it cannot know outcomes).

**Method:**
- Text is anonymised: company name and ticker are removed.
- Claude Haiku 4.5, via the Message Batches API, judges type, $ value, direction, materiality relative to company size, novelty, and red flags.
- Entry is at the first open after the authoritative acceptance time.

Results pending.

### Spike anatomy, step 1 (`research/spike_catalog.py`)

**Definitions:**
- Spike = a week ≥ +25% above the equal-weight universe; crash = ≤ −25%.
- Universe: price ≥ $2, ≥ $500k/day traded, ≥ 26 weeks listed.
- 2017 to Sep 2026: **9,945 spikes and 6,827 crashes** (about 1,000 spikes a year; 1,300–1,650 a year since 2020).
- Catalysts come from the SEC filings index plus the earnings table.

**Spikes:**

| Catalyst | Share | Next 4 weeks: median excess | % up |
|---|---|---|---|
| No filing (news or flow) | 39% | −7.3% | 38% |
| Earnings (scheduled) | 21% | −0.7% | 48% |
| Other filing (10-Q, S-3, 13G…) | 16% | −7.5% | 36% |
| Press release 8-K | 6% | −6.1% | 39% |
| Offering / dilution in the same week | 5% | −7.7% | 36% |
| Material agreement | 2% | −5.0% | 37% |
| M&A forms (under-counted: acquired targets are delisted) | 1.5% | −13.3% | 34% |
| Accounting / listing problem | 0.5% | −22.3% | 33% |

**Crashes:** offering-driven crashes keep falling (−14.1% median, only 26% up). Earnings crashes stabilise (−0.9%).

**Takeaways:**
1. **Chasing spikes after the fact loses.** Every unscheduled type fades by a median of 5–13% over the next month. Only earnings spikes hold.
2. **The catalyst decides what comes next.** Classifying the catalyst fast is worth something on its own: hold real scheduled news, fade unexplained spikes.
3. **39% of spikes have no filing behind them.** Explaining those needs news data (GDELT next). These are also the ones that fade.
4. **"Event minus one" therefore matters most for spikes we can enter early AND exit near the top.** Step 2 looks for signatures in the 1–8 weeks before, against matched controls.

### Steady risers at the 3%/week run rate (`research/steady_risers.py`, `research/results/steady_risers.txt`)

Run rate: 3%/wk = +12.6%/4 wk = +46.9%/13 wk.

**A. How common:**
- A steady run is 13 weeks at ≥ +46.9% with ≥ 9 up weeks, no week above +20%, and an in-window drawdown no worse than −12%.
- There were **3,323 such episodes since 2017** (about 100–700 a year). On a typical week 0.47% of the universe is in one.
- Any-path runs at the run rate are about 6× more common.

**B. Can a steady run be caught after 8 weeks?**
- Take stocks up ≥ 20–30% in 8 weeks with ≥ 6 up weeks and no week above +15%.
- They hit the run rate over the NEXT 13 weeks only 4–7% of the time. All stocks: 4–5%.
- Their 13-week excess return is +0.7% to +2.4%, the same sign in dev and holdout but small.
- **A steady path alone does not predict continuation.**
- Jumpy 8-week risers hit the run rate more often (12%) but crash more (29–38% fall below −20%). Holdout excess −3.3%.

**C. Smooth vs. choppy winners** (top 10% by 26-week return, split by share of up weeks):
- Smooth beats choppy over 13 weeks: +1.9% vs +0.3% in dev, +1.5% vs −3.4% in the holdout. t ≈ 1–1.7.
- Consistent direction, weak strength. This is the known "frog in the pan" effect.

### 8-K item codes (`research/item_events.py`, `research/results/item_events.csv`)

**Setup:**
- Every 8-K since 2017 from current filers, weekly data.
- Excess return vs the equal-weight universe ($2, $500k/day, 26+ weeks listed) in the 4 weeks AFTER the filing week.

**Baseline:**
- Conditioning on being in the universe at t gives a small negative drift, because losers later drop out of the universe.
- Over 4 weeks, current 8-K filers average −0.60% (dev) and −1.33% (holdout).
- **Read the item effects against that baseline.**

| Item | 4-wk after, dev (vs −0.60) | Holdout (vs −1.33) |
|---|---|---|
| 3.02 unregistered share sale | −2.79% (t −7.0) | −5.83% (t −9.7) |
| 3.01 listing deficiency | −2.51% | −7.76% |
| 3.03 holder rights modified (often reverse splits) | −1.19% | −5.15% |
| 5.01 change of control | −2.69% | −11.69% |
| 5.03 bylaws/charter (often split authorisations) | −1.15% | −2.65% |
| 1.01 material agreement (many are financing deals) | −0.99% (small caps −1.24%) | −2.64% (small caps −3.50%) |
| 2.01 acquisition/disposal completed | −1.17% | −3.60% |
| 2.02 earnings, 7.01 Reg FD, 8.01 other | ≈ baseline | ≈ baseline to −0.8% below |

- No item code predicts outperformance.
- Codes tied to **dilution and distress** predict underperformance well beyond baseline in both periods. That gives a second robust avoid/short list alongside the offering result.
- Item 1.01 mixes good contracts with financing deals. Separating them is the LLM reader's job.

### XBRL fundamental factors (`research/xbrl_factors.py`, `research/results/xbrl_factors.csv`)

**Setup:**
- Top-minus-bottom quintile within the $5 / $2M universe, 4- and 13-week horizons.
- 7,065 symbols matched by CIK. Survivorship caveat: delisted companies don't map to tickers.

**Results:**
- **No factor is robust.**
- Gross profitability: dev +1.6%/13 wk (t 2.7), holdout −3.5%.
- Revenue acceleration: dev +0.9%/13 wk (t 3.6), holdout +0.1%.
- Net issuance, low asset growth, ROA, earnings yield, book-to-market: |t| < 2 in both periods.
- The accruals test is broken (1% coverage): cash flow is reported year-to-date and needs a different build. This is low priority given the rest.
- Classic published factors add nothing usable here. That is consistent with their post-publication decay and with the 2024–26 rally in low-quality stocks.

### LLM filing reader: results (`research/llm_analyze.py`, `research/results/llm_filings.txt`)

**Run:**
- 16,996 of 17,000 filings judged.
- Cost: 38.5M input + 2.4M output tokens with Claude Haiku 4.5 Batches ≈ **$25 (≈ $1.50 per 1,000 filings)**.
- Returns are measured from the FIRST OPEN after the authoritative acceptance time, IWM-adjusted.
- The score was designed on dev (2023 – Mar 2025). The holdout (Apr 2025 – Sep 2026, after the model's training cutoff) was scored once.
- Anonymisation leaked some names (e.g. a summary named Tilray). That matters only for dev; the holdout is post-cutoff regardless.

**Bad news keeps drifting down after the open, in both periods:**

| Holdout | n | Day 1 | Day 5 | Day 20 |
|---|---|---|---|---|
| LLM direction −1 | 2,314 | −1.14% | −1.58% (t −5.2) | −2.41% |
| LLM direction −2 | 339 | −2.33% | −1.12% | −2.62% |
| 4+ red flags | 4,595 | −1.01% | −1.23% (t −5.2) | −2.96% |
| Dev, direction −1 | 972 | −0.76% | −1.17% (t −2.7) | −2.80% |

**Good news is priced by the open and then fades:**
- Direction +2: gap +7.6% at the open, then −0.4% (5d) and −1.1% (20d) in the holdout.
- Big positive deals (stated value > 20% of market cap) fade −2.8% to −4.4% over 20 days.

**Event types with the same sign in both periods (5-day / 20-day):**

| Event | Dev | Holdout |
|---|---|---|
| **Contract win** (the one positive) | +5.1% / +6.4% (t 2.4) | +2.6% / +5.0% (t 1.9; n = 207, ~12/month) |
| Clinical "positive" | −3.6% | −2.0% / −3.4% |
| Company announces an acquisition | −0.7% / −1.5% | −2.0% / −4.8% (t −4.1) |
| Equity financing | −0.8% / −3.1% | −1.7% / −3.4% |
| Executive departure | −0.6% | −1.1% |
| Partnership | −1.3% | −1.3% |

**Overall rank correlation** of the score with 1–20 day returns: +0.02 to +0.05.

**Conclusion:**
- Reading small-cap filings gives **a strong, cheap, consistent bad-news signal** (avoid/short) and **one long signal, contract wins**.
- It does not find broad positive under-reaction. Good news is already in the opening price.
- Shorting small caps is limited by borrow cost and availability, so the bad-news side is most usable as a filter on any long book. It can be a short book only where borrow is cheap.

### Spike anatomy step 2: pre-event signatures (`research/signatures.py`, `research/signatures_model.py`)

**Setup:**
- 1.56M stock-weeks (2017 – Sep 2026), 30 features known at the Friday close:
  - price and volume
  - FINRA short-volume share
  - fails-to-deliver (only files already published)
  - Wikipedia attention
  - filing counts and types
  - insider buys
  - earnings due next week
- LightGBM trained on 2017–2023 and scored once on 2024–2026.

**Results** (holdout; lift = the event's rate in the model's top 1% ÷ its base rate):

| Target | AUC | Base rate | Top-1% predicted rate |
|---|---|---|---|
| Spike next week (≥ +25% excess) | 0.89 | 0.86% | 9.8% (11×) |
| Crash next week (≤ −25%) | 0.93 | 0.64% | 17.6% (27×) |
| Run-rate quarter (≥ +46.9% in 13 wk) | 0.77 | 5.2% | 17.1% (3.3×) |

**What drives it:**
- Most of the predictive power comes from volatility. Top features by gain: 12-week volatility (21–47%), distance below the 52-week high, low price, and an earnings report due.
- Distress filings (3.01/3.03/5.01) and share sales (3.02) raise the odds of a spike 3× — and of a crash too.

**Payoff:**
- **Buy the 10 likeliest spikes each week:** catches about 1 spike a week but returns −1.1%/wk excess (median −3.2%).
- **Rank by P(spike) − P(crash):** about −0.2%/wk.
- **Top 20 by P(run-rate quarter), held 13 weeks:**
  - Mean +7.8% vs universe +3.6%. Median −5.8%.
  - 24% of picks lose more than 30% (universe: 8%).
  - Non-overlapping t-stats 0.5–1.3.
  - That is a lottery ticket, not an edge. It does beat a pure top-volatility basket (−12.3%).

**Conclusion:**
- Public pre-event signatures predict THAT a big move is coming (AUC ~0.9), not WHICH WAY.
- "Event minus one" is real for volatility. Direction must come from content: the filing reader's bad-news side, and contract wins.
- The natural instrument for "a big move is coming, direction unknown" is options (straddles). They are priced by the same crowd, so the test would be whether our predicted-move probability beats the options' implied move. That needs options history we do not have free.

### Avoid list and spike filter on slow momentum (`research/avoid_filter.py`)

**Setup:** 12-1 momentum, hold while ranked ≤ 100, entry filters only.

**Results:**
- **Avoid list** (3.02, 3.01/3.03/5.01, or a 424B prospectus in the last 8 weeks — 19% of top-50 momentum names):
  - Top 10: dev 26.4% → 21.4%, holdout 38.1% → 39.6% (max DD −42% → −34%).
  - Top 20: dev 18.3% → 17.8%, holdout 26.6% → 15.7%.
  - Not robust.
- **Spike filter** (skip the top-10 gainers over 1 or 4 weeks):
  - Top 10: dev 26.4% → 19.1%, holdout 38.1% → 34.6%.
  - **Worse.** It was removed from shadow #4 before its first run, so the shadow matches the backtested design.

**Takeaway:** the avoid signals help event-driven, short-horizon trading. They do not help a slow momentum book, whose winners often issue stock into strength and keep running.

### Shadow #6 live (Oct 11, 2026): `automation/shadow_filings.py`, `.github/workflows/shadow_filings.yml`

**Schedule:** twice each weekday, about 9:30pm ET and 8:40am ET.

**What it does:**
- Reads EDGAR's latest-8-K feed (feed parsing verified in Actions with `research/probes/edgar_feed.py`).
- Filters to small caps: $30M–$2B market cap, price ≥ $1, ≥ $300k/day traded, and the study's item list.
- Judges each filing with the study's exact prompt and model.
- Logs every judgement to `data/shadow_filings_judgements.jsonl`.

**Two hypothetical 20-session books, IWM-adjusted, entered at the first open AFTER each judgement:**
1. Contract-win longs.
2. Bad-news shorts (direction ≤ −1 or 4+ red flags), before borrow costs.

Closed trades go to `data/shadow_filings_ledger.jsonl`. Estimated cost is about $0.003 per filing.

**Fix found while wiring it:** the shadow workflows ran `git add` on a list of files that included ledgers not created yet. That makes git stage nothing, so shadows #4/#5 would have silently lost their first state on Monday. Now only existing files are staged.

## Winners first (Oct 11, 2026): `research/winners.py`, `research/results/winners.txt`

Start from the biggest winners and dissect them.

### Before the run

1,213 quarterly top-1% winners, 2017–2026; median next-13-week return +106%. They are compared with the bottom-1% losers (median −63%). Average percentile at the START of the quarter, where 50 = typical stock:

| Trait | Winners | Losers | Typical (middle half) |
|---|---|---|---|
| 12-week volatility | 82 | 85 | 42 |
| Distance below 52-week high | 74 | 78 | 44 |
| Share price | 24 | 22 | 55 |
| $ volume | 36 | 34 | 52 |
| 12-1 momentum | **45** | **36** | 51 |
| Earnings filed in last 13 wk | **47** | **39** | 51 |
| Form 4 activity | **48** | **40** | 50 |

- **Before the run, the biggest winners and the biggest losers look almost the same:** volatile, cheap, small, beaten-down lottery tickets.
- The differences are a few percentile points. Winners have somewhat better 12-1 momentum, are current on their filings, and show more insider-form activity.

### Where they were

- Pharma/biotech (SIC 28) is **29% of all winners, 2.6× its share of the universe**. These are binary clinical and regulatory events.
- Credit/lending (SIC 61) is 3.1× over-represented, and electronics/semis 1.6×.
- In each year, the five industries with the most winners hold 45–69% of that year's winners, against 30–34% of the universe. **Clustering is strong.**

### Is the clustering tradeable in advance?

Next-13-week excess, top vs bottom quintile:

| Signal | Dev spread | Holdout spread |
|---|---|---|
| Industry 13-wk momentum (SIC-3, leave-one-out) | +1.6% (t 1.6) | +0.5% (t 0.2) |
| Own 12-1 momentum | +2.1% (t 1.9) | +1.8% (t 1.7) |
| Strong stock in strong industry (vs universe) | +2.6% (t 2.4) | −0.7% |

- **Industry waves are visible only in hindsight.** Last quarter's hot industry does not reliably stay hot.
- Plain 12-1 momentum is the one trait that keeps working, which is consistent with shadow #4.

### AI post-mortems

`research/winner_postmortems.py`: each 2024–26 top/bottom-1% stock's 8-Ks are read to name the driver, whether its date was known in advance, and any precursor. Queued.

### Earnings run-up for momentum names (`research/earnings_runup.py`, `research/results/earnings_runup.txt`)

Excess return by week relative to the report week (0). Groups are 12-1 momentum percentiles, measured 3 weeks before the report.

| Group | Week −1, dev | Week −1, holdout | Week 0, dev | Week 0, holdout |
|---|---|---|---|---|
| Top 10% | +0.18% | +0.57% | +0.40% | +0.69% |
| 80–90% | −0.07% | +0.03% | +0.08% | +0.18% |
| Bottom 20% | +0.10% | −0.08% | +0.35% | −0.66% |

**The pre-registered rule did not work.** Buying top-20% momentum names one week before their report and holding 2 weeks returned −0.08% in dev and +0.67% in the holdout (t 1.0).

**The positive effect is confined to the top 10%.** That matches the earlier earnings-week result (top-2% reporters +1.1% to +1.5% a week). Narrowing to the top 10% is a post-hoc choice, so it stays a hypothesis for shadow #5, not a finding.

### Queued Oct 11 (parallel research runs)

- `research/fetch_trend.py`: cross-asset ETF and crypto daily bars, for time-series momentum and trend tests.
- `research/fetch_pdufa.py`: an FDA-decision (PDUFA) calendar mined from SEC full-text search, for a biotech run-up test. Pharma/biotech is 29% of the biggest winners.
- `research/fetch_asos.py`: hourly station observations, for the same-day Kalshi test (the high so far vs. market prices).

### Trend following, cross-asset ETFs and crypto (`research/trend_test.py`, `research/results/trend_test.txt`)

**ETFs** (41 ETFs, monthly signal, 10% vol target per asset). CAGR and Sharpe; dev = 2016–22, holdout = 2023–26:

| Book | Dev | Holdout |
|---|---|---|
| Long-only, 63-day | 16.3%, Sharpe 0.71, max DD −50% | 24.7%, Sharpe 1.08, max DD −20% |
| Long-only, 252-day | 10.5%, 0.50 | 28.6%, 1.20 |
| Long/short | 6.8–7.4%, 0.44–0.50 | 1.0–12.5%, 0.14–0.80 |
| SPY | 11.6%, 0.68, max DD −34% | 22.4%, 1.43, max DD −19% |

**Crypto** (16 coins, long when price is above its N-day average, otherwise cash; 25 bps costs):

| Book | Dev (2021–23) | Holdout (2024–26) |
|---|---|---|
| 50-day | 8.6%, Sharpe 0.52, max DD −31% | 14.7%, 0.77, max DD −32% |
| BTC buy & hold | 5.0%, 0.38, max DD −77% | 27.5%, 0.75, max DD −53% |

**Verdict:**
- **Trend following cuts drawdowns but adds no return.** ETF long/short barely makes money. Long-only roughly tracks SPY.
- Crypto trend matches BTC's Sharpe with half the drawdown.
- It is a defensive overlay, not a growth engine.

### Straddles on predicted movers (`research/options_straddles.py`)

The signature model predicts *who* will move (AUC 0.89 spike, 0.93 crash) but not the direction. So the natural trade is to buy a straddle on the names it flags. Alpaca option history only starts in Jan/Feb 2024, so this test is holdout-only. It buys the nearest-expiry ATM straddle at the entry close and holds it to expiry.

| Group | n | Mean P&L / premium | Median | Implied move | Realized move |
|---|---|---|---|---|---|
| Model top picks | 1,045 | −5.3% | −24.1% | 19.6% | 14.3% |
| Control (random universe names) | 1,520 | −6.4% | −23.8% | 6.4% | 4.5% |

**Verdict: no edge.** The options market already prices the moves the model predicts. The flagged names carry triple the implied move, and still realize less than that implied move. The model finds the same volatility the market maker sees.

### PDUFA run-up (`research/fetch_pdufa.py`, `research/pdufa_test.py`, `research/results/pdufa_test.txt`)

804 FDA decision dates (193 companies), mined from SEC full-text search. Only weeks after the date was public are counted. Median lead time is 128 days.

- **Decision week is negative:** −3.6% excess in dev, −2.2% in holdout (medians −1.6% / −0.9%). This is "sell the news" or binary risk.
- **No pre-decision run-up** in the 8 weeks before the decision; every weekly mean is within ±0.7%.
- **Strategy** (buy 4 weeks before, sell before the decision week): dev −0.02% (t −0.03), holdout +1.25% (t 1.4, win rate 54%). Weak and inconsistent.

**Verdict:** not a growth engine. The decision-week drop is a reason to keep known binary events out of a long book.

### Same-day Kalshi weather (`research/kalshi/sameday.py`, `research/results/kalshi_sameday.txt`)

The test asks whether the high observed so far (ASOS hourly data) beats Kalshi prices late in the day. The model takes the high so far plus a historical distribution of afternoon gains.

| Hour | Market log loss (dev / holdout) | Model log loss (dev / holdout) |
|---|---|---|
| 12:00 | 0.162 / 0.213 | 0.207 / 0.294 |
| 14:00 | 0.055 / 0.120 | 0.105 / 0.207 |
| 16:00 | 0.022 / 0.041 | 0.123 / 0.166 |

The market is far better calibrated than the model at every hour. Trades against it lose in both periods (holdout t −3.5 to −8.2). **Closed.** Participants already watch the live observations.

### Winner post-mortems (`research/winner_postmortems.py`)

Haiku read the filings around ~330 top winners and ~300 bottom losers and named each one's driver.

| Group | Unclear | Most common named drivers |
|---|---|---|
| Winners | 253 | earnings/guidance 20, contract/customer 12, acquired/merger 10 |
| Losers | 180 | delisting/distress 58, dilution/offering 50 |

**Verdict:**
- **Most big winners have no filing catalyst.** The filing stream explains losers far better than winners.
- This matches the earlier LLM-reader result: bad news is legible and drifts; good news is either priced at the open or never shows up in filings at all.

#### Post-mortem detail and precursor test (`research/precursor_test.py`, `research/results/precursor_test.txt`)

The sample was 333 winners and 328 losers. Every one had at least one 8-K in its window.

- **Scheduled catalyst:** 8% of winners and 10% of losers had one.
- **Hint before the window:** the model saw a "yes" or "partly" hint for 7% of winners and 13% of losers.
- **Named precursors that are observable as form types:**
  - merger communications (Form 425): AVAV, MOVE
  - proxy solicitation: SDEV
  - preliminary proxy votes on reverse splits or share authorisations: MLGO, TJGC
  - Nasdaq compliance hearings
  - the rest are one-off narratives.

I tested every observable precursor against the base rate, across all universe stocks from 2017 to 2026. Each event is the first such filing in a 4-week gap. Returns are excess returns starting the week after the filing.

| Precursor | 13-week excess (dev / holdout) | Winner rate (dev / holdout) | Base rate |
|---|---|---|---|
| Form 425 merger comms | −2.5% / −4.6% (t −4.3 / −5.4) | 2.3% / 1.9% | 3.8% / 5.2% |
| Proxy solicitation | +0.3% / +0.3% | 4.7% / 6.6% | 3.8% / 5.2% |
| Merger proxy | −4.9% / −6.0% | 3.7% / 2.1% | |
| Tender offer | −0.1% / −3.2% | 3.4% / 6.0% | |
| New 13D stake | −1.1% / −4.3% | 5.7% / 5.6% | |
| Late filer (NT 10-K/Q) | −5.1% / −11.0% (t −4.3 / −5.4) | 5.7% / 7.0% | |
| Preliminary proxy (vote) | −0.1% / −2.8% | 5.4% / 7.6% | |

**Verdict: no precursor is a buy signal.**

- Late filers, preliminary proxies and 13D stakes do raise the odds of becoming a run-rate winner, by about 1.4–1.5× the base rate. But their mean return is negative.
- That is the same lottery-ticket shape as the signature model: these filings predict volatility, not direction.
- Form 425 and merger proxies are reliably negative. Late filers are a strong avoid (−11% over 13 weeks in the holdout).

### Combined book: best Sharpe we can build, and leverage (`research/combined_book.py`, `research/results/combined_book.txt`)

The question: what is the highest Sharpe we can build from the robust pieces, and how far does leverage take it toward 3%/week?

Setup:
- **Long core:** slow 12-1 momentum (shadow #4).
- **Exclusions:** names flagged by filings are dropped. The flags are offering (424B or item 3.02, last 8 weeks), late filer (NT 10-K/Q, last 13 weeks), distress (items 3.01/3.03/5.01, last 8 weeks) and merger (425/PREM14A/DEFM14A, last 13 weeks).
- **Short leg:** new bad-news flags, restricted to price ≥ $5 and ≥ $5M/day so the names are likely borrowable. Borrow costs 4%/yr and trading 15 bps per side. Squeezes are not clipped.
- **Selection:** the long variant and short leg were chosen on dev; the holdout was scored once.

**1. Filing exclusions hurt the momentum core.**

| Long book | Dev CAGR / Sharpe | Holdout CAGR / Sharpe |
|---|---|---|
| Core, no exclusions | 26.4% / 0.75 | 38.1% / 0.85 |
| Excluding offerings | 19.1% / 0.62 | 28.2% / 0.75 |
| Excluding offering + late + distress | 15.2% / 0.54 | 11.5% / 0.46 |

Momentum winners raise money while their stock is hot, and keep rising anyway. The offering drift is a small-cap, non-momentum effect.

**2. The bad-news short leg has no edge among borrowable names.**
- Raw short legs lose 11–20%/yr in both periods.
- Relative to borrowable stocks, the combined flags earn +3.8% to +8.9%/yr excess in dev (t 1.9–3.6), but only −0.3% to +2.6%/yr in the holdout (t ≈ 0). That is before the 4% borrow cost.
- The strong event-study drifts live in names you cannot borrow.

**3. The short leg works only as a hedge.**
- Long plus 0.5× late-filer shorts: Sharpe 0.82 dev / 0.91 holdout, versus 0.75 / 0.85 for long only.
- Correlation between the long book and the short leg is −0.57. The improvement is hedging, not alpha.

**4. Leverage** (financing at 6%/yr):

| Book | Leverage | Dev CAGR / max DD | Holdout CAGR / max DD |
|---|---|---|---|
| Long only | 1.0× | 26.4% / −46% | 38.1% / −42% |
| Long only | full Kelly (1.4–1.5×) | ~28% / −69% | 41.2% / −56% |
| Long + 0.5× short | full Kelly (1.8–1.9×) | 31.2% / −68% | 44.7% / −65% |
| Any | 3× | −8% to +15% / −86% to −98% | |

**Ceiling: about 0.5–0.7%/week geometric**, with 55–70% drawdowns at full Kelly. 3%/week (366%/yr) is about 5× beyond what any tested combination supports, and the core is the best of 106 designs, so live results will be lower.

**Not yet testable: contract-win overlay.**
- LLM judgements cover only a 17k-filing sample. Contract wins are 1.7% of 8-Ks: 281 events, mean +4–6% excess over 20 days, but median about 0 (a lottery-like skew).
- A portfolio test needs the reader run over every small-cap 8-K from 2024 to 2026.

### Contract-win book with full coverage (`research/contract_book.py`, `research/combo_contract.py`)

**Data**
- The LLM reader now covers every qualifying small-cap 8-K from Jan 2024 to Sep 2026: 32,783 filings, about 17.9k of them new. The backfill cost about $26 (Haiku 4.5 via the batch API).
- "Early" = Jan 2024 – Mar 2025, used for choosing. It may overlap the model's training data.
- "Holdout" = Apr 2025 – Sep 2026, scored once.

**Event level** (IWM-adjusted, from the entry open)
- The baseline is bad: the average small-cap 8-K filer trails IWM by −0.9% / −1.0% over 20 days (median −2%).
- All contract wins with direction ≥ 1:
  - Early: +1.3% (n 218).
  - Holdout: +14.1% (n 323), but that figure is driven by one +3,400% name (BNAI). Without it, +3.5% (t 1.9).
  - Removing the best 10 holdout events brings it to 0.
- Contract worth ≥ 10% of market cap: +5.3% early (n 74) and +4.1% holdout (n 100).
  - Against random draws of the same number of 8-Ks, p = 0.03 early and p = 0.04 holdout.
  - The holdout 5-day gain is +5.3%, median +2.0%, t 2.9.
- All other positive news types: −0.9% / +0.05%. Contract wins are the only good news that drifts.

**Portfolio** (buy at the first open after acceptance, hold 20 sessions, equal weight across open positions, 25 bps/side)

The best design on early data: contract value ≥ 10% of market cap, hold 20 sessions, no per-name cap (about 5 positions on average, invested 98% of days).

| | Early | Holdout |
|---|---|---|
| CAGR / Sharpe / max DD | 113% / 1.60 / −29% | 72% / 1.21 / −34% |
| 50 bps per side | 100% / 1.49 | 62% / 1.11 |
| 100 bps per side | 77% / 1.28 | 45% / 0.92 |
| Without the 5 best events (ex post) | 31% / 0.76 | 52% / 1.01 |
| Without the 10 best events | 9% / 0.44 | 29% / 0.73 |
| 20 random 8-K portfolios (mean, best) | Sharpe −0.47, 0.84 | Sharpe −0.04, 0.75 |
| IWM | 0.6% / 0.13 | 25.9% / 1.20 |

**Combined with the slow-momentum core** (weekly, Monday to Monday)
- Weekly correlation between the two is 0.54. Both are small-cap risk-on bets.
- Blending does not beat the contract book alone:

| Book | Leverage | Early CAGR / Sharpe / DD | Holdout CAGR / Sharpe / DD | Holdout per week |
|---|---|---|---|---|
| Momentum core only | 1× | 29% / 0.73 / −28% | 46% / 0.94 / −42% | 0.74% |
| 50/50 blend | 1× | 65% / 1.20 / −21% | 71% / 1.30 / −35% | 1.04% |
| Contract book only | 1× | 90% / 1.25 / −27% | 90% / 1.41 / −31% | 1.24% |
| Contract book only | Kelly from early (1.66×) | 113% / 1.21 / −43% | 137% / 1.37 / −48% | 1.67% |

(At weekly resolution the contract book's CAGR differs from the daily figure above because of how the windows are aligned.)

**Verdict**
- This is the first edge that beats random controls in both periods, survives 50–100 bps costs, and survives removing its best five trades.
- It is still a lottery-skewed book with about 5 names, about 180 qualifying events in 2.75 years (roughly 1.3 per week), and only one regime (a hot small-cap market, 2024–26).
- The ceiling moves from about 0.5–0.7%/week to about 1.0–1.7%/week. 3%/week is still not supported.

**Live check:** shadow #6's records already hold the contract value and market cap, so the ≥ 10% sub-book can be read out of its existing ledger with no change to the shadow.

### Contract wins out of sample, 2017–2023, plus filters, exits, sizing and hedge (`research/contract_filters.py`, `research/llm_counterparty.py`, `research/results/contract_filters.txt`)

**Data**
- The LLM read every qualifying small-cap 8-K from 2017 to 2023: 58,124 filings, about $83. Total coverage is now 93,006 filings from 2017-01 to 2026-09.
- A second read of all 1,577 contract wins (counterparty type, how firm the deal is, timing) cost about $2.
- **Caveat:** the SEC filing set only includes companies that still have a ticker, so 2017–23 is survivor-biased. The random-filing controls share that bias.

**A. Out of sample (2017–2023, never seen by the design)**
- **Event level:** contract wins ≥10% of market cap gained +1.8% (IWM-adjusted, 20 days) versus −0.3% for all 8-Ks (p = 0.04, median −1.1%). For all contract wins it was +0.45% (p = 0.10).
- **Book** (≥10% of market cap, 20-day hold, equal weight, no cap):

| | CAGR | Sharpe | Max DD |
|---|---|---|---|
| Book, 2017–23 | 9.8% | 0.43 | −64% |
| IWM, 2017–23 | 7.3% | 0.41 | |
| Book, 2024–26 | 89% | 1.39 | |

- **Year by year:** −6%, −50%, +141%, +113%, +23%, −35%, 0%, then +165% (2024), +32%, +67%.
- Random-filing books averaged a Sharpe of −0.11 in dev (best 0.26).
- **Verdict:**
  - The edge is real but small: a percent or two over 20 days.
  - The book is a high-beta, small-cap lottery.
  - 2024–26 was an exceptionally kind regime for it.

**B. Filters (terciles chosen on dev)**
- **Adopted on dev** (worst group trails the rest at t < −2):
  - Drop the low third by contract value relative to market cap.
  - Drop US-federal-government customers.
- **On the holdout, both filters hurt:**
  - The federal effect reverses: −4.1% in dev, +3.6% in holdout.
  - Filtered base: holdout Sharpe 0.51, versus 1.39 unfiltered.
  - All contract wins filtered: holdout Sharpe 1.30, versus 1.55 unfiltered.
- No technical, fundamental or counterparty feature separates winners reliably. Holdout tercile means are dominated by a few lottery names.

**C. Exits, sizing, hedge (528 designs, chosen on dev)**
- **What works is breadth plus sizing:**
  - all contract wins, not only the ≥10% ones
  - inverse-volatility weights
  - a 25% cap per name
  - 10-day hold
- Dev-best design: dev Sharpe 1.04 (32%/yr, max DD −40%); holdout Sharpe 1.18 (47%/yr, max DD −35%).
- The median holdout Sharpe of the dev top-20 is 1.02.
- Early loser cuts and trailing stops are neutral.
- The IWM hedge lowers Sharpe (dev 1.04 → 0.96).

**Leverage on the dev-best design** (full Kelly from dev = 2.9×):

| Leverage | Holdout CAGR | Per week | Holdout max DD | Dev max DD |
|---|---|---|---|---|
| 1× | 47% | 0.74% | −35% | |
| 1.45× (half Kelly) | 62% | 0.93% | −48% | −56% |
| 2.9× (full Kelly) | 79% | 1.12% | −78% | −87% |

**Ceiling: about 0.7–1.0%/week at survivable leverage.** 3%/week is not supported by anything tested.

**Live tracking (Oct 11):** shadow #6 now runs a third book on the same judgements, `long_contract_div`. It is all contract wins (direction ≥ 1), held 10 sessions, weighted by 1/vol60 with a 25% cap per name, 25 bps per side. It is tracked as a daily NAV in `data/shadow_filings_state.json` (`div`) plus closed trades in the ledger. There is no extra LLM cost, and no orders are placed.

### Would reverting to the Apr–May version help? (`research/version_replay.py`, `research/probes/alpaca_equity.py`, Oct 16)

**The account itself**
- Apr 17 – May 29: +8.0%, versus SPY +6.5% and IWM +5.3%.
- Almost all of it came from one week: +12.1% in the week ending May 22. The picks that week were an AI/optical/space theme (FCEL +48%, PENG +18%, INTC +13%, MXL, POET, NBIS, LITE, RKLB, VECO and AAOI all up 7–13%). Without that week the stretch is about −4%.
- Peak $111,589 on May 22; −43.6% since.

**There is no single "version" to revert to.** Over Apr 20 – May 29:
- weights changed 8 times (Apr 20: catalyst 0.40 / sentiment 0.25 → May 22: momentum 0.35 / fundamentals 0.27);
- the ranking logic was redesigned on May 4;
- exclusion filters were added on Apr 20;
- the LightGBM model was retrained weekly.

**Replay.** Each snapshot's model, weights and feature list was re-scored on every logged week, using the top-10 forward 1-week return. In sample, every snapshot looks great: the current model averages +8.4%/week on the weeks it was trained on. After each snapshot's date (out of sample):

| Snapshot | Mean per week | Cumulative | Weeks |
|---|---|---|---|
| Apr 20 | −0.42% | −7% | 15 |
| May 08 | +0.04% | −1% | 13 |
| May 22 | −2.59% | −25% | 11 |
| May 29 | −2.45% | −22% | 10 |
| Jun 13 | −1.66% | −13% | 8 |
| Aug 01 | +1.17% | +5% | 4 |
| All names (benchmark) | +0.05% to +0.30% | | |

**Verdict:**
- The good stretch was a rising market plus one theme week, not a better version.
- The weekly self-refine/retrain loop fits the past and fails forward. That is why the stack is frozen.
- Reverting to May 22 would have lost about 25% more than the universe.

**Stops added to the revert test** (`research/stops_replay.py`). Each snapshot's top 10 was replayed out of sample, Mon open → Fri close, with the live rules: hard stop 7/10/15% by volatility, activation at max(3%, 0.75 × average win), then a trailing stop of min(vol/2, 15%).

| Snapshot | No stops | With stops | With stops, pessimistic | Universe |
|---|---|---|---|---|
| May 22, 10 weeks | −1.55%/wk (−15%) | −0.95%/wk (−9%) | −1.33%/wk (−13%) | +0.26%/wk |
| Apr 20, 14 weeks | −1.63%/wk | −0.88%/wk | −1.19%/wk | |

- The May 22 picks had 9 big winners (≥ +10%) and 14 big losers (≤ −10%).
- Stops cut losses by a third to a half but do not turn the book positive.
- In sample, the same snapshots show +4% to +8%/week, which shows how much the weekly retraining overfits.
- The live account also had stops through Jun – Aug and fell from $111.6k to about $74k.

### Theme detection (`research/theme_clusters.py`, `research/results/theme_clusters.txt`, Oct 16)

**Method.** Each week, stocks (≥ $3, ≥ $1M/day) are clustered by k-means on 26 weeks of market-residual weekly returns, about 40 names per cluster, 60–80 clusters, 2017–2026. Heat measures: 4- and 13-week cluster return, breadth, acceleration, breadth change.

**The detector finds real themes.** Snapshot for Oct 2, 2026:

| Theme | Members | 13-week return | Status |
|---|---|---|---|
| Tanker/LPG shipping | FRO, DHT, TNK, HAFN, INSW | +32% | breadth 0.62 |
| Crypto-treasury / AI-health | BMNR, SBET, MSTR, CRCL, TEM, GRAL | +23% | 4w +11% |
| Cloud/security software | NET, OKTA, S, RBRK, GTLB, ESTC | +21% | |
| Genomics tools | TWST, NTRA, ADPT | +14% | |
| Refiners | MPC, VLO, PSX, PBF, DINO | +16% | rolling over: 4w −5%, breadth 0.24 |
| Large SaaS | CRM, WDAY, MSFT, VEEV | | rolling over: 4w −8%, breadth 0.12 |
| IT services | ACN, CTSH, EPAM | | rolling over |

Some clusters are mixed, with no coherent story.

**It doesn't predict.**
- **Cluster level:** the rank IC of heat versus the next 4-week cluster excess return is −0.03 to +0.01 in both periods. The top-minus-bottom quintile spread is −0.3% to +0.3%.
- **Stock level** (Fama-MacBeth): cluster heat adds nothing beyond the stock's own momentum. Holdout 13-week cluster return: −2.8 (t −2.4); hot themes mean-revert.
- **Books** (4-week hold, 25 bps per side):

| Book | Dev 2017–23 | Holdout 2024–26 |
|---|---|---|
| Top 10 by own 13-week return, no clusters | −33%/yr | −58%/yr |
| Inside the hottest clusters | −5% to −10% | −14% to −29% |
| Early themes (accelerating, breadth rising) | −2.6% | +0.4%, max DD −43% |
| Equal-weight universe | +9.4% | +13.9% |

**Verdict.** Themes are easy to see and useful as a dashboard, but by the time a theme shows up in prices, its next month is a coin flip at best. This matches the earlier industry-momentum result. Horizons beyond 4 weeks were not tested.

### Forensic audit: what changed around the end of May? (Oct 16)

**Code, config and workflow changes, May 15 – Jul 5:**
- May 31: holiday guard now checks the *upcoming* week. This was a correct fix; without it, stale scores would have been traded.
- Jun 5–6: `collect_returns` day-count fix (training labels).
- **Jun 5: stage-5 rerank fix.** Live ranking changed from 0.5 × alpha + 0.5 × EV to alpha with a momentum tie-break.
- Weekly weight refinements.
- Model retrains on Jun 1, 6, 13 and 27. Feature importances drift gradually (volume surge / RS / momentum stay on top); there is no break.
- Nothing changed in `alpaca_trader` or `alpaca_monitor` in that window.

**The ranking change did not cause the decline** (`research/rank_formula_test.py`). Both formulas were re-scored on every logged week over the same eligible names; "actual" matches OLD before Jun 5 and NEW after.

| Ranking | Before (7 weeks) | After (11 weeks) | Pick volatility |
|---|---|---|---|
| OLD | +1.1%/wk | −2.04%/wk (−22%) | 13–20% |
| NEW | +2.6%/wk | −1.38%/wk (−15%) | 9–12% |

Reverting the formula would have lost more.

**What did change: the factor the model bets on flipped market-wide.** Top-decile excess return per week, across all logged names (`research/results/version_replay.txt` and inline check):

| Factor | Apr 10 – May 22 | May 29 – Oct 2 |
|---|---|---|
| Short-term RS | +0.61% | −0.89% |
| Regime-adjusted momentum | +0.79% | −0.37% |
| Volume surge | +0.01% | −0.39% |

The account's shape (up, then a steady slide) is the shape of short-term momentum in this period: a rebound rally in which chasing worked, then a market in which it reversed. The May 22 snapshot, frozen with no later changes, also lost −1.55%/wk out of sample.

### Themes at longer horizons (`research/theme_clusters.py` §1b/3b)

- Cluster-heat IC at 13 and 26 weeks is −0.05 to +0.02 in both periods.
- Books held 13–26 weeks do better than 4-week books but at best match the equal-weight universe:

| Book | Dev 2017–23 | Holdout 2024–26 |
|---|---|---|
| Early themes, 26-week hold | 10.2%/yr, Sharpe 0.50, max DD −41% | 8.7%/yr, Sharpe 0.46 |
| Equal-weight universe | 9.4%, Sharpe 0.51 | 13.9%, Sharpe 0.79 |

**Verdict:** "early" detected from price alone carries no edge. Getting in before a theme forms needs non-price information.

### Do the small fixes add up? (`research/avoid_stack.py`, `research/results/avoid_stack.txt`, Oct 16)

**Fixes tested** (each known at formation): skip the 5 biggest 1w/4w gainers, skip the top volatility decile, skip late filers, distress 8-Ks, merger filings, offerings, and LLM bad news; a 10% hard stop; for LIVE only, hold while ranked ≤ 50. Each fix was run alone, then as a greedy stack chosen on dev, and then with all fixes on.

**LIVE proxy** (weekly top 10 by the live-style composite):

| | Dev 2017–23 | Holdout 2024–26 |
|---|---|---|
| Base | −3.4%/yr, Sharpe 0.02, max DD −65% | +0.7%, Sharpe 0.22, max DD −56% |
| All fixes on | +1.4%, Sharpe 0.18, max DD −45% | +12.8%, Sharpe 0.58, max DD −24% |

- No single fix moves dev Sharpe by more than about ±0.07, except the stop, which is −0.22 dev but +0.44 holdout.
- **The fixes do add up**, by about +0.2 to +0.35 Sharpe, but only to roughly market level. They turn a losing book into a mediocre one; they do not create an edge.

**SLOW momentum** (shadow #4):

| | Dev 2017–23 | Holdout 2024–26 |
|---|---|---|
| Base | 26.4%/yr, Sharpe 0.75, max DD −46% | 38.1%, Sharpe 0.85, max DD −42% |
| All fixes on | 12.7%, Sharpe 0.54, max DD −35% | 23.9%, Sharpe 0.81, max DD −23% |
| Greedy pick: 10% stop only | 27.5%, Sharpe 0.81, max DD −34% | 34.9%, Sharpe 0.85, max DD −38% |

- On a book that already works, the filters remove winners: strong momentum names often have offerings, high volatility and bad-news days.
- Only the stop helps robustly, and mostly through drawdown.

### Filing flow as an early theme signal (`research/theme_filing_flow.py`, `research/results/theme_filing_flow.txt`)

**Data:** 20,752 positive and 19,620 negative LLM-judged 8-Ks, 2017–2026, mapped onto the weekly price clusters.
- The share of cluster members with recent good news, its change, bad-news share, and "good news spreading while price is still cold": IC at 4, 13 and 26 weeks is −0.08 to +0.04, with no significant t in either period.
- Book (members with positive filings inside the top-3 "quiet good" clusters, 26-week hold): dev 6.0%/yr (Sharpe 0.35), holdout 12.6% (Sharpe 0.65). Equal-weight universe: 9.4% (Sharpe 0.51) / 13.9% (Sharpe 0.79).

**Verdict:** filing news spreading through a theme does not lead its prices. Company-level contract wins still work (see the contract-win book); theme-level aggregation does not add anything.

### Strategy stack: diversify the surviving books, then lever (`research/strategy_stack.py`, `research/results/strategy_stack.txt`, Oct 16)

**Components** (weekly, 2017–2026, 364 dev weeks / 143 holdout weeks):

| Component | Dev | Holdout |
|---|---|---|
| SLOW (slow momentum + 10% stop) | Sharpe 0.81, 27%/yr | Sharpe 0.86, 36%/yr |
| CONTRACT (dev-chosen contract-win book) | 0.99, 32% | 1.28, 52% |
| ETFTREND (63-day, long-only) | 0.63, 15% | 1.39, 31% |
| CRYPTO (trend 50-day; cash before Jun 2021) | 0.31 | 0.73 |
| LIVEFIX (live proxy + all fixes) | 0.18 | 0.58 |

- Correlations are low: SLOW–CONTRACT 0.28–0.32, CONTRACT–ETF 0.21–0.39, CRYPTO about 0 to everything.

**Mixes** (weights chosen on dev, scored on holdout):

| Mix | Weights | Dev | Holdout |
|---|---|---|---|
| Max Sharpe | SLOW 0.19, CONTRACT 0.35, ETF 0.19, CRYPTO 0.27 | Sharpe 1.18, 22.7%/yr, max DD −21% | Sharpe 1.64, 39.3%/yr, max DD −14% |
| Max Sharpe, no crypto | SLOW 0.26, CONTRACT 0.48, ETF 0.26 | 1.16, 29.7%, max DD −24% | 1.50, 46.4%, max DD −22% |
| Equal weight | | 0.99 | 1.51 |

- LIVEFIX gets zero weight in every optimized mix.

**Leverage** (Kelly from dev; financing 6%/yr):

| Mix | Leverage | Dev | Holdout |
|---|---|---|---|
| Max Sharpe | 2.0× | 37%/yr (0.61%/wk), max DD −42% | 74%/yr (1.08%/wk), max DD −27% |
| Max Sharpe | 2.58× (half Kelly) | 44%/yr (0.70%/wk), max DD −53% | 95%/yr (1.29%/wk), max DD −35% |
| No crypto | 2.0× (half Kelly) | 49%/yr (0.77%/wk), max DD −47% | 87%/yr (1.21%/wk), max DD −42% |

**Caveats**
- The components were included because they survived earlier tests, so holdout Sharpe (1.5–1.6) is optimistic; dev (about 1.15) is the better guide.
- 2024–26 was a strong market for every component.
- The contract book's 2017–23 data has survivorship bias.
- Crypto is zero before 2021, which flatters its dev risk.
- Leverage needs margin; a Roth cannot lever, and small caps have higher margin requirements.

**Verdict:** this is the first combination at or above Sharpe 1.1 on data it was not designed on. About 1%/week becomes plausible at about 2× leverage, with roughly −40% to −50% drawdowns.

### Data checks: universe coverage and intraday stops (Oct 16)

**Research panel: complete.** It is built from Alpaca's full asset list: 15,008 symbols, 12,598 with data (NASDAQ 6,847, NYSE 2,891, AMEX 343, plus ETF venues), active and inactive. **Limit:** Alpaca keeps only about 2,500 delisted names, so 2017–2020 under-represents companies that later died. That flatters every backtest (small caps most), but comparisons between strategies are unaffected.

**Live universe: 23% of eligible stocks were missing.** Of 2,221 eligible names (non-fund, price ≥ $5, ≥ 500k shares/day), 520 were absent. Causes:
- **Suffix filter bug (212 names, since day one).** `01_universe.py` dropped every ticker ending in W, U or R. That rule is meant only for NASDAQ 5-letter warrants, units and rights. It removed MU, PLTR, PANW, INTU, MSTR, UBER, COHR, GLW, NOW, TER, MPWR, SCHW, LOW, KR, PWR and others.
- **Stale sources (about 300 names).** The primary NASDAQ list was a years-old GitHub dataset, so new listings never entered: SPCX, CBRS, HONA, FDXF.
- **Share-volume gate.** It also dropped expensive, heavily traded names such as MELI and FICO.

**Fix (Oct 16):**
- W/U/R rule applied to 5-letter tickers only.
- Alpaca's live asset list (NASDAQ/NYSE/AMEX, tradable, non-fund) unioned in.
- Live nasdaqtrader list read before the stale one.
- A stock also passes the volume gate at ≥ $25M/day.
- Dry run of tonight's exact upsert path (`research/probes/universe_dryrun.py`): 1,811 → **2,438** (+636, −9). All 25 spot checks present. Stage 1 takes 13 minutes.
- Health-check baseline updated.

**Effect on the trial:** the live system and shadows #1, #4 and #5 (which take their universe from `scores_final.csv`) change universe from the Oct 17 run. The Jan 5 live-vs-shadow comparison should start from that run.

**Intraday:** the earlier 5-minute study (`research/intraday_rules.py`, weekly top-15 picks, 2017–2026) found that intraday exit rules move results by only 0.1–0.2% per trade.

**The 10% stop on slow momentum fails on daily bars** (`research/stop_daily_check.py`). It was re-simulated on Alpaca daily OHLC for all 5,070 holding-weeks, 2017–2026; gaps fill at the open, intraday breaches at the stop.
- It triggers in 27.9% of name-weeks: 1,264 intraday, 152 gaps. Gap fills average −14%; the worst is −43%.
- Stopped weeks average a −10.6% fill. Without the stop, those same weeks returned −10.0%, so the stop just locks in the dip.

| SLOW | Dev Sharpe | Holdout Sharpe |
|---|---|---|
| Stop, daily-validated | 0.71 | 0.69 |
| No stop | 0.75 | 0.85 |
| Stop, weekly-low approximation | 0.81 | 0.85 (wrong) |

The stop is dropped. The strategy stack, re-run with SLOW without a stop, is unchanged in substance:
- Max-Sharpe mix: dev 1.16, holdout 1.65.
- At 2×: dev 35.7%/yr, max DD −44%; holdout 75.6%/yr (+1.09%/wk), max DD −27%.

### More books, and hedging out the market (`research/extra_books.py`, `research/hedged_stack.py`, Oct 16)

**Adding PEAD and INSIDER** (pre-registered dev picks, full 2017–2026 series):
- PEAD: Sharpe 0.77 dev / 0.78 holdout. INSIDER: 0.75 / 0.63.
- Combined max-Sharpe is unchanged: 1.16 dev / 1.64 holdout.
- Long US-stock books correlate 0.6–0.8 with SLOW and with each other through shared market exposure. More stock books ≠ more independent books.

**Market-hedged stock books.** Each stock book was regressed on IWM over dev; hedged book = book − β × IWM (short IWM futures or ETF).
- Betas: SLOW 0.80, PEAD 0.70, INSIDER 0.78, CONTRACT 0.74.
- Hedged books keep most of their alpha. CONTRACT hedged: Sharpe 0.91 dev / 1.10 holdout. SLOW hedged: 0.63 / 0.71.
- Hedged-book correlations: CONTRACT_h vs the others 0.03–0.10; ETF trend vs hedged books about 0.

| Mix (dev-chosen weights) | Dev Sharpe | Holdout Sharpe | Max DD (dev / holdout) |
|---|---|---|---|
| Unhedged max-Sharpe (before) | 1.16 | 1.64 | |
| IWM-hedged books + ETF trend + crypto | **1.41** | 1.68 | −11% / −10% |
| IWM-hedged books + ETF trend, no crypto | **1.39** | 1.54 | −12% / −13% |
| SPY-hedged mixes | 1.08–1.17 | | |
| SPY + IWM two-factor hedge | 1.6 | | |

- The SPY-hedged mixes give no gain.
- The two-factor hedge's 1.6 is **rejected**: its collinear betas (long SPY, short more IWM) embed a large-over-small bet that paid in both periods.

**Realistic weekly return**, IWM-hedged mix with no crypto, live Sharpe haircut 20% (about 1.12):

| Leverage | Per week | Max DD |
|---|---|---|
| 2× | 0.42% | −29% |
| 3× | 0.51% | −45% |

- Unhedged at the same haircut: 2× 0.53%/wk, max DD −55%.
- Hedging buys smoothness: about the same return for 10 points less drawdown, or a little more return at the same drawdown. It is not a step change in return.
- Needs a margin account that can short IWM (or IWM futures). A Roth cannot.

### DoD contract awards as a 5th book (`research/dod_awards.py`, Oct 16): **fails**

**Data.** war.gov/defense.gov block cloud servers (403); the RSS gives titles only, back to Aug 2024. History therefore came from USAspending: 47,817 new DoD awards ≥ $7.5M, 2017–2026. The base obligation date is treated as the announcement day; one month-page (2025-09, page 3) failed to fetch.

**Coverage**
- Only 16% of awards mapped to a current ticker, covering 145 companies.
- They are dominated by the big primes: LMT 1,201 events, BA 814, GD 716, LDOS 445, BAH 388.
- 58% of events lack a share count, so award size relative to market cap is unknown.
- Small contractors are mostly private, or already file 8-Ks, which the contract-win book catches.

**Event drift** (IWM-adjusted, 20 days):

| Award size vs market cap | Dev | Holdout |
|---|---|---|
| 0.1–1% | +0.75% (t 2.7) | +0.51% (t 0.7) |
| 1–5% | +1.77% (t 2.7) | −1.14% |
| ≥ 5% | −0.71% | −0.71% |

**Book** (dev-chosen: awards ≥ 0.1% of market cap, 20-day hold): Sharpe 0.53 dev / 0.27 holdout.
- IWM-hedged: 0.31 / −0.24.
- Weekly correlation with the contract-win book: 0.25.

**In the hedged stack**
- The optimizer gave DOD 16–19% weight on its low dev correlation. Dev Sharpe rose (1.39 → 1.44), but holdout fell (1.54 → 1.44 without crypto; 1.68 → 1.59 with crypto). This is the classic sign of a weak book overfitting the mix.
- **Excluded.** `strategy_stack.py` only includes it with `INCLUDE_DOD=1`.
- The live DoD feed question is moot.

### Shadow #7 live: the strategy stack (`automation/shadow_stack.py`, `.github/workflows/shadow_stack.yml`, Oct 16)

**What it tracks.** The four books that exist live, with frozen weights and IWM hedge ratios fitted on 2017–2023 (`research/hedged_stack.py` subset):

| Sleeve | Weight | Hedge |
|---|---|---|
| Slow momentum (shadow #4) | 14.5% | − 0.798 × IWM |
| Contract-win diversified book (shadow #6) | 35.3% | − 0.743 × IWM |
| ETF trend | 29.4% | none |
| Crypto trend | 20.8% | none |

- Backtest of exactly this mix: Sharpe 1.35 dev / 1.72 holdout. Without crypto (rescaled weights): 1.32 / 1.57.
- PEAD and INSIDER are not in it; they have no live implementation.

**How it is marked**
- Weekly, over shadow #4's Monday-to-Monday window, running Tuesday 10:10 ET with a Wednesday backup.
- The ETF and crypto books are recomputed from Alpaca daily bars each run (no state). On research data the replicas give ETF Sharpe 0.69 / 1.26 and crypto 0.52 / 0.77.
- The contract sleeve comes from shadow #6's daily NAV.
- NAV is tracked at 1×, 2× and 3× (6%/yr financing), plus each sleeve.
- Started at shadow #4's Oct 12 mark; first mark about Oct 20. The live data path was dry-run on Oct 16: all 41 ETFs and 16 coins present.

**Review.** The Jan 5, 2027 review task was updated to evaluate #4–#7. It also uses the Oct 19 universe-fix start for the live system and the price-based shadows.

## Kalshi passive market making, weather markets (Oct 16, 2026): `research/kalshi/market_making.py`

**Question.** Can a small account earn the spread by resting orders on Kalshi daily-high temperature markets? The aim is an uncorrelated income stream that funds the stack.

**Data.** 5,950 settled markets (14.7% stratified sample of 40,582, 14 cities, Jun 2024 to Oct 2026): 3.0M trades, 110M contracts. Dev runs to Oct 1, 2025; the holdout runs after. The maker side of each trade is held to settlement. All 14 series use the `quadratic` fee type: takers pay 0.07·p(1−p) and makers pay nothing.

**Maker edge, cents per contract**

| Cut | Dev | Holdout |
|---|---|---|
| All trades | 1.39 | 0.76 |
| Price buckets | 0.5 to 6.6, all positive | 0.4 to 1.8, all positive |
| Hours-left buckets | 1.2 to 2.2, all positive | 0.4 to 1.1, all positive |
| Single trades at the touch | 0.35 | 0.49 |
| Sweeps (taker crosses >1 price level) | 2.90 | 1.29 |
| Deepest level of a sweep | 3.39 | 1.95 |

- **Price impact after the trade.** On single trades the price ten minutes later has barely moved (about 0, maker's view). On sweeps the maker gains about 1.2–2.8¢ by then.
- **By month.** Every month from Jun 2024 to Oct 2026 is positive, but the edge is shrinking: about 2–4¢ in mid-2024, about 1¢ in 2025, about 0.6–0.9¢ in 2026, and 0.06¢ in a partial Oct 2026.
- **By city.** The newer series show losses in the holdout (TBOS, TDC, TSATX, TEWR).

**Passive book vs placebo.** The placebo shuffles the taker side within each market.

| Book | Sharpe, dev | Sharpe, holdout | Return on fill collateral |
|---|---|---|---|
| Real | 4.3 to 7.2 | 4.8 to 7.4 | about 4–9%/month |
| Placebo | −1.9 to +0.3 | −4.0 to +2.0 | about −2% to +2.6%/month |

- The real book wins on about 63–67% of days.
- The real book beats the placebo in every share and cap setting, in both periods.
- This is the first test in this program whose holdout result is not ambiguous.

**Why the backtest overstates it**

1. **The edge is the average maker's.** The book assumes we get our share of every trade. Back-of-queue fills are worse, and the queue at the touch is where pros cancel ahead of news. Single-trade fills at the touch earn only about 0.4¢.
2. **Resting orders tie up collateral.** Kalshi reserves funds for unfilled orders too. The capital figure above counts only fills, so true capital needs are 2–3x higher.
3. **The edge is decaying** as competition grows: from about 2.4¢ to about 0.6¢ in two years.
4. **Fees can change.** If Kalshi starts charging makers 0.0175·p(1−p), that takes about 0.2–0.4¢ off.

**Where the money is.** Most of the edge sits deeper in the book, where impatient sweeps hit. That suggests quoting a few cents behind the touch rather than at it: fewer fills, much better fills, and less racing against pros.

**Realistic size.** After a 50–75% haircut, expect roughly 1–3% a month on deployed capital:
- $2k → about $20–60/month
- $5k → about $50–150/month
- $10k → about $100–300/month

Capacity is not the binding constraint at these sizes. The deep-level pot alone is about $1–2M/yr market-wide.

**Verdict.** The edge is real and robust: positive in every bucket, period and month, and far above the placebo. It is small per contract and shrinking, and its size for a back-of-queue participant is unknown. The next step is a small live test (deep quotes, a few hundred dollars, about 8 weeks), measuring realized cents per contract against the 1.3–1.9¢ deep-level benchmark.

**Bot built (Oct 16):** `kalshi_mm/bot.py`, workflow `kalshi_mm.yml`, run in dry or demo mode only.

**How it quotes.**
- Rests post-only orders 2¢ behind the best bid on both sides.
- 5 contracts per quote, with a cap of ±25 contracts per market.
- $200 total budget, $40 daily loss stop.
- Quotes only 1–48h before close, in the 8 series that were positive in the holdout.
- A KILL file cancels everything. All orders are cancelled on exit.
- Logs quotes, orders, fills and snapshots for the realized-edge measurement.

**Tests.** Offline tests pass for quote logic and Ed25519/RSA signing. A 6-minute dry run against live public books parsed every series and produced about 40 two-sided quotes per cycle (≈$190 collateral if all rested). Touch spreads were typically 1¢.

**Next.** Demo-exchange run once demo API keys are stored as the GitHub secrets KALSHI_DEMO_KEY_ID and KALSHI_DEMO_PRIVATE_KEY. After that comes a funded small live test on an always-on host.

## IRA-compatible stack and risk overlays (Oct 17, 2026): `research/ira_stack.py`

**Caveat found.** The ETF-trend research book runs at a mean 3.2x gross (95th percentile 4.6x). The "1x" stack is therefore really about 1.6x gross, and financing on the extra ~0.6x (about 3–4%/yr) is not charged in the stack backtests or in shadow #7. This should be corrected before any capital decision.

**IRA version.** No margin, no shorting, no crypto, so:
- the IWM hedge becomes an inverse-ETF hedge, which costs cash: w·(1+β) of capital per book;
- crypto becomes BTC+ETH ETFs only;
- the ETF sleeve is capped at 1x gross.

**Results** (dev 2017–23 | holdout 2024–26):

| Version | Dev CAGR | Dev Sharpe | Dev max DD | Holdout CAGR | Holdout Sharpe | Holdout max DD |
|---|---|---|---|---|---|---|
| Taxable 1x | 19.9% | 1.35 | | 34.0% | 1.72 | |
| Taxable 2x | 32.7% | 1.14 | −28.5% | 63.7% | 1.55 | −24.8% |
| IRA 1x, ETF capped | 11.4% | 1.16 | −10.6% | 21.3% | 1.70 | −9.7% |

**IRA conclusion.** Sharpe survives, but returns are about one-third of taxable 2x. After roughly 24% annual tax, taxable 2x still compounds about twice as fast. The Roth is better used for a plain index core; the strategy stays taxable unless the IRA uses futures for leverage.

**Risk overlays on taxable 2x.**
- **Volatility targeting, 8-week lookback (best on dev):** Sharpe 1.14→1.40 dev, 1.55→1.61 holdout. Max drawdown −28.5→−23.5% dev, −24.8→−19.4% holdout. Average leverage in the holdout was 1.47.
- **13-week lookback:** holdout Sharpe 1.77, DD −19%.
- **Halve leverage beyond a 10/15/20% drawdown:** lowers dev Sharpe (1.03–1.10) and gives mixed holdout results. Rejected.
- **Recommendation:** vol targeting (8–13 week lookback) for any leveraged deployment.

## Theme / industry ETF momentum (Oct 17, 2026): `research/etf_momentum.py`

**Setup.** 4,144 ETFs (3,186 active plus delisted fund-named), excluding leveraged, inverse, option-income, buffer and bond funds. Point-in-time liquidity of at least $2M/day and one year of history. Grid of 120 configurations:
- lookback: 1, 3, 6 or 12 months, and 12 months skipping the last month;
- top 5, 10 or 20;
- weekly or monthly rebalance;
- optional absolute filter and de-duplication;
- 10 bps costs.

**Results.**

| | Dev Sharpe | Dev CAGR | Holdout Sharpe | Holdout CAGR | Max DD |
|---|---|---|---|---|---|
| Best on dev (12-1 month, top 20, monthly) | 0.67 | 15% | 0.44 | 10% | about −36% (both periods) |
| Grid median | 0.25 | | 0.73 | | |
| IWM-hedged best | | | 0.20 | | |

- Across configurations, dev and holdout Sharpe correlate at only 0.2: the ranking is mostly luck.
- Every configuration is below buy-and-hold SPY on a risk-adjusted basis in dev, with deep drawdowns (−30 to −45%). The absolute filter made no difference: some ETFs always have positive 12-month returns.

**Verdict.** Rejected. Industry/theme momentum via ETFs does not beat the market, and with the market hedged out it has almost no Sharpe left. That is consistent with the earlier stock-level theme work (detectable but not predictive). Survivorship bias would only make the true result worse.

**Stack check.** Adding the IWM-hedged ETF momentum book to the 4 live books:
- the dev optimizer gives it 9.7%;
- stack Sharpe goes 1.35→1.36 in dev and 1.72→1.64 in the holdout;
- its correlation with ETFTREND is 0.31.

Not added.

**Demo-exchange run (Oct 17, 5 h, $90 budget).**
- 560 cycles; 691 orders placed and 632 replaced as books moved.
- 21 fills (105 contracts), all as maker, zero fees.
- Max position 15 contracts (cap 25); one harmless "post-only would cross" rejection.

**Bugs found and fixed.**
1. Fill records overwrote the log timestamp.
2. Resting orders were not trimmed when fills pushed total exposure past the budget (peak $104 vs $90).
3. Cancel-all left 2 orders behind. It now handles per-order errors, re-checks, and confirms `resting_after: 0`; verified on demo.
4. Settlement records are now logged hourly, for realized P&L per contract.

**Status.** Mechanics verified. Next: a funded real account (a few hundred dollars) plus an always-on host for an 8-week edge measurement.

## Audit of failed and accepted tests (Oct 17, 2026)

Every test in this log was re-read against its code. Findings, most important first.

### Errors that change accepted numbers

**1. The stack's Sharpe was overstated.**
- The ETF-trend book holds 3.2x gross on average. The stack's account gross was 1.5x on average (95th percentile 1.9x) with no financing charged.
- Net of 6% financing on the true gross:

| | Before | Net of financing |
|---|---|---|
| Stack 1x Sharpe (dev / holdout) | 1.35 / 1.72 | 1.14 / 1.56 |
| "2x" Sharpe (dev / holdout) | | 0.93 / 1.40 |
| "2x" CAGR (dev / holdout) | | 25% / 55% |

- "2x" is really about 3x gross on average (max 4.3x).
- All Sharpes in this log are computed on total, not excess-over-cash, returns. Relative comparisons hold; absolute levels are a further ~0.1–0.2 too high.
- **Redo:** re-optimize the stack with the ETF sleeve capped at 1x gross (or financed) and excess-return Sharpes, then update shadow #7 expectations.

**2. Look-ahead in the weekly simulators.** `backtest.py` and `avoid_stack.sim` only consider names whose next-week return exists. That silently skips stocks about to be delisted or halted, and the +150% clip removes huge winners.
- Measured on SLOW (`scratchpad/lookahead.py`):
  - removing the look-ahead and the clip: dev Sharpe 0.78→0.79, holdout 0.96→1.05;
  - booking every non-acquisition-like disappearance (178 of 471 name-weeks) at −100%: dev Sharpe 0.76.
- **Immaterial for SLOW.** The same pattern exists in other weekly studies; with an effect this size it changes no verdict.

### Tests that were incomplete and deserve a better redo

| Test | What was missing | Could the verdict flip? | Redo |
|---|---|---|---|
| Contract-win book 2017–23 (35% of the stack) | The SEC filing set only includes companies that still have a ticker; 2017–23 filers that later delisted are absent | Moderate: dev Sharpe could fall | **Yes.** Add delisted filers via the EDGAR full index, mapped to Alpaca inactive tickers by name |
| Earnings drift (PEAD) | "Surprise" is the 2-day announcement return (EAR), not earnings vs expectation; weekly entry | Could strengthen a hedged PEAD book (currently 0.77/0.78) | **Yes.** XBRL seasonal-EPS surprise plus EAR, daily entry, IWM-hedged |
| Same-day Kalshi weather | Used METAR obs (routine + special), not the 1-minute data the NWS daily max is built from; the true max falls between obs and suffers C→F rounding | Possibly. The market won by a lot, but the model had a handicap traders don't | **Yes, cheap.** IEM 1-minute ASOS plus the 6-hour max groups. Also useful to the MM bot (avoid quoting after the max is effectively known) |
| Insider buying | No routine vs opportunistic split (Cohen-Malloy-Pomorski), the documented source of insider alpha | Possibly a modest book | Yes, lower priority |
| Kalshi cross-market scan | Rate-limit failures cached as "no data" | Unknown; nothing was measured | Rerunning (fixed) |
| XBRL accruals | Broken (1% coverage: cash flow is year-to-date) | Unlikely (factor decay) | Low priority |
| DoD awards | 16% ticker mapping, dominated by primes; obligation date ≠ announcement time | Unlikely: small contractors already 8-K, and those are in the contract book | No |
| Straddles | Traded/VWAP option prices, not bid/ask; holdout only | Unlikely: realized/implied was the same as controls | No |
| IPO lock-ups | Estimated dates, weekly data | Unlikely | No |

### Failures that hold up on review

These were checked and the verdicts stand:
- weekly-turnover momentum;
- regime / macro / options / flow switches (multiple splits, 60-year test);
- rank tranches and bands;
- post-scoring filters;
- large-cap reversal;
- themes and industry momentum (stocks, clusters, filing flow, ETFs; 4–26 week horizons);
- spike signatures (direction);
- precursors;
- avoid filters on slow momentum;
- the 10% stop (daily-validated);
- AI headline classification (clean post-cutoff fail);
- the forecast-based Kalshi weather model;
- ETF theme momentum.

### Systemic limits (not fixable with free data)

- **Survivorship:** about 417 delisted names are missing, and Alpaca keeps limited delisted history. This flatters small-cap long books.
- **One split:** a single dev/holdout split with a short (2.75-year), very bullish holdout that has been looked at many times. Holdout Sharpes are optimistic. Year-by-year (walk-forward) tables and a deflated Sharpe should accompany any capital decision.

## Audit redo 1: the stack, rebuilt honestly (Oct 17): `research/stack_v2.py`

**Changes.**
- ETF and crypto sleeves capped at 1x gross;
- idle cash earns T-bills;
- borrowing at 6%;
- Sharpe on excess-over-T-bill returns;
- IWM hedge betas from dev (SLOW 0.798, CONTRACT 0.743);
- weights re-chosen on dev.

**Sleeves (excess Sharpe, dev / holdout).**

| Sleeve | Dev | Holdout |
|---|---|---|
| SLOW_h | 0.59 | 0.62 |
| CONTRACT_h | 0.85 | 0.97 |
| ETFTREND (1x) | 0.41 | 0.83 |
| CRYPTO (1x) | 0.29 | 0.69 |
| PEAD_h | 0.57 | 0.27 |
| INSIDER_h | 0.55 | 0.02 |

Dev correlations between the four live sleeves are all within ±0.14.

**Mixes at 1x.**

| Mix | Weights | Dev | Holdout |
|---|---|---|---|
| Shadow #7 frozen weights | | exSh 1.08, 15.9%/yr, DD −14% | exSh 1.34, 27.8%/yr |
| Re-optimised live 4 | SLOW 0.10, CONTRACT 0.24, ETF 0.50, CRYPTO 0.15 | exSh 1.12, 12.6%/yr, vol 9.4%, DD −9.7% | exSh 1.38, 22.4%/yr, DD −8.5% |
| Adding PEAD/INSIDER | | 1.19 | 1.30 |

Adding PEAD/INSIDER is the overfitting pattern again; rejected.

**Year by year (re-optimised, 1x, total return %).**

| 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 YTD |
|---|---|---|---|---|---|---|---|---|---|
| +12.0 | +6.6 | +11.0 | +27.3 | +9.3 | +2.1 | +21.9 | +19.6 | +32.8 | +9.8 |

No losing year.

**Leverage (borrowing at 6% lowers excess Sharpe as leverage rises).**

| Leverage | Dev | Holdout |
|---|---|---|
| 2x fixed | 18.4%/yr, exSh 0.90, DD −22% | 39.1%/yr, exSh 1.31, DD −18% |
| **Vol-target, avg 2x on dev (8-week lookback)** | **23.2%/yr, exSh 1.16, DD −16%** | **30.2%/yr, exSh 1.35, DD −13%** (avg leverage 1.41) |

**Deflated Sharpe** (full 2017–26 Sharpe 1.20, assuming trial-Sharpe dispersion of 0.5):

| Designs tried | P(the Sharpe is real) |
|---|---|
| 100 | 0.42 |
| 500 | 0.15 |
| 2,000 | 0.05 |

This research program has tried hundreds of designs. Even honest numbers carry a real chance of being selection luck; shadow #7's live record is the arbiter.

**Bottom line.**
- Realistic, pre-tax: about 20–25%/yr (0.35–0.45%/wk) at vol-targeted ~2x, with drawdowns around −15 to −20%. That is about the previous "realistic" figure, now reached with smaller drawdowns and without hidden leverage.
- Shadow #7 still uses the uncapped ETF sleeve and the old weights. **Proposed change (needs Connor's approval):** cap the ETF sleeve at 1x, use the re-optimised weights, and add 8-week vol targeting.

## Audit redo 2: earnings drift with a real surprise (Oct 17): `research/pead_v2.py`

**Surprise.** XBRL seasonal EPS surprise (XSUE): 61,577 company-quarters, 5,406 companies; usable events 48,988.
- **Event study, 13-week excess by XSUE quintile.** Dev Q5−Q1 is −0.35% (t −0.7); holdout +0.94% (t 1.8). XSUE and EAR both positive: −0.33% vs −0.82% for the rest in dev; −0.38% vs −0.44% in the holdout.
- **Grid (48 designs).** The dev pick is still the old announcement-return score: exSh 0.83 / 0.86, unhedged, beta 0.61. XSUE designs: median 0.60 / 0.80.
- **Hedged, in the honest stack.** Dev 1.13→1.36 but holdout 1.37→1.24: overfit. Rejected.

**Verdict.** With a proper surprise measure, earnings drift adds nothing here. XSUE is only known at the 10-Q filing; 8-K exhibit EPS would be earlier, but the dev spread is not even positive.

## Audit redo 3: same-day Kalshi weather on official-basis temperatures (Oct 17)

**Data.** `research/fetch_asos1min.py`: IEM 1-minute ASOS, 14 stations, Jun 2021 – Oct 2026, stored as 5-minute running averages (ASOS's reporting basis).

**Agreement with the settled high** (full-day max inside the settled bucket):

| Source | Inside | Below | Above |
|---|---|---|---|
| METAR (original test) | 64.7% | 35.2% | 0.1% |
| Raw 1-minute max | 63.8% | | 24.8% |
| **5-minute average** | **87.5%** | 11.9% | 0.6% |

So the original test **was** handicapped: METAR missed the high a third of the time.

**Rerun** (`ASOS_FILE=asos5avg.parquet python research/kalshi/sameday.py`).
- **Model log loss improved sharply** (16:00 holdout 0.13; raw 1-minute was 0.57), but the market is still about 3x better: 0.04 at 16:00, 0.12 at 14:00 (model 0.20).
- **Dev-chosen trade** (14:00, edge threshold 0.10): dev +2.6¢/contract (t 2.5), holdout +0.5¢ (t 0.6).
- 16:00 shows +1.4¢ in the holdout (t 2.2), but it was not the dev pick (dev +0.5¢).

**Verdict.** Much closer to break-even than the original −2 to −3¢, but no robust edge: traders price the live readings better than this model. **Closed fairly this time.**

**Side benefit for the MM bot.** After about 14:00 local, the market knows the day's high. Resting quotes late in the day face informed takers, so the bot's 1-hour cutoff should probably move earlier for markets whose high is already in. Candidate for the live test.

**Shadow #7 v2 (approved by Connor, Oct 17).** `automation/shadow_stack.py` now also tracks the honest stack, beside the original (v1) and from its next mark:
- ETF and crypto sleeves capped at 1x gross, idle cash at about 3.8%;
- weights SLOW_h 0.104 / CONTRACT_h 0.238 / ETF 0.504 / CRYPTO 0.154;
- NAV at 1x and with 8-week vol targeting (leverage = 0.020698 / std of the last 8 weekly returns, clipped 0.5–3x, seeded with research returns Aug 7 – Sep 25), with 6% financing on the borrowed part.

Ledger rows carry a `v2` block; state is in `state["v2"]`. The Jan 5 review should compare v1, v2 at 1x and v2 vol-targeted.

## Bugs that helped: what was really going on (Oct 17)

Connor's rule: when a "bug" beats the corrected version, find out why before discarding it. Every such case in this log:

**1. Weekly-low stop approximation (looked better than the daily-validated stop).** It booked gap-downs at exactly −10%, a fill that cannot happen. Nothing to keep.

**2. ETF-trend book at 3.2x with no financing.**
- Re-tested with financing: leverage inside the low-vol ETF sleeve vs the same total volatility from account-level borrowing gives dev excess Sharpe 1.04 vs 0.95 and holdout 1.34 vs 1.33.
- A marginal risk-parity benefit. The apparent gain was mostly free borrowing. Nothing to adopt.

**3. The live system's mistimed trades (Tue-open in, Mon-open out beat the designed Mon-close timing, Round 1). A real effect.**

On the 5-minute data (the proxy's weekly top-15 picks, 2017–26):

| | Night (close→open) | Day (open→close) |
|---|---|---|
| Dev | +11.8 bp (t 9.4) | −11.7 bp (t −5.7) |
| Holdout | +16.4 bp (t 4.7) | −18.4 bp (t −4.4) |

- Monday daytime is the worst (−18 / −31 bp). This is the documented overnight/intraday "tug of war" in momentum stocks.
- After hedging out IWM's own overnight return: +7.3 / +11.5 bp per night (t 4.2 / 2.5).

**Execution lessons** (`scratchpad/timing.py`, weekly panel):
- **Never buy hot momentum names at the open.** LIVE book, buys at Monday open instead of close: dev −15.2%/yr vs −3.4%, holdout −11.3% vs +0.7%.
- **For slow momentum, sell timing barely matters.** Selling at Monday open hurts (0.75→0.67) because names being sold have already lost momentum. Tuesday-open exits are neutral.

**Overnight-only book (5-minute data, weekend excluded).** Before costs Sharpe 1.98 / 1.85. Very cost-sensitive:

| Cost per side | Dev Sharpe | Holdout Sharpe |
|---|---|---|
| 2 bp | 1.31 | 1.43 |
| 5 bp | 0.30 | 0.80 |

Closing and opening auction orders (MOC/MOO) fill at the official print with no spread, so real costs could be about 1 bp.

**Full test running:** `research/overnight_momentum.py`. Official daily open/close prints, full universe, three signals × top 10/20/50, with and without the weekend night, 0/1/2/5 bp, IWM-hedged, dev pick then holdout once.

## Overnight-only momentum, full test (Oct 17): `research/overnight_momentum.py`

**Setup.** Official daily open/close prints (Alpaca SIP), 2017–26, weekly signals, buy at the close and sell at the next open every night.

**Average night / day per basket (bp, before costs).**

| Basket | Night dev | Night holdout | Day dev | Day holdout | Beta to IWM night |
|---|---|---|---|---|---|
| LIVE top 10 | 12.3 | 12.4 | −6.9 | −6.6 | 0.7 |
| 12-1 top 50 | 13.8 | 19.7 | −2.6 | −11.8 | 1.0 |
| Last-week hot | about 0 | | | | |

IWM's own night is +6.3 bp in both periods.

- The 5-minute preview (+12/+18 bp on weekday nights alone) was overstated: the last 5-minute bar is not the official closing print.
- The weekend night is the biggest single night (LIVE: 16.9 / 26.2 bp vs 11.0 / 8.4 on weekday nights).

**Breadth.**
- The median name earns only about the market's night (+5–9 bp).
- Winsorised 10/90 baskets earn +10–13 bp; 52–54% of names rise overnight.
- The best 20 of 2,456 nights supply 26–31% of the cumulative total.
- **Real but right-tail-heavy.**

**Books** (Sharpe on daily returns; hedged = minus beta × IWM night):

| | Hedged Sharpe dev | Hedged Sharpe holdout | Raw return dev | Raw return holdout |
|---|---|---|---|---|
| Dev pick, 1 bp/side (LIVE top 10, with weekend) | 1.27 | 0.77 | 28%/yr | 26%/yr |
| Dev pick, 2 bp/side | 0.85 | 0.52 | | |
| 12-1 top 50, 1 bp (not the dev pick) | 1.07 | 1.76 | | |

At 0 bp the hedged Sharpe is about 1.7–1.8 in dev; the edge roughly halves with every basis point of cost.

**In the honest stack (weekly, IWM-hedged).**
- At 1 bp the dev optimizer gives it 55%. Dev excess Sharpe 1.12→1.64, but holdout **1.38→1.37**. At 2 bp: holdout 1.38→1.29.
- Correlation with the other books: −0.11 to +0.25.
- Classic dev-only gain: **does not improve the stack out of sample.**

**Against the pre-registered kill criteria.**
1. At least +5 bp hedged: borderline pass (winsorised hedged dev 3–6 bp, holdout 7–8 bp).
2. Survives 2 bp in both periods: weak pass (0.85/0.52).
3. Not a handful of names: partial (right-tail driven, median ≈ market).
4. Dev pick holds in holdout: degraded (1.27→0.77).

**Verdict.** A real, documented effect, but modest here, and decisively dependent on costs of 1 bp or less per side. Not a stack improvement on current evidence. The only way to settle the cost question is real auction fills: a paper shadow (MOC buys / MOO sells of the LIVE top 10 nightly on Alpaca paper) would measure fill price vs the official print. Proposed, not built.

## Audit redo 4: contract-win book with delisted filers (Oct 17)

**Added.** 591 later-delisted issuers (29% of inactive symbols matched by name via the EDGAR master index), 6,544 small-cap 8-Ks 2017–23, judged by the same LLM prompt (`llm_delist/`). Contract wins in dev went to n 1,138.

| | Survivors only | With delisted filers |
|---|---|---|
| Dev contract-win drift (20d, vs all 8-Ks −0.28%) | | +0.48% (p 0.105) |
| Base book (≥10% of mcap, equal weight), dev Sharpe | 0.43 | 0.42 |
| Dev-best design (all wins + filters, 10-day, 1/vol, 25% cap), dev Sharpe | 1.04 | **0.92** |
| Same design, holdout Sharpe | 1.18 | 1.17 (46%/yr) |

- Hedged CONTRACT sleeve: dev excess Sharpe 0.85→0.72, holdout 0.97→0.95.
- **Honest stack:** re-optimised live 4 at 1x goes from 1.12 / 1.38 to **1.04 / 1.37**. Vol-target ~2x: dev 21.1%/yr (DD −16%), holdout 29.0%/yr. Re-optimised weights barely move (0.115 / 0.214 / 0.506 / 0.165 vs shadow v2's 0.104 / 0.238 / 0.504 / 0.154), so shadow #7 v2 is left as is.
- Deflated Sharpe: P(real) is 0.35 at 100 trials and 0.11 at 500.

**Verdict.** Survivorship flattered the contract book's dev result by about 0.1 Sharpe. The holdout is unaffected, and the conclusions hold. Coverage is still partial (71% of delisted symbols unmatched), so the true dev figure is likely a little lower again.

**Audit redos complete:** stack rebuilt; PEAD (real surprise) rejected; same-day weather closed fairly; contract survivorship measured. The cross-market Kalshi scan is re-running after its third bug fix (sampling dropped the window column).

**Shadow #8 live (approved by Connor, Oct 17): overnight-only momentum.** `automation/shadow_overnight.py`, `.github/workflows/shadow_overnight.yml`.
- **Picks:** LIVE-proxy top 10 each Friday, through the same panel builder and research code as #4.
- **Marking:** every trading morning, last official close → today's official open.
- **NAVs:** raw at 1 and 2 bp/side, IWM-hedged (beta 0.67) at 1 bp, the basket's daytime return, and IWM's own night.
- **Schedule:** cron weekdays 11:20 ET plus an 18:20 ET backup; idempotent and catches up missed nights. First entry close Mon Oct 19, first mark Tue Oct 20.
- **No orders:** official prints stand in for auction fills, so fill quality still needs real orders to measure.
- **Dry run on Oct 12–16** (formation Oct 9: MRNA, HPE, DELL, PAYS, TEAM, OKTA, ECO, LITE, HZO, ASX): nights −184, −203, −370, −6 bp; raw NAV 100 → 92.5. Verified against raw prints (DELL 507.93 → 471.21, LITE 896 → 845 overnight on Oct 14–15) as a genuine momentum gap-down week, not a bug. It is a reminder that the left tail is real.
- **Fix found:** the free SIP feed refuses queries ending within 15 minutes of now, so the shadow queries bars up to 20 minutes ago.

**Earnings nights in the overnight book (Oct 17).** Earnings name-nights are those whose open is the first reaction session.

| Basket | Share of name-nights | Share of the cumulative night return | Mean earnings night (sd) |
|---|---|---|---|
| LIVE top 10 | 1.2% | 18% | +179 / +202 bp (sd 7–11%) |
| LIVE top 50 | 1.3% | 11% | |
| 12-1 top 50 | 1.2% | 7% | |

Momentum names mostly beat on earnings.

**Excluding them lowers Sharpe** (LIVE top 10 hedged at 1 bp: 1.27→0.94 dev, 0.47→0.18 holdout) **and does not change the worst night or drawdown** (worst −7.8% / −12.2% either way). The book's tail risk is market/sector-wide momentum gaps (like Oct 14–15), not single-name earnings.

**Keep earnings nights.** Manage the tail with breadth (top 50 was steadier), the IWM hedge and possibly sector caps.

**Sector cap (Oct 17, before shadow #8's first mark; approved by Connor).** At most N picks per SEC SIC 2-digit industry; unknown SIC is never capped.

| Basket | Cap | Hedged Sharpe dev | Hedged Sharpe holdout | Holdout worst night | Holdout max DD |
|---|---|---|---|---|---|
| LIVE top 10 | none | 1.27 | 0.77 | −12.2% | −28% |
| LIVE top 10 | 3 | 1.26 | 0.78 | −8.0% | |
| LIVE top 10 | **2 (dev best)** | **1.39** | **0.87** | **−7.4%** | **−25%** |
| 12-1 top 50 | 10 / 5 | no gain | | | |
| LIVE top 50 | 5 | 1.26 | 1.04 | | |

Shadow #8 now applies cap 2 (SIC from SEC submissions, cached in state; workflow passes SEC_USER_AGENT). Dry run: OKTA (the third SIC-73 name) was replaced by IOVA; the Oct 12–16 week was still −7.2%, a broad momentum gap that sector caps cannot diversify away.

## Drawdown protection beyond stack-level vol targeting (Oct 17)

Connor asked for confidence measures and back-off rules to protect gains. Tested on the honest 4-book stack with the current v2 8-week stack-level vol target (~2x).

| Version | Dev exSh | Dev CAGR | Dev DD | Holdout exSh | Holdout DD |
|---|---|---|---|---|---|
| **Current v2** | **1.06** | **21.1%** | **−16.4%** | **1.31** | −12.5% |
| + per-book vol targeting (8/13/26 wk) | 0.85–0.97 | | −15 to −18% | 0.95–1.25 | −11 to −13% |
| + per-book equity-curve filter (cut a book to 50% when its trailing 13/26-week return < 0) | 0.76–0.86 | | worse, −18 to −21% | 1.25 | |
| Same filter cutting to 0% | 0.34–0.51 | | | | |
| Both combined | 0.67 | | | 1.02 | −9.9% |

The equity-curve filters cut books after losses and miss the rebounds. That matches the factor-momentum finding: momentum outperforms *after* lagging.

**Conclusion.** Every added back-off rule lowers dev Sharpe. Together with the earlier failures (regime labels, 12 stress features, options/credit/short-volume signals, fixed stops, drawdown de-levering) and the successes (vol targeting; vol-managed + macro momentum, shadow #3):
- **drawdowns are not predictable from these signals, but volatility is**;
- the stack-level vol target already in shadow #7 v2 is the protection that works.

## Kalshi cross-market scan: results (Oct 17)

> **Superseded by the full-coverage update below (Oct 18).** The numbers in this section came from 1,970 of 6,654
> series with volume: a sampling bug silently skipped every series whose volume was concentrated in a few markets.: `research/kalshi/mm_scan.py`, `scan_analysis.py`

Coverage: 10,429 of 15,187 series cached (the rest were request failures, not cached; re-dispatched to fill in).
1,970 series had enough settled volume (>= 20k contracts): 18,652 sampled markets, 12.2M trades, 1.45B contracts.
Samples are volume-weighted, 12 markets per (series, first 90 days / last 90 days), up to 3,000 trades per market
(the most recent ones), so the data is mostly 2026 and mostly high-volume markets.

**Average maker edge** (maker side of every trade, held to settlement, clustered by market): +0.71c, t 5.8.
- By series age at close: 0-30 days +1.14c (t 6.5); 31-90d +0.30 (t 1.3); 91-180d +1.17 (t 3.1); 181-365d +0.12 (t 0.4); >1y -0.57.
- Same series, early vs late window (n = 479): median 0.94c -> 0.39c. New-series edge is real but modest, and
  "new" is confounded with one-off political/election series.
- Categories: Sports +0.72 early / +0.52 late (most of the volume); Financials late -6.4c (t -6.1, makers lose);
  Weather +0.2 (small sample here; the dedicated study found 0.76c holdout); Politics +1.4 early / -0.2 late.
- Per-series rankings are mostly noise: of 289 eligible late-window series, 11% have t > 2 and 7% have t < -2
  (12 markets each). The stand-outs with big t are multi-outcome longshot markets (NBA triple double t 13.8,
  Korn Ferry t 9.8, NFL first TD t 8.0, DP World R1 leader t 8.1, F1 pole t 6.3) -- the same longshot bias below.
- Sports by contract type: spreads/totals early +2.1c / +1.2c but negative late; props +0.9 / +1.9; game winners +0.3 / +0.4.
  NHL (-4.9c, t -3.5), Serie A and CS2 negative; MLB +2.7, NBA +1.6 (t ~2.5).

**Calibration (all categories): a strong favourite-longshot bias.**

| YES price | 0-5 | 5-10 | 10-20 | 20-35 | 35-50 | 50-65 | 65-80 | 80-90 | 90-95 | 95-100 |
|---|---|---|---|---|---|---|---|---|---|---|
| settled minus price (c) | -1.3 | -4.3 | -5.9 | -4.9 | -1.0 | -0.7 | +6.1 | +3.7 | +3.0 | +0.5 |

**Longshot fade** (buy NO as a taker when YES is cheap, at the prices where takers actually sold YES, held to
settlement, after the 0.07*p*(1-p) taker fee; clustered by event):

| YES price | events | fade c/contract | t | return on NO cost |
|---|---|---|---|---|
| 0-5c | 9,855 | +0.85 | 5.0 | 0.9% |
| 5-10c | 8,863 | +2.61 | 6.1 | 2.8% |
| 10-20c | 9,449 | +4.17 | 6.6 | 4.9% |
| 20-35c | 9,602 | +3.91 | 3.6 | 5.4% |
| 35-50c | 8,934 | -1.25 | -0.7 | -2.2% |

Positive in 2026 for sports (+2.4 / +3.9 / +3.3c in the 5-10 / 10-20 / 20-35 buckets) and non-sports (+4.1 / +6.6 / +8.7c),
and in 2023-2025 where there is data. Negative only in Weather, Mentions, Commodities.
Caveats: essentially one year (2026) of data; sampled markets are high-volume; returns are per settlement cycle
(days for sports), with a lose-the-stake tail (NO at ~85c pays -85c when the longshot hits); depth at the bid
limits size. This matches the published Kalshi maker/taker findings (cheap contracts are overpriced).

**Proposals (not built; need Connor's approval):**
1. Paper shadow "longshot fade": each day, markets closing within 24h with YES bid 5-35c, ex Weather/Mentions/
   Commodities: record buying NO at the NO ask, fixed $ per event, mark at settlement. 8 weeks before real money.
2. Bot tilt: in the weather MM bot, quote only the NO side when YES is under 35c (sell longshots, don't buy them):
   maker edge plus the bias, no taker fee.
3. Weekly new-series watch (`NEW_ONLY=1`): edge in a series' first 30 days is ~1.1c vs ~0.3c later. Worth a weekly
   run, but the current NEW_ONLY path re-lists all 15k series; it needs a filter on series first-close date
   before fetching trades to be cheap.

### Full-coverage update (Oct 18)

**Bug:** `scan_series` drew markets with pandas' weighted `sample(replace=False)`, which raises when one market carries
more than 1/n of a series' volume. The exception was caught and printed, not cached, so ~4,750 series -- many of the
biggest one-off events, Mentions and soccer markets -- were silently skipped (the follow-up run looked like
"request failures"). Fixed with numpy sequential weighted sampling; code errors now surface as ::warning:: and a
coverage notice. Re-run: 15,187 series attempted, 0 request failures, 0 code errors; 6,654 series with data.

**Maker edge, full coverage:**
- By series age at close: 0-30d +1.16c (t 17.6); 31-90d +0.63 (t 4.5); 91-180d +0.88 (t 4.4); 181-365d +0.33 (t 1.7); >1y +0.63 (t 2.1).
  New series still pay most, but the drop after launch is gentler than the partial sample suggested.
- Sports +1.24c early (t 11.5) / +0.68 late (t 3.1); Mentions +1.37 / +0.99; Entertainment +1.24 early but 0.02 late;
  Weather +0.33 / +0.54; Financials ~0 (the -6.4c late figure was a small-sample artifact).

**Longshot fade, full coverage** (taker-NO prices, after fee, clustered by event):

| YES price | events | fade c/contract | t | return on NO cost |
|---|---|---|---|---|
| 0-5c | 21,771 | +1.06 | 13.3 | 1.1% |
| 5-10c | 19,399 | +3.33 | 10.7 | 3.6% |
| 10-20c | 20,362 | +4.86 | 10.5 | 5.7% |
| 20-35c | 20,236 | +5.36 | 7.4 | 7.4% |
| 35-50c | 18,993 | +0.36 | 0.3 | 0.6% |

YES 5-35c by half-year: 2024-H2 +6.6c, 2025-H1 +5.3, 2025-H2 +4.4, 2026-H1 +4.3, 2026-H2 +3.6 (t 3-7 each; earlier halves are thin
and mixed). Positive every half since 2024 but slowly shrinking -- the same decay seen in the weather maker edge.
By category (5-35c): Sports +4.9c (t 14.1, 36k events), Politics +5.1, Elections +4.5, Entertainment +3.5, Crypto +5.5,
Weather +2.8 (now positive), Mentions +1.7 (weak); Financials, Commodities, Science/Tech and World are zero or negative.

**Verdict:** both findings are stronger on full data. The proposals stand, with the exclusion list updated to
Financials / Commodities / Science-Tech / World (Weather and Mentions no longer excluded, Mentions low priority).

## Longshot fade as a strategy: does NOT hold (Oct 18): `research/kalshi/longshot_fade.py`

The scan's longshot result (+3-5c per contract) was contract/trade-weighted across all trades. Tested as rules one could run:
- **First-time-in-band entry** (per market, $10 NO, max 3 per event): taker -6 to -8% per trade on 2026, t -10 to -16.
  Cause: contracts that end up winning pass through every price band on the way to $1, so "ever traded in band"
  over-selects winners. Same data, per market: in-band YES settled 26% vs ~17c average price; markets that FELL into
  the band settled YES 29%. Market-equal fade -10c (holdout) vs +2c trade-weighted vs +4c contract-weighted.
- **Snapshot rule** (no path selection: price = last trade at close-h, h = 1-96h; bands 5-15 ... 20-40c):
  dev-picked cell 5-15c at 1h: dev +4.7% (t 7.6) -> holdout -0.8% (t -1.7) at a 0.5c half-spread, -1.4% at 1c.
  Holdout is negative in essentially every cell (-0.3% to -6%). Maker version (rest an offer at p, filled only if a
  later taker buys YES at >= p) is worse: -5% holdout at the dev pick -- adverse selection.
- **New-series market-making edge, re-weighted per market:** 0-30d series +0.25c (t 1.9) on 2026 vs +1.21c contract-weighted;
  older series ~0. The contract-weighted figure is driven by large fills a fixed-size bot won't get.

**Verdict:** rejected. The bias exists in aggregate but sits in large trades / paths that a rule can't select in advance.
None of the three proposals (paper fade, bot tilt, new-series watch) go ahead. Lesson for every Kalshi study here:
report per-market (and per-fill) results, not only contract-weighted ones. The weather MM edge (1.39c / 0.76c) was
measured contract-weighted too; the real-money pilot's per-fill P&L is the test that settles it.

Demo vs prod (probe, Oct 18 afternoon): same tickers, but demo 24h volume per weather market 20-390 contracts vs
2,000-23,000 on prod, and demo books were empty while prod had 1,000-4,000 contracts at the best bid. Demo is a
separate, thin exchange: real events and settlements, not real prices or fills.

## Weather MM edge re-measured per fill (Oct 18): `research/kalshi/mm_perfill.py` -- holds

After the longshot result flipped under re-weighting, the weather MM edge was re-measured the way the bot earns it
(bot filters: 1-48h to close, 3-97c; dev < 2025-10-01 <= holdout; 3.0M trades, weather sample).

| holdout | per contract | per trade | per fixed-5 fill | per market (t) |
|---|---|---|---|---|
| maker at the touch | +0.90c | +0.81c | +0.95c | +0.94c (7.8) |
| deep fill, 2c behind (sweep reached our level) | +2.85c | +2.86c | +2.85c | +3.55c (14.4) |

Weighting barely matters here (unlike the longshot fade): the edge is spread evenly across trades and markets.
Deep fills are certain when a sweep trades beyond our level (price priority), so the fill proxy is sound; the edge is
net of the adverse selection in those sweeps. Positive in every price bucket; by time to close, 6-48h carries it
(6-12h +2.2c, 12-24h +3.7c, 24-48h +2.4c) while 3-6h is ~0 (thin, 600 fills) -- consider MIN_HOURS = 6 for the pilot.
Verdict: the real-money pilot is justified; expect ~+2-3c per filled contract before any queue/latency slippage.

## Weather expansion: which other temperature series earn (Oct 19): `research/kalshi/weather_expand.py`

The bot's per-fill deep-fill edge (2c behind, size 5, 6-48h to close) on every daily high/low temperature series,
~52-60 sampled settled markets per series from the last 365 days, full trade histories. Control = the current series
measured identically (Austin was dropped by a filter bug -- `US$` also matched KXHIGHAUS -- so it was not re-tested).

- Control (7 current cities): per-market edge 0.9-5.7c, median 3.5c; t 0.4-3.4 (only ~52 markets each). Dallas 5.7c,
  Philadelphia 3.8, Miami 3.7, NYC 3.5, LA 1.5, Chicago 1.0, Denver 0.9.
- 36 other series with data: 67% positive per market; t > 2 in 3, t < -2 in none (about 1 would pass t > 2 by luck).
  Daily HIGHS median +2.2c per market; daily LOWS +1.0c with thin volume (1-4 fills per market) -- skip the lows.
- Pass (per-market > 1.5c, t > 2.5, recent-180d > 0.5c, >= 5 fills/market): **Atlanta high (KXHIGHTATL) +5.5c t 3.4,
  Boston high (KXHIGHTBOS) +4.8c t 2.7, Las Vegas high (KXHIGHTLV) +4.1c t 3.2** -- volume ~4-7k contracts/market,
  similar to the control; positive in both halves of the year.
- Next tier (positive, not significant): Houston, Minneapolis, Phoenix, Seattle, San Francisco highs (2-3c, t 1.0-1.7).

Verdict: add ATL, BOS, LV. At the current $90 budget the bot is already capital-bound (resting orders fill the budget),
so more series spread the same money over more markets rather than adding profit; the value shows up when the budget grows.

## Intraday strategies: all rejected (Oct 19): `research/intraday_strats.py`

5-minute SIP bars 2017-2026 for SPY/QQQ/IWM/DIA, 10 sector SPDRs, 48 large stocks; costs 1 bp/side (index ETFs),
2 bp (others). Dev 2017-23 pick, holdout 2024-26.
- A intraday momentum (first half hour -> last half hour, index ETFs): dev pick Sharpe -0.37; holdout -2.06, gross -1.3 bp/trade.
  No variant has positive gross returns in the holdout worth trading (best +0.7 bp). The published effect is gone.
- B short-term reversal (stock drops vs SPY, buy, SPY-hedged, hold 15-60 min): dev pick +3.9 bp net (Sharpe 1.35) ->
  holdout -8.5 bp net, gross -2.5 bp. Holdout gross is ~0 across all variants.
- C opening-range breakout: negative in dev and holdout (holdout gross +0.4 bp median, below any realistic cost).
Verdict: at retail costs there's nothing at 5-minute to 1-day horizons here; gross edges are 0-1 bp vs 2-4 bp round-trip costs.

## Intraday follow-ups (Oct 19): `research/intraday_timing.py`

**Overnight execution timing** (live-proxy top-10 picks, 5-min bars, weekday nights; vs buying at the close auction
and selling at the open auction): every alternative is worse or equal. Moving the entry earlier (15:30 / 15:45 / TWAP of
the last 30 min) changes ~0 bp; moving the exit later costs 4-6 bp per night by 09:35-10:00 and ~12 bp by 10:30 (dev
t -2 to -5; holdout same sign). Conditional exits (hold if gapped up / first bar up) are worse still. And leaving the
auctions adds spread. Verdict: the MOC-in / MOO-out design is already the best execution; a live version must use
auction orders (sell ON the open, not a market order a minute after it).

**Multi-timeframe trend + dip** (62 liquid symbols; long when the 60-min trend is up, the prior 15 min dipped and the
current bar turned up; optional 20-day filter; hold 30/60 min or to the close): the dev pick (60m > 0.4%, dip > 0.3%,
hold to close, long only, no daily filter) earned **+3.5 bp gross per trade in dev and +3.7 bp in the holdout** --
the only intraday signal here with a stable pre-cost edge -- but -0.5 / -0.3 bp net at 2 bp per side (break-even
~1.8 bp per side), holdout daily Sharpe -1.7. The 20-day filter and short side hurt. Not tradable at the assumed cost;
the open question is real cost: entry is a market order (half-spread, ~0.3-2 bp across these names) and the exit could
be a closing-auction order (no spread). Worth one cost-realistic re-score before dropping it.

**MTF cost re-check** (`research/mtf_costcheck.py`; same signals, entry half of a 1c spread + 0.2 bp, exit at the closing
auction + 0.2 bp): net +1.9 bp/trade dev, +2.9 bp holdout, but t 0.75 / 0.93 and daily Sharpe -0.3 / -1.1 (returns are
noisy and day-clustered). Rejected -- not distinguishable from zero.

## Live alpha / EV scores, tested directly on the logged weeks (Oct 19)

performance_log.csv: 23 formation weeks with realised forward returns (Sep 2025 - Oct 2026), ~1.8k names/week.
| Score | mean weekly rank IC | t | top-decile excess/wk | top-10 excess/wk |
|---|---|---|---|---|
| alpha (LightGBM) | -0.009 | -0.3 | -0.02% | -0.49% |
| EV | -0.021 | -0.6 | -0.42% | -1.12% |
| 50/50 alpha+EV | -0.015 | -0.5 | +0.08% | -0.94% |
| raw momentum signal | -0.036 | -1.3 | -0.21% | -1.43% |
- alpha is not calibrated: names scored 0.95-1.00 beat the weekly average 44% of the time (excess -0.36%/wk).
- The EV veto points the wrong way: EV > 0 names -0.25%/wk excess vs +0.08% for EV <= 0.
- So no weighting of alpha and EV can help -- neither carries signal in the live period (consistent with the
  postmortem: the factor the model bets on, short-term RS/momentum, reversed from late May). 23 weeks is short, but it
  is every live week there is. The stack's edge comes from the separately tested books, not these scores.

## Alpha / EV rebuilt (Oct 19): `research/alpha_v2.py` -- both versions fail the holdout

Price/volume features a weekly shadow could compute (r1w, r4w, r13w, 12-1 / 6-1 / 3-1 momentum, 52-week-high
distance, 12-week vol, trend, log $ volume, log price), research universe, target = next 4-week excess return.
Books: top 20, 4-week overlapping tranches, 15 bp/side, excess vs the equal-weight universe.

| Book | dev 2017-23 excess/yr (Sharpe) | holdout 2024-26 excess/yr (Sharpe) |
|---|---|---|
| v2a LightGBM (rank target, trained 2017-22, early-stopped 2023) | +20.2% (1.41) | **-6.5% (-0.58)** |
| v2b dev-IC-weighted blend (log price, log $vol, -r4w, -vol12, hi52, -r1w) | +0.9% (0.13) | **-11.2% (-0.90)** |
| 12-1 momentum, same book | +5.6% (0.33) | -4.7% (0.03) |
| LIVE proxy, same book | -3.1% (-0.06) | +5.9% (0.39) |
- Dev 4-week rank ICs are all small (|IC| <= 0.034, t <= 2.3): no price/volume feature predicts 4-week relative returns
  reliably. The ML model's dev Sharpe is fit, not edge.
- Calibration does not survive: holdout names with alpha_prob 0.55-0.60 beat the universe 43% of the time; EV deciles
  invert (dev top decile +1.09% per 4 weeks -> holdout -0.26%). The EV > 0 filter changed nothing (all top-20 had EV > 0).
Verdict: a better alpha/EV at the weekly-to-monthly horizon can't be built from price/volume; the edges that hold are
specific setups (overnight, contract filings, slow momentum's long holds), not a general score. No shadows built.

## Trading after the station has decided a bucket (Oct 19): `research/kalshi/obs_decided.py`

3M weather trades, 14 stations, 2021-2026. A bucket is decided when the high so far already exceeds its top (certain NO)
or a "greater than" threshold (certain YES); readings must be 10 / 30 min old at the trade; margin 0 / 1 F.
- **Defense (maker side):** in decided markets makers are on the losing side for only 1-7% of contracts (vs ~40% in
  open markets) and earn +1.0-1.2c (holdout) vs +0.7c in open markets. No filter needed -- the bot isn't being
  picked off there (and MIN_HOURS=6 already avoids most of it).
- **Sniping with the precise 5-minute averages** (the official basis, but assembled after the fact): certain-NO
  buckets still traded at ~75c on 351 city-days in 2025-26, +22.6c per contract after fees, wrong 0.13%. Looks huge,
  but those readings are not public in real time.
- **Sniping with real-time hourly METAR** (what a bot can actually read): the certain side trades at 98-99c almost
  always; only ~100 trades on 13 city-days in 2025-26 were at <= 97c (+7.7c). Total edge ~+1c/contract at 99c, i.e. the
  market prices public readings within minutes.
Verdict: no snipe with public data. The gap between the two runs is the value of faster/more precise readings than
the hourly METAR (5-minute ASOS feeds exist via NWS/MADIS in whole degrees C, commercial feeds in finer detail) --
untested whether any real-time feed is precise and fast enough; that would be its own project.

## Non-weather expansion (Oct 19): `research/kalshi/other_expand.py` (weather_expand on 147 candidates)

The bot's deep-fill test (2c behind, size 5, held to settlement) on 147 recurring non-sports/politics series
(112 with enough fills), windows 6-48h (the bot's) and any time >= 6h before close (needed for weekly/monthly markets).
Control: the weather highs, same run, median +2.6c per market.
- Broadly positive: 69% of series positive per market; t > 2 in 21, t < -2 in 5 (6h+ window; ~3 each by chance).
  By category (median per market): Commodities +6.2c, Economics +4.0c, Crypto +2.6c, Entertainment +2.5c;
  Financials -2.1c and Science/Tech -4.3c negative.
- Strongest with real fills (t clustered by event; monthly series have few events, so t is generous):
  WTI oil weekly range (KXWTIW) +10.3c t 7.4 (4 fills/market), LA monthly rain (KXRAINLAXM) +6.9c t 7.0 (5),
  Bitcoin monthly one-touch (KXBTCMAXMON) +5.3c t 3.7 (9, high volume), SpaceX launch count (KXSPACEXCOUNT) +3.9c t 3.0
  (34), CPI (KXCPI) +6.5c t 2.3 (22). Mentions (Trump/Fed word counts) also score high but are live-event markets
  with informed traders and thin books -- excluded. Central-bank decisions score high t but < 1 fill per market.
- Practicality: these are weekly/monthly, so the bot would quote them for days to weeks (capital tied up longer) and
  needs a per-series quoting window (MAX_HOURS is global, 48h). Their fills per market are lower than weather's.
Verdict: real second-tier opportunity. Add when the bot's budget outgrows the weather markets (resting + positions
regularly below budget). Shortlist: KXWTIW, KXBTCMAXMON, KXSPACEXCOUNT, KXCPI, KXRAINLAXM. Needs a per-series window.

## Kalshi Liquidity Incentive Program (Oct 19): `research/probes/kalshi_incentives.py`, `lip_capture.py`

GET /incentive_programs (public): 6,735 active liquidity programs across 600 series, ~$100 per market per weekly period
typical; every daily high/low weather market (all cities incl. ATL/BOS/LV and the lows) pays $20 per market per ~26 h
period (~$22/market/day), target size 1,000, discount 50% per tick below the reference price. Runs to Jan 1, 2027.
Scoring (help.kalshi.com): per second, per side, reference price = level where cumulative size from the best bid
reaches target/5; size counts until the target is reached; full credit at/above the reference, 0.5^ticks below;
reward split by share; snapshot void unless both sides have >= target.
Order-book probe (58 open weather markets, 15 min, our hypothetical 5-contract order):
| order placement | reward per contract-day | capital per contract | reward / capital per day |
|---|---|---|---|
| at best bid | 1.28c | 49c | 2.6% |
| 1c behind | 1.30c | 57c | 2.3% |
| 2c behind (the bot today) | 1.26c | 59c | 2.1% |
- The reference price usually sits below the best bid (deep books), so the bot's 2c-behind quotes already qualify.
- By price (at the bid): 5-10c 0.8c/day, 20-80c 1.7-2.1c/day, > 90c 1.25c/day; snapshots void ~30% of the time in
  the tails (thin side).
Implication (unverified until Kalshi pays): the bot's resting orders (~$90 at ~50c = ~180-200 contracts) may earn
~$2-2.5/day from the program on top of the trading edge -- comparable to or larger than the spread edge at this size,
and it rewards keeping the budget fully resting, which argues for more markets (lows, ATL/BOS/LV all pay) before
larger size. Caveats: my reading of the scoring rules; competition changes daily; Kalshi can change/end the program.
Verification: rewards shown in the Kalshi account after payout.

## Polymarket US and cross-venue arbitrage (Oct 19): `research/probes/pmus_markets.py`, `xvenue_arb.py`

- Polymarket US (CFTC-regulated, available in Texas) has a public gateway + authenticated trading API (Ed25519 keys).
  20,000+ open markets: sports (futures, props, game lines) and politics, a few macro (Fed, GDP); essentially no
  weather (1 temperature market) and no CPI. Taker fee 0.0695 p(1-p) (~Kalshi's). Maker rebate (-0.0125) was made
  volume-tiered on Oct 19, 2026: nothing below $10M/month. Liquidity rewards exist (e.g. NBA props $25-300 per period,
  target 1,000-1,500). -> No natural home for the weather bot.
- Cross-venue game-winner arbitrage (75 NBA/NFL/college games matched, 20 min, 1,341 snapshots): PM vs Kalshi mid
  correlation 0.95, median gap 0.5c (p90 1.5c); best net of both taker fees median -6.4c per contract. The only
  "positive" case (+45c, one college game) was a team-code mismatch between venues, not a price gap. No arbitrage.

## ForecastEx (Interactive Brokers) as a second venue -- Oct 19, 2026: REJECTED
Probe `research/probes/forecastex.py` pulled ForecastEx's public daily files (forecastex.com/api/download: `pairs` =
every trade, `prices` = daily OHLC/OI/settlement) for Aug 6 - Oct 19 2026: 866k trades, 47M contracts. It lists daily
high temps for ~30 US cities (plus lows and hourly), $0 maker fee, API via IBKR. Weather is 70% of its volume (LA alone 18M).
No aggressor flag, so the side is inferred with the tick rule; checked on Kalshi weather 6-48h (2025-26), where the
true taker side is known: tick rule +0.88c/contract vs true +0.86c (68% accuracy, unbiased in aggregate).
- Touch maker, daily highs 6-48h: +0.38c/contract but -1.20c per city-day (t -6.4); lows -3.5c; hourly -0.7c.
  Only LA/NYC/Austin/Miami are ~0 to +1.4c, none significant. Kalshi same measure: +0.86c (t 5.7).
- Deep-quote proxy (a print >= 2c through the previous print within 10s, filled 2c behind): ForecastEx daily highs
  -6.3c per fill, -12.0c per city-day (t -31.6); non-weather -15c. Kalshi same proxy: +1.77c per city-day (t 7.6).
Reading: ForecastEx's price jumps are informed (they keep going), so a resting deep quote is run over; the $0 maker fee
doesn't come close to covering it. Not pursued. Scripts: research/kalshi/forecastex_mm.py, forecastex_deep.py.

## Locking in daily gains (take-profit / trailing stop) -- Oct 20, 2026: REJECTED
`research/kalshi/profit_lock.py`: the bot's deep fills (6-48h, 5-lot 2c behind, 25/market cap) on 14 weather series,
marked hourly at last trade; day P&L from Central midnight; a lock-in sells everything at mark -/+1c plus taker fee.
Profit over the period, % of capital (95th pct of cost at risk); holdout Oct 2025-Oct 2026 (dev 2021-25 agrees):
hold to settlement 871 | take at +2/4/8/12%: 533/677/824/847 | take then stop for the day: 467/654/805/838 |
trailing (sell if a +X% day halves): 695/808/861/871 (+12% never fired). Every rule earns less; the best Sharpe
gain (11.2 -> 11.8, take+stop 4%) does not hold in dev (6.2 -> 5.4). Selling early gives back the 2c the quote was
paid plus the fee. Absolute returns here are inflated (fills assumed at sweep prices, no queue competition); compare rules only.

## Selling SPY option premium with defined risk -- Oct 20, 2026: PROMISING, cost-sensitive (paper only)
`research/options_premium.py` (Alpaca option 1-min bars, Feb 2024 - Oct 2026; first half to Jun 2025 picks, second
half checks). Entry 10:00 ET at the 15-min VWAP, held to expiry, settled at the SPY close. 70k simulated trades;
983 with an impossible credit (>= 60% of width: an untraded wing) dropped. Realised SPY moves averaged 94% of the
implied move at every tenor (0DTE/1DTE/7DTE): a premium exists, but it is about 6% of the straddle price.
- Best consistent setup: **0DTE iron condor, short strikes 1x the implied move out, $5 wings.** At $0.01/leg cost:
  first half RoR +3.1%/trade (Sharpe 1.55) -> second half +3.1% (Sharpe 1.69); all 677 days t 2.6, win 74%,
  22 max-loss days (3%), 23 of 33 months positive, worst month Feb 2025. At 2% of equity risked per trade:
  ~16%/yr, max drawdown -7%. Neighbouring 0DTE condors (k 0.5 / 1.5, $5 wings) also positive.
- **Costs decide it:** at $0.03/leg the same setup is +1.2%/trade, t 1.0. $5 wings beat $2 everywhere (costs per $ risk).
- 7DTE put spreads look best in the second half (Sharpe ~5) but not the first, and 7DTE call spreads lose: that is
  the 2024-26 rally (SPY +0.33%/week, 59% of weeks up), not premium. Rejected as a premium strategy.
- Aug 5 2024: 0DTE entered at 10:00 *after* the gap and made money that day; the big losses were ordinary -2% days
  (Aug 1, Aug 7 2024, Apr 4 2024). Same-day entry avoids overnight gaps.
- Caveats: only ~2.7 years (no 2017-23 period); the fill assumption is the whole result; Alpaca paper fills are
  optimistic, so a paper shadow must log the live bid/ask at order time to measure real cost.
- **Shadow #9 (Oct 20, 2026, Connor approved): `automation/shadow_condor.py`**, no orders. Daily ~10:00 ET (dispatcher
  09:00 CT + GitHub backups), live quotes (OPRA if available, else indicative; logged), settled at the official
  close. Three books at 2% risk/day: NATURAL (bid/ask), MID, VWAP1C (the backtest's price). Review alongside the others.

### Same test on other ETFs (`research/options_premium_etfs.py`, Oct 20, 2026)
The SPY-chosen setup (0DTE iron condor, 1x implied move, ~0.8% wings) run unchanged on each ETF -- out of sample.
Return on risk per trade at $0.01/leg, first half -> second half (t):
QQQ +6.0% (2.9) -> +4.5% (2.4), still positive at $0.03 (+3.3 / +2.6) -- PASSES, but its daily P&L correlates
0.86 with SPY's: the same bet, not diversification. | IWM +3.1 (1.5) -> -1.6 (-0.7): fails. | DIA +1.2 -> +7.1 on
~75 days a half (daily expiries only recently): too short. | GLD +5.5 (2.4) -> +1.4 (0.6), negative at $0.03;
correlation 0.09 with SPY -- the only real diversifier, but unproven. | TLT, SLV, XLE, XLF, EEM: negative.
Realised/implied same-day moves are < 1 on every ETF (0.75-0.94): the premium exists everywhere, but on thinner
option markets the trade-to-trade prices and spreads eat it. 7DTE condors: no consistent result anywhere.
Next: QQQ is the only addition; split the 2% daily risk between SPY and QQQ rather than adding risk.
Data note: Alpaca refuses same-day option bars ("OPRA agreement is not signed"); the shadow settles next morning.
- Shadow #9 now also books QQQ (~0.8% wings) and a COMBO (1% SPY + 1% QQQ) per pricing (Connor approved Oct 20).
  QQQ's first entry (Oct 20) was at 10:58 ET, not 10:00; from Oct 21 both enter at 10:00.

## Forecast-uncertainty filter for the weather bot (step 1 of an LLM "forecast confidence" idea) -- Oct 20, 2026: REJECTED
`research/kalshi/mm_uncertainty.py`: the bot's simulated deep fills (53k, 3,327 city-days; mostly 2025-26), edge to
settlement by city-day forecast uncertainty known in advance: GFS-vs-NBM disagreement (eve / morning) and the overnight
NBM shift; plus hindsight |actual - forecast| ("bust") as the ceiling any uncertainty signal could reach.
- Holdout edge per contract is flat across every feature (1.9-2.8c); on the most uncertain days it is the same or higher.
- Even with hindsight, the biggest forecast-bust fifth of city-days earned +2.5c/contract vs +1.7c on the calmest fifth.
- Skipping the most uncertain fifth: edge 2.23c -> 2.26c, but keeps only 84-92% of the P&L. Net loss.
Reading: uncertain days bring bigger impatient sweeps that pay the deep quotes; the bot's losers are not forecast-
uncertainty days. Since a perfect hindsight signal doesn't separate winners from losers, an LLM reading forecaster
discussions can't either -- step 2 (AFD + Haiku) not run.

## Copying top prediction-market traders (Polymarket proxy) -- Oct 20, 2026: REJECTED
Kalshi's data terms forbid harvesting its site (profiles), so `research/pm_copytrade.py` used Polymarket's public
Data API: 400 top-volume wallets, 1.7M trades sampled (latest 500 per wallet per 30 days), ranked on BUY edge to
resolution Oct 2025-Apr 2026, tested Apr-Oct 2026 (377k resolved test BUYs).
- No persistence. Ranked by formation t-stat (n >= 200): top 10 went from +26c/share (t 35) to -0.8c; top 25 +17c ->
  -0.2c; top 50 +14c -> -0.4c; bottom half -0.7c. Correlation of formation skill with test edge 0.05-0.09.
- Copying late (+1c spread): top 10 -2.4 / -2.5 / -4.2c at 5 / 15 / 60 min; top 25 -3.3c; top 50 -1.0 to -1.2c.
  Their own $-weighted test edge was negative (-1.4 to -4.6c).
- Consensus (>= 3 top-25 wallets buying the same outcome within 24h): only 4 cases in six months.
Reading: leaderboard skill doesn't persist out of sample; copying adds a lag cost on top. Not pursued, and Kalshi
profiles would not be expected to differ.

## Technical analysis on Kalshi weather odds (RSI, 3-hour momentum) -- Oct 20, 2026: REJECTED
Hourly last-trade price per market, 1-48h before close; RSI(6-hour EWM) and 3-hour change. Dev < Oct 2025 <= holdout.
- Taker signals (buy at the price + 2c + fee): holdout after costs RSI<25 buy YES -4.6c, RSI>75 buy NO -1.8c,
  3h drop >= 10c buy YES -1.7c, 3h rise >= 10c buy NO -0.7c per contract. Gross there is mild reversion (spikes give
  back 1-3c over the next 3h), but crossing the spread and paying the fee eats it.
- Maker tilt (do the bot's deep fills earn more when they fade a recent move?): dev said yes for >= 10c moves
  (+5.6c fade vs -0.1c), holdout no (+2.3c fade vs +2.5c). The reversion is what the deep quotes already harvest; no
  extra tilt survives. Not changed.
- **v2 (`research/pm_copytrade2.py`): pool built from the formation period itself, by size band.** ~1,000 wallets with
  >= 30 resolved formation BUYs, from takers in ~1,500 markets that closed Oct 2025-Apr 2026; t-stats by wallet.
  Top 10% of each band, own edge in Apr-Oct 2026 vs the band's bottom half:
  <$2k +0.9c (wallet-t 0.2) vs -0.8c | **$2-20k +1.7c (wallet-t 3.7, 77% of wallets positive) vs -2.1c** |
  $20-200k +0.4c (t 0.0) vs -1.1c | $200k-2M -2.5c vs -0.7c. Skill-to-skill correlation 0.21 in $2-20k, ~0 elsewhere.
  So a real but small persistent edge exists among mid-small traders ($2-20k a half-year).
- Copying it doesn't pay: $2-20k top wallets copied 5 / 15 / 60 min late at +1c: -3.2 / -3.0 / -3.1c (13 wallets,
  843 trades); every band negative except a noisy +1.2c in $200k-2M (t -0.3). Their trades lead the price by minutes,
  so the edge (~2c) is gone by the time a copy fills. The smoke test's $20-200k "sweet spot" did not survive.
- 29 wallets were top in both halves (results/pm_copy2_watchlist.csv). Not actionable: copying them late loses, and
  copying within seconds would need a real-time chain monitor on a venue Connor can't trade. Idea parked.
- **Profiling the 29 persistent wallets** (what they trade): 45% sports, 26% other, 12% weather, 10% politics.
  One is a pure weather specialist on Polymarket's daily-high markets (+4.6c/share, 2,923 buys): buys only on the
  target day, mostly 1-5pm ET, and its edge is in the leading bucket at 50-90c (wins 71-87%, +8-10c); its cheap
  buckets lose. (The "+34c" wallet is not weather -- it fades long-dated hype markets, e.g. "China invades Taiwan
  before GTA VI?".) **Same idea on Kalshi -- buy the leading same-day bucket at 50-90c at 11am-5pm local, taker:**
  -0.4c to -9.6c per contract after fee + 1c in every hour, both periods (gross -7c to +2c). Kalshi's afternoon
  favourites are fairly priced; the Polymarket specialist's edge is either Polymarket's thinner weather books
  (possibly priced off Kalshi) or a faster live-observation feed. Nothing to get ahead of on Kalshi without a
  faster feed (see the NWS feed probe).
- **Mirroring the weather specialist onto Kalshi** (`research/pm_weather_mirror.py`): of 2,604 high-temperature buys,
  only 9% had an exactly matching Kalshi bucket (edges differ by city), 243 resolved, 132 with Kalshi 1-min asks.
  Buying the same bucket on Kalshi at its ask + fee at 0 / 1 / 5 min: +3.2 / +3.7 / +4.0c per contract, t 1.3 on 22
  city-days -- not significant. And the "same" bucket is often a different bet: Polymarket and Kalshi resolve on
  different stations/sources, so prices diverge wildly (San Francisco: Polymarket 59c vs Kalshi 14c, Kalshi won 17%;
  Atlanta 37c vs 16c). Only NYC lined up (66c vs 73c). ~0.6 usable signals a day at a few contracts each: even if real,
  pennies. Dropped.

### NWS real-time feed, afternoon re-run (Oct 20, 2026 ~20:45-21:25Z, highs forming) -- free feed unusable, PARKED
`research/probes/nws_feed.py` (fixed: blank temperatures crashed two runs; errors now annotated). Unlike Oct 19, new
observations did arrive (59 in 40 min across 8 stations, 5-minute spacing), but:
- **latency 12-28 min, median 19.8 min (p90 25)** from observation time to appearing on api.weather.gov;
- **whole degrees C** in 88% of 5-minute obs (1 C = 1.8 F against 2 F-wide buckets) -- tenths only in hourly METARs;
- **KNYC (Kalshi's NYC station) reports hourly only**, newest obs ~53 min old at the start.
A decided-bucket snipe needs < ~10 min latency and F-level precision; the free feed gives neither. Parked unless a
faster precise source appears (e.g. a paid ASOS 1-minute / Synoptic feed).

## Market making on Polymarket US (sports) -- Oct 20, 2026: NOT TESTABLE FROM PUBLIC DATA, not pursued
- Trade history (with aggressor side) is only in the institutional Report API (`/v1/report/trades/search|stats|csv`,
  participant credentials); the docs say "there is no public/retail substitute". Public data is book-derived price
  history only (`/v1/price-history`: 1-minute points for the last hours, 3-hour points beyond) -- no fills, so the
  Kalshi-style deep-fill test can't be run. A real test would need a Polymarket US account + market-data API key and
  ~2 weeks of recorded live trades.
- Incentives (Oct 19 snapshot, 200 programs): all NBA player props, pools $5-300 per period, target size 1,000-2,000
  contracts per side -- i.e. $500+ resting per side per prop to earn a full share, split with other makers, in markets
  that reprice on injury/lineup news within seconds. Taker fee 0.0695 p(1-p) (as Kalshi), no maker rebate < $10M/mo.
- Priors: Kalshi sports market making paid makers little; ForecastEx (thin, $0 maker fee) lost to informed sweeps.
  Parked; revisit only if the Kalshi bot's live edge is confirmed and capital outgrows weather.

## "Basically decided" favourites (97-99.5c) and chaining them -- Oct 21, 2026: REJECTED
`research/kalshi/favorites_snapshot.py`: at fixed local times (evening before 21:00; market day 10:00-22:00) buy every
side whose ASK in the hourly candle is 97-99.5c, hold to settlement, taker fee (100-lot and 5-lot rounding).
Holdout (Oct 2025 - Oct 2026, ~3,000 city-days per price band):
  97c won 96.4% -> -0.77c/contract (per city-day -0.37c, t -1.3) | 98c won 97.1% -> -1.03c (-0.08c, t -0.4) |
  99-99.5c won 98.3% -> -0.76c (-0.04c, t -0.3). Best hours (14:00, 16:00, evening-before) ~0; 18:00-22:00 worse (-2 to -4c).
  Dev (2021-25) is far worse (-11 to -25c): thin early books posted 97-99c asks on undecided buckets.
- The earlier trade-weighted table (+0.2 to +0.6c) was an artefact: trades print at 97-99c mostly once a bucket IS
  decided; a standing 97-99c ASK is not a decided bucket -- 99c asks lose 1.7%, not 1%.
- Chain at 14:00 local (best-priced 97-99c side each day, whole stake rolled): holdout 367 legs, 7 losses (1.9%),
  first wipe-out at leg 18, +1.04% per winning leg -> about -0.9% expected per leg. Chaining compounds a negative edge.

## Live weather bot diagnosis, first 3 days (Oct 21, 2026) -- favourite-only quoting
`kalshi_mm/diagnose.py` on 1,325 live fills (5,633 contracts; 3,214 in finished markets). NB: analytics before this date
read Kalshi's ask fills ('side: no, action: sell', book_side 'ask') as long YES -- half the fills scored backwards in
report/dashboard/diagnose; fixed (`report.fill_yes`, by book_side). Corrected live results, per contract to settlement:
overall ~-0.8c; SWEEP fills -0.0c, DRIFT fills (single print / gradual) -3.2c; 5-min markouts -1 to -2c.
By price paid for the side held: <20c -8.6c, 20-50c -9.2c, 50-80c +7.2c, 80c+ +11.7c.
Backtest (bot's deep fills 6-48h), per city-day, dev / holdout: <20c +0.1 / -1.2c (t -2.1); 20-50c -1.5 / -5.0c (t -6.8);
50-80c +6.3 / +7.6c (t 9.6); 80c+ +4.8 / +4.8c (t 10.1). Favourite-side-only fills: +5.4c (t 6.6) / +6.0c (t 11.8).
The original per-contract average hid that the long-shot side loses. Change: FAV_MIN=0.5 -- the bot only adds inventory on
the side priced >= 50c; reducing orders always allowed (`bot.favourite_only`). Roughly halves fills.
AMENDED Oct 22: reducing quotes below 50c are dropped too -- 46% of post-switch contracts were long-shot buys unwinding
favourite positions, which net to the same losing long-shot bet. Exits from old long-shot positions (favourite-side buys) stay.

## Observation-window quote pulling (:45-:59 past the hour) -- Oct 22, 2026: REJECTED
Live hint (`kmm diagnose`, pre-favourite-only fills, 777 settled contracts): fills at :45-:59 settled -7 to -8c vs +3 to
+6c at :15-:44 -- hourly station readings land ~:51-:56. `research/kalshi/minute_window.py` on the public archive,
6-48h before close, within-city-day difference (window minus rest), t clustered by city-day:
simulated deep fills, favourite side: dev -1.0c (t -0.9), holdout +0.4c (t 0.8); all deep fills holdout -0.1c (t -0.3);
maker edge at the touch, favourite side, holdout -0.1c (t -0.3). No observation-window effect; the live pattern was noise
in a small, long-shot-heavy sample. Quotes stay up all hour. Also: `diagnose` gained a closing-line ("vs close") column
(mid at close - 6h vs fill), now with a 3h lookback and a count column.

## Bot speed-up + observation-window switch (Oct 22, 2026)
Old cycle: market list for every series, then one order book per market, sequentially, each over a NEW HTTPS connection,
then a 20s sleep -- every quote was re-checked only about once a minute (stale quotes = the DRIFT fills that lose).
Now: kept-alive connections (no TLS handshake per request), books fetched by 6 parallel workers under a shared
15 reads/s and 8 writes/s limiter, market list cached 5 min, fills log de-duplicated in memory, 5s between cycles. Local
mock with 70ms latency: ~96 books in ~6.5s (rate-limit bound). Each cycle logs its duration (`secs` in cycles.jsonl).
QUIET_MINUTES (env, e.g. 45-59; blank = off) makes the bot quote only position-reducing sides in those minutes -- ready
if the favourite-only live data confirms the :45-:59 pattern. `kmm diagnose <since>` limits the diagnosis to fills after
a time (e.g. the favourite-only switch) and adds observation-window x fill-kind and x side-held tables.

## Favourite cut-off curve and edge-sized quoting -- Oct 22, 2026 (`research/kalshi/fav_curve.py`)
Simulated deep (sweep) fills, 6-48h, held to settlement; dev 2017-25/09, holdout 2025/10-2026/10; per-contract edge.
- Curve at 2c resolution: positive almost everywhere in BOTH periods (holdout ~+1 to +4c for 10-48c held prices,
  +1 to +5c for 50c+), per-bin noise ~+/-2c. No sharp threshold -- tuning FAV_MIN to the cent is noise.
- Cut-off sweep (quote only sides >= cut): dev-best 22c; holdout P&L $3,297 (t 7.1) vs 50c $2,318 (t 3.3); 20c $3,434.
- Price x hours to close: no consistent interaction.
- Edge-scaled sizing (size by dev edge of the 10c band): holdout per-city-day mean/sd 0.167 vs flat 50c 0.074 and flat
  22c 0.157 -- most of the gain is from quoting more bands, not from the scaling.
CONFLICT: this contradicts the Oct 21 band table quoted above (20-50c -5.0c holdout), whose script was not saved and
cannot be re-run -- treat that table as unverified. The LIVE evidence still says long-shot fills lost (-9c, 1,682
settled contracts) while the sim says they earn +1-2c; live SWEEP fills overall ran ~2-3c below the sim (-0.0c vs
+2-3c), so the sim is optimistic everywhere. Decision: keep FAV_MIN=0.5 until the live price x fill-kind table
(added to diagnose) shows whether live long-shot losses are DRIFT fills (which faster re-quoting targets) or SWEEPs too.

## Live order-book stream (WebSocket) -- Oct 22, 2026, built, off by default
`kalshi_mm/ws.py` + bot: USE_WS=yes keeps every quoted market's book from Kalshi's orderbook_delta channel and wakes the
bot the moment a book changes (min 1s between cycles) -- re-quote latency ~1-2s vs ~14s polling. Safeguards: a book is
served only after a snapshot and with no sequence gap (gap/disconnect -> drop all copies, reconnect, those markets fall
back to normal requests); unknown message shapes are never turned into empty books; every 60s three stream books are
compared with normal requests (ws_check.jsonl) -- 2+ mismatches -> resync, 3 such checks running -> stream switched off
with a phone alert. First 40 raw messages saved to ws_sample.jsonl to verify Kalshi's field format. Tested only against
a local mock (Kalshi unreachable from the research sandbox): snapshot, delta, sequence gap -> reconnect, stale-copy
detection -> resync -> switch-off all behaved.

## Does the market lag new forecast-model runs? -- Oct 22, 2026: NO (`research/kalshi/model_lag.py`)
43,844 bucket x run pairs (GFS MOS and NBM text runs revising the forecast high, implied probability change >= 3 pts,
markets in the trade sample, May 2024 - Oct 2026). The market barely responds to these runs at all: price change
regressed on the implied change is ~0.0-0.1 at every horizon to +6h (holdout NBS 0.02 at +30 min -> 0.10 at +6h), i.e.
the 4x-daily text products carry almost no news the price doesn't already have (traders use faster hourly gridded
NBM / HRRR). Trading into the "lag" as a taker: held to settlement, dev-best (GFS, entry run+4h, >= 10 pts) dev +5.4c
(t 2.6) -> holdout +0.4c (t 0.4); exiting 2h later loses ~-3 to -4c everywhere (spread + fees). Rejected. Untested:
the hourly gridded NBM / HRRR runs themselves (GRIB archives on AWS; heavy) -- the market's actual inputs.

## What a real-time station feed must deliver -- Oct 22, 2026 (`research/kalshi/obs_value.py`): PROMISING
Decided-bucket snipe (buy the certain side as a taker at traded prices <= 97c, after fee, margin 1F) on the trade
sample, by reading delay x precision. Holdout 2025-26 / dev Jun-Dec 2024, cents per contract (city-days):
| reading | 2 min | 10 min | 20 min | 30 min |
| exact 5-min avg (F) | +12.1 (115) / +12.0 | +13.9 (41) / +11.7 | +14.2 (29) / +11.6 | +14.7 (22) / +10.0 |
| whole C (free 5-min feeds) | +17.6 (193) / +17.3 | +20.0 (75) / +17.6 | +20.5 (54) / +16.5 | +21.1 (47) / +13.9 |
| hourly only | +15.0 (8) | +9.2 (6) | +8.7 (5) | +5.5 (4) |
Wrong calls 0.7-1.3% holdout (whole C), 0% dev. Whole-C readings flag MORE decided buckets and are wrong LESS often
than the exact F averages -- the official high evidently sits closer to the C-rounded value. This REVERSES the Oct 20
parking of the free NWS feed ("needs < 10 min and F precision" was an assumption, not a test): at the measured ~20 min
delay and whole C it is +16 to +21c/contract in both periods. Caveats: trade-print prices are not guaranteed fills;
the sample covers ~11% of markets and ~25-190 city-days; KNYC reports hourly only. Next: a paper shadow on the droplet
that reads the NWS feed live, flags decided buckets and records the actual Kalshi ask and depth (no orders).
- **Live sniper shadow result (Oct 25, `kmm sniper`, Oct 22-25):** 75 markets flagged (72 settled), **0 wrong calls**,
  but **0 buyable at <= 97c** when first flagged; reading age at flag median 19 min. The free feed is accurate but too
  slow: by the time it shows a decided bucket, Kalshi already prices it at 98-99c. The trade-print backtest above was
  too optimistic (prints at <= 97c were not available asks at flag time). Verdict: no snipe -- and no "flip" of the
  :45-:59 window -- with the free NWS feed. The informed traders who pick off quotes at :45-:59 (see the Oct 25
  minute-of-hour diagnosis: favourites +10.3c at :00-:44 vs -5.8c at :45-:59, 1,741 / 512 settled contracts) are
  faster than this feed. Defence (QUIET_MINUTES=45-59, on from Oct 25/26) instead of offence, unless a faster feed
  (< ~5 min) is found and costs less than it earns.
- **Paper orders (Oct 22, Connor):** `automation/paper_condor.py` places the shadow's SPY + QQQ condors as real 4-leg
  limit orders in a second Alpaca paper account (secrets ALPACA_PAPER2_KEY/SECRET), 5% risk each from Oct 26 (1% on Oct 23), starting at mid
  and stepping 5c/min toward natural. Not a cost test (paper fills are optimistic) -- a mechanics test: order
  acceptance, fill behaviour, and what happens at expiry to physically settled SPY/QQQ options (assignment leaves
  shares overnight; the backtest assumed cash settlement). Next morning: equity P&L, option events, leftover shares
  closed at market, all in data/paper_condor_ledger.jsonl.

## Condor overlay on the momentum book -- Oct 23, 2026 (`research/mix_condor_momentum.py`)
Momentum = LIVE-proxy top 10, weekly, fully invested, 15 bp/side, absolute returns; condors = COMBO (SPY $5 / QQQ 0.8%,
0DTE, 1x implied move) risking f of equity per day on the spare margin. Overlap Feb 2024 - Oct 2026 (139 weeks).
- Weekly correlation +0.15; in momentum's worst 10% of weeks (avg -10.1%) the condors were ~flat (-0.2 / -0.4% at 2%/day
  vs +0.5 / +0.3% otherwise); condors correlate -0.27 with |SPY| (big weeks hurt them), +0.17 with SPY.
- Momentum proxy alone over this window: CAGR -4%, vol 35%, max DD -56%, beta 1.25 -- the drawdown is momentum's.
- Overlay adds roughly the condor return with little extra drawdown: at $0.01/leg, 2%/day -> CAGR +19% (DD -49%),
  5% -> +60% (-43%); at $0.03/leg, 2% -> +7% (-55%), 5% -> +23% (-56%). Condors alone at 2%: +24% / -6% ($0.01),
  +12% / -8% ($0.03).
Reading: the two are close to independent, so the overlay is nearly free diversification -- size it by the condors'
own drawdown tolerance (Kelly ~20%/day if the backtest is exact). The binding problem in this window is the momentum
book itself, not the mix. Caveats: 2.7 years; the LIVE proxy is not the live multi-signal system.
- **Six momentum books (Oct 23, `research/mix_condor_v2.py`)**, Feb 2024 - Oct 2026, alone -> + condors at 2%/day
  (CAGR / max DD; $0.01 | $0.03 per leg): LIVE10 -4%/-56% -> +19%/-49% | +7%/-55%; LIVE50 -3%/-32% -> +20%/-29% |
  +8%/-33%; LIVE10 IWM-hedged -14%/-56% -> +6% | -5%; SLOW (12-1, hold while top-100) +35%/-42% -> +66%/-36% |
  +49%/-38%; SLOW_h +21%/-47% -> +49% | +34%; **STACK_v2 +31%/-11% (Sharpe 1.69) -> +62%/-10% (Sharpe 2.48) |
  +46%/-13% (1.97)**; STACK_v2 at 5%/day: +118%/-17% ($0.01), +68%/-20% ($0.03). Correlation with condors 0.11-0.16
  for every book. Caveat: STACK_v2 already runs ~1-3x leverage, so the condor collateral competes for its margin
  (Reg-T); the pairing needs portfolio margin or a smaller stack leverage cap.

## Can the big losing condor days be skipped? -- Oct 23, 2026 (`research/condor_skip.py`): NO (one lead to watch)
SPY + QQQ same-day condors, dev Feb 2024 - Jun 2025 / holdout Jul 2025 - Oct 2026, warnings known before 10:00 ET:
VIX level, VIX 1-day change, VIX vs 20-day mean, event premium (today's implied move / VIX-implied daily move),
yesterday's realised/implied ratio and its 5-day mean, Fed days, weekday. Max-loss days (~3% SPY, ~5-6% QQQ) are
spread across every bucket; the "dangerous-looking" days (VIX spike, high event premium, Fed day) are among the BEST
days -- the option market charges for the danger and the condor collects it. Skipping high-VIX days (tested before)
or any top-quintile warning loses money. The only rule that survived the holdout: skip days whose VIX barely moved
(middle quintile of VIX change) -- worst bucket in dev and holdout for both ETFs (SPY -1.4/-3.0%, QQQ -2.3/-2.6% RoR),
skipping it lifts holdout RoR ~+1.2-1.4 pts and total P&L 110-167%. No clear mechanism (cheap premium on quiet days?)
and it was picked among ~8 features x 5 buckets: a lead for the shadow to log, not a rule.

## Same-day condor on modelled prices, 2016-2026 -- Oct 23, 2026 (`research/condor_synth.py`): WARNING
Implied move from the prior VIX/VXN close (log-fit on the real 2024-26 implied moves), credit from Black-Scholes at that
move scaled to the real 2024-26 credits, settled on actual SPY/QQQ 10:00 -> close moves. Validation 2024-26: day-by-day
correlation with the real backtest 0.88, but the model's mean RoR is LOWER (SPY +2.2 vs +3.1%, QQQ +2.9 vs +5.3% at
$0.01) -- it misses the event premium the real prices carry. Mean RoR per trade, $0.01/leg, all weekdays:
SPY 2016 -1.2, 2017 -0.1, 2018 -8.6, 2019 0.0, 2020 +3.9, 2021 +5.0, 2022 -9.3, 2023 -5.9, 2024 -2.3, 2025 +2.3, 2026 +7.1;
2016-23 -2.0% (t -3.5), 2%/day book -57%. QQQ 2016-23 -4.4% (t -4.5); 2018 and 2022 had 21-22% max-loss days.
Even adding back the model's 1-2.4 pt underestimate, 2016-23 is about -1% (SPY) / -2% (QQQ) per trade. The losing
years are those where intraday realised moves ran above VIX-implied ones (2018, 2022, 2023). Caveat: pre-2022 same-day
options may have been priced richer than today's VIX relationship implies -- only real old prices can settle it.
Implication: the 2024-26 edge may be regime-specific. Before any real money: buy one month of historical option
quotes (e.g. ThetaData, SPY back to ~2016 Mon/Wed/Fri expiries) and rerun options_premium.py on real 2016-23 prices.

## Same-day condor on REAL 2016-24 option prices (ThetaData) -- Oct 23, 2026 (`research/options_theta.py`): EDGE IS THIN
ThetaData Standard (one month): every same-day SPY expiry Jan 2016 - Mar 2024 (1,208 days with data; Mon/Wed/Fri until
2022) and QQQ (809), whole chain's 10:00-10:15 one-minute bars; identical rules to options_premium.py. Validation on the
37 overlapping days (Feb-Mar 2024) vs the Alpaca-price backtest: RoR correlation 1.00, implied-move correlation 0.999,
same means -- the two sources agree. Mean return on risk per trade, 2016-23 ($0.01 | $0.03 per leg):
- SPY (1,133 trades): **+0.8% (t 1.1) | -1.0% (t -1.5)**; by year at $0.01: 2016 -0.3, 2017 +0.9, 2018 -5.6, 2019 +2.3,
  2020 +3.5, 2021 +1.2, 2022 +4.4, 2023 +0.3. 2%/day book over 8 years +17% (~2%/yr), max DD -16%; at $0.03 -21%.
- QQQ (712): **0.0% | -4.9% (t -3.2)**; 2018 -16.8% with 19% max-loss days.
- vs the 2024-26 backtest: SPY +3.1% | +1.2%, QQQ +5.3% | +2.9%. The modelled test (condor_synth) was too pessimistic
  for 2022-23 (real premiums were richer than the VIX fit) but right about the sign of the problem.
Verdict: over 8 more years the premium is roughly cost-sized: at a realistic $0.03/leg the condor loses on both ETFs;
only near-mid fills ($0.01) leave a small SPY edge (+0.8%/trade, not significant). The 2024-26 result was a favourable
stretch. Not a real-money strategy; the condor overlay is dropped from the plan. Shadow #9 / the paper account keep
running at no cost (fill-cost data), but the bar to revive it is live fills at ~mid AND a reason to expect 2024-26 to
persist. Data stays in research-data/theta/ (chains) and results/options_theta_* -- the ThetaData subscription can go.
- **Regime check (Oct 23, Connor: "is 2024-26 the new normal?")** -- split at 2022, when SPY/QQQ got same-day expiries
  every weekday and 0DTE volume exploded (ThetaData to Jan 2024 + Alpaca from Feb 2024, $0.01 | $0.03 per leg):
  SPY 2016-21 +0.4% (t 0.6) | -1.3% vs **2022-26 +2.5% (t 2.8) | +0.6%** (difference t 1.8); QQQ 2016-21 -1.7% |
  -7.6% vs **2022-26 +4.1% (t 3.4) | +1.2%** (difference t 2.4-3.6). The edge is concentrated in the daily-expiry era,
  including the 2022 bear market (SPY +4.4%) -- consistent with retail lottery-ticket demand for 0DTE options (the
  same long-shot overpricing as on Kalshi), not merely calm markets. Revised verdict: a plausible structural premium
  since 2022, still cost-sensitive (at $0.03/leg it is not significant). Condors move from "dropped" to "conditional":
  small real allocation only if live fills land near mid, with a stop rule on the rolling realised premium.
- **Where the premium lives (Oct 23, ThetaData chains 2016-24, seller's view, 10:00 price vs payoff at the close):**
  OTM puts are overpriced in both eras on both ETFs -- sellers keep 13-48% of the premium from 0 to 2 implied moves
  out (t ~2-3 per bucket); near-money calls are about fair (-6 to +8%); options 3+ moves out almost never pay but cost
  2-5c with 1-2c spreads (tick-bound, untradeable). Defined-risk forms dilute it, because the insurance leg is
  overpriced too: 0DTE put credit spreads 2022-26 at $0.01/leg SPY +1.2-1.5%/trade, QQQ +2.3-2.9% (t 1.6-2.6); at $0.03
  not significant; 2016-21 about zero. Call spreads ~0. No structure beats the condor's regime/cost profile; harvesting
  the put premium in full needs naked short puts (crash risk, Level 4 margin) -- not pursued.

## Full 0DTE options grid on real QUOTES, 2016-2026 -- Oct 24, 2026 (`research/options_theta_full.py`): AFTERNOON CONDORS
ThetaData Standard bid/ask quotes (15-minute marks, 09:45-16:00) for every same-day SPY/QQQ expiry, 7,560 variants:
entry 09:45-15:00 x condor / put spread / call spread x shorts 0.5-2 implied moves out x 3 wing widths x fill at
mid / mid-1c-per-leg / natural (sell bid, buy ask) x exit hold / take 50% / stop at 2x credit / both. Return on risk per
trade. Dev = 2016-23 (pre-2022 and 2022-23 separately), holdout = 2024-Oct 2026. Raw quotes stay in the private
Actions cache only (licence); only aggregates are in research-data (results/options_full_*.csv,
options_candidates_daily.csv = daily strategy returns of 48 candidate variants).
- **Data holes.** ThetaData has no quotes for 2016-17, most of Jan-Aug 2022, Mar-Oct 2025 (incl. the April tariff
  crash) and pre-2022 QQQ. The missing days are not calmer on average (SPY |open-close| 0.55% vs 0.57% present), but
  the holes include the stress periods, so they were rebuilt from 15-minute TRADE bars (mid = last trade, bid/ask =
  mid -/+ max(0.5c, 1.5%)). Calibration on 60 days with both: per-trade means within 0.3 pt, day-level corr 1.00.
- **Ranking by dev t-stat is a trap:** it picks far-OTM, k = 2 variants with ~0.3-1.6% per trade that fade to ~0-0.6%
  in the holdout (QQQ dev winner holdout rank 2879/3780). What holds is the broad SHAPE (dev vs holdout correlation of
  variant means 0.74 SPY, 0.47 QQQ): later entries > morning; shorts 0.5-1 move out > 1.5-2; hold to the close > take
  profit at 50% (tp50 negative in dev); a 2x stop is roughly neutral on the mean and trims tails; natural fills still
  positive (bid/ask on these is often 1c, so "mid - 1c per leg" is WORSE than natural).
- **Candidate family = iron condor, middle wing (SPY $5, QQQ 0.8%), natural fill**, 2018-Oct 2026 incl. the rebuilt
  gaps, book risking 2% of capital per trade (Sharpe on business days, zeros on non-trade days):

  | | per trade | Sharpe | CAGR | max DD | worst year | full-loss days |
  |---|---|---|---|---|---|---|
  | SPY 10:00 k1 hold (= current paper/shadow) | +1.5% | 0.7 | 5.6% | -16% | 2018 -5.9% | 1.9% |
  | SPY 13:00 k1 hold | +2.4% | 1.6 | 9.6% | -7.3% | 2018 -0.6% | 1.2% |
  | SPY 14:00 k1 stop 2x | +2.6% | 2.3 | 10.3% | -5.4% | 2018 -0.2% | 0.0% |
  | SPY 14:00 k0.75 stop 2x | +3.0% | 2.0 | 12.1% | -7.0% | 2018 -0.5% | 0.4% |
  | QQQ 10:00 k1 hold | +2.1% | 0.6 | 6.2% | -21% | 2018 -17.4% | 7.5% |
  | QQQ 13:00 k1 stop 2x | +4.4% | 2.0 | 14.1% | -8.5% | 2022 +1.8% | 1.0% |
  | QQQ 14:00 k1 stop 2x | +3.9% | 2.0 | 12.5% | -6.2% | 2026 +2.1% | 0.8% |

  Stress windows (trade-bar proxy, natural, hold): April 2025, summed RoR over the month -- SPY 10:00 k0.5 -277%,
  10:00 k1 +101%, 13:00 k1 +145%, 14:00 k1 +144%; QQQ 14:00 k1 +104%. 2022 H1 gap days -- SPY 14:00 k1 +3.3%/trade,
  13:00 k1 -0.4%; QQQ 10:00 k0.5 -12.7%, afternoon +2 to +7%. The morning entry carries the tail; the afternoon
  entry has had no losing year since 2018 on either ETF.
- Why it makes sense: a 13-14:00 condor sells the last 2-3 hours of a 0DTE option, where retail lottery demand is
  heaviest relative to the remaining move, and the short time left caps the size of the move it can lose to.
- Caveats: the afternoon family was chosen after seeing the holdout too (but the dev rows point the same way: SPY dev
  mid-hold 12-15:00 ~+2% vs morning ~+1%; QQQ dev best at 14-15:00); 15-minute marks mean real stops fill worse in a
  fast tape; 2018-21 are Mon/Wed/Fri SPY and Friday-only QQQ, mostly from the trade-bar proxy for QQQ; afternoon
  credits are small in dollars, so live fill quality decides it -- exactly what the paper account measures.
- Verdict: condors move from "conditional" to **the strongest candidate we have**, but only in the afternoon form.
  Proposed (needs Connor's OK): move the paper condor from 10:00 to 14:00 ET, k = 1, stop at 2x credit, SPY + QQQ,
  and log the natural vs actual fill. Real-money decision after ~2 months of paper fills (Jan review). ThetaData can be
  cancelled: the study is complete.
- **Options sleeve x momentum v2 book, 2018-2026 (Oct 25, `research/mix_options_v2.py`).** Daily natural-fill series for
  same-day condors, put spreads and call spreads (real quotes + calibrated trade bars on the gap days), SPY and QQQ half
  each, sleeve risking f of equity per day, added to STACK_v2 (weekly). Each structure's variant chosen by DEV
  (2018-23) Sharpe of the book WITH the sleeve at 2%/day (choosing by the sleeve's own Sharpe picked far, wide, low-
  return spreads that added ~nothing -- first run discarded for that reason, before looking at the holdout). Sharpe /
  CAGR / max DD, dev | HOLDOUT 2024-26:

  | | dev 2018-23 | holdout 2024-26 |
  |---|---|---|
  | STACK_v2 alone | 1.19 / +23% / -17% | 1.60 / +29% / -11% |
  | + condor 14:00 k1 w1 stop 2x, 2%/day (robust centre) | 1.49 / +32% / -20% | 2.47 / +55% / -9% |
  | + condor 14:00 k1 w1 stop 2x, 4%/day | 1.67 / +41% / -24% | 3.01 / +86% / -12% |
  | + condor 15:00 k0.5 narrowest wing, 2%/day (dev pick) | 2.02 / +54% / -25% | 3.11 / +99% / -12% |
  | + call spread 15:00 k0.5 narrowest, 2%/day | 1.73 / +38% / -21% | 2.55 / +59% / -10% |
  | + put spread 14:00 k0.75 narrowest stop 2x, 2%/day | 1.53 / +35% / -21% | 1.88 / +41% / -14% |
  | dev split of 4%: condor 2 + call 1 + put 1 | 2.26 / +70% / -27% | 3.36 / +130% / -11% |

  Correlation with the book (dev / holdout): condor -0.00 / +0.09; call -0.11 / -0.02 (a mild hedge: +0.24%/wk in the
  book's worst 10% of weeks); put +0.23 / +0.11 (piles on: -0.23%/wk in the book's worst weeks). Reading: the options
  sleeve is close to independent of the book, so it mostly ADDS its own return and its own volatility -- Sharpe up a
  lot, max DD up a little (it widens the dev drawdown from -17% to -20/-25%). Condors are the sleeve; a little call
  spread is the only piece with any hedge value; put spreads are momentum's risk twice. Caveats: the dev picks sit at
  the grid's edge (15:00 = latest entry, closest strikes, narrowest wings) -- the model is least trustworthy there
  (one hour of gamma, fills in the last hour, 15-minute marks), so the 14:00 / k1 / middle-wing version is the one to
  plan with; the book is itself a backtest (shadow #7); intraday spreads need max-loss collateral alongside a book
  that runs 0.5-3x leverage (Reg-T margin binds). What this data can't test: covered calls / collars on the book's
  own stocks, longer-dated index puts as a hedge (ThetaData pull was same-day SPY/QQQ only).

## Kalshi edge, corrected -- Oct 26, 2026 (`kmm windows`, `kmm study`): diagnose cache bug; real edge ~+1c
- **Correction.** `kmm diagnose` cached each market's result at first sight; markets first seen while open stayed
  "no result" forever (113 of 199), so its "to settle" column covered 86 markets. The +10.3c for favourites outside
  :45-:59 (Oct 25) was that subset; on all settled markets it is **+0.8c (4,081 contracts)**. Fixed in diagnose.py.
- Minute of the hour, all settled fills (city-day-clustered ±2se): :00-:14 -0.8c, :15-:29 +0.2c, :30-:44 +2.3c,
  :45-:50 -3.8c, **:51-:59 -7.1c ±4.4c** (both halves negative) -- the hourly station readings. Long shots show the same
  pattern. The quiet window (QUIET_MINUTES=45-59, from Oct 26) stands; it lifts favourites from ~-0.7c to ~+0.8c.
- Long shots outside the window are ~break-even (-0.2c), not -9c: favourite-only adds little; the window does the work.
- `kmm study` (all cuts, ±2se clustered by city-day, split halves): only the minute effect is solid. Suggestive, both
  halves the same sign but inside the noise: 50-60c favourites -5.2c (60c+ mildly positive); fills of quotes that
  rested 5-120 min -4 to -5c vs < 1 min +5.9c; 6-12h to close +6.5c, 24-36h -4.4c. Not supported: burst cooldown
  (fills after other fills did better), city effects (5-7 city-days each). Current-logic trades +6.6c in the first
  half vs -3.2c in the second (after Oct 21). Decision (Connor, Oct 26): one change only -- FAV_MIN 0.5 -> 0.6, clean
  test restarted from market day Oct 27; markout (60-min) columns added to `kmm study` to test the rest faster.
- Also open: Kalshi's Liquidity Incentive Program (to Jan 1, 2027) pays for resting size near the best price; the bot
  quotes 2c behind. Check whether weather markets carry reward periods.

## Machine learning for quote toxicity -- Oct 26, 2026 (`research/kalshi/toxicity.py`): NO USABLE SIGNAL in public data
Connor asked whether ML/clustering has an angle. Our own fills are ~80 independent city-days (any model memorises noise),
so the model was trained on the public trade sample (3.0M taker trades, May 2024 - Oct 2026): every trade scored from the
maker's side, maker holding the favourite (50-97c), 1-48h before close -- 1.32M fills, 3,735 city-days. Label: 60-min
markout (and settlement). 14 causal features (minute, hour, hours to close, days ahead, price, size, time since last
trade, city-day activity 10/60 min, net taker flow 30 min, price move 5/30 min, city, weekday). Small gradient-boosted
trees (depth 3, 200 iterations, min leaf 500-2000), judged only out of sample, ±2se clustered by city-day.
- Dev < Oct 2025 -> holdout after: in-sample quintiles +4.4c ... -4.6c (m60) collapse to **+0.5 ... -0.5c** out of sample;
  skipping the predicted-worst 20% lifts m60 +0.10 -> +0.26c and settlement +1.29 -> +1.43c -- inside the noise.
- Retrained on recent data (Oct 2025 - May 2026 -> test Jun - Oct 2026): same picture (skip worst 20%: m60 +0.24 -> +0.39c,
  settle +1.51 -> +1.63c, ±0.8 / ±2.9c). Top features: hours to close, city, 5-min price move.
- The minute-of-hour rule shows NO effect on public taker trades either (as `minute_window.py` found), although it is
  -7c on our own fills (Oct 26, 54 city-days, both halves). So what picks off the bot is specific to ITS quotes (deep,
  resting, hit around the hourly readings), not visible in generic maker-at-the-touch data -- a public-tape model
  cannot learn it.
Verdict: no ML filter from public data. The right training set is the bot's own fills with markouts (`kmm study`), which
needs months, not weeks, of data -- revisit at ~300+ city-days. The bigger ML idea (a forecast model for bucket
probabilities from NWS/model output) remains the long project; the market does not lag model runs (model_lag.py).

## Kalshi perpetuals: funding-rate carry -- Oct 26, 2026 (`research/perps_funding.py`): REAL BUT THIN, watch only
Public `/margin/funding_rates/historical`, all 28 perps (crypto every 8h since Jun 2026; metals, US500, US Tech 100, WTI
daily since Sep-Oct 2026). Carry trade = short the perp + hold the same notional spot, collect funding (positive = longs
pay shorts). Annualised simple funding (avg daily x 365, Kalshi's convention), whole history | last 30 days:
- **BTC +9.4% | +14.9%** (144 days, worst 30-day stretch still +0.2%, but only 52% of settlements positive); XRP +6.2 |
  +18.0; SOL +3.3 | +13.7; LINK +5.3 | +22.9; ETH -0.6 | +1.9; most smaller coins slightly NEGATIVE (shorts pay).
- Metals: **platinum +16.3%** (82% of days positive, 32 days), palladium +6.9, silver +6.2, gold +4.9; US500 +4.7,
  US Tech 100 +2.9, WTI +2.4 (2-3 weeks of data).
Reading: funding exists and is positive on BTC and the metals, but after the cash the capital could earn anyway (~3.8%)
and two-venue costs (spot round trip ~0.5%, Kalshi perp fees unknown, collateral for the short), BTC carry is roughly
+4-5%/yr excess on capital, with venue, liquidation and basis risk and ~5 months of history. Not worth an application
now (on a few hundred dollars it is ~$10-20/yr). Watch: if BTC/platinum funding stays > ~15% annualised for a few
months, or Kalshi publishes low perp fees, revisit with mark-vs-spot basis and fee data.
- **Perps edge, follow-up (Oct 27, `research/perps_edge.py`, Connor: "there has to be inefficiencies").** (1) Funding vs
  offshore, BTC, same days since Jun 2026: Kalshi +9.5%/yr vs **Deribit +3.3% (spread +6.2%, t 8.0, Kalshi richer on
  67% of days, last 30 days +12.0%)**; vs OKX (Jul-Oct) +12.8 vs +5.7 (spread +7.0%, t 8.1, 75% of days, last 30 +11.3);
  vs Hyperliquid (also retail-heavy) +1.4% (t 1.8, n.s.); Bybit blocks US. **A real structural premium**: longs on the
  US-only venue pay ~6-7 pts/yr more than on the big offshore exchanges -- fenced-off retail demand, as in 0DTE options.
  (2) Basis, Kalshi BTC perp mid vs spot (hourly): 90% of hours within ±2 bps of its own 7-day median, median bid/ask
  0.5 bps, deviations decay within minutes (AR(1) half-life ~0.1h). A reversion rule shows 8-14 "trades" at +120-190 bps
  with 100% wins -- that is the signature of stale hourly snapshots / outliers, not a tradeable edge; the basis is
  tightly arbitraged. Verdict: no basis edge; the funding premium is real. Harvesting it = short Kalshi BTC perp + long
  spot BTC: ~9-15%/yr gross on notional, ~7-11%/yr on capital after margin collateral, i.e. ~3-7 pts over T-bills,
  market-neutral, with venue / funding-flip (only 52% of settlements positive) / liquidation risk and 5 months of
  history. Next: track it as a no-order shadow (daily funding accrued on a hedged short) before any application.

## Weather categories beyond daily highs: is there room to scale? (Oct 27, 2026)
`research/kalshi/weather_other.py`: a live inventory of all ~250 Climate & Weather series, plus the bot's deep-fill test (2¢ behind, 5-lot, held to settlement) on every series with at least 10 settled markets. The 8 daily highs are the control (median +2.6¢ per market). Capital velocity is added because a cent earned on money locked up for a month is worth far less than a cent earned on money locked up for a day.

| kind | 24h volume now | bot's test | capital held |
|---|---|---|---|
| daily highs (24 cities) | 311k | control +2.6¢ | ~0.5 day |
| rain: 90% is KXRAIN daily | 283k | KXRAIN -0.3¢ (t -0.1): no edge | ~0.7 day |
| rain: KXRAINWKND weekly | 3k | +11.7¢, t 2.3, 35 open markets | ~1 day |
| rain: monthly city series | <6k each | KXRAINLAXM +6.9¢ t 6.9 | ~16 days |
| daily lows | 54k | ≤0 (Oct 19: skip) | |
| hourly temps | 30k | scan -11¢ weighted; closes inside the bot's 6h rule | hours |
| snow monthly (season starting) | <1k now | +4–7¢ | ~9 days |
| hurricanes / climate / disasters | 3–10k (OI 0.2–0.5M) | +2–10¢ on few markets | 7–15 days |
| ski resort opening dates | ~45k (Aspen, Alta lead) | untested: annual, too few settled | weeks |
| heat | ~0 | dead | |

Conclusions:
- Capacity is not what limits growth. The bot fills a few hundred contracts a day against 311k of daily-high volume, so even at $4k it would be well under 1% of that flow. Cutting weak cities does not shrink the room left to grow.
- No other weather category combines the volume and the edge of daily highs. The one large pool, the KXRAIN daily rain markets, shows no edge.
- Long-dated markets (snow, hurricanes, climate, disasters) do show positive edge, but they lock capital up 10–30× longer. Per dollar per day they earn roughly a tenth of daily highs.
- The scale path, in order:
  1. Add the next-tier daily-high cities (HOU, MIN, PHX, SEA, SF; Oct 19 study).
  2. Raise caps on the cap ladder.
  3. Possibly add one small extra: KXRAINWKND. It is weekly, with a good edge but thin volume, and needs per-series windows. Shadow it before any money goes in.

## Backtest vs real fills, and the full weekend-rain history (Oct 27, 2026)
**`kmm calibrate`** runs the research backtest (2¢ behind, 5-lot, sweeps) on the 188 settled markets the bot really traded (favourite, outside the quiet window) and compares it with the real fills on those markets.

| | Backtest | Real |
|---|---|---|
| Edge per contract | +1.45¢ | +1.28¢ |
| Contracts per market | 83 | 23 |

- Paired real minus backtest: +0.75¢ ±3.0¢. **The per-contract edge needs no markdown.** Volume does: the bot gets **~0.28× the backtest's contracts**.
- City direction mostly agrees: DAL, LAX and AUS are good in both; ATL and BOS are bad in both. This is a second independent strike against ATL and BOS for Nov 4.

**`research/kalshi/rain_weekend.py`, KXRAINWKND, every settled market** (Aug 22 – Oct 24: 10 weekends, 205 markets):
- Bot rule: **+7.6¢ ±9.5 (clustered by weekend), t 1.6**. Not significant. Leaving out any one weekend gives +5.3 to +11.9¢.
- The edge sits 6–24h before close (+10.7¢). Fills 96h+ out are negative. That contradicts the "early forecasts are mushy" explanation; the edge behaves like the daily highs.
- The per-city numbers are noise: 1–8 markets each.
- Volume is growing: October weekends had 750–880 backtest contracts, against 20–180 in Aug–Sep.
- **Realistic:** shrink the edge toward zero (t 1.6 → about +3–4¢) and apply the 0.28× fill rate. That is **≈ $3–6 per weekend**.
- **Verdict:** not worth deploying. Re-run in mid-December (about 18 weekends) and fold it into the January review.

## Crypto sleeve via spot ETFs (Oct 27, 2026)
Crypto isn't available on the live Alpaca account: Alpaca offers it only in approved states, and Texas isn't one; the account has no crypto agreement. Connor approved the "faithful" switch:
- **Rule:** same coin signals and weights; each coin is held through its spot ETF (BTC→IBIT, ETH→ETHA, SOL→BSOL, XRP→XRP/GXRP); coins without an ETF stay in cash.
- **Implementation:** `CRYPTO_VIA=etf` is the default in `automation/live_stack.py`. The weekend runs now exit quietly, since there's nothing to trade.

`research/crypto4.py` compares the three versions inside the live mix. Figures are at 1×, before vol targeting; the crypto era starts June 2021.

| Variant | Ann. return, crypto era | Excess Sharpe, crypto era | Dev | Holdout |
|---|---|---|---|---|
| C16, as backtested | 15.8% | 1.12 | 1.04 | 1.38 |
| C4 faithful (live now) | 14.6% | 1.05 | 1.03 | 1.29 |
| C4 renormalised | 17.4% | 1.21 | 1.06 | 1.49 |

**Caveats:**
- **Cost of faithful:** about 1.2 points a year and about 0.07 of Sharpe.
- **Renorm's edge is flattered:** BTC, ETH, SOL and XRP got ETFs *because* they won (survivorship). On dev the gap is small (1.06 vs 1.03); most of the gap is in the holdout.
- **Concentration:** renorm also puts up to 15% of the book into just four coins.
- **Decision:** at the January review.

## Do quiet-hours price drifts predict settlement? (Oct 28, 2026, `research/kalshi/drift.py`): NO usable signal
The test: daily-high markets in the public trade sample (19,618 snapshots priced 10–90c). At 30/24/18/12/9/6 hours before close, take the favourite's price drift over the previous 3 or 6 hours. Score it against settlement minus price, and against the price change over the next 3 hours. Errors are clustered by city-day; dev is before Oct 2025, holdout after.
- **Settlement:** no anchor/lookback has a slope that is significant with the same sign in both dev and holdout. Dev hints at mild snap-back at 12 hours (−0.36¢ per ¢ of drift, ±0.19), but the holdout shows −0.08 (±0.17).
- **Strongest drifters:** favourites that ran up the most (top fifth, about +25¢ in 3 hours, 12 hours out) settled −8.6¢ (dev) and −3.7¢ (holdout) below price. The sign is consistent, but neither is significant (±5–7¢). It's a hint, not a rule.
- **Sample size:** about 1–2k snapshots per anchor. The trade sample covers only part of the markets, so a full-coverage re-run from hourly candles would have roughly 10× the data. Not pursued unless there's another reason; the prior from the earlier ML test is low.

## Selling dead positions at 2–3¢ ("salvage"), Oct 29, 2026 (`research/kalshi/salvage.py`): NOT WORTH IT
The test covered all 4,465 settled markets in the bot's 11 series over the last 90 days (67 market days). At 5pm local on the market day, 4,389 had a side priced at 5¢ or less.
- **Safety:** that "dead" side won 0.07% of the time (3 markets): 1 of 4,222 priced at 1¢, 1 of 48 at 3¢, 1 of 38 at 4–5¢.
- **Demand:** takers bought the dead side at 2¢ or more after 5pm in only **3.9%** of markets (median 0 contracts). Most of that volume sat in the few markets that weren't really dead.
- **Value:** at 20 contracts a market, an ask at 2–4¢ would have made **$0.07–0.92/day across all 11 cities** before queue position, and about a quarter of that at the bot's real fill rate.
- **Verdict:** pennies. Buyers of long shots show up while the outcome is still uncertain, not after the high is in. Not built.

## Marginal-contract curve past the city-day cap (Oct 29, 2026, `research/kalshi/depth_curve.py`)
The test replayed whole city-days (440: the 40 most recent per series, 11 series) under the bot's backtest rule (favourite ≥ 60¢, 6–48h before close, quiet window) with no cap. Edge per contract by contracts already held in the city-day, with 95% bands by city-day and by market day:

| Depth | 0–9 | 10–19 | 20–29 | 30–39 | 40–59 | 60–79 | 80–119 | 120+ |
|---|---|---|---|---|---|---|---|---|
| Edge per contract | +1.1¢ | +2.2¢ | +0.1¢ | +3.5¢ | +2.7¢ | +3.7¢ | +2.8¢ | +1.7¢ (±~3) |

- **The curve is flat.** Contracts deeper in a city-day earn about the same in the backtest; there is no sign of decay out to 120+ backtest contracts (roughly 33+ real at the 0.28 fill ratio).
- **Why live still matters:** the backtest can't model queue adverse selection, i.e. being filled when the makers ahead of us pull their quotes. So the live per-city-day > per-contract gap is either that effect or "busy days are bad days" (weather volatility), and the live DEPTH table in `kmm study` is the arbiter.
- **Read:** nothing in the public tape argues against stepping the cap up (30 → 40). Judge each step by its live depth band.

## FROZEN decision rule for the Kalshi cap ladder (Oct 31, 2026; Connor + Claude)
This rule is applied at each weekly review from Nov 4, using the dashboard's Edge now card / `kmm edge-now`:

| Check | Action |
|---|---|
| Shrunk per contract ≥ +2¢ and per-city-day (by-day band) not clearly negative | Step the city-day cap up one rung (30 → 40 → 50 …), TOPUP=yes from the first step |
| Shrunk per contract between +1¢ and +2¢ | Hold |
| Shrunk per contract < +1¢ | Step back one rung |
| Per-city-day by-day band entirely below zero | Pause and review |

Measurement methods are frozen until the January review. They change only to fix an actual bug, and any such change is stated plainly. Context: Oct 31, the shrunk per-contract figure was +3.2¢, and per city-day +11¢ ±8.5 by day.

## Nov 4, 2026 Kalshi review (frozen rule applied)
Clean test, Oct 27 – Nov 3: 88 city-days, 9 market days. Per city-day +7.7¢ ±4.4 by day (clears zero). Per contract +1.4¢ ±4.5. **Shrunk per contract +1.9¢ (51% live) → HOLD the city-day cap at 30.**

**Leak found and fixed (`kmm study`):** the quiet window had left position-reducing quotes up.

| Window | Contracts | Edge per contract | 60-min markout |
|---|---|---|---|
| :45–:50 | 108 | −37.5¢ | −29¢ |
| :51–:59 | 125 | +10.3¢ | |

Net about −$28 over the 9 days. From Nov 4, `QUIET_FULL=yes` pulls all quotes in :45–:59.

**DEPTH:**

| Contracts in | 0–9 | 10–19 | 20–29 | 30–39 | 40+ |
|---|---|---|---|---|---|
| Edge per contract | +2.1¢ | +3.1¢ | −2.0¢ (±8.5) | +4.1¢ | +4.4¢ |

No decay, so no lower cap.

**BURST:** after 2 or more fills in a city-day within 10 minutes, −3.4¢ / −9.5¢ (356 contracts; halves disagree). Build a pause option and decide on Nov 11.

**Cities:** none pruned. ATL is +4.9¢ and BOS +4.4¢ in the clean test; all cities are within noise at 7–8 city-days each.

**Incentives:** zero (below the $1 payout minimum at our size); dropped.

**Next review:** Nov 11.

## Does market activity say when/where to deploy? (Nov 4, 2026, `research/kalshi/activity.py`)
Public tape, about 880 recent city-days (80 per series, Aug–Nov) in the bot's 11 cities, using the backtest rule (as `depth_curve`). Bands are 95%, clustered by market day.

**1. Busy vs quiet: NO SIGNAL.** City-days are split by contracts traded in the 3 hours before the fill (causal), in thirds:

| Third | Edge per contract | 1st / 2nd half |
|---|---|---|
| Quiet | +2.6¢ ±2.3 | +0.7 / +4.5 |
| Middle | +1.6¢ ±2.2 | +0.2 / +2.9 |
| Busy | +2.8¢ ±2.6 | +1.6 / +4.1 |

By whole-day volume (hindsight) it's +2.8 / +2.4 / +1.9. There is no activity-based cap rule to be had. The overall backtest edge here is about +2.3¢, consistent with research.

**2. By hour (Central):** the edge is thinnest around midday, when most volume trades. From 11:00 to 14:00 it is +0.2 to +1.6¢ on 6–9% of volume per hour; overnight and evening it is +4 to +6¢ on 1–3% of volume per hour. Every hour's band is ±3–5¢ and the halves disagree. It's a hint only; not acted on.

**3. Capacity trend** (median contracts per city-day by month):
- Most of the older cities traded 2–3× more in Dec–Apr than in summer and fall. For example, CHI went from about 210k (January) to 84k (October), and NY from 380k to 173k.
- The 2026 "T" series are shrinking: BOS 65k → 17k, LV 50k → 18k, ATL 77k → 50k.
- So capacity is seasonal, and winter is the larger market. The cap ladder has more room Dec–Mar if the edge holds; BOS, LV and PHIL are the thinnest markets.

## Kalshi post-mortem: Oct 27 – Nov 6 clean test (written Nov 9, 2026)
**Timeline:** Oct 27–30 strong, with two all-win days and the account peaking near $400. From Oct 31 – Nov 3, losses mostly came from the quiet-window leak. The leak was fixed Nov 4 (QUIET_FULL; afterwards only 5 contracts filled in :51–:59). Nov 5 was a large loss, including the $98-deposit bug that masked the daily stop; that bug is fixed. The bot was stopped Nov 5 at 21:00 CT and its positions settled by Nov 6.

**Post-fix, Nov 4–6 (`kmm calibrate 2026-11-04`, same 81 markets):** real −8.42¢ per contract against backtest −8.36¢. Paired by city-day: −4.3¢ ±8.5 (n.s.). **The bot executed the strategy faithfully; the losses were the strategy's.**

**Public-tape backtest by market day:** Nov 4 −2.9¢, **Nov 5 −17.3¢** (the worst day in the sample: forecasts busted in NY, CHI and LAX), Nov 6 −0.8¢, then Nov 7 +7.7¢ and Nov 8 +6.2¢ while the bot was off.

**Final clean-test scorecard (11 market days, 120 city-days):**
- Per city-day: +3.9¢ ±6.0 by day.
- Per contract: −0.8¢ ±4.4 by day.
- **Shrunk per contract: +0.8¢** (51% live).
- Current-logic history: shrunk +1.7¢.

**Under the frozen rule:** shrunk < +1¢ means STEP BACK one rung (30 → 20; the bot was already at 15 when stopped). The per-city-day band is not entirely below zero, so the rule does not say pause.

**Lessons:**
1. Buying favourites is short volatility. Bust days like Nov 5 are part of the strategy and must be counted in its edge.
2. Live per-contract edge over 11 days is about 0–1¢, the low end of or below the research's +2–3¢.
3. The cap clips the heavy days, and the backtest says those are its best days.
4. Two process bugs cost real money (the leak and the deposit/stop interaction); both are fixed.

## Fair-value Phase 2: hourly NBM vs the Kalshi price (Nov 10, 2026, `research/kalshi/fairvalue.py`)

Question: is the hourly gridded NBM (Phase 1 archive, every run, mean + ensemble sd of the daytime max) a sharper or
additional source of truth than the market, and can it tell the bot which favourites not to buy?
Setup: 539k market-hours with a two-sided book (spread ≤ 10c), 12–36h before the window end, 10 series, Oct 2024 – Oct
2026; latest NBM run public by then (run + 75 min); Y = round(X), X ~ N(mean + station bias, (k·sd)² + c²); fitted on
DEV (< 2025-10-01), judged on HOLDOUT (369 market days); CIs by market-day bootstrap.

| | DEV log-loss | HOLDOUT log-loss |
|---|---|---|
| market mid | 0.421 | **0.367** |
| NBM model | 0.418 | 0.427 (worse by +0.059, CI +0.053..+0.066) |
| blend (fit on DEV) | 0.396 | 0.373 (worse than the market by +0.006) |

- A year ago the model was as sharp as the market and a blend beat it (the information was there). From Oct 2025 the
  market got much sharper (log-loss 0.42 → 0.37) while the NBM stayed put. Even fitting the model on the holdout itself
  (cheating) only gets 0.424. Every quarter since 2025Q4 the market beats it by ~0.05.
- Favourite filter: favourites at ≥ 60c earn +1.1c at the mid; where the model disagrees by > 5 pts, +0.8c — no
  useful separation.
- Taker on model-vs-book gaps after fees: −2.3c (5 pts) / −2.6c (10 pts) per contract.

**Verdict: no edge from NBM. The market now prices in far more than the free hourly blend** (likely HRRR/RAP runs,
live observations and private models). This is also consistent with our favourite-side edge shrinking over time. Free
forecast data has now been tested four ways (Oct 8 text NBM, Oct 22 run lag, Nov 10 hourly NBM, sniper) with the
same answer. The only free input not yet tried is same-day live observations (ASOS 1-minute / 5-minute) — that is the
sniper's territory, and it lost on speed.

## Kalshi bot retired (Nov 12, 2026)

Connor's call after the fair-value Phase 2 result: shut it down and withdraw. Scheduled daily check, Dec 15 deadline
task and the Kalshi new-series watch workflow disabled. Lessons: the favourite-side edge was real in the backtest but
small (+0.7–0.8¢ shrunk per contract live), short volatility (bust days dominated), and shrinking as the market got
sharper; every free information source we tested was already priced in.

## Should the momentum books reach into smaller / thinner stocks? (Nov 12, 2026, `research/universe_floor.py`)

Question (Connor): the best stretch came when very small stocks got in; with the live account in the hundreds, price
impact is nil, so loosen the universe and maybe go back to the weekly pick-10?
Facts first: the live pipeline's floor has been the same since its first commit (Mar 27, 2026): price ≥ $5, ≥ 500k
shares/day, ≥ $300M market cap. The live stack's CONTRACT sleeve already reaches down to $30M caps / $1 / $300k a day.
In the live log, the best weeks (Apr 24 +11%, May 15 +14%) had median pick prices of $55 and $100; the weeks with
sub-$5 picks (Apr 17, May 1) were −3% and +1%.
Test: 2017 – Sep 2026 weekly panel, top-10 equal weight, live momentum proxy and 12-1 momentum, weekly pick-10 /
weekly with top-30 buffer / monthly with buffer; per-name half-spread costs by dollar volume and price (tiny orders,
so spread only), 2x sensitivity; small-cap disappearances −30% (0% sensitivity). Dev 2017–23, holdout 2024–26.

- The names a looser floor ADDS (≥ $1 and ≥ $250k/day but below $5 / $2M) are a disaster as a momentum book:
  −20% to −45% CAGR in every design, in dev and holdout, at 1x costs and with 0% delisting losses. Even with ZERO
  costs, top-10 momentum within them returns +2.7%/yr (weekly) / −1.9% (monthly) against +9.4% for simply holding the
  whole slice — momentum points the wrong way in small, cheap stocks (lottery-ticket reversal).
- Loosening the whole universe: the old pick-10 gets worse at every step (dev CAGR $5/$2M +0.2% → $1/$250k −26%).
  For other books a looser floor sometimes wins the holdout and loses dev (or vice versa) — noise, no consistent gain.
- Spring 2026 (Mar–Jun), old pick-10: $5/$2M +5.1%, small slice −18.6%.
- Old weekly pick-10 on today's universe: +66% over the last 52 weeks, but +0.2%/yr 2017–23 and −62% max drawdown
  — a hot regime, not a reliable design. Monthly with a buffer is the better shape (live proxy holdout +27.8%,
  Sharpe 0.85; dev +5.3%).
**Verdict: do not loosen the universe; do not switch the live account back to the weekly pick-10.**

## Selection lab: can documented fixes pick better stocks? (Nov 13, 2026, `research/selection_lab.py`)

Prompt (Connor, after 4 live weeks of the new stack trailing the old pick-10): "we need to make it so we are picking
the right stocks." Tested on the $5 / $2M universe, top-10, spread costs, 2017-23 dev / 2024-Sep 2026 holdout; bar =
beat BOTH incumbents (old pick-10 proxy and 12-1) on Sharpe in dev AND holdout.
- Residual momentum (beta-stripped, vol-scaled; Blitz et al.): best holdout of anything (weekly resid12 Sharpe 1.00,
  +30%/yr) but weak dev (0.35 vs 0.60). Monthly resid6 is the most even (0.61 / 0.53 vs 12-1's 0.67 / 0.43). Lead, not a
  winner.
- Horizon switching (use whichever signal's book did best over the last 13/26/52 weeks): worse than either incumbent
  in the holdout (−6% to −15%/yr). Chasing last year's winner does not work at the stock-signal level.
- Crash guard (cash after negative 2-year markets in high vol): 25 weeks triggered (2020, 2023); cut dev returns,
  no holdout effect. Rejected.
- Ensemble of 8 signals: middling in both periods.
- Every top-10 price-momentum book swings ±30-50% year to year; with 10 names out of ~2,600, picking is dominated by
  noise. **Price-momentum variants are exhausted as a source of better picks.** The only stock picker that has held up
  in dev, holdout and live is the information-based one (CONTRACT_h: 0.85 / 0.97, live sleeve +1.8% while the others
  fell). Next lead: more information-based pickers from 8-K events (filings data has item codes back to 2016).

## New strategy families, Nov 13, 2026 (Connor: "in any regime there are winners -- find them")

Note first: the 8-K item scan (Oct 11) and winners-first study (Oct 11) already answered the obvious versions: no 8-K
item predicts outperformance, and before their run the biggest winners look like the biggest losers (volatile, cheap,
beaten down; ~3/4 with no filing catalyst). So the hunt is for MECHANISMS (forced/slow/overpaying counterparties) in
families never tested here.

**Merger arbitrage (`research/merger_arb.py`).** Targets from PREM14A / DEFM14A / SC TO-T / SC TO-C / SC 14D9 on the
target's CIK, entered the Monday after the filing week, held to completion (stops trading) or 52 weeks.
- All 1,346 events: +5.0%/yr dev, +9.3% holdout, beta 0.62 -- most "events" are not cash targets (acquirers' proxies,
  stock deals), so this is mostly market exposure.
- Cash-deal signature (rose >= 15% in 8 weeks, then < 2%/week moves: priced just under an offer; all ex ante): dev
  2017-23 +10.6%/yr, Sharpe 0.58, **beta 0.15**, 87% of deals completed, median 10 weeks. But only ~2-3 deals open at a
  time (max DD −35% from concentration), and the holdout is unreadable: only 4% of 2024-26 deals show a completion.
- **Data hole found:** the weekly panel has only 13-23 names per year that stop trading in 2023-2026, against 126-514 a
  year in 2018-2022 (US delistings run several hundred a year). Alpaca dropped most companies delisted after ~2022.
  So the 2024-26 HOLDOUT of every stock backtest here is close to survivor-only: it flatters long books, small caps most,
  and breaks anything that depends on exits (merger arb). Earlier notes said survivorship mainly hit 2017-20; it is
  worst in the holdout. Fix needs a delisted-inclusive price source (paid EOD vendors carry them).

**Calendar effects (`research/calendar_effects.py`).** Turn of month, pre-holiday, mid-month, opex week, Mon/Fri; SPY,
QQQ, IWM 2016-26 and the Fama-French daily market back to 1963.
- Textbook result: turn-of-month and pre-holiday were strong 1963-2009 (t +4.4 and +4.2) and faded after publication
  (2010+: t +0.5 and +1.1; SPY/QQQ/IWM 2016-26 TOM t −0.5 to +0.2). The Monday effect flipped sign.
- No timing rule beats buy-and-hold in any recent period (in the market only ~20% of days). **Rejected.**

## Data checks and 8-K timing (Nov 13, 2026)

**Stock splits.** All 13 big-name splits checked (NVDA, AVGO, CMG, WMT, LRCX, SMCI, AAPL, TSLA, GOOGL, AMZN, ORLY, FAST,
IBKR) are adjusted correctly in `close` and `d1_close` (the prices the simulators use); price filters use `raw_close`.
But 408 weeks in the $5 / $2M universe show a >= 3x move with no adjustment, ~118 within 3% of a whole split ratio --
a mix of real squeezes (KOD, VEEE) and missed splits, mostly in small names and leveraged ETPs (e.g. OIG $0.38 -> $11.66,
PHOE −90%). backtest.py's |r| < 150% clip removes the reverse-split ones; the newer simulators (universe_floor,
selection_lab, merger_arb) clip at 300% and can keep a phantom +200% / −66% / −90%. Rare against ~1.3M name-weeks, but
it can hit a 10-name book; to be filtered in the delisted-data rebuild (cross-check against a vendor split calendar).

**Are 8-Ks "too late"? (`research/eightk_timing.py`).** 6,593 8-Ks of 48 large caps with 5-minute bars, 2017-2026;
excess move vs SPY in the 3 days before the SEC acceptance time vs the 3 days after:
- Earnings (2.02): 65% of the move comes after acceptance -- the 8-K goes out with the release (mostly after the close),
  so it is not late, but the reaction is at the next open, which a filing feed cannot beat.
- Every other item (1.01, 5.02, 7.01, 8.01, 5.07): 49-50% before / 50% after, and pre/post uncorrelated -- exactly what
  ordinary volatility gives with no news. For large caps these 8-Ks carry no price information: either already
  press-released or immaterial. Filed during market hours: 56% before (news out first, filing after).
- Small caps differ (LLM study, Oct 11): the filing is often the only publication; good news gaps at the first open
  and fades, bad news and contract wins drift. That is where the 8-K edge lives.
- Not yet squeezed: mid caps ($2-10B) were never LLM-read (the reader covered $30M-$2B); intraday entry on
  market-hours small-cap filings (needs small-cap intraday data); both need the delisted data first for an honest
  2024-26 test.

**Data source chosen:** EODHD -- delisted tickers in every package (26,000+ US delisted, mostly from 2000), listed via
`exchange-symbol-list/US?delisted=1`; EOD plan $19.99/month with 100,000 calls/day (one month is enough to pull it).

**Free fix for the delisting hole (probe `research/probes/alpaca_delisted.py`, Nov 13).** Alpaca still serves daily
bars for tickers it has dropped from its asset list, if asked by ticker (e.g. AATC, AEAE, ATEK, BCLI, BPTH, CARV --
bars up to their last trading day). The panel missed them only because it fetched the asset list. So prices are free;
what is missing is a complete LIST of 2023-26 delisted tickers. The SEC route is noisy (of 1,021 tickers with a
Form 25 / 15-12 filing, 692 still trade -- warrants, units, notes, share classes). Plan: get the list from EODHD's
delisted symbol list (one call; try the free account first), pull bars from Alpaca, rebuild 2023-26.

## Growth + yield index (Nov 13, 2026, `research/growth_yield_index.py`)

Idea (Connor): hold the X stocks that most consistently beat the S&P 500 on BOTH price growth and dividend yield over
rolling windows; prune those that stop. Dividend yield from the drift of adjusted/raw close (SPY ~1.1%, KO 2.6%, T 3.5%
over the last 52 weeks); universe price >= $5, ADV >= $5M, 3+ years listed; top 20/30/50, rebalanced quarterly, kept
while within the top 2X; 2019 - Sep 2026; spread costs.
- CONSIST3y (share of nine rolling 52-week windows beating SPY on both): +10.8%/yr, Sharpe 0.57, max DD −40%, beta 1.1
  (X=30). BOTH156 (beat on both over 3 years): +10.2%, 0.53. SPY: **+17.1%, Sharpe 0.96**. Every variant and size
  trails SPY in 2019-22 and 2023-26; ahead only in 2024-25. Yield-only: +3.1%. Growth-only: +15.3% with −59% DD.
- Why: beating on both is mostly a sector/cycle state, not a lasting trait -- today's list is banks and financials
  (BCS, NWG, BNY, MS, STT, C, GS, HSBC...) after their 2025-26 run; the same screen held cyclicals into 2022 (−20%).
  It ends up a leveraged sector bet with beta > 1 and worse drawdowns than the index. Only 14 of 2,552 stocks beat
  SPY on both in all nine windows.
- The survivorship hole flatters 2023-26 here, so the true gap is likely wider. **Rejected.**
- **Grid (`research/growth_yield_grid.py`, same day, Connor: "experiment with X and window sizes"):** 256 variants --
  X 5-100, window 13-156 weeks, consistency span 0-104 weeks, monthly or quarterly rebalance. None beats SPY's Sharpe in
  either period (SPY 0.68 / 1.43). On raw return 4% beat SPY in 2019-22, 27% in 2023-26, 2% in both. Best picked on
  2019-22 (2-year window, latest only, 5 stocks, quarterly): +18.2% / +25.0% vs SPY +12.9% / +21.8%, but Sharpe
  0.67 / 0.85 vs 0.68 / 1.43 and max DD −41% -- more return only from more risk (SPY at the same volatility earns more).
  Results improve steadily as X grows toward the market (Sharpe 0.29 at 5 stocks -> 0.47 at 100 in 2019-22): the
  selection itself subtracts value. **Rejected across the grid.**

## Lead-lag clustering (Nov 13, 2026, `research/leadlag.py`) -- "more sophisticated methods", step 1

Peers from the data: every 13 weeks, from the prior 104 weeks of market-residual returns -- each stock's 10 / 25 most
correlated stocks (kNN) and 100 k-means clusters. Signals: peers' last-week / 4-week return (PEER), and peers minus the
stock's own return (GAP = laggard of a moving group); control: own reversal. 2018-23 / 2024-Sep 2026, $5 / $2M.
- No peer lead-lag: peers' recent return has a slightly NEGATIVE rank IC with next week's return in both periods
  (t −0.4 to −1.4).
- The laggard gap has dev IC t +1.8 to +2.2 (1-week) but holdout t +0.1 to +0.3 -- and it is mostly own short-term
  reversal (control OWNREV1: dev t +1.7, holdout +0.3).
- Weekly top-10/30 books after spread costs: nothing consistent; best on both periods KM100_GAP4 top-10 +12.7% / +8.8%,
  Sharpe 0.49 / 0.40 -- below the incumbents (12-1 monthly 0.67 / 0.43) and SPY. **Rejected.**

## Trend quality among momentum stocks (Nov 13, 2026, `research/trend_quality.py`) -- step 3

Daily bars (new `research/fetch_daily.py`: 11,375 symbols, 2016-Nov 2026). Among the top 20% by 12-1 momentum, five
trend-quality measures; best vs worst third by next-4-week excess return (t from non-overlapping periods), and
momentum books restricted to the better-quality half (top 10/30, every 4 weeks, 2x buffer, spread costs).
FIP (frog in the pan, Da-Gurun-Warachka 2014) was named in advance as the published candidate.

| measure | best-worst 4w, 2017-23 | 2024-26 |
|---|---|---|
| FIP (many small steady gains) | +0.43% (t 1.2) | +0.96% (t 1.1) |
| R2 smoothness | +0.09% (0.4) | +0.33% (0.9) |
| VR5 persistence (Hurst-type) | −0.04% (−0.1) | −0.80% (−2.3) |
| VOLCLU calming volatility | 0.00% (0.2) | +0.44% (1.7) |
| DD126 shallow drawdown | −0.32% (−0.2) | +0.81% (0.9) |

Books: plain 12-1 top-30 +14.2% / −13.5% (Sharpe 0.53 / −0.09; this daily-built universe is broader than the weekly
panel's, so plain 12-1 is weaker here than in selection_lab). **12-1 within the steadier FIP half, top-30: +15.8% /
+18.1%, Sharpe 0.58 / 0.61, max DD −49% / −43%.** Top-10: +16.4% / +13.0%. DD126 half top-30: 0.63 / 0.63 but its
sort is inconsistent across periods. VR5 (fractal persistence) is the wrong way round in the holdout.
Verdict: **FIP is a lead** -- published, same sign in both periods, big improvement as a filter on the SLOW sleeve's
12-1 pick -- but each period alone is t ~1.1, and the holdout is survivor-only. Re-test on the delisted rebuild; if it
holds, propose a paper shadow "12-1 with FIP filter" beside the live SLOW sleeve for the Jan 5 review.

## Plan for the Jan 5, 2026 review: combining edges (agreed Nov 13)

1. Rebuild 2023-26 with delisted stocks (EODHD list + Alpaca bars) and re-score every surviving edge on it.
2. Overfitting toolkit for every candidate: Deflated Sharpe Ratio (Bailey & López de Prado 2014) counting the trials
   behind it, Probability of Backtest Overfitting via combinatorially symmetric cross-validation where a grid was
   searched, and the t > 3 multiple-testing hurdle (Harvey & Liu 2015).
3. Correlations between the edges that pass; combine with equal risk weights.
5. Pick-10 + CNN veto: compare with vs without Phase 2 (sell half at activation + trail) vs a plain hard stop only
   (Nov 14: the veto now blocks the collapsing names the stops were protecting against).
4. Adaptation is allowed only as a rule tested walk-forward (re-estimated each period on past data only, scored on
   the next): slow, shrunk toward equal weights, with edges retired only on strong evidence. Fast re-weighting toward
   what worked recently already failed here (horizon switching, Nov 13; weekly weight rewrites, frozen in Oct).

## Chart-image CNN (Nov 14, 2026, `research/chart_cnn.py`) -- step 2: a real signal, on the losing side

Jiang-Kelly-Xiu 20-day chart images (64x60, OHLC bars + 20-day MA + volume), 2-model ensemble of a 3-block CNN,
trained on 2017-21 (186k images), early-stopped on 2022-23 (52k), tested on 2024 - Nov 2026 (416k images, 148 weeks,
never seen in training). Label: beat the median stock over the next 5 trading days from Monday's close.
Universe: daily bars, price >= $5, 20-day $ volume >= $2M (98% clean operating companies, checked).

| | rank IC (t) | top decile vs median | bottom decile vs median |
|---|---|---|---|
| validation 2022-23 | 0.023 (t 3.0) | +14 bp/wk | −55 bp/wk |
| TEST 2024-26 | 0.023 (t 4.4) | +10 bp/wk | −102 bp/wk |

- The strongest statistical result of the whole program: same IC in both unseen periods, clears the t > 3 multiple-testing
  hurdle in each. Baselines on the same samples (4-week momentum, 1-week reversal): IC ~0 / slightly negative.
- But almost all of it is the BOTTOM decile: the 10% of charts the model dislikes lose 0.5-1.0% a week against the median
  (−25% to −40% a year); deciles 2-10 are flat (+0 to +17 bp). Frequent bottom names: ELAB, SPRC, BDRX, FFAI, MLGO,
  KITT, HOLO, MNTS -- serially diluting microcaps in slow collapses. The model has learned the death-spiral shape.
- As a long book it is weak: top-10 −10.6% / +12.3%, top-50 −4.7% / +2.0% a year (weekly turnover after costs).
- The test lacks most delisted stocks, which are exactly bottom-decile types -> the bottom-decile loss is likely
  UNDERSTATED. Next: use it as a VETO on other books (contract wins, FIP momentum, old pick-10 proxy), 2022-26 where the
  predictions are out of sample; re-check after the delisted rebuild.

**CNN as a veto (`research/cnn_veto.py`, Nov 14, first pass).** Pickers run 2022+ with stocks in the CNN's bottom
10% / 20% barred that week. 2024-26 (full prediction coverage, out of sample):
| book | Sharpe none | bottom-10% veto | bottom-20% veto | CAGR none -> 10% veto |
|---|---|---|---|---|
| old weekly pick-10 proxy | 0.46 | 0.83 | 1.05 | +10.6% -> +27.5% |
| proxy monthly, top 10 / buffer 30 | 0.58 | 0.86 | 0.90 | +16.9% -> +31.3% |
| 12-1 momentum, top 30 | 0.36 | 0.50 | 0.44 | +6.3% -> +13.3% |
| 12-1 within the FIP-steady half | 1.04 | 1.09 | 1.01 | +42.6% -> +44.5% |
2022-23 is not yet a fair read: the first CNN run predicted only a 20% sample of 2022-23 (validation thinning), so the
veto barely applied there (pick-10 −0.28 -> −0.33; proxy monthly 0.48 -> 0.54; 12-1 0.43 -> 0.49). Rerunning the CNN
with every 2022-23 sample predicted and the models saved. Contract wins: no effect (bottom-decile filers +1.5%
abnormal over 20 days vs +2.8% for the rest, 44 events). The FIP filter already avoids most of what the CNN vetoes.

**Shorting the CNN's bottom decile (`research/probes/cnn_short.py`, Nov 14).** 2024-26, weekly, spread costs:
- All bottom-decile names (~276/week): +42% a year at 0% borrow, +29% at 10%, +5% at 30% (Sharpe 1.67 / 1.23 / 0.35).
- Only names Alpaca flags easy-to-borrow TODAY (75% of name-weeks): **−23% a year at 0% borrow** (Sharpe −1.17, DD −55%).
  Small-account version (20 lowest-scored ETB names): −3% at 0% borrow, DD −50%, worst week −17%.
- Reading: the short profit sits in names that later collapsed, delisted or became hard to borrow -- the ones you could
  not have shorted cheaply, if at all; names still listed and easy to borrow today are, by selection, the survivors
  that recovered. Today's flags carry hindsight in both directions, so the true number is unknowable without
  historical borrow data. Also, samples with a 5-day move beyond ±150% were dropped when the CNN was built, so the
  biggest squeezes are still missing. **Verdict: not a usable short strategy; keep the CNN as a veto.**

**Writing calls on the CNN's bottom decile (`research/probes/cnn_calls.py`, Nov 14).** Options exist more often than
expected: 85% of the latest bottom-decile names (341 of 400) list calls 14-60 days out. But the ~10% out-of-the-money
call near 30 days has median open interest 33, a live bid on only 235 of 341, a median bid of 1.5% of the stock price,
and a quoted bid-ask spread of 74% of mid (Alpaca's free indicative feed, Friday's last quote; likely wider than the
true NBBO, but the middle-decile reference shows the same picture at 88%). The writer's gain is capped at the premium,
~1.5% of the stock a month, before crossing a spread that wide; a capped bear-call spread collects even less; put-call
parity passes the borrow cost into the call price; squeezes remain. **Rejected without needing paid option history.**

**CNN veto, full 2022-23 coverage (Nov 14, second CNN run: every 2022-23 sample predicted, models saved to
results/chart_cnn_seed*.pt).** Sharpe without -> with the bottom-10% veto:
| book | 2022-23 | 2024-26 |
|---|---|---|
| old weekly pick-10 proxy | −0.28 -> −0.39 | 0.46 -> 0.84 |
| proxy monthly top 10 / buffer 30 | 0.48 -> 0.44 | 0.58 -> 0.84 |
| 12-1 momentum top 30 | 0.43 -> **0.67** | 0.36 -> **0.52** |
| 12-1 within FIP-steady half | 0.55 -> **0.70** | 1.04 -> **1.06** |
The veto improves the 12-1 books in BOTH periods (FIP 12-1 + veto: +19.4% / +42.5% a year, DD −27% / −38%); for the
pick-10 proxy it helps only 2024-26 -- not consistent. Contract wins: still no effect.

**Delisted fill (`research/fetch_delisted.py`, Nov 14).** EODHD free tier returned the delisted US list (60,355 rows;
key in the EODHP_API_KEY secret). 22,329 common-stock tickers not current on Alpaca and not already held; Alpaca has
daily bars for 5,736 of them. Their trading ended: 2022 728, 2023 1,098, 2024 777, 2025 695, 2026 444 (the panel had
13-23 a year). Merging into the weekly panel (adjusted + raw closes) via `research/rebuild_delisted.py`.

**Rerun on the delisted-inclusive panel (Nov 14; 20,125 symbols; 779 / 719 / 454 stocks stop trading in 2024 / 2025 /
2026).** CNN veto books, Sharpe (CAGR):
| book | 2022-23 none -> veto | 2024-26 none -> veto |
|---|---|---|
| old weekly pick-10 proxy | −0.29 -> −0.46 | **0.19 (+0.3%)** -> 0.45 (+10.0%) |
| proxy monthly top 10 / buf 30 | 0.24 -> 0.10 | 0.67 -> 1.00 |
| 12-1 top 30 | 0.63 -> 0.70 | 0.37 -> 0.42 |
| 12-1 within FIP-steady half | 0.63 -> 0.69 | **1.13 (+46.7%)** -> 1.06 |
- The survivor-only panel flattered the old pick-10 most: 2024-26 falls from +10.6%/yr (Sharpe 0.46) to +0.3% (0.19).
- FIP-steady 12-1 holds up on honest data in both periods (0.63 / 1.13) -- the strongest stock book we have.
- The veto is inconsistent here, but this CNN never saw the delisted names (its daily data was survivor-only), so it
  cannot veto the very collapses now in the universe. Rerunning the CNN with the delisted daily bars included.

**CNN retrained WITH the delisted stocks (Nov 14, third run; 10,948 symbols, test 447k images).**
IC 0.013 (t 2.1) in 2022-23, 0.020 (t 3.9) in 2024-26; top-bottom decile 52 / 96 bp/wk; top decile still only +14 bp
vs median -- the winner side stays weak (top-10 +6% / −11%, top-50 −11% / +0.5%). Veto on the honest panel, Sharpe:
| book | 2022-23 none -> veto10 | 2024-26 none -> veto10 | max DD 2024-26 |
|---|---|---|---|
| old weekly pick-10 proxy | −0.29 -> −0.46 | 0.19 -> 0.47 | −50% -> −37% |
| proxy monthly top 10 / buf 30 | 0.24 -> 0.29 | 0.67 -> 0.80 | −34% -> −34% |
| 12-1 top 30 | 0.63 -> 0.71 | 0.37 -> 0.45 | −45% -> −42% |
| **12-1 within FIP-steady half** | **0.63 -> 0.72** | **1.13 -> 1.21** | **−44% -> −36%** |
The veto now improves 3 of 4 books in BOTH periods (all but the weekly pick-10). Best combination so far:
**FIP-steady 12-1 momentum + CNN bottom-10% veto: +20.4% / +52.6% a year, Sharpe 0.72 / 1.21.**
Trend quality rerun on the delisted-inclusive daily set: FIP best-minus-worst +0.65% / +0.93% per 4 weeks (t 1.7 / 1.2,
slightly stronger than survivor-only); FIP top-30 book +17.5% / +21.1% (Sharpe 0.61 / 0.68) vs plain 12-1 +6.8% /
−12.4%. Contract wins: still no veto effect. Next: paper shadow of FIP 12-1 + veto for the Jan 5 review (with the
DSR / PBO overfitting checks); CNN v2 (all training samples, daily samples, collapse-target head) as an overnight run.

## Shadow #10 and CNN v2 launched (Nov 14, Connor: "Do it")

- **Shadow #10 (no orders; numbered #9 at first, but #9 is the 10am condor shadow), `automation/shadow_fip_veto.py`,** in the Monday shadow workflow: FIP-steady 12-1 momentum
  + CNN bottom-10% veto, top 30, rebalanced every 4th entry week, kept while eligible and within the top 60.
  CNN weights frozen in `models/cnn_v1/` (the delisted-aware run); live scoring uses `research/chart_images.py` and
  reproduces the research scores exactly (corr 1.000 on Jun 6, 2025). First entry Nov 9: 30 names bought, 30 of the
  steady half vetoed. Judged at the Jan 5 review with DSR / PBO checks.
- **CNN v2, `research/chart_cnn2.py`:** daily training samples 2017-21 (~600k), a second "collapse" head (bottom 10%
  over the next 20 days), one seed per run, two seeds training in parallel; predictions for every Friday 2022+.

## CNN v2 and the ETF chart CNN (Nov 14-15, 2026)

**Stock CNN v2** (`research/chart_cnn2.py`; ~694k daily training charts 2017-21, two heads, 2 seeds, delisted
included). Clearly better than v1 on every read, both out-of-sample periods:
- up head IC 0.021-0.026 (t 3.6-4.0) in 2022-23 and 0.027-0.030 (t 5.2-5.7) in 2024+ (v1: 0.013 / 0.020)
- collapse head: its top 10% trail the rest by −2.5% to −2.7% over the next 20 days in 2022-23 and −4.6% in 2024+;
  22-28% of them actually land in the bottom 10% (base rate 10%)
Veto on the v2 collapse head (seeds averaged), honest panel, Sharpe none -> veto 10% -> veto 20%:
| book | 2022-23 | 2024-26 |
|---|---|---|
| old weekly pick-10 proxy | −0.29 -> −0.17 -> −0.16 | 0.19 -> 0.61 -> 0.71 |
| proxy monthly top 10 / buf 30 | 0.24 -> 0.23 -> 0.28 | 0.67 -> 1.01 -> 1.10 |
| 12-1 top 30 | 0.63 -> 0.64 -> 0.75 | 0.37 -> 0.68 -> 0.73 |
| 12-1 within FIP-steady half | 0.63 -> 0.74 -> 0.85 | 1.13 -> 1.14 -> 1.15 |
v1 (bottom-10% veto) for comparison: −0.46 / 0.47; 0.29 / 0.80; 0.71 / 0.45; 0.72 / 1.21. v2 is more consistent: at
10% it improves or holds every book in both periods; the 20% veto improves all four in both (but 20% was chosen after
seeing results -- counts as an extra trial in the overfitting check). FIP 12-1 + v2 20% veto: +25.8% / +48.1%,
Sharpe 0.85 / 1.15. Contract wins: do NOT veto -- in 2024-26 the CNN's high-risk filers did better (+4.8% vs +2.3%
abnormal over 20 days, 81 events). Shadow #9 stays frozen on v1; v1 vs v2 decided at the Jan 5 review.

**ETF chart CNN, 20-day label, monthly** (`research/etf_chart_cnn.py`, 86 ETFs pooled, I20 and I60 images): no skill.
Month-end rank IC −0.03 to +0.01 (|t| < 0.9) in both periods -- and the live 63-day trend score's cross-sectional IC is
also ~0 (−0.03). Books on the 41 sleeve ETFs, Sharpe 2022-23 / 2024+: live TREND −0.17 / 1.31; EQUAL (all 41) 0.03 /
1.68; CNN I20 top half −0.20 / 1.38; CNN I60 top half −0.09 / 1.43; TREND + I20 veto 0.22 / 1.10; TREND + I60 veto
−0.63 / 1.12. No CNN variant is a credible improvement (I60's margins are tiny with zero IC). Side finding worth the
Jan 5 review: holding all 41 at the same sizing beat the live trend rule in both periods (58 months -- thin).

**ETF chart CNN, 5-day label, weekly rebalance (same script, HORIZON=5; Connor: "beat the median ETF over the next
week?").** No skill either: weekly rank IC −0.025 to +0.010 (|t| <= 1.1) for I20 and I60, both periods. Weekly books,
Sharpe 2022-23 / 2024+: TREND (live rule run weekly) −1.15 / 1.04 (weekly whipsaw in 2022-23, −12% a year); EQUAL
0.01 / 1.56; CNN I20 top half −0.21 / 0.97; CNN I60 top half −0.22 / 1.12; TREND + I20 veto −1.03 / 0.86; TREND + I60
veto −1.50 / 0.41. I60 "beats" weekly TREND in both periods only because weekly trend is so bad; it trails simply
holding all 41. **Rejected at both horizons.** Again EQUAL beats the trend rule -- for the Jan 5 review: test the ETF
sleeve as an equal-risk hold vs the 63-day trend switch over the full 2016-26 history before drawing anything from 58
months.

## First combined estimate (Nov 15, 2026, `research/combo_estimate.py`)

Merger arb rerun on the delisted panel: 2024-26 still unreadable -- the SEC filing set only covers companies that still
have tickers, so 2024-26 targets are missing (27 deals, 7% "completed"). Needs a rebuild from EDGAR's full form index
(PREM14A / DEFM14A / SC 14D9 by CIK, mapped to delisted tickers by name). Used on 2017-23 only below.

Weekly streams: FIPV = FIP-steady 12-1 top 30 + CNN v2 veto (veto active from 2022); CONTRACT = contract-win book
(2024+); CONDOR = 2pm SPY+QQQ condor, 2% of the account at risk a day; MERGER (2017-23); ETF_EQ = 41 sleeve ETFs at
equal risk; ETF_TREND = live rule.
| window | stream Sharpes | weekly correlations | equal-risk combined Sharpe | means halved |
|---|---|---|---|---|
| A 2024-02..2026-08 (106 wk) | FIPV 0.86, CONTRACT 1.34, CONDOR 3.10, ETF_EQ 1.98 | −0.10..+0.37 (CONTRACT-ETF_EQ highest) | 3.38 | 1.69 |
| B 2018..2023 (268 wk) | FIPV 0.60, CONDOR 1.01, MERGER 0.55, ETF_EQ 0.53 | −0.13..+0.21 | 1.33 | 0.66 |
- The edges really are close to independent (|correlation| mostly < 0.15) -- stacking works as the maths says.
- Window A is a short, unusually good stretch (condor Sharpe 3.1; backtest condor RoR ~4.7%/trade vs ~2.5% live paper)
  -- treat 3.4 as fantasy. Window B covers a fuller mix of markets (2018 vol shock, 2020 crash, 2022 bear): **combined
  backtest Sharpe 1.33, 0.66 after halving every edge.**
- What half-Kelly sizing would allow (log growth 0.75 x S^2/2): S 1.33 -> ~94%/yr (~0.26%/day) at ~66% volatility;
  S 0.66 -> ~18%/yr at ~33% volatility. Reg T margin (2x) and weekly data hiding the condor's gap-day tails cap this
  further. Honest planning range for the true combined Sharpe: ~0.7-1.3, i.e. ~20-90%/yr if levered to half-Kelly
  AFTER live verification, with deep drawdowns.

## Drawdown protection on the new books (Nov 15, 2026, `research/drawdown_overlays.py`, `cnn_veto.py EXIT_WEEKLY=1`)

Connor: can the CNN protect gains / cut the big drawdowns? Tested on FIP-steady 12-1 + CNN v2 veto:
- **CNN weekly exit** (sell a holding as soon as the collapse head flags it, cash until the next rebalance), 2022+:
  Sharpe 0.71 / 1.20 and max DD −27% / −39% at a 10% flag, vs the plain veto 0.74 / 1.14 -- no material change. The
  veto at purchase already does the job; collapses mostly come from names that looked fine a week earlier.
- **Volatility targeting** (8- or 13-week, 0.5-2x, average ~1.2-1.3x): FIPV 2017-23 Sharpe 0.65 -> 0.55-0.57 and DD
  −42% -> −49 to −52% (worse); 2024-26 1.16 -> 1.20-1.30. On the equal-risk combination: 1.28 -> 1.20-1.26 (2018-23),
  3.44 -> 3.08-3.19 (2024-26). Not consistent -- unlike the Oct 17 stack, these books' volatility does not cluster
  enough before their losses.
- **Diversification is the protection that works:** the equal-risk combination's max drawdown is −22% in 2018-23
  (FIPV alone −42%) with Sharpe 1.28 vs 0.65; worst 13 weeks −20% vs −36%. Same story as Oct 17: drawdowns are not
  predictable from these signals; combining independent edges is what cuts them.

## Merger arbitrage on a complete deal list (Nov 15, 2026, `research/fetch_merger_index.py` + `merger_arb.py`)

EDGAR full-index 2016-2026: 8,252 merger-form filings (PREM14A, DEFM14A, SC 14D9, SC TO-T/C) from 3,681 companies;
2,093 mapped to tickers -- 1,286 of them delisted, matched by name to the EODHD list and accepted only if the ticker
was trading in the weeks BEFORE the filing (no look at the outcome). 2024-26 now has ~180 mapped targets a year, and
80% of the cash-deal-signature deals show the stock stopping trading (completion), vs 7% before.
Cash-deal signature book (rose >= 15% in 8 weeks, then < 2%/week moves), net of spreads:
2017-23 +6.4%/yr, Sharpe 0.38, beta 0.40; **2024-26 −2.2%/yr, Sharpe −0.17** (13 deals open on average). Per deal: median
+1.0-1.2% over ~8-9 weeks, mean ~0 -- the breaks (4.5-4.8% of deals lose >20%) eat the spread. The earlier +10.6%
(2017-23) came from a thin, survivor-skewed event set. Entering at the proxy filing is weeks after the announcement,
when the spread has already compressed. **Rejected as built**; an announcement-day entry (8-K 1.01 / DEFA14A on the
target) is the only variant left worth a look.
Combination without merger arb (FIPV, CONDOR, ETF_EQ), 2018-23: combined Sharpe 1.27 (0.63 with means halved).

## CORRECTION + earnings drift / insider buying in the combination (Nov 15, 2026)

**Correction to "First combined estimate" and "Drawdown protection on the new books":** the stock books (FIPV, MERGER)
are indexed by formation week but CONDOR / ETF_EQ / CONTRACT by the calendar week the return is earned. Combined
without shifting, they were one week out of line, which hid their correlation. Aligned (`combo_estimate.py` now shifts
formation-indexed books by a week):
- FIPV vs ETF_EQ correlation is +0.41 (2018-23) / +0.51 (2024-26), not −0.1; FIPV vs CONTRACT +0.34. Only the CONDOR
  is close to independent of everything (−0.08 to +0.21).
- Equal-risk FIPV + CONDOR + ETF_EQ, 2018-23: Sharpe **1.14** (0.57 with means halved), not 1.27-1.33. FIPV + CONDOR
  alone: 1.25 -- the ETF hold adds little once aligned. 2024-26 (with CONTRACT): 2.92 (1.46 halved).
- Drawdown overlay rerun: the combination's 2017/18-23 max drawdown is −34% (Sharpe 0.93), not −22%; FIPV alone −42%
  (0.65). Diversification still helps, by less than first reported; vol targeting still no consistent help.

**PEAD and INSIDER** (pre-registered books from `research/extra_books.py`, rebuilt on the delisted-inclusive panel):
Sharpe 0.76 / 0.48 (2018-23), 0.65 / 0.72 (2024-26), but correlated with FIPV at 0.65-0.85 and with each other at
0.69-0.80 -- the same long-stock bet. Adding them LOWERS the combined Sharpe (2018-23 1.14 -> 0.97; 2024-26 2.92 ->
2.18). Not independent edges. The stock books are largely one bet; genuinely new edges must come from outside
long-equity exposure (option premium, market-hedged books once margin is available, other asset classes).

## Option-premium variants, classic TA, three-sector tilt (Nov 15, 2026, `research/quick_trio.py`)

**Condor / spread variants** (SPY+QQQ, quotes, stop at 2x credit; return on risk per trade; vs the 2pm k=1 condor):
- Same-day premium sold at other times is only partly correlated with the 2pm trade: noon put spread (k=1) corr 0.28-0.29,
  Sharpe 1.06 / 1.00 (2018-23 / 2024-26); 3pm condor (k=1) corr 0.45-0.49, Sharpe 2.83 / 2.86; 3pm call spreads corr
  ~0.3, Sharpe 2.0 / 2.7. 10am entries lose in 2018-23.
- Equal-risk trio (2pm condor + 3pm condor + noon put spread): daily Sharpe 1.25 -> **2.30** (2018-23), 3.25 -> 3.33
  (2024-26). On the 2pm condor's worst 5% of days the 3pm condor loses −37% of risk and the noon put −14% on average
  (2pm −88%) -- real diversification -- but the trio's worst single day is still ~−100% of daily risk (all three can
  max out on the same crash day), so daily risk must be sized for a total loss.
- Caveat: the live 3pm paper account (k=0.5) is at −2.7% per trade over 13 days against a large positive backtest
  (1.6 SE below); the 2pm matches its backtest (+2.5%/trade live vs +2.55% 2018-23). Candidate for Jan 5: an
  option-premium sleeve of 2-3 entry times, paper first.

**Classic technical analysis** (SPY, QQQ, IWM; long or cash): buy-and-hold has the best CAGR almost everywhere. The
200-day moving-average filter matches or slightly beats buy-and-hold's Sharpe (SPY 0.84 vs 0.78; 1.31 vs 1.25) with
much smaller drawdowns (SPY −20% vs −34%) at lower return -- a risk reducer, not alpha. Golden cross, MACD and Bollinger
dips trail. RSI(2) dip-buying works only in 2024-26 (Sharpe 1.1-1.2, but 0.2-0.4 in 2016-23). Nothing new beyond what
the CNN and trend tests found.

**XLK + XLY + XLV tilt:** equal-weight basket Sharpe 0.94 vs SPY 0.86 (2016-23) but 1.27 vs 1.60 (2024-26); CAGR
+15.3% vs +13.2%, then +16.4% vs +19.6%. All of the long-run edge is technology (XLK +22-26%/yr); health care and
consumer discretionary trailed SPY in both periods (XLV +2% in 2023-24). The "three sectors win" chart is hindsight on
tech's decade (it fell ~80% in 2000-02). **No edge.**

**Shadow #11 (no orders), `automation/shadow_premium.py` + `.github/workflows/shadow_premium.yml` (Nov 15):** the
option-premium trio -- noon put spread, 2pm condor, 3pm condor on SPY + QQQ, one implied move out, held to the close,
natural and mid pricing from live quotes; per-slot books at 2% risk a day and a TRIO book with the same 2% split across
the three. Runs at 12:05 / 14:05 / 15:05 ET (crons cover EST and EDT) and settles the next morning. Judged on Jan 5
alongside the 2pm and 3pm paper accounts.

## Other independent edges (Nov 15, 2026) — research/indep_edges.py
Question: is there anything besides the condor that is close to uncorrelated with the FIP stock book? Three candidates, weekly, Friday-labelled (checked against SPY at lags −1/0/+1: no lead or lag).

**1. Treasury auction cycle (Lou, Yan & Zhang 2013).** 705 coupon auctions of 5y+ notes and bonds, 2015–26 (Treasury Fiscal Data API). The direction is right — bonds slip before auctions and recover after — but the effect is not significant:

| | pre-5d excess vs SHY | t | post-5d | t |
|---|---|---|---|---|
| IEF 2016–23 | −4.6 bp | −1.4 | +2.7 bp | 0.8 |
| IEF 2024–26 | −8.1 bp | −1.9 | +5.0 bp | 1.1 |
| TLT 2016–23 | −7.0 bp | −0.8 | +5.0 bp | 0.6 |
| TLT 2024–26 | −20.6 bp | −1.9 | +5.8 bp | 0.5 |

Rules, excess over SHY: TLT only in the 5 days after auctions, Sharpe −0.14 / +0.14. TLT except in the 5 days before, +0.24 / +0.72 (+1.8% / +4.5% a year). Added to FIPV+CONDOR it lowers the Sharpe in every window. **Rejected** as an edge. At most it's a timing rule for when to hold long bonds.

**2. Crypto trend (the live crypto sleeve)** and **3. non-stock trend** (the ETF sleeve's rule on bond, gold, commodity and currency ETFs only):

| Window | FIPV | CONDOR | CRYPTO | NONSTOCK_TREND | corr with FIPV (crypto / non-stock) | corr with CONDOR (crypto / non-stock) |
|---|---|---|---|---|---|---|
| 2018–23 | 0.61 | 1.09 | 0.33 | 0.66 | 0.05 / 0.14 | −0.06 / 0.00 |
| 2021-07..2023 | 0.27 | 1.76 | 0.53 | 0.34 | 0.09 / 0.05 | −0.10 / −0.21 |
| 2024–26 | 1.15 | 3.10 | 0.60 | 1.36 | −0.01 / 0.10 | 0.15 / 0.13 |

Equal-risk combination Sharpe:

| Combination | 2018–23 | 2021-07..2023 | 2024–26 |
|---|---|---|---|
| FIPV+CONDOR | 1.25 | 1.47 | 2.80 |
| + non-stock trend | 1.37 | 1.53 | 2.74 |
| + crypto | 1.33 | 1.70 | 2.57 |
| + both + auction | 1.20 | 1.20 | 2.30 |

**Read:**
- Both trend streams are genuinely near-uncorrelated with the stock book and the condor.
- They add about +0.1 Sharpe in the weak-stock years (2018–23, 2022). They subtract slightly when the condor is very strong (2024–26) at equal risk.
- The right weight is smaller than equal: about their Sharpe relative to the others.
- **Neither is new.** Both are already sleeves in the live stack. So this confirms the existing sleeves earn their place as diversifiers. It doesn't find a new edge.
- **Still the only strong independent edge: the condor.**

**For Jan 5:** in the equal-risk sizing, weight streams by Sharpe (not equally) and keep the non-stock trend and crypto sleeves at about half the weight of FIPV and the condor.

## Jan 5 prep: split audit and overfitting checks (Nov 15, 2026)

**Missed splits (`research/split_audit.py`).**
- Method: scan 23M daily bars for an overnight gap within 4% of a split ratio, where dollar volume holds (0.5–2x over the next 10 sessions) and the new level holds.
- Hits: 507 such gaps; 86 of them fall in the $5 / $2M universe.
- About half are real data errors:
  - spin-offs the vendor never adjusted (AA/Arconic, DLPH/Aptiv, MTW, TRN/Arcosa, SNX/Concentrix, ZWS, ENOV/ESAB, BEP);
  - true splits (SLGN 2:1);
  - ADR ratio changes (IX, AZN);
  - ticker-change duplicates (ADMP=DMK, LRMR=ZFGN, DFTX=MNMD, RPHM=OKUR).
- The rest are real crashes, mostly biotech trial failures (SVRA, QURE, FULC, STMP) and March 2020.
- Volume cannot tell these apart, so "fixing" all of them would delete real losses. Instead, `backtest.load_panel` rescales them only under `SPLIT_FIX=1`, as a sensitivity bracket.
- **Result: immaterial.** FIP 12-1 + CNN v2 veto, Sharpe as-is vs fixed:

| Veto | 2022–23 | 2024–26 |
|---|---|---|
| none | 0.63 vs 0.63 | 1.13 vs 1.13 |
| 10% | 0.74 vs 0.74 | 1.14 vs 1.13 |
| 20% | 0.85 vs 0.85 | 1.15 vs 1.17 |

The default stays as-is, the conservative choice.

**Overfitting (`research/overfit_checks.py`; output `results/overfit_checks.csv`).**

*Probability of backtest overfitting (PBO)* across all 352 saved option-premium variants. This measures how often the in-sample best variant lands below median out of sample:

| Window | PBO | Winner's Sharpe in sample | Winner's Sharpe out of sample |
|---|---|---|---|
| 2018–26 | 0.04 | 3.3 | 2.1 |
| 2018–23 | 0.10 | 3.5 | 1.9 |
| 2024–26 | 0.34 | 4.8 | 2.2 |

- Selection within the option family generalises.
- Expect about a 1/3 haircut from the backtested best to reality.

*Deflated Sharpe (DSR)* is the probability the true Sharpe is above 0 after N tries; ≥0.95 is the usual bar.

| Book | N | 2018–26 | 2024–26 |
|---|---|---|---|
| 3pm condor | 360 | 0.91 | 0.91 |
| 3pm condor | 7,560 (every grid cell; highly correlated, so too harsh) | 0.51 | 0.70 |
| trio | 360 | 0.78 | 0.97 |
| 2pm condor | 360 | 0.32 | 0.94 (strong only since 2024) |
| noon put | any | ≤0.09 (on its own it's luck-level; it belongs only as a diversifier) | |

For the stock book (FIPV) the result depends on how widely the tried variants' Sharpes spread:
- **Narrow grid spread (0.15/yr):** DSR 0.62–0.92.
- **Realistic spread (0.4/yr, since the variants tried ranged from Sharpe 0 to 1.2):** 2018–23 0.05–0.24; 2024–26 0.41–0.67; 2018–26 0.07–0.36.

**On its own, the stock book does not clear the luck bar.** Its edge is plausible but unproven.

FIPV + CONDOR at equal risk, realistic spread:

| N | 2018–23 | 2018–26 | 2024–26 |
|---|---|---|---|
| 50 | 0.76 | 0.98 | ≥0.98 |
| 200 | 0.61 | 0.95 | ≥0.98 |
| 1,000 | 0.44 | 0.86 | ≥0.98 |

**Read:** the condor family is the part least likely to be luck. Size it first once live fills confirm it. The stock book should earn its weight from live results.

**Jan 5:** rerun `split_audit.py` and `overfit_checks.py` with the fresh panel, append the shadow #10/#11 live weeks, and read this table first.

## Condor skip-day models: neural net vs simple rule (Nov 15, 2026, `research/condor_skip_nn.py`)

Connor: point the CNN-style approach at the condor.
- **Setup:** noon put spread, 2pm condor and 3pm condor (k = 1, held to close), real-quote outcomes on SPY and QQQ, about 3,000 trades per slot from 2018–26.
- **Inputs:** only what's known at entry: the 5-minute path up to entry, the gap, prior ranges, VIX and VIX9D prior closes, and the weekday.
- **Method:** walk-forward by year, 2020–26 tested. Skip the riskiest 10% / 20% of days, with the cut-off taken from earlier predictions only.
- **Pre-registered pass bar:** raise the Sharpe in 2020–23 AND 2024–26, for the 2pm AND 3pm condors, AND beat the heuristic.

| Sharpe (2% risk/day) | 2pm 2020–23 | 2pm 2024–26 | 3pm 2020–23 | 3pm 2024–26 |
|---|---|---|---|---|
| no skip | 1.00 | 3.15 | 2.56 | 2.97 |
| **H: skip top 10% range-so-far** | **1.11** | **3.83** | **2.96** | **4.21** |
| H: skip top 20% | 1.33 | 3.32 | 3.12 | 4.25 |
| GBM skip 10% | 1.09 | 3.27 | 2.40 | 3.19 |
| NN (1D CNN) skip 10% | 0.85 | 2.98 | 2.29 | 3.18 |

- **The neural net and the GBM fail.** Their year-by-year rank correlation with outcomes is unstable (−0.06 to +0.24), and they lower the Sharpe in at least one required cell. About 3,000 days is too little for them to learn more than the obvious.
- **The simple pre-registered rule passes every cell.** Skip when today's high–low range so far is in the top 10% relative to the 20-day mean daily range. The cut-off is about **1.4x by 2pm, 1.5x by 3pm**.
  - The 3pm Sharpe improves in **7 of 7 years**, the 2pm in 6 of 7, on both SPY and QQQ.
  - Skipped trades average −0.1% to −9% return on risk vs +5–8% for kept trades. The skip removes about 1/3 of all max-loss trades in 2024–26 (27 of 75 at 2pm, 21 of 52 at 3pm) and keeps 100–118% of the P&L.
  - Return by range-so-far decile is flat until the top decile (2pm −1.6%, 3pm −6.2% vs about +6% elsewhere). The max-loss rate there is 13–15% vs about 4–5%.
- **Mechanism:** intraday volatility clustering. Wide-range days keep moving into the close by more than the 2–3pm straddle prices. This doesn't contradict the Oct 23 pre-open finding: there, the danger was priced in at 10:00; here, the move has already happened by 2–3pm.
- **Caveats:**
  - It's one rule among 6 model × skip combinations, so mild multiple testing.
  - It doesn't help the noon put.
  - It needs live confirmation.
- **Added Nov 15 (approved):** shadow #11 logs range-so-far / 20-day range at entry and keeps skip-books (2pm_skip, 3pm_skip, trio_skip; cut-offs 1.4x / 1.5x) alongside the unchanged books.

## Novel edges batch (Nov 15, 2026) — "test everything"

Eight unorthodox ideas, each with its pass bar written into the script before the data were looked at. Periods: dev 2018–23,
holdout 2024–26. **Trial count for the Jan 5 deflated-Sharpe check: about 8 ideas, 2–4 variants each (~25 trials).**

| # | Idea | Script | Verdict |
|---|---|---|---|
| 3 | Lazy prices: 10-K text barely changed year over year (Cohen–Malloy–Nguyen) | `fetch_10k_sim.py`, `novel_eval.py` | **PASS.** Q5−Q1 95bp/mo (t 3.6) and 129bp (t 2.8). Vetoing the bottom quintile ("changers") lifts the 12-1 book Sharpe 0.35→0.37 and 0.31→0.36. Independent: corr with size 0.02, with FIPV −0.09; holds in small/mid/large. Most of it is the short side: Q1 −62bp/−90bp vs universe (t −3.8/−3.2). Risk-factor-section version fails (t 2.0/1.6). |
| 5 | Overnight vs intraday 12-1 momentum | `novel_stock_signals.py` | **PASS, but a refinement of 12-1, not a new edge.** Intraday-only 12-1 top decile Sharpe 0.61/0.49 vs plain 12-1 0.46/0.31; overnight-only 12-1 is negative. Candidate replacement ranking for the stock book on Jan 5. |
| 2 | Fed days and Kalshi odds for the condor | `fetch_kalshi_fed.py`, `novel_eval.py` | **Reported only (no pass bar possible at n≈55).** 2022-03+: Fed-day condors average −9%/trade vs +6–7% other days, max-loss 25–30%, t≈−1.9. Kalshi odds add nothing. Out-of-sample check on 2018–Feb 2022 with the public FOMC calendar: same sign but weak (2pm −1.0% vs +2.5%, 3pm +0.3% vs +3.1%, t≈−0.5). So mostly a 2022–23 hiking-cycle effect; a skip costs ~8 days a year. |
| 7 | Supply chain: customers' last-month return predicts suppliers (Cohen–Frazzini) | `fetch_customers.py`, `novel_eval.py` | **Fail.** Q5−Q1 supplier spread +38bp/month (t 0.6) in 2018–23, +7bp (t 0.1) in 2024–26. Coverage was partial: 2 of 4 extraction shards hit the 340-min limit, leaving 2,559 links (441 suppliers, 264 customers), and the regex links are noisy (e.g. NDAQ, MAR picked up from non-customer sentences). The point estimate is near zero, so more extraction work is not worth it. |
| 4 | Same-calendar-month seasonality (Heston–Sadka) | `novel_stock_signals.py` | Fail: spread t −0.5 / +1.3. |
| 6 | SPY/QQQ intraday momentum (Gao et al.) | `intraday_momentum.py` | Fail: worked 2017–23 (slope t 2.3/3.9), gone in 2024–26; net Sharpe −1.1 to −2.2 after 3bp. |
| 8 | Wikipedia attention spikes | `fetch_wiki.py`, `novel_eval.py` | Fail: t 2.0 then 0.2; the veto hurts the 12-1 book in 2024–26 (0.31→0.19). |
| 1 | Dealer gamma (GEX) as a condor filter | `dealer_gamma.py` | Blocked: needs ThetaData open interest (subscription lapsed). Lesson: archive broadly before any paid data source lapses. |
| — | Treasury auction cycle | `indep_edges.py` | Fail (see "Other independent edges"). |

**What to carry forward (all need Connor's approval; nothing live changed):**
- Lazy-prices veto as a shadow on the stock book — the only genuinely new, independent stock signal found in this whole research cycle.
- Intraday-12-1 ranking as a Jan 5 candidate alongside "plain 12-1 + CNN veto".
- Fed-day skip in the shadow #11 skip books: cheap, sign-consistent, but the evidence is weak outside 2022–23.

**Approved Nov 15 (Connor: yes to 1 and 2):**
- **Shadow #12** `automation/shadow_lazy_veto.py` (in the Shadow Portfolios workflow, after #10): shadow #10's exact book
  plus the lazy-prices veto (bottom 20% of the universe's 10-K similarity, 10-K accepted in the past 365 days). Rebalance
  weeks aligned with #10, so the #12 − #10 gap is the veto's effect. 10-K similarities: `data/lazy_prices_sims.csv`
  (seeded from research data through Oct 9, then updated each run from EDGAR's daily form index).
- **Shadow #11 Fed-day books** `{2pm,3pm,trio}_skipfed_*`: the range-skip books plus no condor on FOMC decision days
  (`FED_DAYS` in shadow_premium.py, federalreserve.gov calendar through Dec 2027 — extend before then). The range-only
  skip books are unchanged, so both versions are measured side by side.

## "So bad they're good" — losers and over-hot winners (Nov 15, 2026, `research/loser_rebound.py`)

Connor's observation: low-scored names often did great, and top-scored names often looked priced out. Pre-registered
monthly tests ($5 / $2M universe, delisted included). Results: `results/loser_rebound.csv`.

| 12-1 decile, next month | Mean | Median | P(≥ +20%) | P(≤ −20%) |
|---|---|---|---|---|
| Bottom (worst), 2018-23 / 2024-26 | −0.6% / −2.8% | −2.2% / −2.8% | 13% / 12% | 16% / 19% |
| Middle (5th) | +0.6% / +0.9% | +0.6% / +0.5% | 4% / 3% | 3% / 2% |
| Top (best) | +0.8% / +0.7% | −0.3% / −0.6% | 11% / 13% | 9% / 12% |

- **The observation is real, but it is volatility, not edge.** The worst-scored names are 3x as likely as a typical stock to
  jump 20%+ in a month, and even more likely to drop 20%. On average they lose. Drop the best 5% of their outcomes and
  the mean falls from −1.3% to −5.0% a month. Picking the jumpers in advance does not work: before the run, big winners
  and big losers look alike ("Before the run", Oct).
- **Long-term reversal (3-year losers): FAIL.** Excess return vs universe −16bp (t −0.2) and −305bp (t −4.9).
- **1-month losers: FAIL** (−31bp t −0.6; −247bp t −5.5), consistent with the dead large-cap reversal.
- **Over-hot winners:** within the top decile, last month's biggest spikers do not lag the rest (t −0.4 / +0.9). The top
  decile's median is negative and its tails are fat both ways. In 2024-26 the top decile also earned less than deciles
  6–9; in 2018-23 it earned the most. Not consistent. The FIP "steady gains" filter already targets this.
- **Loser rebound after a market crash (Daniel–Moskowitz):** +210bp/month over the universe in the 4 stress months
  (index ≥ 15% below its 12-month high), −200bp otherwise (t −4.0). Too few months to trade. It is mainly a risk for the
  momentum book: momentum crashes when beaten-down losers snap back.

## Momentum crash protection on 100 years of French data (Nov 16, 2026)

`research/crash_guard_french.py`, pre-registered. Data: Ken French 10 momentum portfolios and FF factors, 1926-07..2026-09 (Connor attached the zips; the library blocks cloud downloads). Trigger = 24-month market return < 0 AND 126-day market vol in its top third (known at t−1): 119 of 1,200 months, only 4 since 2017.

PASS needed: long-only top decile, value- AND equal-weighted, Sharpe up AND max drawdown smaller in BOTH 1937–79 and 1980–2026.

| Long-only top decile | VW 1937–79 Sharpe / maxDD | VW 1980–2026 | EW 1937–79 | EW 1980–2026 | Verdict |
|---|---|---|---|---|---|
| Base | 0.90 / −60% | 0.80 / −51% | 0.94 / −64% | 0.81 / −59% | |
| R1 cash when triggered | 0.91 / −57% | 0.79 / −43% | 0.93 / −58% | 0.77 / −42% | **Fail** (Sharpe flat/down) |
| R2 half cash | 0.92 / −56% | 0.80 / −45% | 0.95 / −59% | 0.80 / −46% | **Fail** |
| R3 Daniel–Moskowitz dynamic | 1.09 / −44% | 0.95 / −22% | 1.10 / −44% | 0.79 / −46% | **Fail** (EW 1980+ Sharpe down) |

- The guards cut drawdowns but not risk-adjusted return for a long-only book. Momentum crashes come from the **short leg** (losers snapping back after a bear market): on the long-short reference the guards help a lot (VW 1980+ Sharpe 0.57 → 0.79 R1, → 1.29 R3). We can't short, so that benefit isn't ours. Consistent with the Nov 15 loser-rebound finding (test C).
- R3's value-weighted improvement is mostly de-risking (avg weight 0.4–0.6 since 1980; VW CAGR 16.2% → 12.6%, 2017–26 20.3% → 8.9%) and it needs up to 2× leverage. Our book is closer to equal-weight, where it fails. Same conclusion as the earlier vol-targeting rejection.
- No R3-capped-at-1× variant was run; that would be a post-hoc trial.
- **No change to any book.** Trial count +3.

## Contract-led pick-10 (Nov 24, 2026, `research/contract_pick10.py`)

Connor: "pick 10 based around contract wins, with the remaining [slots] filled in by the old pick 10." 10 slots × 10%, daily simulation. Contract slots = the live CONTRACT sleeve's event set (all contract wins + dev-adopted filters: drop low rel_value and US-federal-government counterparties; 1,207 events 2017 – Sep 2026), first open after the 8-K, held 10 sessions, 25 bps/side. Remaining slots = the old pick-10 research proxy (selection_lab `live_proxy`), formed Friday, bought Monday close, spread costs. Contract judgements end 2026-09-24.

| Book | Dev 2017–23 CAGR / Sharpe / maxDD | Holdout 2024–Sep 26 | Last 52 wk (to Sep 26) | May–Sep 2026 |
|---|---|---|---|---|
| **Combo** (contract + pick-10 fill) | 9.5% / 0.45 / −46% | 30.0% / 0.85 / −35% | +25% / 0.72 | −20% |
| Pick-10 proxy alone | −0.4% / 0.14 / −65% | 9.1% / 0.42 / −55% | +64% / 1.33 | −6% |
| Contract alone, 10 slots, rest cash | 14.3% / 0.69 / −27% | 29.6% / 0.99 / −27% | +15% / 0.57 | −24% |
| Contract sleeve as live (1/vol, 25% cap, fully invested) | 27.7% / 0.92 / −40% | 50.1% / 1.23 / −32% | +26% / 0.74 | −44% |
| IWM | 7.3% / 0.41 / −41% | 13.9% / 0.73 / −28% | +16% / 0.89 | +1% |

- Average contract names open: ~5 (dev), ~6 (holdout), ~8 (May–Sep 2026); the rest of the combo is pick-10 fill.
- The combo beats the pick-10 proxy in both periods but trails contract-alone on Sharpe and drawdown in both: the fill adds volatility, not return (holdout CAGR 30.0% vs 29.6%).
- "1–2 names carry the week" is present in every one of these books: in weeks up > 2%, the top two names alone made the whole gain in 12–42% of weeks; the other 8 names' median week is −1.3% to −1.9%. It is a property of concentrated small-cap books, not what separates the winners.
- May–Sep 2026 every stock book lost while IWM was flat, the contract sleeve most. The recent drought is not specific to the pick-10 scorer.
- Years (combo / pick-10 / contract-alone / IWM): 2022 −19 / −15 / −3 / −21; 2023 +33 / −13 / +62 / +17; 2024 −2 / −12 / +6 / +11; 2025 +76 / +21 / +69 / +13.
- Caveats: pick-10 is the research proxy, not the full live scorer; 2023–26 price data drops most delisted names (flatters holdout); 2026-10/11 not covered.

## Volatility trades on flagged movers, re-examined (Nov 24, 2026)

Connor: trade the predicted movers' volatility (condor or its inverse) instead of direction. Data: `options/straddles.parquet` (`research/options_straddles.py`): 1,045 model picks + 1,520 random controls with listed options, Jan 2024 – Oct 2026, nearest 5–40-day expiry ATM straddle at Friday VWAP, held to expiry (median 7 days). 54% of model picks have no listed options. New cuts chosen on Jan 2024 – Apr 2025, confirmed on May 2025 – Oct 2026 (≈8 extra trials).
- Long straddle (buy vol): model −5.3% per trade, control −6.4%; median −24%. Realized move ≈ 0.7× implied in every subset.
- Short straddle (sell vol), before costs: model +5.3%, control +6.4% — the generic volatility premium; the model adds nothing. Breakeven bid-ask cost ≈ 5–7% of premium; small-cap option spreads are typically wider. 8–9% of trades lose more than the whole premium; worst −708%.
- Best first-half cuts (no earnings inside the option's life; richest implied vol) shrank to control level in the second half (short +2.7% / +5.0% / +7.3% before costs).
- Earnings-inside straddles: long roughly breakeven (+0.7% / +2.3%), not an edge.
- **Rejected.** The tradeable form of selling volatility is the index condor (penny-wide SPY/QQQ spreads), already in paper testing.

## Live XSP condor (Nov 24, 2026, `automation/live_condor.py`) — Connor's decision
Connor chose to run the 2pm condor with real money ahead of the Jan 5 review: 1 contract, dry run Wed Nov 25, live from Mon Nov 30.
- XSP (European, cash-settled; Alpaca lists it, live account is options level 3, cash account) → no assignment, loss capped at width − credit.
- 14:00–14:30 ET entry, shorts 1 implied move out (ATM straddle mid; spot by put-call parity), $1 wings, held to settlement; skip when SPY's range so far ≥ 1.4× its 20-day mean range or natural credit < $0.05; limit from mid toward the live natural in $0.01 steps.
- Sizing: one contract ≈ 30% of the account at risk; growth-optimal stake on 2018–23 backtest ≈ 37% (2 contracts would exceed it). $1 wings are untested in the backtest (the candidate used SPY $5 wings).
- `live_stack.py` keeps $100/contract in cash while CONDOR_LIVE is yes/probe/dry and ignores option positions.
- Floor rule (Connor, Nov 24): no condor while account equity < $180 (CONDOR_FLOOR); phone alert, resume automatically above it. Connor will add regular deposits if the trial shows promise.
- Sizing (Nov 25): CONDOR_STAKE_PCT (30) of equity / that day's max loss per contract, min 1, max CONDOR_MAX (5, a ceiling until the live record is long; binds above ~$1,270); skip if max loss per contract is outside 40–98% of the width (bad quotes). Stock bot reserves the same % in cash.
- 3pm slot (Nov 30, Connor): CONDOR_SLOTS="14,15" splits CONDOR_STAKE_PCT across 2pm (k=1, range cut 1.4) and 3pm (k=0.5 as the 3pm paper account, range cut 1.5 = top ~10% by 3pm); 2pm always trades >= 1 contract, 3pm skips while its share can't cover a contract (account < ~$500). 2022-26 backtest at 30% total: 2pm only +5.7%/wk vs 2pm+3pm +7.2%/wk, days <= -10% 10.5% -> 8.0% (absolute levels optimistic; noon added at a fixed 30% lowered growth).
- Switch: repo variable CONDOR_LIVE (`dry` → `yes`), CONDOR_CONTRACTS = 1. Public ledger `data/live_condor_ledger.jsonl` holds ratios only.

## Own same-day option data via Alpaca (Nov 24, 2026, `automation/chain_logger.py`)
Connor chose to collect data instead of a ThetaData month. Every 15 min 10:00–15:45 ET, SPY/QQQ/XSP same-day chains → derived values only in `data/chain_log/YYYY-MM-DD.csv.gz`: spot (XSP via put-call parity), ATM straddle mid/natural, and for k ∈ {0.5, 0.75, 1, 1.25, 1.5} × wings {$1, $2, $5}: condor / put spread / call spread credits at natural and mid, strikes, leg bid-ask as a share of the condor credit. Settlement computed later from closes. Started by the dispatcher's 09:15 CT live-stack trigger (one long job).
- **Found:** shadow #11 recorded nothing Nov 15–24 — its GitHub crons fired 4–8 h late (after the close). The logger now runs it at 12:05 / 14:05 / 15:05 ET.
- Feed: only Alpaca's free *indicative* option feed is available (no OPRA): good for credit levels, approximate for exact spreads; live fills measure real costs.
- Enables (pre-register before looking, ~2–3 months of data): thin-credit skip, $1 vs $2/$5 wings, k grid, entry time, XSP vs SPY pricing.
- Fed-day skip (Connor, Nov 28): the live condor skips FOMC decision days and FOMC-minutes days (both 2:00 pm ET releases, at entry). ~15 days/yr. Insurance rule, not a tested edge (decision-day evidence weak; minutes untested). Calendar in `automation/fed_calendar.py` (revised Nov 12, 2026 schedule: no Oct 2027 decision; Dec 2027 → Nov 17); shadow #11 skipfed books now use it too.
- Open interest (Nov 28): chain logger saves each same-day contract's open interest daily (`oi_*.csv.gz`) for a dealer-gamma skip test.
- First chain data (Nov 25, 2pm, k=1, $1 wings): SPY natural/mid credit 0.30/0.34, XSP 0.23/0.30; XSP leg spreads ~2× SPY's share of the credit on the indicative feed. Live fills will show the real gap.

## Jan 5, 2027 review — addendum (written Nov 28, 2026)
Also review at Jan 5 (beyond the original review list):
1. **Live XSP condor** (`data/live_condor_ledger.jsonl`, ratios only; first live day Nov 30): trades, skips by reason (range, Fed, thin credit, floor), return on risk vs the backtest (~79% wins, ~+2.3%/trade), fill credit vs the logged natural/mid. Too few trades for a verdict; flag fill-cost problems (XSP spreads looked ~2× SPY's on the indicative feed).
2. **Shadow #11** only has data from Nov 25 (its crons fired after the close Nov 15–24; now run by the chain logger).
3. **Chain logger** (`data/chain_log/`): health check (23 snapshots/day, 3 underlyings, OI file daily). No rule changes from it before ~Feb–Mar; pre-register thin-credit, wing-width, dealer-gamma and entry-time tests before looking.
4. **Pending decisions:** Contract-10 stock book (proposed Nov 24, awaiting Connor's OK); live stack daily churn (band fix proposed Nov 20).
5. `automation/fed_calendar.py` dates run to Dec 2027 (revised Nov 12, 2026 schedule).

## Contract-10 goes live + news logging (Nov 28, 2026)
- Connor: "do what's best" → **Contract-10 replaces the four-sleeve stock book from Tue Dec 1** (`automation/live_stack.py`, STACK_BOOK overrides): contract value ≥ 5% of market cap (judge's `dollar_value_usd` / `mcap`), mcap ≥ $100M, held 5 sessions, 1/vol60 weights capped 25% each, ≤ 10 names, rest SGOV (after the condor's cash reserve), no leverage/hedge, existing names re-traded only when > 25% off target. Mon Nov 30's run sends a preview to the phone. On Nov 28 only 1 name qualified (3 excluded as < 5% of mcap, 4 past 5 sessions) → expect long stretches mostly in SGOV. Difference from research: the live judge does not output counterparty type, so the dev "US-federal-government counterparty" filter is not applied.
- Unscheduled news (Connor: wars, layoffs, CEO news, not only the Fed): the chain logger counts Alpaca/Benzinga headlines every 15 min by theme (geopolitics, trade, Fed/rates, layoffs, CEO/company shocks, crisis words; mega-cap tagged) → `news_*.csv.gz`, counts only. Test a pre-registered news-shock skip with the condor data (~Feb–Mar). News already out by 2pm is largely captured by the range rule; news after entry is not knowable at entry.

## Condor optimization — protocol and pre-registered tests (written Nov 28, 2026, BEFORE any live chain data is analysed)
Connor: "optimize all components, backed with data, but not overfit to the point of breaking things."

**Protocol (applies to every change to a live component):**
1. Written down before looking: the rule, the metric, the pass bar, the data window.
2. A reason it should work (a mechanism, not only a fit). Prefer structural edges (premium, dealer hedging) over patterns.
3. Few knobs: one parameter at a time, values from a short pre-set list. The pass must also hold at the neighbouring values (no knife-edge optimum).
4. Two independent windows must both pass (backtest halves, or backtest + live chain data). Beat the random-skip control for any skip rule.
5. Count trials; the bar rises with the count (≈ 70 trials on the stock side so far; condor-side trials listed below).
6. Shadow or paper first when the change alters risk; live changes one at a time, with a date, so effects are attributable.
7. Default is no change. A failed test is a result, recorded here.

**Pre-registered condor tests (run ~Feb–Mar 2027 on `data/chain_log` + backtest; settlement = 4pm close vs strikes):**
| # | Question | Rule / values | Pass bar |
|---|---|---|---|
| C1 | Thin-credit skip | skip when natural credit / width is in the bottom 10% or 20% of the trailing 60 days | Sharpe up in live chain data AND in backtest halves, beats random 10/20% skip |
| C2 | Wing width | $1 / $2 / $5, hold vs 2× credit stop | per-trade Sharpe; wider+stop must beat $1-hold in chain data AND in both backtest halves |
| C3 | Dealer gamma | skip when estimated net dealer gamma (OI × Black-Scholes gamma at the straddle IV) is in its most negative 10% | as C1 |
| C4 | News shock (pre-entry) | skip when crisis+geopolitics headline count 12:00–14:00 ET is in its top 10% (trailing 60 days) | as C1 |
| C5 | News shock (after entry) | close the condor at the next 15-min mark when crisis+geopolitics headlines in the prior 15 min ≥ the trailing-60-day 98th percentile | Sharpe up vs hold in chain data; closing cost at the logged natural |
| C6 | Second trade | add the 3pm condor ($1 wings) at half stake each | live/paper 3pm record within its backtest range at the Jan 5 review AND combined Sharpe up in chain data |
| C7 | Third slot: noon vs 1pm (added Dec 1) | condor at 12:00 and at 13:00 (k=1, $1 wings) alongside 2pm+3pm at an equal 1/3 split of the same total stake | correlation with the 2pm condor in chain data; pick the slot whose 3-way split raises weekly growth vs 2pm+3pm in chain data AND in the backtest grid (12:00 / 13:00 entries) |
Expected sample by March: ~60–80 trading days of chain data — enough to reject clearly bad rules, not to prove small gains; a C-test that "passes" on chain data alone goes to paper/shadow first. Condor-side trials so far: range skip (passed), CNN/GBM/NN skip, VIX level/term (failed), inverse-CNN (failed), Fed-day (weak; adopted as insurance), = 7; C1–C6 add 6 families.

## Trading the condor's skip days (Nov 30, 2026)
Connor: use the days the condor skips. (1) Reverse the condor (buy it / a straddle): on range-rule skip days the condor seller's mean is -0.2% / -1.6% (2pm, 2020-23 / 2024-26) and -2.7% / -8.4% (3pm; only the last t -2.3) — roughly break-even, so a buyer's gain is far smaller than the extra ~$0.10 bid-ask a buyer pays. Rejected without a new test. (2) Intraday momentum (`research/intraday_momentum_skip.py`, pre-registered): on skip days, does SPY continue in the day's direction from entry to the close? SPY 5-min bars 2018-26.
| Primary: sign vs prior close, skip days | 2018-21 | 2022-26 |
|---|---|---|
| 14:00 entry → close | +9.0 bp, hit 45%, t 0.9 (n 129) | **-6.9 bp**, hit 47%, t -1.2 (n 103) |
| 15:00 entry → close | +13.6 bp, t 2.1 (n 156) | +0.2 bp, t 0.0 (n 151) |
**Fail** — the sign flips at 14:00 and the 15:00 effect vanished in the daily-expiry era (plausibly 0DTE dealer hedging). Skip days do keep moving (mean absolute move to the close 42-64 bp vs ~29 bp on other days), confirming the skip rule, but the direction is unpredictable and option prices already charge for the bigger move. Skip days stay flat. Trials +2.

## Scaling (Nov 30, 2026)
Connor: at what size does the condor hit liquidity limits; can TWAP/VWAP-style execution stretch it? Same-day S&P options are the deepest options market, so capacity is far above a personal account; the binding constraint is fill quality per contract (cents per leg), not market depth. Path: XSP → SPY → SPX as size grows (SPX is 10× XSP, cash-settled, tighter relative spreads — but **Alpaca does not serve SPX options**, checked Nov 30; SPX would need another broker). Execution aids for later (≥ ~5–10 contracts per slot): time-sliced entries over the window, strike laddering, multiple slots (already). Contract-10 (small caps) is the component with real capacity limits.
- Chain logger now records quoted sizes on the four legs at the natural prices (`natural_depth` = smallest). First after-hours test on the indicative feed showed sizes of 1 on SPY/QQQ — check in market hours whether the free feed reports real sizes; if not, depth needs the OPRA feed.

## Calendar skip rules (Dec 1, 2026, `research/condor_calendar_skip.py`, pre-registered)
2020-26 condor return on risk (2pm + 3pm, after the range rule), 7 candidate skip days. Pass = mean on those days below the rest by t < -2 in both 2020-23 and 2024-26 (SPY) AND Sharpe up in both.
- **Last trading day of the month:** SPY mean -2.1% vs +4.5% (t -1.7) in 2020-23, -12.3% vs +8.2% (t -3.2, full-loss 18.8% vs 2.8%) in 2024-26; QQQ worse in both too; skipping raised the Sharpe in all 4 (2.02→2.26, 4.19→5.05, 2.51→2.65, 5.07→5.53). Near-pass (2020-23 t misses -2) with a known mechanism (month-end rebalancing / market-on-close imbalances). **Adopted live Dec 1** (Connor), ~12 days/yr, via `automation/fed_calendar.fed_event` (also used by shadow #11's skipfed books only for Fed days).
- Failed: monthly OPEX Fridays, quad witching, first trading day of the month, days around holidays (condor did as well or better), Mondays (weak only in 2024-26), Fridays (skipping hurts). Trials +7.
- **Stake monitor (Dec 1, Connor: find the stake's upper limit from live data and ride it):** `automation/condor_kelly_report.py`, weekly (Sat) to the phone + `data/condor_kelly.json`. Live growth-optimal stake by bootstrap (median, 20th–80th pct), blended with the backtest prior 37% at weight n/(n+60); CEILING = blend using the live 20th percentile; suggested stake = 0.75 × ceiling, moving at most +5 points per review. Plus fill quality vs natural/mid. Report only; the stake changes only when Connor edits CONDOR_STAKE_PCT. Simulated 30-day test: live Kelly 80% range 1–57% — a month of trades pins the ceiling only loosely; expect ~3–6 months before it is tight.

## Pick-10 paper: phase-2 partial sell removed (Dec 2, 2026)
Paper week of Nov 30: 3 names hit phase 2, none hit a floor, the basket still hovered around flat. Cause: the phase-2 partial sell sold ~2/3 of each winner at +1.8% / +2.2% / +4.0% at activation, leaving the winners at ~2.5% of the account each (AMPL later +10%) while the losers stayed ~9–10% each. Connor: remove it and let the paper account run. `automation/alpaca_monitor.py` PHASE2_PARTIAL_SELL now off by default (phase 2 trails the full position); env PHASE2_PARTIAL_SELL=1 restores it. Paper account only. Note: the full-ride vs partial-sell shadow ledger (`data/shadow_phase2_fullride.jsonl`) never recorded any events — the paper account itself is now the comparison (before/after Dec 2).

## Dec 2, 2026 -- condor loss controls after the first live losing day (research/condor_loss_controls.py)
Trigger: XSP fell ~0.2% in the last 10 minutes and closed ~0.8 below the 3pm condor's 741 short put (2pm condor fine).
Pre-registered, 9 trials. Pass = higher two-slot growth at 15%/slot in BOTH dev 2018-23 and holdout 2024-26.
- T1, 3pm at k=0.75 or 1.0 instead of 0.5: **FAIL.** Real quotes (SPY 15:00 condor, $2 wings, natural fills, after the
  range cut): mean RoR k0.5 +6.9% / +10.1% (dev / holdout), k0.75 +5.6% / +9.2%, k1.0 +4.2% / +6.8%. Wider strikes
  lose less often (win 70% -> 78%) but give up more credit than they save. The model agrees in the holdout.
- T2, buy back at 15:45 if the price is through or within d (0 / 0.25 / 0.5) of a short strike: **FAIL** in the model at
  every d and both exit costs. By 15:45 a threatened short is already expensive, and many of those days recover by the
  close. Real-quote analogue (stop at 2x credit on the 15-minute marks): a wash at 3pm. At 2pm k=1 it was slightly
  better in both periods (+3.4 vs +2.7, +7.5 vs +7.3). NOT pre-registered here, so it's only a candidate for the Feb-Mar tests.
- T3, skip the 3pm when its short strike is within $1 of the 2pm short on the same side: **FAIL** (holdout worse).
Model caveats: SPY 5-minute bars rescaled to XSP. The implied move comes from a VIX fit times the chain logger's 3-day
intraday straddle profile, scaled x1.55 so that losing-day shares match the real-quote series. After that scaling, the
day-by-day correlation with real RoR is 0.81-0.87, and the out-of-sample k checks match within 1 point. But the model's
$1-wing credits look too high, so treat its absolute returns as unreliable and T2/T3 as directional only. A clean T2 test
needs real 15:45 quotes; the chain logger now records them every day.
Decision: no change. Dec 2 was an ordinary losing day.

## Dec 3, 2026 -- short-strike rounding (research/condor_strike_rounding.py)
Found while setting this up: the real-quote backtest rounds each short strike to the NEAREST dollar, but live_condor.py
rounds OUTWARD (put down, call up), so live trades a range ~$1 wider than the one tested (model: 3pm 3.1 vs 2.1 wide,
2pm 6.4 vs 5.4).
Pre-registered: V1 nearest, V2 centred, V3 inward vs V0 outward (live); pass = better growth in both periods and no
slot's mean RoR lower. 3 trials.
- Model: **no variant passes.** Nearest and inward win the holdout but lose dev. Centred is identical to outward by
  construction: the outward range's middle is always within $0.50 of the price, so a $1 shift can't improve it.
- Real-quote proxy (outward ~= nearest at a larger k: about +0.5 implied moves at 3pm, +0.3 at 2pm): the tested nearest
  rule did better in BOTH periods at both slots (3pm k0.5 +6.9/+10.1 vs k0.75 +5.6/+9.2; 2pm k1 +2.7/+7.3 vs k1.5 +1.4/+3.9).
- Decision: Connor's call -- keep outward, or align live with the tested rule (nearest). The stake/Kelly figures come
  from the nearest-rounding backtest.

## Dec 4, 2026 -- what hit Dec 2, mega-cap event days, and the news feed
- **Dec 2 last 10 minutes** (1-minute bars, 2:50 CT -> close): semis SMH -1.05%, NVDA -0.95%, AVGO -0.67%, XLK -0.64%,
  MSFT -0.54%, SPY -0.17%. Equal-weight RSP was -0.04%, and XLF/XLE/XLV were up. Volume in the last 5 minutes ran 8-20x
  the minutes before. So: concentrated chip / mega-cap selling into the close (ahead of the Nvidia CEO's Senate testimony
  the next day), with no headline in the feed.
- **Mega-cap event-day skip (research/condor_megacap_events.py, pre-registered, 4 trials): FAIL.** Flags: one of 8
  mega-caps reports after the close that day ("pre"), or reacts that day. Real-quote SPY condors after the range cuts:
  on pre-report days the closing move is a bit bigger (25.5% vs 20.8% of days move >= 0.19% in the last 10 minutes),
  but the condors EARNED MORE (3pm mean RoR +12.7% / +25.3% vs +6.4% / +8.4%, dev / holdout), because event days pay
  bigger credits. Skipping never helped in both periods.
- **News feed:** the chain logger captures every headline that exists (Dec 2 live total 329 = after-the-fact total
  329). But Alpaca's feed is now a single aggregator (fiscal.ai) publishing in half-hourly batches -- nothing in the
  final 25 minutes on Dec 1-3. It can't flag an intraday shock in time, so news counts are not a usable skip input;
  price-based signals (the range rule, implied-move jumps in the chain log) are.

## Dec 4, 2026 -- dynamic width: widen on "risky-looking" days (research/condor_dynamic_width.py)
Pre-registered, 8 trials, real quotes ($2 wings, natural fills, range cuts applied). On days in the top third of a signal
(threshold from dev), widen 2pm k1 -> 1.5 and 3pm k0.5 -> 0.75. Signals: one-way trend since the open; move in the last
hour; range so far (below the skip cut); VIX vs its 20-day mean.
- **No signal passes.** Widening always trims days that lose 10%+ of the account a little (e.g. 3pm 7.4% -> 6.5% of days
  in the holdout), but costs growth in at least one period every time. 3pm "trend" and "range" widen helped the holdout
  but hurt dev.
- The flagged days do lose a bit more often (3pm on choppy days: 35% vs 27%), but they still average a positive return,
  because the credit is bigger on those days.
- Takeaway: to have fewer bad days, a smaller stake does it more cleanly than day-to-day widening.

## Dec 4, 2026 -- backtest net of fees (research/condor_net_of_fees.py)
Live fees are ~$2.21 per XSP condor (index contract fee $0.50/contract is 90% of it). The real-quote backtest had none.
Applied per condor; risk is approximated as 80% of the width; natural fills (live has been filling at the mid, about
$3-6 better per condor, which roughly offsets the fee).
- 3pm k0.5: mean RoR +7.0 / +10.1% gross -> +5.6 / +8.8% net ($2 wings) -> ~+4.2 / +7.4% net ($1-wing scenario).
  Kelly stake ~0.23-0.33 for $1 wings. Robust after fees.
- 2pm k1: +2.7 / +7.3% gross -> +1.3 / +5.9% net ($2) -> ~0.0 / +4.5% net ($1 wings). With $1 wings the 2pm edge in
  2018-23 is gone after fees; it relies on the recent period.
- Two-slot book at 15%/slot, $1 wings net: median week +2.9% (2018-23) / +8.4% (2024-26); losing weeks 41% / 32%;
  weeks <= -20%: ~10%.
- Implications (not adopted, for the review): the 2pm slot with $1 wings is marginal after fees; $2 wings halve the fee
  drag once the account can carry them (~$1,000+); weighting more of the stake to the 3pm slot is a candidate test;
  Kelly net of fees supports ~20% total over 30% until live data says otherwise.

## Growth path (Dec 4, 2026) -- what unlocks as the account grows
Rough planning thresholds, not tested; each step is checked against live data (and pre-registered where it is a
strategy change) before it is switched on.
| Account size | Unlocks / changes | Why |
|---|---|---|
| start | XSP, $1 wings, 2pm + 3pm slots, 30% stake, 1 contract per slot | smallest setup that works in a cash account |
| ~$1,000 | $2 wings; raise CONDOR_MAX | halves the fee drag (fee is per contract); the 2pm slot needs it most; chain logger is collecting $2-wing quotes |
| ~$1,300+ | CONDOR_MAX starts to bind -- raise it as the account grows | safety cap on contracts per slot |
| ~$2,000 | recheck account rules | below $2,000 Alpaca treats cash accounts as limited margin (unsettled funds usable); above it settlement timing may matter |
| Feb-Mar review | third slot (noon/1pm), stake split between slots, 2x stop on the 2pm, $2 wings | pre-registered tests on live data |
| ~$5,000-6,000 | XSP -> SPX | same index, 10x size; fees per dollar ~1/5 of XSP's |
| ~$20,000-25,000 | paid OPRA feed (~$99/month) | better quotes and fills; worth it once the cost is under ~0.5%/month |
| ~$50,000-100,000 | multiple contracts per slot; compare brokers (Tradier $0.35/contract index fee vs Alpaca $0.50); tax planning (SPX/XSP are Section 1256: 60/40 long/short-term) | size and cost |
| ~$250,000+ | expect returns per dollar to shrink; diversify (QQQ/NDX, Eurex index options -- future projects) | capacity: big orders fill worse, one daily S&P bet stops being enough |
$1M horizon: ~7 years from the starting size at a sustained 2%/week net with no deposits, ~14 at 1%/week; deposits
shorten it. 2%/week over years is unproven, and the rate should be expected to fall with size.

## Dec 4, 2026 -- PRE-REGISTRATION: bad-day tests D1-D8 (written before any of these results were seen)
Common rules: live baseline (2pm k1 cut 1.4, 3pm k0.5 cut 1.5, $1 wings, nearest strikes, 15% per slot), outcomes net of
~$2.21 fees per condor. PASS = better two-slot growth AND no more days losing >= 10% of the account, in BOTH the dev and
holdout periods. Thresholds are fixed on dev only. Running trial count before these: ~35; these add 11. Treat a single
pass as weak evidence.
- D1 Dealer gamma (live data, from Dec 7): estimate net dealer gamma near the price at 2pm/3pm ET from the per-strike
  snapshots (SPY + XSP 0DTE: gamma x (open interest + day volume) x sign, assuming customers net short calls / long
  puts -- the standard GEX convention). Rule: skip the slot when the estimate is in its most negative third. 1 trial.
- D2 Open-interest pin (live): centre the condor on the highest OI+volume strike within 0.5 implied moves of the
  price instead of the price itself. 1 trial.
- D3 Size by edge: stake 1.5x on days flagged by D8's ratio top third and 0.75x on its bottom third (pre-registered
  direction: high VIX1D/VIX = options rich = more edge). 1 trial. (The event-day upsizing idea is NOT tested on
  2018-26 data: it came from looking at both periods. Forward test only.)
- D4 Implied vs realized at entry (live): skip when realized range so far / implied move at entry is in its top
  third. 1 trial per slot (2).
- D5 Implied-move drift (live): skip when the straddle at entry is >= 25% above the same-time 5-day average for that
  time of day. 1 trial.
- D6 Trend tilt (live, strike-level data needed): shift both shorts 0.15 implied moves toward the day's direction
  (prior close -> entry) when |move| is in the top third. 1 trial.
- D7 Closing-imbalance exit: blocked on data (closing imbalance feeds are paid). Not scheduled.
- D8 VIX1D (now): ratio = prior-close VIX1D / VIX. Skip both slots when the ratio is in its top third. Dev Apr 2023 -
  Jun 2024, holdout Jul 2024 - Oct 2026 (VIX1D starts 2023). 2 trials (D8 skip, D3 sizing).
Data being collected for D1-D6: data/chain_log/strikes_*.csv.gz (from Dec 7), oi_*.csv.gz, chain log, vix_term.csv.
Review: February-March 2027, with C1-C7.
- **D8 / D3 results (research/condor_vix1d.py), Dec 4: both FAIL.** Days with a high prior-close VIX1D/VIX (top third)
  were still profitable (+1.4%/day dev, +2.3% holdout, two-slot book at 15%/slot, net of fees). Skipping them cut
  days losing >=10% (10.5 -> 6.7%, 9.4 -> 6.0%) but also cut growth by more than half in both periods. Sizing 1.5x/0.75x
  by the ratio: roughly flat in dev with more big-loss days, worse in the holdout.

## Dec 5, 2026 -- stake split between the two slots (research/condor_slot_split.py)
Pre-registered: total 30%, share to the 3pm-ET slot s in {0, .25, .33, .5 (live), .67, .75, 1}; pick on dev, must
beat 0.5 in the holdout on growth without more days losing >= 10%. Real quotes, net of fees ($2 wings; $1-wing scenario).
- **FAIL.** Dev picks s = 1.0 (all to the 3pm slot; the 2pm slot was weak in 2018-23). In the holdout, all-3pm earns
  LESS than 50/50 and has far more days losing >= 10% (15.8% vs 9.8% of days, $2 wings). The 2pm slot's job is
  diversification: the two slots' bad days only partly overlap.
- Not pre-registered as the pick, so not adopted: a 2:1 tilt (s = 0.67) beat 50/50 on growth in BOTH periods (both
  wing cases) but with more 10%+ loss days (13.6 vs 12.1% dev, 11.9 vs 9.8% holdout, $2 wings). A growth-vs-bumpiness
  trade-off, not a free gain. Candidate for the Feb-Mar review on live data.

## Dec 5, 2026 -- the live skip rules in the backtest (research/condor_live_skips.py)
Measurement of the live skips (Fed decision days, Fed minutes days = decision + 21, last trading day of the month),
real quotes, net of fees, 30% total. 203 of 1,551 days skipped.
- With all live skips, $1-wing scenario: 50/50 -> average week (compounded) +2.19% (2018-23) / +6.63% (2024-26);
  2:1 tilt -> +2.69% / +6.74%. Without skips: +0.68 / +6.27 and +1.36 / +6.49. Skips also cut days losing >= 10%
  (e.g. 50/50 12.4 -> 9.1% and 10.0 -> 7.8%).
- By rule (50/50, mean account return per day vs +1.33% / +2.30% on non-skip days, $2 wings):
  month-end -1.97% / -5.18% (bad in BOTH periods -- the skip earns its keep);
  Fed decision -1.86% / +3.78% (bad in 2018-23, good in 2024-26 -- mixed);
  Fed minutes +1.55% / +3.79% (GOOD in both periods -- the minutes skip gives up profitable days).
- Candidate for the Feb-Mar review: drop the Fed-minutes skip (set a priori, not from data; the data says those days
  are better than average in both periods).
- (Dec 7, Connor: "circle back") Revisit a learned skip model (NN/GBM) once the per-strike data (positioning, greeks,
  volume; from Dec 7) covers ~1 year, and only if a simple rule on that data (D1/D2) shows a real signal first.
  The Nov 15 neural-net skip failed for lack of data (~3,000 days), not by design.

## Dec 7, 2026 -- wing width as a share of the price (research/condor_wing_pct.py)
The live CONDOR_WING_PCT = 0.15% was set to reproduce today's $1 XSP wing (a capital-driven choice), NOT optimized.
Measurement on real quotes (SPY $2/$5/$10 wings binned by wing / price, after the range cuts, net of fees):
- Narrower wings earn more per dollar at risk, after fees, in both slots and both periods. 3pm-ET slot, mean return
  on risk: 0.35-0.5% wings +6.0% (2018-23); 0.2-0.35% wings +9.9% (2024-26) vs ~+1-2% for 1.5-5% wings. The 2pm-ET
  slot is noisier but leans the same way (best bin 0.35-0.5%: +2.3% / +9.2%).
- The data has NOTHING below ~0.2% (SPY's narrowest $2 wing was ~0.27% at SPY ~700), so the live 0.15% is an
  extrapolation, with roughly double the fee drag of 0.27% (2.8% vs 1.4% of the amount at risk).
- Caveat: wing % is confounded with time (narrow % bins come from later, higher-priced years).
- Implication: ~0.25-0.35% (= $2 XSP wings today) is the best-supported width. It's held back only by capital: one $2
  condor risks ~$160, so 15% per slot covers it from an account of ~$1,100. Then set CONDOR_WING_PCT ~0.27
  (Feb-Mar review / $1,000 checkpoint).

## Dec 7, 2026 -- PRE-REGISTRATION: pooled late-move model (N1), written before any result
Connor: the Nov 15 neural-net skip failed for lack of data -- get more. research/condor_pooled_nn.py.
- Data: 5-minute bars, 61 instruments other than SPY (13 ETFs: DIA IWM QQQ XLB XLE XLF XLI XLK XLP XLRE XLU XLV XLY; 48
  large stocks), 2017-Oct 2026. SPY is never used for training.
- Target (per instrument-day, entry 14:00 and 15:00 ET): log of |close - price at entry| / that instrument's trailing
  20-day mean of the same quantity -- "how abnormal is the move into the close". This needs no option data.
- Inputs (known at entry): the day's 5-minute path open -> entry (returns, high-low ranges, volume vs its 20-day
  same-time average, all scaled by the 20-day mean daily range), the overnight gap, range so far / 20-day range, prior
  VIX close / its 20-day mean, weekday.
- Model: small 1D CNN + MLP, regression. Train 2017-2021, early stopping on 2022-2023 (still non-SPY). Baseline to
  beat inside the model: a linear fit on range-so-far alone.
- Test on SPY real-quote condors (natural fills, net of fees, $2 wings) in 2022-23 and 2024-26 (after the training
  window; 2017-21 excluded because other instruments share those market days):
  M = skip the slot when the model's prediction is in its top 10% (cut-off from the 2022-23 non-SPY predictions);
  M+H = skip if M or the live range rule fires. Compare with H (live range rule alone).
- PASS: M or M+H beats H on growth at 15%/slot AND on days losing >= 10% of the account, in all four cells (2pm and
  3pm entries x 2022-23 and 2024-26). 2 trials. If it fails, the learned-skip idea is closed until the strike-level
  data (D1/D2) shows a signal.
- N1 deviation (Dec 7, before any result): the 5-minute bar files have no volume column, so the volume input is
  dropped. Everything else as registered.
- **N1 result (Dec 7): FAIL by the pre-registered bar (3 of 4 cells), but the strongest skip signal so far.**
  Trained on 74,821 non-SPY instrument-days. The model predicts the size of SPY's move into the close OUT OF SAMPLE
  (it never saw SPY): rank correlation 0.23 / 0.25 (2pm-ET entry, 2022-23 / 2024-26) and 0.31 / 0.38 (3pm), above the
  range-only line (validation 0.16 vs 0.10, 0.21 vs 0.13).
  Condors, M+H (skip if the model's top-10% OR the range rule) vs H (range rule alone), growth at 15% / days losing
  >= 10% of the account:
  3pm-ET slot: 2022-23 1248 vs 709 / 5.9 vs 9.6%; 2024-26 1064 vs 1017 / 4.4 vs 6.8% -> better on both, both periods.
  2pm-ET slot: 2022-23 180 vs 62 / 5.1 vs 7.8% (better); 2024-26 239 vs 436 / 4.9 vs 5.7% -> fewer big losses but much
  less growth: the extra days it skipped averaged +4.9% (profitable) -- the cell that fails.
  The SPY prediction distribution sits higher than the non-SPY cut-off, so M skipped 15-25% of SPY days, not 10%.
- Not adopted (strict bar failed). The 3pm-slot result is a candidate for a pre-registered FORWARD test: run the model
  live as a shadow flag on the 3pm-ET slot and judge at the Feb-Mar review.

## Dec 8, 2026 -- tiers by rule (automation/tiers.py)
Connor: handle hot runs and dry spells by rule. Live from Dec 9:
- Contract cap per slot = max(CONDOR_MAX var, ceil(equity / $250)) -- grows with the account (was a fixed 2).
- Wing width 0.15% -> 0.27% of the price ($1 -> $2 XSP wings) once the account has closed above $1,100 on 10 straight
  trading days; back to 0.15% only below $880 (80%). Tier read from the ledger's wing_tier; CONDOR_WING_PCT overrides.
- One-time phone notes when the account has held above $2,000 / $5,000 / $20,000 for 10 trading days (Tradier,
  SPX, paid data) -- those steps stay manual.
- The stock book's condor-reserve cap scales the same way.

## Dec 9, 2026 -- anatomy of the losing days (research/condor_loss_anatomy.py)
Alpaca's news archive has nothing before 2026 (now a batched aggregator), so: price fingerprints from our own 5-minute
data + scheduled events (Treasury Fiscal Data API auctions, FOMC / minutes / Beige Book, mega-cap earnings, expiries,
month/quarter end). Real-quote SPY condors 2018-Oct 2026 after the range cuts; losing days compared with winning days.
- Scheduled events: only month-end (lift 2.2x / 1.9x, already skipped live), quarter-end (a subset) and Fed decision
  days at the 2pm-ET slot (1.7x, p=0.05, already skipped) are more common on losing days. 1pm Treasury auctions,
  long-bond auctions, Fed minutes, Beige Book, mega-cap earnings and monthly expiries are NOT (several are better than
  average days). Big losses had a scheduled event 58% / 54% of the time vs 52% / 52% of all days -- the excess is
  the month-end/Fed days already skipped. => The predictable part of the losses is already handled.
- Fingerprints: big losses are BROAD market moves (median breadth 1.0 -- all ten sectors the same way; 111 of 126
  big losses at 2pm-ET, 103 of 167 at 3pm-ET). Single-sector / mega-cap-led losses like Dec 2 are rare (2 + 2).
  Sudden one-bar jumps are rare (0 / 11). At the 3pm-ET slot, 49 of 167 big losses (29%) came mostly in the last
  10 minutes (closing flows). => Losses are mostly steady whole-market drifts into the close, not headline spikes.
- Implication: scheduled-event skips are exhausted (beyond month-end / Fed already in place). What's left is
  unscheduled whole-market drift and closing flows -- news archives could label them but not predict them. The one
  lead: closing-imbalance data (paid) for the 29% closing-rush losses at the 3pm-ET slot (D7).

## P1 — Pairs trading (Dec 9 2026) — REJECTED
Script: research/pairs_trading.py. 48 large caps (research-data intraday_liquid, adjusted), daily closes 2017-01..2026-10.
Method A: Gatev-Goetzmann-Rouwenhorst distance method (12m formation, 6m trading, 2-sigma open, cross-zero close,
one-day execution wait, 6 overlapping portfolios). Method B: 16 named textbook pairs (KO/PEP, V/MA, XOM/CVX, GS/MS, ...),
60-day z-score, |z|>2 in, |z|<0.5 out, 30-day stop. Costs 5 bp/leg/side + 0.5%/yr borrow. Dev 2018-22, holdout 2023-26.
- GGR, all 4 variants: -2.0% to +1.4%/yr, Sharpe -0.40 to +0.34, both periods. GROSS of all costs 2018-26: +0.26%/yr, Sharpe 0.08.
- Named pairs equal-weight: -0.4% (dev), -2.1% (holdout); gross ~0. KO/PEP -2.7% / -8.1%. Individual pairs flip sign dev->holdout
  (XOM/CVX +5.7 -> -6.7, ABT/TMO +6.0 -> -11.6, ORCL/MSFT +9.9 -> -5.8): noise, not edge.
- Consistent with the literature: the GGR excess return (1962-2002) decayed after the late 1990s; among liquid large caps it is gone.
- Also impractical now: shorting needs a margin account with >= $2,000 equity.
Not pursued further. A Lowe's leg (HD/LOW) was not in the data; no reason to expect a different result.

## Weekday breakdown (Dec 11 2026) — descriptive, no rule change
Script: research/condor_weekday.py (real SPY quotes, live rules + skips, net of fees, $2 wings).
- Every weekday is positive in both slots and both periods (20 of 20 cells).
- Monday is the weakest in both slots (vs the other days: 1pm-CT slot -3.1pt, t -1.7; 2pm-CT slot -4.7pt, t -1.9) but still
  positive everywhere (+1.3 to +5.4% per trade). With 10 weekday comparisons, |t| < 2 is what chance produces.
- Tuesday looks best in the 1pm-CT slot (+4.4pt, t +2.1), but Tue/Thu SPY expiries only exist from Nov 2022, inside the era
  when the condor did better on every day -> confounded by period, not a day effect.
- Decision: no weekday rule (skipping a positive-mean day lowers growth). Watch item for the Feb-Mar review: Monday,
  pre-registered direction 'worse', judged on the live counterfactual tracker only.

## Dec 11 loss post-mortem (rebound fade after a -2.9% day) — nothing predictive
Live: both slots filled (range ratio 0.77, calm); the S&P's +1.1% rebound faded into the close through the put side; ~-11% account day.
Signals at entry: range rule OK, no scheduled event, N1 shadow said trade (pred -0.47/-0.50, far below thresholds), VIX term
still elevated after Dec 10. Post-hoc check, 'day after a <= -2% close' (n=36-38 per slot 2018-26): mean -3.6% / -4.7%
per trade vs +3.7% / +6.7% after quiet days, big-loss rate ~2-3x -- BUT diff t -0.4..-1.4, and the 2pm-CT slot was +13.7%
on these days in holdout (n=8). Found after a loss = hindsight; not a rule. Watch item only (live counterfactual), Feb-Mar review.

## D7 — closing-auction imbalance (PRE-REGISTERED Dec 11 2026, before any imbalance data is seen)
Motivation: 29% (49/167) of the 2pm-CT slot's big losses happen mostly in the last 10 minutes (loss anatomy); Dec 7 and
Dec 11 live losses were decided by the closing rush. NYSE and Nasdaq publish closing-auction imbalances from 3:50 ET; XSP
trades to 4:00 ET. Licensed data (Databento, NYSE Integrated XNYS.PILLAR + Nasdaq TotalView XNAS.ITCH, imbalance schema,
history from May 2018): pulled and processed inside GitHub Actions only; nothing licensed or derived per-day enters the
repo or a public artifact; the log prints test statistics only. Cost guard: estimate first, abort above $100.
Feature (fixed now): at the first imbalance message per symbol at/after 15:50:00 ET, for a fixed list of 80 S&P 500
mega/large caps (research/d7_imbalance.py), X = sum(sign * total_imbalance_qty * ref_price) / sum(paired_qty * ref_price),
sign +1 buy / -1 sell / 0 none; closing auctions only.
Target: y = official SPX close / implied SPX at 15:50 - 1, implied SPX = SPY(15:50) * SPXclose(t-1) / SPYclose(t-1).
STEP 1 (the gate, one trial): OLS y ~ X. Dev 2018-05..2023-12 sets the sign. PASS only if, in holdout 2024-01..2026-10:
  (a) slope t >= 2.0 with the dev sign, AND (b) on the 20% of holdout days with the largest |X|, sign(y) = sign(X) on >= 60%.
  Also reported, not part of the gate: R^2, the same on the 2pm-CT slot's big-loss days.
STEP 2 (only if STEP 1 passes; separately pre-registered then): a 3:50 ET exit/hedge rule on the condor, priced with
  real late-day quotes and spreads. If STEP 1 fails, D7 is closed and imbalance data is not bought.
Prior: ~20-30% (imbalances are public to HFTs; the 15:50 price may already contain them).
### D7 STEP 1 RESULT (Dec 11 2026, run 48905452591): PASS
- dev 2018-05..2023-12: n=1413, slope t +7.32, R^2 0.037. holdout 2024-01..2026-10: n=696, slope t +6.59 (gate >= 2.0, same
  sign: buy imbalance -> S&P rises into the close), R^2 0.059. Holdout top-20% |X| days: n=140, direction right 72.9% (gate 60%).
- Data notes: META (FB until Jun 2022) and RTX (UTX until Apr 2020) unresolved on those dates (78 names then); half-days have
  no 3:50 auction (dropped); a few Databento 'degraded' days left in. First run cancelled at ~Jan 2021 (too slow, cache only
  saved on success) -> ~$24 of the $125 credit lost; v2 (8 parallel, always-save cache) finished in 34 min.
- CAVEAT for STEP 2: y starts at the SPY 15:50:00 price. Part of the predicted move may happen in the first seconds after
  the 15:50 publication (HFTs), which we can't capture. STEP 2 must measure from a realistic action time with 1-minute data,
  and net of real late-day XSP spreads. Live data still costs >= $1,000/month (NYSE imbalance tier) -> not viable at current size.

## D7 STEP 2a — does the signal survive a realistic delay? (PRE-REGISTERED Dec 11 2026, before running)
Cost: $0 (X from the D7 Actions cache; SPY 1-minute bars from Alpaca's free historical feed).
Same X. Target y2 = official SPX close / implied SPX at 15:52:00 - 1 (implied = SPY 1-min price at 15:52 x prior-close
SPX/SPY ratio) -- i.e. only the part of the move left after a 2-minute reaction time. Same OLS, same dev/holdout split.
PASS only if holdout: slope t >= 2.0 in the dev sign AND top-20% |X| days direction hit >= 60%.
Also reported (not gating, feeds 2b): share of the 15:50->close move already done by 15:52 on top-20% days, and the
mean move left after 15:52 in the predicted direction on those days, in XSP dollars.
STEP 2b (only if 2a passes, separately pre-registered): exit/hedge economics with real late-day option quotes.
### D7 STEP 2a RESULT (Dec 11 2026): FAIL -> D7 CLOSED
- After a 2-minute reaction time (15:52): dev slope t +1.61 (R^2 0.002), holdout t +1.66 (gate 2.0), holdout top-20% hit 57.1% (gate 60%).
- Top-20% |X| days, move in the predicted direction (XSP $): 15:50->close +0.51, of which +0.42 (81%) is done by 15:52;
  only ~$0.10 is left -- less than the cost of closing even one side of the condor. The imbalance is real information,
  but the market prices it within ~2 minutes. Not usable without co-located speed; imbalance data will not be bought.
- Total Databento spend ~ $100 of the $125 free credit (incl. ~$24 lost on the cancelled first run). No further spend.

## C8 — later entry, after the top-of-hour jolt (PRE-REGISTERED Dec 15 2026, forward data only)
Observation (SPY 5-min bars 2018-26, Fed days excluded): the first 5-minute bar after 14:00 and 15:00 ET moves ~1.2x a
typical afternoon bar (the last 10 minutes ~1.75x); our entries are at 13:58 / 14:58 ET, just before it.
Data: chain_logger strikes snapshots at 14:00/14:05/14:10 and 15:00/15:05/15:10 ET from Dec 15 2026 (no history at 5 min).
Test (Feb-Mar review, counterfactual on the logged chains, live fill model, same strike/size rules): mean return on risk
and growth per slot for :00 vs :05 vs :10 entries. Adopt a later entry only if it beats :00 on BOTH mean return on risk
and win rate, in both slots, with >= 40 paired days. Expected: little difference (one bar ~1% of the remaining variance).

## R1 — market regime and the condor (Dec 15 2026, descriptive + PRE-REGISTERED watch item)
Connor: losses cluster in the current correction (S&P ~10% below its Oct 6 high, under its 200-day average, Fed hiking).
Backtest (real SPY quotes, live rules, per-trade return on risk; dev 2018-23 / holdout 2024-26):
- 1pm-CT slot: BETTER in corrections in both periods -- below 200-day avg +5.9% / +17.9% vs above +1.6% / +5.8%;
  big-loss rate ~5-9% either way.
- 2pm-CT slot: big-loss rate 2-3x higher in corrections in BOTH periods (below 200-day 20% / 29% vs above 7% / 9%;
  drawdown >= 8%: 18% / 33%). Mean return mixed: dev higher (+8.7% vs +5.7%), holdout lower (-4.1% vs +10.1%, n=42).
- The last 30 minutes move ~10-25% more in downtrends (0.20 vs 0.15 of a normal day's range).
Reading: corrections make the 2pm-CT slot riskier (closing-rush exposure) while the 1pm-CT slot thrives; the 2pm slot's
mean effect flips between periods (small holdout n). Not a rule yet.
Pre-registered for the Feb-Mar review (live counterfactual, both slots, every day): R1 = when SPY's prior close is
below its 200-day average, move the 2pm-CT slot's stake to the 1pm-CT slot (same total stake). Adopt only if, on the
correction days logged from Dec 16 on, it beats the current split on growth AND worst day.

## Regime sweep (Dec 15 2026, research/condor_regimes.py) — nothing predicts the condor's average
18 features known before entry (trend 20/60d, vs 50/200-day avg, drawdown from 1y high, realised vol, vol expansion,
prior-day return/|return|/range, open gap, month, day of month, range so far, move open->entry, |move|, position in the
day's range, last-hour move) x 2 slots = 36 tests; worst dev quintile vs the rest, re-checked on holdout.
- Consistent at |t| >= 2 in both periods: 1 (1pm slot, MIDDLE drawdown quintile -- not monotone, ~the 1-2 chance hits
  expected from 36 tests). Partial (|t| >= 1.5 both): 2 -- incl. 1pm slot worst when the market is FAR ABOVE its
  200-day average (complacent bull), consistent with R1 (the 1pm slot does better in corrections).
- Several dev 'signals' reverse sign in holdout (vol expansion, range so far, 200-day for the 2pm slot).
Combined with earlier work (VIX level/change, VIX1D, VIX term, events, news, weekday, after-crash days, closing
imbalance): the option price adapts to the regime, so regime moves risk (R1: the 2pm slot's big-loss rate is 2-3x in
corrections) more than it moves the average. Regime is a sizing question (R1), not a skip rule.

## S1 / S2 — other iron structures, forward-tested (PRE-REGISTERED Dec 16 2026)
Priced daily next to the live rule on our own XSP chain snapshots (14:00 / 15:00 ET), same fill model, settled at the
official SPX close / 10, net of fees; data/counterfactual_variants.jsonl (ratios only), backfilled from Dec 8.
- S1 iron butterfly: short put + call at the strike nearest XSP; long wings at the strikes nearest +/- 1 implied move.
- S2 skewed-up condor: live width, shorts at spot - 0.75 k move (put) / spot + 1.25 k move (call), $1 wings -- sells
  more of the rich put premium and leaves room for the usual upward drift. (For the 2pm slot, k = 0.5, rounding to $1
  strikes often makes S2 identical to the live rule.)
Judged at the Feb-Mar review, per slot, excluding Fed / month-end days: adopt only if mean return on risk AND growth at
the slot stake beat the live rule, with a worst day no worse than the live rule's, over >= 40 days.

## O1 — market odds vs outcomes: the edge in probability + the exit question (PRE-REGISTERED Dec 16 2026)
automation/odds_log.py, daily in the live job; data/odds_paths.jsonl (live days, minute paths) and data/odds_entry_cf.jsonl
(every logged slot-day, traded or skipped). Probabilities and outcomes only.
- Edge monitor: realised win rate minus mean market odds at entry (non-event slot-days). Shown in the Sunday stake report.
  A shrinking gap is the early warning that the premium is fading.
- Exit question, judged at the Feb-Mar review (>= 40 live days): when the market odds at 15:30 or 15:45 ET are below 35%,
  is the realised win rate ABOVE the market's (=> holding is right, no stop) or BELOW it by >= 10 points with >= 15
  cases (=> pre-register a specific late exit rule and test it on the counterfactual)?

## C9 — 1DTE XSP condor (PRE-REGISTERED Dec 16 2026, forward data)
chain_logger now saves the NEXT XSP expiry's chain at 14:00 / 15:00 ET (und "XSP1DTE" in strikes_*.csv.gz).
Test at the Feb-Mar review (>= 40 days): the live rule's condor on the 1DTE chain (same k, wing, fill model), settled at
the NEXT trading day's official SPX close / 10, vs the 0DTE live rule on the same days. Adopt as an extra slot only if its
mean return on risk is >= the 0DTE slot's AND its correlation with the 0DTE slots is < 0.5 (diversification).

## C10 — crowded strikes (PRE-REGISTERED Dec 16 2026; research/crowded_strikes.py)
Within 2 implied moves of spot, per snapshot: cheapness = the strike's normal-model implied vol (from its mid) minus
its neighbours' (+/-1-2 strikes, same type); crowding = its volume so far today. Hypothesis: crowded strikes are sold
down (negative rank correlation). Pass: mean correlation t <= -2 over >= 40 snapshots -> pre-register 'sell the
less-crowded neighbour strike' in the counterfactual. First look (Dec 8-16, 12 snapshots): puts -0.15 (t -1.2),
calls -0.14 (t -1.4) -- the hypothesised direction, not yet significant.

## P2 — what should the non-condor money hold? (PRE-REGISTERED Dec 16 2026, research/probes/sleeves.py)
Goal (Connor): raise the COMBINED account's Sharpe -- more return AND less risk, not one at the other's expense.
Account model: condor at the live 30% stake (15% per slot, backtest per-trade return on risk, live rules, $2 wings,
natural fills: research/results/condor_daily_ror.csv) + its 30% cash reserve earning T-bills (BIL) + 70% in the sleeve.
Daily, 2018-01..2026-10. Dev 2018-23 picks; holdout 2024-26 confirms. Data: Alpaca daily bars, dividend-adjusted.
Candidates (~30 trials, all fixed now):
- Static: BIL (cash), SPY, QQQ, RSP, IWM, IEF, TLT, GLD, USMV, QUAL, MTUM, BTAL, DBMF, JEPI*, QYLD, XYLD
  (*JEPI from 2020: compared on its own window only); mixes SPY/IEF 60/40, SPY/GLD 80/20, SPY/TLT/GLD 1/3 each.
- Rules (monthly rebalance on the last trading day, signal from that day's close, applied from the next day):
  T1 trend: SPY when SPY > its 200-day average, else BIL.
  T2 dual momentum: SPY if its 12-month return > BIL's, else IEF.
  S1 sector momentum: top 3 of the 10 SPDR sectors (XLB XLE XLF XLI XLK XLP XLU XLV XLY XLRE) by 6-month return.
  S2 sector regime: SPY > 200-day -> cyclicals (XLK XLY XLF XLI), else defensives (XLP XLU XLV).
  S3 S1 when SPY > 200-day, else defensives.
  S4 volatility regime: 20-day realised vol < 15% -> cyclicals; > 25% -> defensives + BIL (50/50); else SPY.
Pass: beats the BIL sleeve (the do-nothing default) on combined Sharpe in BOTH periods AND has a combined max drawdown
no worse than the BIL sleeve's + 5 points in both. Among passers, prefer the higher holdout Sharpe; ~30 trials, so a
small Sharpe edge (< 0.1) is treated as a tie.
### P2 RESULT (Dec 16 2026): the sleeve barely moves the combined account; sector regime rules add nothing
- Combined-account Sharpe spans only 1.73-1.94 (2018-23) and 3.73-3.91 (2024-26) across all 25 sleeves; cash (BIL) is
  1.76 / 3.79. Every growth sleeve is ~uncorrelated with the condor (|corr| <= 0.12), so it adds return at little
  account-level risk -- but the account's max drawdown is set by the condor at 30% (-61% to -74% whatever the sleeve).
- 17 sleeves pass vs cash; with ~25 trials and differences <= 0.15 Sharpe they are statistically tied. Gold's holdout lead
  is the 2024-26 gold rally (luck-prone).
- Sector rotation (S1-S4) and trend rules (T1/T2): no better than simply holding SPY (S1 10.7% vs SPY 11.9% a year in
  2018-23, lower again 2024-26). Covered-call ETFs (QYLD/XYLD/JEPI): lower returns than SPY. Rejected as not worth the complexity.
- Takeaway: to cut ACCOUNT risk the lever is the condor stake, not the sleeve. For the sleeve itself, a plain index (SPY or
  80/20 SPY/GLD) is the simple, robust choice; the 1/3 SPY/TLT/GLD mix had the smallest sleeve drawdown in holdout.

## Collision rule test, SPY real quotes (Dec 17, 2026) -- research/condor_collision.py

Pre-registered (in the script header). ThetaData SPY same-day quotes at 14:00 / 15:00 ET, 2018 - Oct 2026; live rules
with $1 wings; collision = 3pm short lands on the 2pm long wing. A = tested strikes, B = shift that side out (live since Dec 14).

| period | collision days | 3pm slot on them, mid (A vs B) | natural (A vs B) | t (A-B, mid / nat) | account growth A vs B (mid) |
|---|---|---|---|---|---|
| dev 2018-23 | 71 of 850 (8%) | +7.2% vs +9.4% | +5.9% vs +5.7% | -0.43 / 0.04 | 216% vs 281% |
| holdout 2024-26 | 28 of 357 (8%) | +12.1% vs +6.7% | +12.8% vs +3.3% | 0.66 / 1.39 | 55,041% vs 50,630% |

Decision rule (keep B only if it beats A in BOTH periods at mid): **switch to A when sizes match.** No difference is
statistically significant; B wins the 3pm leg more often (69-71% vs 59-64%) but A earns more when it wins. The account-level
growth/drawdown levels in this script are NOT comparable with the main backtest ($1 SPY wings, simplified fee/risk model)
-- only the A-vs-B comparison is the result. 529 listed expiries returned no quotes.

## XSP check (Dec 17, 2026) -- research/xsp_check.py + research/xsp_vs_spy.py -- IMPORTANT

ThetaData XSP same-day quotes, 1-minute, 14:00-14:05 / 15:00-15:05 ET, 2019 - Oct 2026 (761 usable expiry days; 918
listed expiries had no quotes). Live rules, $1 wings, fees $2.21/condor. Settlement approximated from SPY's close.

1 BASE: the live condor LOSES on XSP at the live 30% stake: account growth/yr -74% (2019-23) / -57% (2024-26) at mid
fills, -99% at natural; SPY backtest on the same dates +749% / +12,194%.
Why (xsp_vs_spy, same days, same rules): XSP's implied move is ~10-13% LOWER than SPY's on the same day (2024-26 2pm:
0.222% vs 0.255%), so XSP pays less (credit -0.018) for strikes that sit closer (paid at close +0.030); and XSP's 4-leg
bid/ask spread is 3-5x SPY's (0.11-0.21 vs 0.04). Per slot, 2024-26, return on risk at mid after fees: SPY 2pm +8.7%,
3pm +17.7%; XSP 2pm +1.9%, 3pm -1.8%. XSP growth/yr at stake 5/10/15/30%: 2019-23 +14/+13/-3/-77%; 2024-26 -6/-22/-44/-92%.
2 COLL (XSP): dev A -74% vs B -61% account growth; holdout A -57% vs B -80% -> rule says A; secondary given (1).
3 DELAY: no flag; a 1-2 minute slip costs little (if anything later entries were slightly better at mid).
Not acted on: the collision change was approved conditionally, but (1) changes the picture; live stake/pausing is
Connor's decision. Open: SPX (SPXW) on the same test -- SPX liquidity is SPY-like, XSP is thin.

## Dec 17-18, 2026 follow-ups (SPX, live fills, December, widened, SPY closed early)

- live_fills.py: 19 real XSP fills vs ThetaData at the fill minute: fill = real mid - 0.010 on average (median -0.010),
  +0.021 above natural. ThetaData's mid matched several fills to the cent; Alpaca's indicative feed was off by up to 0.12.
- xsp_vs_spy.py with official S&P closes (FRED SP500): XSP implied move 12-15% below SPY's every year 2019-2026; per
  trade at mid after fees 2024-26: SPY +8.7% / +17.7%, XSP +2.1% / -4.0% (2pm / 3pm ET).
- spx_check.py: SPX implied move is like XSP's (SPY - 0.037 pts), so SPY's richness is SPY-specific; but SPX spreads are
  SPY-tight and fees ~0.6% of risk -> 10-point wings per trade at mid: 2019-23 +1.4% / +5.9%, 2024-26 +5.6% / +0.5%;
  account growth at 10% stake +91% / +61% per yr, 30% stake +11% / -39%.
- dec_gap.py: December 2026, all 26 live entry minutes: XSP implied move below SPY's every time (avg -13.6%); XSP spreads
  now 0.04-0.08 (near SPY's 0.04). December was a losing month on both (SPY wins 14/26, XSP 16/26).
- xsp_widen.py: shorts $1 further out: wins 85-90% but credit ~0.10-0.13; still negative after fees.
- spy_close_early.py (pre-registered): SPY condors bought back at 15:55 (small-account SPY): buyback costs nearly the whole
  credit (2024-26 2pm-ET: credit 0.246, buyback 0.231), per trade -3% to -8% after doubled fees -> NOT viable. The SPY
  edge is earned in the final minutes.

## Pre-registered forward checks (Dec 18, 2026) -- automation/forward_check.py, in the weekly stake report

1 GAP TRACKER (Connor's thesis: XSP may start pricing like SPY): XSP vs SPY implied move at 14:00/15:00 ET from the chain
  logger. Trigger: daily median gap above -5% on 20 consecutive logged days -> re-test XSP with fresh quotes. Calibration:
  December logger -11.5% vs ThetaData -13.6%.
2 FORWARD TEST: from Dec 18 the live account trades XSP 1pm-CT only, 1 contract. After 40 settled trades: average
  return on risk after fees > +3% per trade -> scale up; otherwise stop XSP until SPX size.

## index_check.py (Dec 18, 2026) -- other small cash-settled index options (pre-registered)

Entry mid - 0.01, $2.21 fees, official closes where FRED has them (MRUT: parity at 15:59), SPY range skip, smallest wing.
- XSP (reference): 2019-23 -0.3%/trade, 2024-26 -0.4%/trade after fees (wins 73% / 59-65%); 10% stake -29%/yr -> no edge.
- XND: only 40 scorable days of 1,037 pulled; 4-leg spread 0.46-1.59 of the wing (XSP 0.10-0.27); -7.9% to -22%/trade.
  Too few trades to judge; too illiquid to trade either way.
- MRUT: 45 scorable days of 1,144; spread 0.31-2.55 of the wing; -17%/trade. Too few to judge; too illiquid.
- DJX: no scorable trades (daily expiries only since May 2026; quotes too thin).
Conclusion: none of the small cash-settled index options is a better home than XSP; among them XSP is the most liquid.

## volume_skip.py (Dec 19, 2026) -- lingering volume as a skip signal (pre-registered)

XSP condor, live rules after the range skip, real quotes, official settlement, mid - 0.01, fees. SPY relative volume
10:30->entry (RV_SESSION) and last hour before entry (RV_LASTHR) vs the prior 20 days; skip top 20% (dev cutoff).
2019-23: high-volume trades did worse (gap -6 to -10 pts). 2024-26: they did BETTER (gap +3.5 to +12.6 pts).
Rank correlation of volume with the late move relative to the implied move: -0.03 to +0.13 (about zero).
All 4 candidate rules fail (must pass both periods). Busy days are already priced in by the options.

## volume_mid.py (Dec 19, 2026) -- middling volume; widening instead of skipping (pre-registered; 9th-12th volume look)

Settlement fell back to SPY close x XSP/SPY at 15:00 (FRED unreachable). MIDDLE = dev 20th-80th pct of RV_SESSION.
A (trade only middling days): middle beat the tails by +10.7 / +6.9 pts in 2019-23 but LOST to them by -4.7 / -10.3 pts
  in 2024-26 -> fails (the pattern flips again).
B1 (shorts +$1 on middling days): wins 85-90% but -5.0 / -1.9 pts (14:00) and -0.2 / +5.0 pts (15:00) -> fails.
B2 ($2 wings on middling days): -1.3 / +0.9 pts (14:00); +1.8 / +5.4 pts (15:00) -> fails the +2 bar in dev, but it is the
  only variant positive in both periods. Near miss only; not adopted. Volume closed as a line of research.

## Live changes Dec 19, 2026 (Connor's call)

- 15:00 ET slot RETIRED in code (CONDOR_ALLOW_15=yes re-enables). The 14:00 slot's size is unchanged (stake still divided by
  the slots listed in CONDOR_SLOTS).
- VOLUME RULE on the 14:00 slot: skip when SPY volume 10:30 -> entry is middling (0.74x-1.14x its 20-day norm). This FAILED
  its pre-registered test (volume_skip.py / volume_mid.py) and is adopted on Connor's judgement, judged forward: skipped days
  are logged as shadow trades and scored in the weekly report (automation/forward_check.py) against the traded days.
  CONDOR_VOLUME_RULE=off disables. Applies to the friends' accounts too (same code and variables).
- Dec 19 evening (Connor: "too few trades"): volume rule turned OFF by default (CONDOR_VOLUME_RULE=on re-enables); the
  ratio is still logged on every 1pm trade for the weekly volume watch. The 15:00 slot stays retired.

## COMPLETE 2024-26 XSP data (Dec 19, 2026) -- Databento fills ThetaData's Jul 2024 - Apr 2026 hole

Databento cross-check (59 days, contract by contract at 14:00 ET): identical to ThetaData (median |mid diff| $0.000;
both are the OPRA record). Gap pull: 454 of 460 days, $8.46 (+$1.18 cross-check). Settlement: SPY-based estimate
(FRED unreachable). rules_now.py, live rules (1pm-CT only, range skip), 590 trades 2024-01 .. 2026-10:
- volume rule OFF: win 72%; per trade after fees -0.4% at real fills (mid - 0.01), +0.9% at mid; t -0.20.
  By year: 2024 -0.8%, 2025 -1.6%, 2026 +1.5% per trade. Growth at 15%/trade: -53%/yr at fills, -29%/yr at mid
  (max drawdown -93% / -85%); at 10%: -30% / -8% per yr.
- volume rule ON: 271 trades, win 68%, -3.4%/trade at fills (t -1.06): worse; the earlier +3% came from the partial data.
xsp_trends.py, 34 months: credit minus payout per $1 before fees 0.018 (2024) -> 0.031 (2026), t +0.70; win 71% -> 73%;
spread 0.185 -> 0.126 (t -1.2); XSP vs SPY implied move -9.8% -> -12.3% (t -2.8, months with SPY quotes only).
Quarterly edge per $1 before fees ($0.022 fees): 24Q1 -0.013, Q2 +0.058, Q3 +0.016, Q4 +0.008, 25Q1 +0.036, Q2 +0.014,
Q3 +0.007, Q4 +0.063, 26Q1 -0.002, Q2 +0.001, Q3 +0.061, Q4(16d) +0.150. No significant trend; recent quarters strong
but 2026 Q1-Q2 were flat.

## xsp_search.py (Dec 19, 2026) -- pre-registered parameter search, 420 variants

Selection on DEV (2024-01..2025-06) only; judged on HOLDOUT A (2025-07..2026-10) and HOLDOUT B (2019-2023).
SELECTED: CONDOR, shorts at 0.5 x the implied move both sides, $2 wings, range skip >= 1.4:
  DEV +5.1%/trade (n 314) | HOLDOUT A +3.8% (n 263) | HOLDOUT B +0.1% (n 424) -> PASSES (A >= +3%, B >= 0).
  Growth in A: 5%/trade +36%/yr, 10% +61%/yr, 15% +64%/yr. In B: -3% / -11% / -24% per yr (break-even edge, swings).
The dev top 10 is one region (k 0.5-0.75, $2-3 wings, skip 1.2-1.4): holdout A +1.8 to +4.0%, B -2.3 to +1.0%.
Across all 420 variants dev rank barely predicts holdout (rank corr +0.18): the region, not the exact pick, is the finding.
Read: closer shorts + $2 wings works after 2024; 2019-23 is about break-even. Settlement = SPY-based estimate (bias ~0.3
pts/trade against short options, a bit larger for closer strikes). Fill = mid - 0.01.

## Live change Dec 19, 2026 (Connor approved; stake 15%/trade accepted)
- 14:00 ET shorts at 0.5 x the implied move (was 1.0), range skip 1.4 unchanged, 15:00 slot retired, volume rule off.
- Wings: $1 until the account has closed above $870 on 10 straight days, then $2 (tiers.TIER2_EQUITY 870, was 1,100);
  back to $1 below $696. One $2 condor then risks <= ~15% of the account.
- Stake curve (xsp_search.py, selected variant): Kelly 13% (holdout 2025-26) / 16% (dev); 30% loses (-36%/yr in the
  holdout). Forward test restarted Dec 21: 40 trades, bar +3%/trade after fees.
- Bridge period ($1 wings, 0.5x shorts): search result for that cell was holdout A +2.5%, B -2.3% -- weaker than $2 wings.

## Dec 21, 2026 -- the 2pm-CT (15:00 ET) slot gets its own search (Connor: "Sure")
- Live record Nov 30 - Dec 18 (exact, from fills + Alpaca settlement records): 1pm 13 trades, 9 wins, -7.6%/trade on risk;
  2pm 7 trades, 4 wins, +18%/trade (margin of error ~ +/-23 pts at this sample size).
- 15:00 slot now SHADOW-logged on the main account (planned strikes + credit, no order, no message); weekly report scores it.
- Databento 15:00 pull for Jul 2024 - Apr 2026 (MODE=gap15, cap $11), then research/xsp_search.py MODE=15: same grid,
  same dev (2024-01..2025-06) / holdout A (2025-07..2026-10) / holdout B (2019-23) split, same bar (A >= +3%, B >= 0).

## xsp_search.py MODE=15 (Dec 21, 2026) -- the 2pm-CT (15:00 ET) slot, same pre-registered search
Databento 15:00 fill: 454 days, $8.43 total (incl. a transient-502 restart). Coverage: 2024 239, 2025 247, 2026 195 days.
SELECTED (dev only): CONDOR, shorts 1.0 x move both sides, $3 wings, range skip >= 1.2:
  DEV +1.4%/trade (n 257) | HOLDOUT A +2.5% (n 135) | HOLDOUT B +0.7% (n 362) -> FAILS (A < +3%), narrowly.
Positive in all three periods; dev ranking predicts holdout better than for the 1pm slot (rank corr +0.38 vs +0.18).
Neighbours: kp1.0 kc0.5 $3 skip 1.2: A +4.0%, B +0.9%; kp1.0 kc0.75: A +3.7%, B +0.3% (not selected; not adopted).
Stakes for the selected variant (low variance, $3 wings): 10%/trade +27%/yr (A), +4%/yr (B); Kelly 17-43%.
One $3 condor risks ~$250 -> needs ~$1,700 of account at 15%. Verdict: stays parked + shadow-logged; revisit at ~$1,700
with forward shadow data.

## spy_partial_close.py (Dec 22, 2026) -- SPY held, threatened side bought back at 15:55 (pre-registered)
Cached ThetaData SPY quotes (15:55 available on 298 days: 2018-23 only 56 days / 109 trades -- thin; 2024-26 197 days).
Reference: HOLD (cash-settled ideal) +1.6% (2018-23) / +12.0% (2024-26) per trade; CLOSE-ALL at 15:55 -5.4% / -3.6%.
Close a side at 15:55 if spot within BUFFER of its short strike (buy-back mid + 0.01; "assignment" = close between short
and wing on a side left open):
  $0.25: -1.5% / +8.9% per trade, assignment 1.8% / 4.5% of trades
  $0.50: -3.6% / +5.7%, assignment 1.8% / 2.7%
  $1.00: -5.5% / +0.9%, assignment 0.0% / 0.8%
All fail (bar: >= +3%/trade AND <= 1% assignment in both periods). The trade-off is direct: buffers small enough to keep
SPY's edge leave shares behind on ~1 trade in 20-40. Not viable for a small cash account.

## es_pricing.py (Dec 22, 2026) -- CME E-mini same-day options vs SPY (pre-registered reading)
53 days 2024-26, 14:00 ET, ATM straddle / forward vs SPY same minute: E-mini mean -12.5%, median -9.8% (XSP/SPX -12 to -15%)
-> priced like SPX/XSP (EFFICIENT). Futures options carry no SPY-style premium; the futures route (Micro E-mini options,
margin-based assignment) is closed. SPY's richness is SPY-specific (consistent with paying for physical settlement /
early + after-hours exercise rights, and/or retail flow). Cost $3.94 (first run lost to a NaN-quote bug; raw now cached).

## spy_last_minute.py (Dec 22, 2026) -- SPY condor, threatened side bought back at 15:59 ET (pre-registered; FAILS)
Databento OPRA 15:59 quotes (cached), 544 days; periods Apr-Dec 2023 (337 trades) and 2024-26 (560). Spent $7.76 (cap $7 overshot by one pull).
Hold-to-close ideal: +5.8% (2023) / +13.3% (2024-26) per trade.
Buffer $0.10: +3.5% / +8.1%, assignment 3.6% / 3.8%.  $0.25: +1.9% / +6.9%, 2.1% / 1.4%.  $0.50: -0.5% / +4.1%, 0.3% / 0.5%.
Bar (>= +3%/trade AND <= 1% assignment in both periods): all three fail. Trade-off is structural: tight buffer keeps the edge but
leaves shares ~4% of trades; wide buffer removes assignment but gives back the edge (2023 negative). Not modelled: after-hours
exercise of slightly-OTM shorts, so real assignment would be higher. SPY route closed at retail size.

## index_condor.py (Dec 22, 2026) -- live 1pm rule, untuned, on SPXW / NDXP / RUTW (pre-registered; all FAIL the bar)
Databento OPRA 14:00 ET, Apr 2023 - Dec 18 2026, cost $47.66. Fills mid - 0.25 x (mid - natural), fees $4.80/condor.
Bar: >= +3%/trade in both P1 (2023-24) and P2 (2025-26), n >= 100.
SPX:  P1 +2.3% (n 326, t 0.8, 15% stake +12%/yr)   P2 +4.3% (n 342, t 1.8, +109%/yr)   -> fails narrowly (P1)
NDX:  P1 +9.3% (n 83, below n bar)                   P2 +1.7% (n 207, t 0.5, -4%/yr)     -> fails
RUT:  P1 +1.8% (n 239)                               P2 +1.4% (n 288)                     -> fails (at mid +5.0 / +3.9%: fills matter)
Daily correlation: SPX-NDX 0.80, SPX-RUT 0.46, NDX-RUT 0.34 -> NDX is not an independent bet; RUT partly.
Read: SPX tracks XSP (same index): weaker 2023-24, strong 2025-26 -- consistent with XSP holdout A. No second index adds a
passing independent edge. (Combined-portfolio lines in the log use common days only; not relied on.)

## xsp_ideas.py (Dec 22, 2026) -- butterfly + FOMC skip on the live XSP 1pm rule (pre-registered; both FAIL)
1067 XSP days 2019 - Oct 19 2026 (cached; $0). Per trade, DEV / A / B:
live condor (k0.5, $2, skip 1.4): +5.7% / +4.0% / +0.1%
iron butterfly $2 wings: +15.4% / +3.4% / -0.8%   (fails: B < 0 and below live in A)
iron butterfly $3 wings: +10.2% / +3.3% / -0.1%   (fails)
-> the butterfly's DEV advantage vanishes out of sample (same shrinkage pattern as the 420-variant search).
FOMC days (statement at 14:00 ET entry): 2024-26 +6.8% (n 17) vs +4.8% other; 2019-23 -43.2% (n 9) vs +1.1% -> no change
(not negative in both periods; n tiny). Butterflies on FOMC days: -11% / -19%.
Condor + $2 butterfly mix (equal risk; pre-registered): same-day correlation +0.70. A: condor +79%/yr at 15% (Kelly 13%),
fly +23% (Kelly 8%), mix +60% (Kelly 11%). B: -22 / -51 / -36% at 15%. DEV: fly +1262%/yr at 15% (the mirage). -> MIX fails.
By year the butterfly beats the condor per trade in 2021, 2022, 2024, 2025, 2026, but it is the same edge with bigger
swings (win ~54%), so it compounds worse; 2023 bad for both.

## kalshi_spx.py (Dec 22, 2026) -- Kalshi same-day S&P close markets vs SPX options (pre-registered; NO EDGE)
1500 KXINXU daily-close markets on 33 days (Nov 2 - Dec 18 2026; public API history starts ~Nov 4), 14:00 ET bid/ask
vs options-implied P(close >= K) from cached SPXW quotes. Kalshi mid tracks the options odds within ~1 cent in every
bucket (e.g. 0.240 vs 0.236, 0.505 vs 0.496, 0.912 vs 0.908) -> Kalshi is priced off the options market; no
favorite-longshot gap vs fair. Trades with >= 5c edge after fees: 58, -5.5% per $ (day t -0.7) -> no edge.
(Realised frequencies sat below both in this short window = the market's drift after 14:00, not mispricing.)
Note: first run had a closure bug (all days used the last day's options book); fixed before reading results.

## xsp_skip2.py (Dec 22, 2026) -- premium-richness and skew skip signals (pre-registered; all three FAIL)
1002 live-rule XSP trades 2019-26. Thresholds from DEV only; pass = growth up at 15% in both holdouts + skipped < kept in DEV.
RICH_TODAY (straddle vs today's 5-min realised vol): DEV +211 -> +199%/yr; A +86 -> +230%/yr (but skips 62% of A days:
  the measure drifted); B -21 -> -22%. Fails (B, DEV).
RICH_PAST (straddle vs prior 20 days' afternoon moves): backwards -- skipped days did BETTER in all periods. Fails.
SKEW (put vs call premium at the short strikes): DEV +211 -> +14%; A +86 -> +170%; B flat. Fails (DEV).
Correlation with the trade result: -0.06 / -0.10 / -0.01. Condor skip trials now ~16.
OI (dealer pinning) data: Databento OPRA statistics ~$0.01/day per root in a morning window (~$10 per root for 2023-26).

## pin_test.py (Dec 22, 2026) -- dealer gamma (GEX) from same-day SPXW open interest as a skip (pre-registered; PASSES, provisional)
Databento OPRA statistics OI (pre-open), 928 days 2023-03..2026-12, $9.88. Signal NET_GEX = sum dollar-gamma x (call OI -
put OI) / sum dollar-gamma x (call+put OI) at 14:00 ET (gamma from 14:00 implied vols, T = 2h). Live rule on SPX
(quarter-spread fills, fees). Threshold = P1 (2023-24) 25th pct = -0.114; P2 2025-26 held out.
P1: skip 25%, skipped -9.6% vs kept +6.4%/trade; growth at 15% +12 -> +161%/yr.
P2 (held out): skip 29%, skipped -5.0% vs kept +8.1%; growth +109 -> +260%/yr; losers caught 43/121 for 55 winners.
PIN (OI share within +/-0.25% of spot) also passes but weaker (P2 +109 -> +149%).
Robustness (diagnostics after the pass): improves every year (2023 -45 -> +134, 2024 +94 -> +188, 2025 +73 -> +126,
2026 +155 -> +494%/yr); every cutoff 10-40th pct helps in both periods (t 1-2 each); quintiles monotone in result
(-3.2, +0.9, +3.3, +4.3, +11.5%/trade) AND in mechanism (afternoon move 0.99 -> 0.74x the straddle from low to high GEX:
dealer long-gamma days pin, short-gamma days run). corr with range ratio -0.16 (mostly new information).
Caveats: ~18 condor skip trials; one holdout period; individual t ~1-2 (the monotone quintiles + every-year + mechanism are
the stronger evidence); tested on SPX, live trade is XSP (same index).
Live data: Tradier sandbox chains return same-day SPXW open_interest + greeks (checked Dec 22: 466 of 576 Dec-23 contracts
with OI, total 166k) -> free live source. To verify: Tradier OI vs Databento OI on the same day.

## lever_meta.py (Dec 22, 2026) -- does WATCHING levers on rolling 12/18/24-month windows pay? (pre-registered; NO)
Flag rule: lever ON for a month only if it raised growth over the trailing 12, 18 AND 24 months and not hurt over all
history. XSP 2021-09..2026-10 (61 months, base = range rule): watch-and-switch +19%/yr vs base +44%/yr; rich_today flagged
17 months (helped 4, hurt 9), skew 5 (2/2). SPX 2025-05..2026-12 (base = range + gamma): nothing ever flagged.
-> Switching on recent performance loses (flags light up as a lever's good stretch ends). Lever watch kept as a
report line only (skew, rich_today, pin logged daily in the ledger since Dec 23; no trading effect).
Combination diagnostic (pin_test MODE=combo, SPX 2023-26, growth/yr at 15%): gamma only +161 / +260 (2023-24 / 2025-26);
gamma+skew +109 / +337; gamma+pin +107 / +232; gamma+rich +112 / +103; all four +120 / +133. Gamma alone is the only
version strong in every year.

## Charm / vanna on top of gamma (Dec 22, 2026; pin_test MODE=greeks, xsp_skip2 MODE=gexgreeks; pre-registered strict bar; FAIL)
Skip if |CHARM| or |VANNA| (dealer-convention imbalance, from same-day SPXW OI) in the top 25% of 2023-24 days, on top of
the live gamma rule. Bar: beat gamma-only in P1 and P2 on SPX and XSP, skipped < kept, positive mechanism.
|charm|: SPX +161 -> +145 / +260 -> +272%/yr; XSP +119 -> +202 / +288 -> +153 (XSP P2 skipped days +13.2% vs kept +7.3%).
|vanna|: SPX +161 -> +208 / +260 -> +246; XSP +119 -> +317 / +288 -> +148 (P2 skipped +12.5% vs kept +7.4%).
Mechanism corr with afternoon move: charm +0.07, vanna +0.12 (weak). Both help 2023-24, hurt 2025-26 -> fail. ~20 trials.

## weekly_condor.py (Dec 29, 2026) -- weekly iron condors, Mon 14:00 ET -> Friday (pre-registered; all FAIL)
171 weeks Apr 2023 - Dec 2026, $19.70. Shorts spot -/+ k x weekly straddle, wings w x straddle, quarter-spread fills, fees.
XSP (hold to cash settlement): every variant negative in both periods, -5.6% to -9.7%/trade, 15% stake -47% to -70%/yr.
SPX: -5.5% to -9.4% (2023-24), -1.4% to -4.0% (2025-26). Kelly ~0 everywhere.
SPY (closed Fri 15:30, dividend weeks skipped): 2023-24 -5.3% to -6.4%/trade. 2025-26 column unreliable (most Friday exit
quotes missing -> n 5-23) and the hold-to-close reference is broken (5-min SPY bars are dividend-adjusted) -- neither used.
Read: no weekly edge after costs on any of the three; the 0DTE edge is specific to the last two hours of the day.

## moonshot.py (Dec 30, 2026) -- ex-ante model for stocks that double within 12 months (pre-registered; PASSES, provisional)
Listed + delisted daily bars 2016-26, month-end cohorts 2017-01..2025-11, universe px >= $1 and 20d median $vol >= $500k
(534,775 stock-months, base rate 4.2% double). HistGradientBoosting, walk-forward by year 2020-25 (train windows end before
the test year). Basket = top 20 predicted each month, held 12 months, 1% round-trip cost.
2020-22: top-20 +49.2% 12m (SPY +14.0%, universe +12.7%, bottom-20 -1.1%); hit rate 20.1% vs 5.9% (3.4x); AUC 0.80.
2023-25: top-20 +56.4% (SPY +21.3%, universe +14.5%, bottom-20 +5.9%); hit 21.7% vs 4.4% (5.0x); AUC 0.82.
By year: 2020 +149 (SPY +36), 2021 +2 (-2), 2022 -4 (+8), 2023 +40 (+28), 2024 +56 (+16), 2025 +74 (+19).
Checks: capped at +300% per stock still +33% / +32%; without the top 1% of picks +37% / +42%; median pick +2% / -1%;
19% / 26% of picks lose > 50%; 28% of monthly cohorts lose money (worst -57%). NOT "buy volatility": top-20 by vol60 alone
-10% / -37%; 12-1 momentum top-20 +14% / +21%. Picks: median price ~$4 (56% under $5), beaten down (negative 12-1),
volatile; biggest winners real (RGTI, QBTS, ACRS, RIOT, CVNA, SMR, ERAS). Feature importance: vol60 >> max21, price,
52w low/high. Open issues before any money: leveraged ETFs in the universe (SOXL), costs on sub-$5 names likely > 1%,
12 overlapping sleeves x 20 names = 240 positions (shorter holds untested), delisting returns at last print.
Robustness round (moonshot_robust.py, pre-registered; PRIMARY FAILS): ETF-like products removed (153,887 of 534,775 rows),
compounded growth with periodic rebalancing, costs 1% / 3%. PRIMARY top 20, 3-month hold, 3% cost: 2020-22 -1.5%/yr
(SPY +14.6%, DD -64%), 2023-25 +23.8% (SPY +21.0%). 1-month holds die on costs. Best: 12-month hold, top 20, 3% cost
+18.6% / +31.6% a year (SPY +12.3% / +21.2%), DD ~-40%. The first round's +49/+56% was the arithmetic average of
overlapping 12-month cohorts (with leveraged ETFs in); compounded, the edge is +6 to +10 points a year over SPY at best.
Round 2 (moonshot2.py, pre-registered; FAILS). FIX: round 1's price filter and log-price feature used split-ADJUSTED
prices, which inflate the past price of stocks that later reverse-split (adj/raw > 1,000x on 1% of rows) -> look-ahead
bias. Raw prices now; ETFs out. DEV 2020-22 (top 20, 3% cost, compounded/yr; SPY +14.6%): round-1 features A/L12 -16.1%,
A/L3 -4.1%; +fundamentals B/L12 -4.3%, B/L3 +10.3% (best); +filings C -11 to -14%; all D -11 to -16%. Selected B/L3 ->
FINAL 2023-25 once: 3m hold +23.2% (SPY +21.0%), 6m +33.2% (SPY +21.3%), 12m +21.3% (SPY +21.2%); doubling hit rate
16.7% vs 6.1% base. Read: the model ranks doublers 2.5-3x better than chance, but the basket does not beat SPY after
realistic costs; most of round 1's apparent edge was the adjusted-price look-ahead plus leveraged ETFs.
Round 3 (moonshot3.py, pre-registered; FAILS): round-2 B/L3 picks, top 40 -> vetoes -> first 20, 3m hold, 3% cost.
Compounded/yr, DEV 2022-23 | RECHECK 2024-25 | FRESH 2026 (Jan-Aug cohorts, never used before); SPY +9.0 | +16.9 | +27.7:
none -10.6 | +20.1 | -15.5; CNN collapse veto (top 20%) +5.0 | +34.5 | -18.6 (selected); dilution veto -6.7 | +15.1 | -28.8;
CNN+dilution -3.3 | +35.6 | -29.6; + LLM-negative 8-K veto -3.3 | +34.0 | -23.0. The CNN veto clearly improves the basket
(avg 3m pick +5.4% -> +9.2%) but the basket still trails SPY in DEV and badly in the clean 2026 test.

## Magnet-centred condor (Dec 30, 2026; pin_test MODE=magnet; pre-registered; FAILS)
Live rule on SPX 2023-26 (477 days). Magnet = strike within 1% of spot with max gamma x (call+put OI) at 14:00. Condor
re-centred on the magnet when within half a straddle (21% of days; median offset 3.7 pts vs straddle 10.4).
Mechanism: close no nearer the magnet than the 14:00 spot (9.30 vs 8.96 pts); slope of (close-spot) on (magnet-spot)
+0.36 (t 1.2) -- at most a weak pull. Growth at 15%: 2023-24 +148 -> +101%/yr; 2025-26 +205 -> +201%. Net gamma (how
much dealers dampen moves) matters; WHERE the open interest sits does not predict where the close lands.

## Per-day condor chooser (Dec 30, 2026; research/chooser.py via xsp_skip2 MODE=chooser; pre-registered; FAILS)
Scale model of the afternoon move (log|z| on range, straddle/spot, premium vs today's realised vol, skew) x training
days' standardised moves; each day pick the max expected-log-growth condor from 75 shapes (kp, kc 0.25-1.25; $1/$2/$3
wings) or none. Walk-forward by year; effective test years 2023-26 (earlier years too few XSP days to train).
Growth at 15% vs the live rule: 2023 -87 vs -78%/yr; 2024 +53 vs +347; 2025 +130 vs +45; 2026 +266 vs +124.
2023-24 worse, 2025-26 better -> inconsistent, fails. It leaned to very near put shorts (k 0.25 on 56-78% of picks)
and wide wings in 2025-26 -- a model chasing the latest regime rather than a stable improvement.

## Megacap-earnings lean-in (Dec 30, 2026; xsp_skip2 MODE=earn; pre-registered; FAILS)
Afternoons when AAPL/MSFT/NVDA/AMZN/GOOGL/META/TSLA/AVGO report after 16:00 ET. Live rule: 2019-23 +15.3%/trade (n 34, win
79%) vs -1.2% other days (t 2.6); 2024-26 +3.6% (n 53) vs +5.0% (t -0.2). Premium not richer in 2019-23 (0.96x vs 0.97x of
the prior 20-day median), slightly richer in 2024-26 (1.04x) but no better. Lean-in (20% on those days) lowers growth in
2024-26. Strong in one period only -> no rule.

## Fed-day 15:00 "crush" condor (Dec 30, 2026; xsp_skip2 MODE=fomc15; pre-registered; FAILS)
Fed decision days, condor sold at 15:00 ET (shorts 1.0 straddle out, $3 wings), no range skip. 2019-23 -9.5%/trade (n 9),
2024-26 +10.3% (n 16, win 88%); same trade on other days ~0%. The live 14:00 trade on Fed days: -43.2% (2019-23) / +6.8%
(2024-26) -- the Fed-day skip has protected against the bad era. Too few days and opposite signs -> no rule; logged.

## Bond / dollar stress skip (Dec 30, 2026; xsp_skip2 MODE=bonds; pre-registered; FAILS)
TLT or UUP 9:30-14:00 range >= 1.5x its prior 20-day mean range (8-10% of days). Live rule on stress days: +1.7%/trade
(2019-23) and +7.4% (2024-26) vs ~0.0% / +4.6% other days -- stress days were BETTER. Corr with |result| +0.07 / +0.04.

## Skip-rule interactions (Dec 30, 2026; pin_test MODE=override; pre-registered; both FAIL)
SPX 2023-26, 669 days with OI. Override A (no range skip when net_gex in its top quarter, >= +0.503): adds back 6 days;
2023-24 +148 -> +126%/yr (the 1 added day -100%), 2025-26 +205 -> +247% (5 days +34.9%). Override B (no gamma skip when
range in bottom quarter, <= 0.53): adds 21 days; 2023-24 +148 -> +78% (13 days -27.7%), 2025-26 +205 -> +210%.
Range x gamma table (mean/trade, n): negative-gamma days lose in EVERY range bucket (-9.2% / -5.5% / -5.2% / -19.4%);
positive gamma wins in every bucket incl. range >= 1.4 (+9.0%, n 11). -> The two rules act independently; gamma is the
dominant one; no interaction beats plain OR logic.

### Dec 30, 2026: three more pre-registered ideas, all fail

- **Leveraged-ETF close flow** (`research/letf_close.py`): on days SPY had moved ≥1% by 3:30, trading 3:30–4:00 in that direction made −0.1 / −0.6 bp per trade (t −0.2). Fails.
- **S&P 500 addition front-running** (`research/sp500_adds.py`): the top 20 profitable non-members by market cap were added within 3 months 3.9× (2018–21) and 5.9× (2022–26) as often as the top-200 base rate, but the basket made +13.2% vs SPY +15.7% and +13.6% vs +13.2% a year. The prediction works, but the trade doesn't. Fails.
- **Turn-of-month timing for the core book** (`research/turn_of_month.py`): SPY on turn-of-month days made +8.6 vs +5.8 bp/day (2016–20) and +5.5 vs +5.9 bp/day (2021–26); pooled t 0.2. Those days are 19% of all days and earned 22% of the return. Tilting the 80/20 book cut return by about 3.5 points a year for no Sharpe gain. Fails: the effect has disappeared.
- **Claude 8-K desk:** already covered by the October LLM filing study (bad news drifts, good news is priced by the open; the contract-win long went into Contract-10, now off).
- **Biotech run-up into PDUFA dates** (`research/pdufa_runup.py`): 563 tradeable FDA decision dates known ≥35 days ahead (from SEC filings). Buying 30 days before and selling the day before, vs XBI after 0.6% cost: 2016–20 mean +1.8% (t 0.8, median −2.5%, 40% win); 2021–26 mean +0.7% (t 0.6, median −1.5%, 46% win). Fails: the run-up is a lottery (a few big winners, most lose). Holding through the decision: −2.5% / −2.8% mean over the next 5 days in both periods ("sell the news", consistent with the October 8-K finding that positive clinical news fades).
- **Biotech drift after a PDUFA date is first announced** (`research/pdufa_announce.py`): buy the day after the first 8-K naming the date, hold ~4 weeks (exit before the decision), vs XBI after cost: 2016–20 −1.0% (n 93, 45% win), 2021–26 −1.5% (n 270, t −2.0, 44% win). The announcement day itself averages only +0.3% / +0.8%: assigning a date is barely news. Fails; if anything these stocks lag XBI afterwards (financing usually follows).
- **Day-trading good biotech news** (`research/bio_daytrade.py`): Claude-judged positive clinical/approval 8-Ks (biotech/medtech, 2023 – Sep 2026), buy at the first open after the filing, sell at that close, vs IWM, 0.8% cost: 2023–24 −2.28%/trade (n 616, t −5.5, 38% win); 2025–26 −1.33% (n 1,097, t −3.9, 40% win). Strong news and 10%+ gaps are no better. Fails decisively: the jump happens before the open (big-gap events gapped +40% on average) and the stock fades during the day. The mirror image (short at the open) is only about +0.5% to +1.5% before costs and borrow on these names; not tradeable in a cash account.
- **Legging into the condor 13:00–14:00** (`research/legging.py`, theta_run 52862224208, Databento $13.96): 751 range-rule days. Legging (selling a side early once spot moved 0.25× the straddle toward it) happened on 92% of days and collected a worse credit (0.568 vs 0.706 together at 13:00 / 0.677 at 14:00). Per trade: 2023–24 legged −8.2% vs together 13:00 −0.6% / 14:00 −1.6%; 2025–26 legged −3.6% vs +7.5% / +2.6%. Fails in both periods: selling the side the market moved toward means selling it cheap and then being tested. Side note (not pre-registered, no gamma filter, $2 wings): together at 13:00 beat together at 14:00 in both periods. Not acted on; Paper 2's 11:00 slot is already the live test of an earlier entry.
