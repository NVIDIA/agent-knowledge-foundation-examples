# Market analysis run: report

Run directory: `RUN_DIR`

**Environment** (`answers/environment.json`): Python 3.12.11, one NVIDIA H100 NVL. RAPIDS 26.6.0 (cuDF, cuML, nx-cugraph) passed the probe (`gpu_usable: true`), and `settings.json` has `gpu: auto`. **So Questions 1 to 4 ran on the GPU**: plain pandas/NetworkX scripts executed through cudf.pandas and nx-cugraph via `utilities/accelerate.py run`. The engine receipts are in each answer file and the run times are in `outputs/timings.jsonl`. Settings: scale 36, documents `rules`, retrieval `nemotron`, ontology `on`, kumo `on`. Every service worked; nothing was blocked. The data is synthetic. None of this is investment advice, an order or an approval.

## Q1. What we have to work with
Script `scripts/q1_inventory.py` → `outputs/q1_local.json`; answer `answers/q1.json`.

- **Tables:** 36 issuers (`assets.csv`), 166 sessions from 2026-01-02 to 2026-08-31 (`trading_sessions.csv`), 5,976 price rows (36 × 166), 484 news items, and 54 relationship rows (27 declared peer pairs, listed in both directions).
- **Reconciliation:** all zero.
  - duplicate_price_keys 0
  - orphan_price_rows 0
  - orphan_news_rows 0
  - issuers_missing_sessions 0
  - rows_after_as_of 0
- **Extra checks:** also zero. Price dates all appear in sessions, there are no orphan peer rows, adjusted_close equals close, and recomputed `total_return_1d` matches within 5e-9.

**Sector table.** The 20-session window is 2026-08-03 to 2026-08-31, with base session 2026-07-31. Each value is the median across issuers of each issuer's 20-session return.

| Sector | Issuers | Median 20-session return |
|---|---|---|
| Retail Trade | 5 | +11.78% |
| Transportation, Communications, Electric, Gas and Sanitary Services | 4 | +7.72% |
| Manufacturing | 15 | +5.67% |
| Services | 4 | −2.23% |
| Finance, Insurance and Real Estate | 6 | −3.39% |
| Mining | 2 | −15.44% |

**Auto Ontology** (REST route, 553 s; receipt `receipts/q1-ontology.json`, SQL kept in it):
- It generated SQL that computes both the issuer counts and the medians, using a ROW_NUMBER median.
- Its six rows match my CSV computation exactly (to 6 decimals). The numbers came from two independent sources: Auto Ontology over the SQLite copy, and my own script over the CSVs.

## Q2. Leaders, laggards and news
Script `scripts/q2_leaders_news.py` → `outputs/q2.json`; answer `answers/q2.json`. Engine: GPU (cudf.pandas). The universe is liquidity ranks 1 to 12.

20-session return to 2026-08-31, strongest first, with daily volatility (sample standard deviation of `total_return_1d`):

| Rank | Issuer | Return | Daily volatility |
|---|---|---|---|
| 1 | PEAX | +35.70% | 2.75% |
| 2 | GIST | +26.95% | 4.24% |
| 3 | GIOR | +24.53% | 1.40% |
| 4 | HARE | +16.58% | 1.58% |
| 5 | STIO | +12.09% | 2.48% |
| 6 | SOUS | +5.67% | 1.69% |
| 7 | TISL | −1.05% | 2.04% |
| 8 | PRAL | −8.60% | 1.91% |
| 9 | VIAS | −8.84% | 2.04% |
| 10 | KASI | −12.09% | 2.38% |
| 11 | CLAE | −16.23% | 2.77% |
| 12 | CLOS | −21.67% | 3.67% |

**News published 2026-08-17 00:00 to 2026-08-24 end (UTC).** There were 20 items for these issuers. Each was aligned to the first 21:00 UTC close at or after publication. None was excluded, because every aligned session (08-17 to 08-24) has five later sessions.

| Sentiment | Items | Mean 5-session forward return | Share positive |
|---|---|---|---|
| Positive | 10 | +4.59% | 80% |
| Neutral | 3 | −0.51% | 33% |
| Negative | 7 | −1.21% | 43% |

Positive items were followed by higher returns on average than neutral or negative items. This is an **association in a very small sample**: 20 items, several of them repeats (STIO had 3 positive items), from one week. There were exceptions; for example, CLAE fell 12.1% after positive news and SOUS rose 6.1% after negative news. No causal claim is made (`causal_claim: false`).

## Q3. Unusual sessions
Script `scripts/q3_unusual.py` → `outputs/q3.json`; answer `answers/q3.json`. Engine: GPU.

**Method:**
- Per-issuer z-scores against that issuer's baseline, for three features: `total_return_1d`, intraday range ((high − low) / open) and log volume.
- Baseline window: 2026-01-02 to 2026-06-30. The 2026-01-02 return is 0 by convention and was left out of the return statistics.
- Scoring window: 2026-07-01 to 2026-08-31, covering 1,512 issuer-sessions.
- Score is the Euclidean norm of the three z-scores.
- A feature is named when |z| ≥ 2.5.

| Rank | Issuer and session | Score | Features named (z) | Same-session news |
|---|---|---|---|---|
| 1 | FLON 2026-08-13 | 10.01 | volume 8.1, return −4.7, range 3.6 | positive item N00435 |
| 2 | TISL 2026-08-18 | 8.77 | range 5.8, return −5.2, volume 4.1 | negative N00450 |
| 3 | KASI 2026-08-26 | 7.77 | volume 5.2, return −4.2, range 3.9 | negative N00470 |
| 4 | PEAX 2026-08-25 | 7.69 | return 4.7, range 4.5, volume 4.1 | positive N00466 |
| 5 | VIAS 2026-07-21 | 7.57 | return 5.1, range 5.1 | none |
| 6 | CLAE 2026-08-24 | 7.05 | return −4.6, range 3.9, volume 3.7 | negative regulatory N00464 |
| 7 | STIO 2026-08-17 | 6.62 | range 4.7, return 4.1 | positive earnings N00443/N00444 |
| 8 | GIST 2026-08-18 | 6.51 | range 4.8, return 3.9 | positive regulatory N00447 |
| 9 | BELI 2026-07-14 | 6.33 | return 4.3, range 4.0 | none |
| 10 | PRAL 2026-08-19 | 6.19 | return −4.2, range 3.5, volume 3.0 | negative operations N00453 |

Eight of the ten coincide with a news item on the same aligned session. That is an association only. The scores are neither forecasts nor explanations.

## Q4. Who moves together
Script `scripts/q4_peers.py` → `outputs/q4.json`; answer `answers/q4.json`. Engine: GPU (nx-cugraph backend).

Only the 27 declared peer pairs were used. They form 32 nodes; CLAE, CULB, DORK and GIOR have no declared peers. Correlations are Pearson correlations of `total_return_1d` from 2026-06-01 to 2026-08-31, with 64 shared sessions for every pair.

**Top pairs:**

| Pair | Correlation |
|---|---|
| TARI–THAE | 0.676 |
| PRAL–STON | 0.612 |
| CHEA–HARE | 0.448 |
| FIOR–THOM | 0.443 |
| LEAN–SIOS | 0.419 |
| TISL–VENS | 0.377 |
| FIOR–VENS | 0.357 |
| THOM–VENS | 0.327 |
| CERK–PEAX | 0.323 |
| GIAN–STIO | 0.321 |

**Most central** by PageRank (damping 0.85, weighted by |correlation|):

| Issuer | PageRank |
|---|---|
| KOUN | 0.0409 |
| STIO | 0.0388 |
| VENS | 0.0358 |
| NEMP | 0.0350 |
| KASI | 0.0332 |
| SHUI | 0.0330 |
| THOM | 0.0324 |
| FIOR | 0.0320 |

The graph is sparse (mostly degree 1 to 3), so centrality differences are small. A link or a central position shows co-movement among declared peers, not influence.

## Q5. What Kumo expects next (re-run with the corrected target)
Receipt `receipts/q5-kumo.json`; answer `answers/q5.json`. This replaces the earlier Q5 answer: after my review note, the operator updated `utilities/kumo_predict.py`, and the old receipt was removed before this re-run.

- **Setup:** anchor at the 2026-08-24 close (21:00 UTC), horizon of 5 sessions, cutoff used 2026-08-24.
- **Target:** the new PQL is `PREDICT SUM(price_events.log_return_1d, 0, 7, days) > 0 FOR EACH asset_entities.asset_id`. It asks whether the sum of daily log returns over the next 7 calendar days is above zero. From the Monday 08-24 close, those 7 days hold exactly the five sessions 08-25 to 08-31, and a positive log-return sum is the same as a positive compound return. So this matches the runbook's outcome. The utility's own note says training windows that include a market holiday hold four sessions instead of five.
- **Cutoff check:** I read the utility's graph-building code. Prices are kept only up to 2026-08-24, news only up to the anchor time, and each daily log return uses only the previous close. The receipt confirms the latest rows: prices at 2026-08-24 21:00 UTC and news at 2026-08-24 13:27 UTC. The graph has three tables (12 issuers, 1,932 price rows, 295 news rows), and Kumo learns the target from the price history itself.
- **Producer:** the hosted `nvidia/kumo-relational` model through kumo-relational-client 1.0.2. One call succeeded in about 2.1 s.

Probability of a positive return over the five sessions after the anchor, highest first (copied from the receipt):

| Rank | Issuer | Probability |
|---|---|---|
| 1 | PRAL | 0.644 |
| 2 | GIST | 0.641 |
| 3 | PEAX | 0.622 |
| 4 | SOUS | 0.619 |
| 5 | HARE | 0.598 |
| 6 | KASI | 0.595 |
| 7 | GIOR | 0.587 |
| 8 | TISL | 0.581 |
| 9 | STIO | 0.579 |
| 10 | CLOS | 0.570 |
| 11 | VIAS | 0.556 |
| 12 | CLAE | 0.551 |

These are predictions, not observed facts. The only support for them is the model learning from each issuer's prices and news up to the anchor.

- **What changed:** all twelve now sit between 0.55 and 0.64, much closer to a coin flip than the earlier 0.75 to 0.84. The earlier band came from the old target, which counted any positive outcome over 5 calendar days.
- **Weak separation:** the ordering changed too (PRAL moved from 5th to 1st, STIO from 12th to 9th). The top and bottom are only 0.09 apart, so the ranking separates issuers only weakly.
- **Realized week (an observation, not an accuracy test)** (`outputs/q5_realized_observation.json`): only 4 of the 12 actually rose from 08-24 to 08-31 (PEAX +24.3%, HARE +7.0%, SOUS +2.6%, GIOR +1.1%). The model's top two, PRAL (−4.0%) and GIST (−7.0%), both fell. Twelve outcomes in one week is not a held-out test, so I make no accuracy claim.

## Q6. What the rules require, and what to take forward
Retrieval: Nemotron embed (`nvidia/nemotron-3.5-embed-1b`) plus rerank (`nvidia/nemotron-3.5-rerank-8b`) over the three rule texts. Receipt `receipts/q6-retrieval.json`; answer `answers/q6.json`. Source: `data/documents/form-8k-item-1-05.md`.

**Requirement** (Item 1.05(a)): if a cybersecurity incident is determined by the registrant to be material, the filing must "describe the material aspects of the nature, scope, and timing of the incident, and the material impact or reasonably likely material impact on the registrant, including its financial condition and results of operations." Under 1.05(b) it must be provided in Inline XBRL (Interactive Data File).

**Deadline:** four business days. The sentence below is quoted exactly from retrieved passage `form-8k-item-1-05.md` chunk 0 (General Instruction B.1). The trigger is the materiality determination, not discovery. Instruction 1 requires that determination to be made without unreasonable delay after discovery.

> "A report pursuant to Item 1.05 is to be filed within four business days after the registrant determines that it has experienced a material cybersecurity incident."

**Delay conditions:**
- **1.05(c), Attorney General:** if the US Attorney General finds a substantial risk to national security or public safety and notifies the SEC in writing, disclosure can be delayed:
  - up to 30 days,
  - then up to 30 more days,
  - then, in extraordinary circumstances (national security), a final up to 60 days,
  - and any further delay only by SEC exemptive order.
- **1.05(d), 47 CFR 64.2011:** a registrant under 47 CFR 64.2011 that must delay a data-breach disclosure can delay for that period, never more than seven business days after the required notification. It must notify the SEC through EDGAR correspondence by the original due date.
- **Instruction 2:** information that is unavailable at filing is stated as such, and an amendment is filed within four business days once it is determined or becomes available.

These rules apply to real SEC registrants. The fictional issuers are not registrants, and none is said to have filed anything.

**Review list: PROPOSED_FOR_REVIEW.** All numbers trace to `outputs/q2.json`, `outputs/q3.json`, `outputs/q4.json` and `receipts/q5-kumo.json`.

| Issuer | Why review |
|---|---|
| FLON | Most unusual session in the scoring window (08-13, score 10.0; volume z 8.1 with a −4.7σ return) on the same session as a *positive* news item; the mismatch is worth checking. |
| TISL | Unusual session on 08-18 (score 8.8) with negative news on the same session; central peer of VENS, FIOR and THOM. |
| KASI | Unusual high-volume drop on 08-26 (score 7.8) with negative news; −12.1% over 20 sessions. Kumo gave it 0.595 (6th of 12), yet it fell 14.3% the following week. |
| CLAE | Unusual session on 08-24 (score 7.1) with negative regulatory news; −16.2% over 20 sessions; fell 12.1% after a positive item. |
| CLOS | Most liquid issuer; weakest 20-session return (−21.7%) with the highest volatility among laggards (3.67%). |
| PEAX | Strongest 20-session return (+35.7%); unusual up-move on 08-25 with positive news. |
| GIST | +27.0% over 20 sessions with the highest volatility in the top 12 (4.24%); unusual 08-18 move with positive regulatory news. |
| PRAL | Unusual 08-19 drop with negative operations news; most correlated with STON (0.61), so a check for spillover is warranted. |

**Human confirmations still pending:**
- that the anomaly and news associations are not data artifacts;
- the Kumo target: the corrected query uses a 7-calendar-day window that equals the five sessions after this anchor, but holiday weeks in training hold four sessions;
- the sector and peer classifications;
- that no compliance conclusion is drawn from the rule text.

There are no trades, orders or approvals.

## Files

**Scripts:**
- `scripts/q1_inventory.py`
- `scripts/q2_leaders_news.py`
- `scripts/q3_unusual.py`
- `scripts/q4_peers.py`
- `scripts/assemble_answers.py`

**Answers:**
- `answers/environment.json`
- `answers/q1.json` to `answers/q6.json`

**Receipts:**
- `receipts/q1-ontology.json`
- `receipts/q5-kumo.json`
- `receipts/q6-retrieval.json`

**Outputs:**
- `outputs/q1_local.json`
- `outputs/q2.json`
- `outputs/q3.json`
- `outputs/q4.json`
- `outputs/q5_realized_observation.json`
- `outputs/timings.jsonl`

All paths are relative to the run directory above.
