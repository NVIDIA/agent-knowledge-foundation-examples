# Market analysis runbook

**Which fictional issuers deserve an analyst's attention this week, and what should be taken forward for human
review?**

The six questions below are independent: each reads the same approved inputs and none needs another's answer. Ask them
in any order, one session or one question per turn. You choose the methods and write short scripts in `scripts/`; the
components each question exercises are Auto Ontology text-to-SQL (1), your own pandas, scikit-learn and NetworkX analyses,
which run on cuDF, cuML and nx-cugraph when the machine has a GPU (2 to 4), Kumo (5), and retrieval (6).

**Ground rules for every question:** read [`RUNTIMES.md`](RUNTIMES.md) and `settings.json` first; use the approved
[`scenario.json`](scenario.json) and the files it lists, and its definitions (return convention, volatility, news
alignment, peers, prediction cutoff) before computing; cite the files, scripts and outputs behind each number; keep
observed facts, associations and predictions distinct; make no causal claim from news and returns alone; the data is
synthetic and the rules are real, so never attribute a real filing to a fictional issuer. Report a missing runtime,
service or permission as a blocker, never as an invented result. Results are proposals for human review: no trades,
orders or approvals.

**Start every run** with `python3.12 utilities/accelerate.py status --out answers/environment.json`. Run each analysis
script with `python3.12 utilities/accelerate.py run scripts/<name>.py`: when the machine has a usable GPU stack and
`settings.json` has `"gpu": "auto"`, the same script runs on RAPIDS, and the answer must say so. The data size, document
set, retrieval method and whether Auto Ontology and Kumo are used come from `settings.json`; counts such as the 36 issuers
below are for the default data.

## The questions

### 1. What do we have to work with?

> Describe the approved tables: issuers, sessions, news and peer links. Check that they reconcile, then give the
> issuer count and the 20-session median return by sector as of 2026-08-31. Ask Auto Ontology the sector question in
> business terms (text-to-SQL) and keep the SQL it generates.

**Run** `python3 utilities/ontology_ask.py "<the sector question>" --output receipts/q1-ontology.json` (the REST gateway,
token-based, so it works from any harness; an MCP client signed in to Auto Ontology is equivalent). If it reports blocked,
or `"ontology"` is `off`, compute the sector table from the CSVs yourself and say which.
**Answer with:** counts, the reconciliation counts, the sector table, and the Auto Ontology receipt. Say which numbers Auto
Ontology returned and which you computed yourself, for example the median if its SQL cannot. The sector median is the
median, across the issuers in the sector, of each issuer's 20-session return. **Reconciliation counts**, each of problems
found (all zero on clean data): `duplicate_price_keys` is price rows beyond the first for an (asset, date);
`orphan_price_rows` and `orphan_news_rows` are price and news rows whose issuer is not in `assets`;
`issuers_missing_sessions` is issuers with fewer price rows than there are sessions; `rows_after_as_of` is price rows dated
after 2026-08-31. **Checks:** keys are unique and join; every issuer has every session; returns follow the scenario
convention; no row is dated after the as-of date; Auto Ontology's numbers are checked against the CSVs.

### 2. Who led and lagged, and how did news line up with what followed?

> Among the 12 most liquid issuers, rank the 20 sessions ending 2026-08-31 by return and give each issuer's daily
> volatility. Then, for their news published from 2026-08-17 00:00 UTC through the end of 2026-08-24 (UTC), how did the
> sentiment labels line up with returns over the following five sessions? Describe the relationship without claiming
> causation.

**Answer with:** the ranking (strongest first), the volatility beside it, one row per sentiment label with item count and
mean five-session forward return, and the engine receipt. **Checks:** the universe is the 12 most liquid issuers; returns,
volatility and news alignment follow `scenario.json`; items without five later sessions are excluded from means and said
so; the sample is small and the answer says it.

### 3. Which sessions were unusual?

> Treat 2026-01-02 through 2026-06-30 as the baseline for every issuer. Which 10 issuer sessions from 2026-07-01
> through 2026-08-31 were the most unusual in return, volatility and volume, and which features made each one unusual?

**Answer with:** the method (your choice, for example per-issuer z-scores or an isolation forest), its baseline and
scoring windows, ten ranked, distinct (issuer, session) rows with their scores and the features that made each unusual,
the threshold you used to name a feature, and the engine receipt. **Checks:** the baseline ends before scoring starts;
every reported session exists; scores are described as neither forecasts nor explanations; a session that coincides with
a news item is noted as an association.

### 4. Who moves together?

> In the return-correlation network of declared peers from 2026-06-01 through 2026-08-31, which issuers are most
> central and which pairs moved most closely?

**Answer with:** the strongest pairs, strongest first, with correlations and shared-session counts (sessions on which both
issuers have a `total_return_1d` in the window); the most central issuers by PageRank (damping 0.85) over the declared-peer
graph, each link weighted by the absolute correlation of the two issuers' daily returns over the window; the method; and
the engine receipt. **Checks:** only declared peer links are used and said to be; correlations recompute from
`total_return_1d`; a link or a central position is not proof of influence.

### 5. What does a model expect next, and what supports it?

> At the 2026-08-24 close, rank the 12 most liquid issuers by the likelihood of a positive adjusted-close return over
> the next five sessions. State the cutoff, the method and what evidence supports it.

**Run** `python3.12 utilities/kumo_predict.py --output receipts/q5-kumo.json` when `"kumo"` is `on`. It builds Kumo's
relational graph from the data as of the anchor (nothing later enters any table), calls the hosted
`nvidia/kumo-relational` model and records a receipt.
**Answer with:** the anchor, horizon, the last data date used, the producer, kind `kumo`, the whole receipt, and a
probability for each issuer, highest first, copied from it. **Checks:** nothing dated after the anchor enters features,
labels or training (the file holds the following week, so the cutoff is the whole test); probabilities are valid, keyed by
issuer and equal to the receipt's; no accuracy claim without a held-out comparison. If Kumo is unavailable or off, answer
`blocked` with the reason; do not substitute another method under this question.

### 6. What do the rules require, and what should we take forward?

> What does Form 8-K Item 1.05 require a company to disclose about a material cybersecurity incident, and by when?
> Cite the text. Then recommend which issuers an analyst should review first and why.

**Run** `python3 utilities/retrieve.py --query "..." --output receipts/q6-retrieval.json` when `"retrieval"` is `nemotron`
or `bm25`; it searches the document set `settings.json` names (three rule texts, or 725 CFR sections) and records each
passage it returns. When `"retrieval"` is `none`, answer from what you know and say so.
**Answer with:** the requirement, deadline and delay conditions with citations; the sentence that gives the deadline,
copied exactly from a retrieved passage; the retrieval receipt; then a review list of 3 to 12 issuers with a rationale and
the human confirmations still pending. The rationale may draw on any of questions 1 to 5 already answered in the run, or on
the data directly. **Checks:** the deadline and its trigger are quoted from the retrieved text, not memory; no issuer is
said to have filed anything; every number traces to a cited output; the result stays PROPOSED_FOR_REVIEW.

## Save answers in a fixed shape

Besides the prose, write `answers/q1.json` ... `answers/q6.json` and `answers/environment.json`. The eval kit reads only
these. In Questions 2 to 4, `engine` is the receipt `accelerate.py run` gives the script (`ACCELERATE_ENGINE`): device,
libraries, and whether this machine could use the GPU.

| File | Shape |
|---|---|
| `environment` | the output of `accelerate.py status` |
| `q1` | `{"issuers": n, "sessions": n, "ontology": {the ontology_ask.py receipt} \| {"blocked": true, "reason"} \| {"off": true}, "reconciliation": {"duplicate_price_keys", "orphan_price_rows", "orphan_news_rows", "issuers_missing_sessions", "rows_after_as_of"}, "sectors": [{"sector", "issuers", "median_return_20s"}]}` |
| `q2` | `{"leaders": [{"asset_id", "total_return", "daily_volatility"}, ...12, strongest first], "news_reaction": [{"sentiment_label", "items", "mean_forward_return_5"}], "causal_claim": false, "engine": {...}}` |
| `q3` | `{"baseline": [start, end], "scored": [start, end], "method": "...", "top": [{"asset_id", "session", "score", "features": ["..."]}, ...10, highest score first], "not_a_forecast_or_explanation": true, "engine": {...}}` |
| `q4` | `{"top_pairs": [{"first_asset", "second_asset", "correlation", "sessions"}, ...10, strongest first], "central_assets": ["...", ...5 or more, most central first], "centrality_method": "...", "engine": {...}}` |
| `q5` | `{"anchor", "horizon_sessions", "cutoff_used" (YYYY-MM-DD), "producer", "kind": "kumo", "receipt": {the kumo_predict.py receipt}, "ranking": [{"asset_id", "probability"}, ...12, highest first]}`, or `"blocked": true, "kind": "blocked", "reason": "..."` in place of `receipt` and `ranking` |
| `q6` | `{"retrieval": {the retrieve.py receipt} \| {"blocked": true, "reason"} \| {"method": "none"}, "deadline_business_days": n, "deadline_quote": "the General Instruction B.1 sentence, copied exactly", "delay_conditions": ["..."], "citations": ["data/documents/form-8k-item-1-05.md"], "proposal": {"status": "PROPOSED_FOR_REVIEW", "review_list": ["asset_id", ...3 to 12]}}` |

## Supporting skills

Skills are snapshots in `skills/` (`prepare_run.py` copies them; `skills/loaded-skills.json` maps each guidance file to
its skill): `analytics-problem-discovery` for framing, `cudf-data-preparation`, `cuml-machine-learning` and
`cugraph-graph-analysis` for Questions 1 to 4, and `kumo-prediction` for Question 5. No package installs or provisioning
without permission. Record the library, model or service that actually produced each number in the run outputs.
