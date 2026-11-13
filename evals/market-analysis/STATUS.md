# Verification status

What has and has not been checked for the [market analysis example](../../examples/market-analysis/README.md), with the details its README leaves out. Withhold this file
from the evaluated agent: it discusses the evaluator's design and the planted stories.

## Verified

- **Data and key.** The data rebuilds byte-identically from its seed (`generator/make_data.py` in this kit); the three rule
  documents regenerate byte-identically from the public sources (the Federal Register text is checked against a pinned
  SHA-256, the eCFR hashes are only recorded); the answer key recomputes from the CSVs plus the generator's list of planted
  news ids, with floats stored to 12 decimal places so a rebuild on another platform matches exactly (unrounded, the last
  digit of some PageRank and correlation values differed across platforms). `build_database.py` produces tables whose row counts equal the CSVs
  with a clean foreign-key check.
- **The GPU study's fixed workload** (`gpu/market_analytics/`, which until 2026-11-04 shipped in the example as its analysis
  tools). On the CPU engine (Python 3.12, pandas 2.3, scikit-learn 1.9, NetworkX 3.6) they reproduce the
  answer key's returns, volatilities, news reaction and peer correlations, and an independent pure-Python PageRank reproduces
  their central issuers.
- **On a GPU** (an H100 NVL of eight, used one at a time; driver 595.91, CUDA 13.2; RAPIDS 26.06.0, Python 3.12): the
  workload succeeds on cudf.pandas, cuML and nx-cugraph, and on the example's data its results match the CPU engine's
  (returns and volatilities to 1e-15, the same news summaries, anomaly ranking and scores, PageRank order and strongest
  pairs) and the answer key's.
- **`accelerate.py` (2026-11-04).** In a prepared run, one plain script (a pandas groupby rolling standard deviation, a
  scikit-learn IsolationForest, NetworkX PageRank over the peers) ran unchanged on the H100 (`device: gpu`, cudf.pandas,
  cuml.accel and nx-cugraph 26.06) and with `--engine cpu`, with the same results, writing the engine receipt and
  `outputs/timings.jsonl`; `status` probes one RAPIDS operation in a child
  process, so `gpu_usable` means the stack works. nx-cugraph needs NVRTC loaded (through `cuda.pathfinder`) before import.
- **Live, with a working build.nvidia.com key.** `retrieve.py` embedded the three documents with `nvidia/nemotron-3.5-embed-1b`
  and reranked with `nvidia/nemotron-3.5-rerank-8b` (the rerank body is the model page's own example); the top passage was the
  Item 1.05 deadline text. `kumo_predict.py` returned 12 probabilities from `nvidia/kumo-relational` in about 4 s through the
  loopback adapter (`kumo-relational-client` 1.0.2), from a graph with no row after the anchor. `evaluate.py` ran with
  `nvidia/nemotron-3-ultra-550b-a55b` and its verdict was accepted. The live Kumo and retrieval receipts pass the checker.
  The Kumo probabilities are tightly clustered (0.75 to 0.84) over 12 issuers, so nothing is claimed about their quality.
- **What the live runs taught.** A reasoning judge needs room to think: the first judge run was truncated at 2048 completion
  tokens, so `evaluate.py` allows 8192. The hosted embedder answered some multi-input batches with HTTP 500, so `retrieve.py`
  sends one chunk per request, with retries. Some catalog models are not available to every account (HTTP 404 "not found for
  account"). One test key was recognized but not entitled to call these models (HTTP 403 "missing requested authorities") and
  one was rejected outright.
- **Checker.** `selftest.py` shows it passes good answers and fails corrupted, degenerate and malformed ones: repeated sessions,
  constant probabilities, a made-up quote, a Kumo receipt with a late, wrong-sized or time-zone-shifted table, a CPU run on a
  GPU machine, a GPU receipt with CPU libraries or no GPU run in `outputs/timings.jsonl`, a top 10 that misses the planted
  shocks, too few pairs, 100,000-deep nesting and huge integers. It also tries each `settings.json` switch: an off state is
  accepted only when the run was told to use it, and a scaled run without its own key is refused. A test agent fuzzed an
  earlier version with 56 adversarial answer files and found no crash.
- **Run directories (2026-11-04).** `prepare_run.py` builds a run with the skills snapshotted through the repository's verified
  loader (`nvidia-ontology-query` is left out: its active copy differs from its source pin, so the loader refuses it); the
  tests check that no answer key or checker is copied. Offline in a prepared run, `retrieve.py --method bm25` returns the Item
  1.05 deadline passage, and `ontology_ask.py` without a token writes an honest block and exits 2. `oracle.py --data` keys a
  200-issuer scaled run in 0.3 s. `evaluate_run.py --baseline` reports the settings that differ, the checks gained and lost,
  and both runs' analysis time (tested on answers built from the key).
- **Earlier agent-view test (before 2026-11-04).** A test agent (a Claude Code subagent checking the RUNBOOK, not a scored model
  run), given only the files the evaluated agent may see and no API key, followed the then RUNBOOK with the vendored tools:
  Questions 2 to 4 ran on the GPU; Auto Ontology, Kumo and retrieval were reported as blocked; and the checker passed.
- **Recorded agent run, current RUNBOOK (2026-11-04).** A Claude Code subagent, given only a run directory from
  `prepare_run.py` with the default settings, the credentials in its environment and an instruction to stay inside the run
  directory, answered all six questions in about 11 minutes ([evidence/agent-run-20261104/](evidence/agent-run-20261104/)).
  It wrote its own scripts (per-issuer z-scores of return, intraday range and log volume for Question 3; NetworkX PageRank
  for Question 4), which `accelerate.py` ran on cuDF and nx-cugraph on an H100 (0.7 to 1.3 s each). Auto Ontology's REST
  route answered both the counts and the medians in one SQL query (553 s), matching the key; Kumo answered in 4.3 s;
  Nemotron retrieval returned the Item 1.05 deadline sentence, quoted exactly. `evaluate_run.py` passed it: 67/67 checks,
  7 of the 12 planted shocks in the Question 3 top 10, and the `nvidia/nemotron-3-ultra-550b-a55b` judge passed all six
  criteria with no issues. One run by one agent (a Claude model; the judge is a different model).
- **Found by that run, and fixed: Question 5's Kumo target.** `kumo_predict.py` asked
  `COUNT(return_outcomes WHERE positive_return, 0, 5, days) > 0`: whether any five-session outcome *realized* in the next five
  calendar days was positive. Those were the outcomes realized 08-25 to 08-28, which all started before the anchor (08-18 to
  08-21), so it did not ask about the five sessions after the 2026-08-24 close; all twelve probabilities were 0.75 to 0.84.
  The agent flagged it. The query is now `SUM(price_events.log_return_1d, 0, 7, days) > 0`, over a graph of issuers, prices
  (with a daily log return from the previous close) and news, nothing after the anchor: from the Monday anchor the next 7
  calendar days are exactly the five sessions 08-25 to 08-31, and a positive sum of log returns is a positive compound
  return (training windows near a holiday hold four sessions). The `return_outcomes` table is gone; the key, checker and
  self-test follow. Live: one call, about 2 s; probabilities 0.55 to 0.64. The same agent re-answered Question 5 with it
  and the run was re-scored: 67/67 checks and the judge's six criteria again. (4 of the 12 rose that week, and the model's
  top two fell; twelve outcomes are not an accuracy test.) The superseded answer is kept in the evidence.

- **Auto Ontology, live.** Installed with Docker Compose from `NVIDIA/auto-ontology` (main at `cdaf61e1`) following the
  `nvidia-ontology-setup` skill, with the example's SQLite database mounted read-only and `CONNECTION_STRINGS` pointing at it.
  The catalog pass took 2.3 s (5 tables, 40 columns, keys, 45 embeddings); semantic compilation, which is off by default and
  was switched on, took 176 s and produced one term per table (Financial Asset, Daily Price, Company News, Asset Relationship,
  Trading Session) and 4 semantic links. Through the REST gateway (`POST /api/chat/completions` with an API token) it answered
  issuers per sector in 32 s and the per-sector median 20-session return in 134 s, writing a window-function median in SQL;
  all six sectors' counts and medians equal the answer key (to 5e-11), and the answer built from that receipt passes the
  checker. Lessons: `nvidia/nemotron-3.5-embed-1b` and `-8b` returned HTTP 500 on Auto Ontology's 32-input embedding batches,
  so the deployment uses `nvidia/nemotron-3-embed-1b`, which handles them; the MCP server accepts only OAuth sign-in tokens,
  not API tokens; and a stale `nvcr.io` Docker login blocked the image build until it was built with anonymous pulls.

- **One live run of all six questions (2026-11-03, the vendored-tools version).** A fixed driver followed the RUNBOOK on the agent-view copy with every
  component live: Auto Ontology (451 s; the same question took 134 s earlier, so expect a range), the market tools on the GPU
  (5 to 9 s each), hosted Kumo (6 s) and Nemotron retrieval (15 s). The checker passed 67 of 67 checks and the judge passed all
  six criteria. A script chose each step, so this shows the components and evaluation work together, not how hard the
  questions are for a model. The driver calls the tools that version shipped, so it does not run against the current example.
  Report: [`user-testing/RUN-20261103-MARKET-ANALYSIS-LIVE-ALL-COMPONENTS.md`](https://github.com/NVIDIA-dev/agentic-analytics-experiments/blob/568185e502585d3487a85b534a85ffd476859d86/user-testing/RUN-20261103-MARKET-ANALYSIS-LIVE-ALL-COMPONENTS.md).

- **Auto Ontology over MCP (2026-11-03).** An MCP client (MCP Python SDK 1.30) signed in with OAuth through a browser over
  an SSH tunnel and called the server's tools; every call was authorized by that sign-in and validated through Auto
  Ontology's UserInfo endpoint. `ask_question` answered Question 1 in 416 s with SQL, 6 rows, `row_count` 6 and `truncated`
  false; every sector's count and median 20-session return equals the answer key, and the answer built from this receipt
  passes the checker. Findings to report to Auto Ontology:
  1. The MCP server advertises its authorization server as `http://localhost:3000/`, but that server's metadata names the
     issuer `http://localhost:3000/api/auth`, and the path-form metadata URL for that issuer returns 404. MCP Python SDK 1.30
     enforces the issuer match (RFC 8414 3.3) and refuses to sign in; the test client logged the mismatch and skipped that one
     check. Strict clients fail without a fix on the server.
  2. The MCP server's protected-resource metadata advertises an empty `scopes_supported`, so the SDK requested no scope,
     while Auto Ontology requires `openid`; the test added `openid profile email offline_access` to the sign-in request.
  3. `check_readiness` reported `ready: false`, `can_execute_sql: false` and "No database connection is configured" although
     SQL then ran: the connection comes from `CONNECTION_STRINGS`, not the UI. An agent that stops on readiness would block.
  4. `check_answerable` timed out at the MCP server's 30 s default (`AUTO_ONTOLOGY_MCP_TIMEOUT_S`).
  5. The sign-in page reported success on attempts where the code never reached the client (its callback port was not
     forwarded); consent was recorded but no token issued. On a remote host the client's callback port must be tunneled.

- **Uplift studies (2026-11-03).** Recorded in the [kit README](README.md) with evidence in `evidence/`: definitions written for the
  seven ontology questions raise them from 1/7 to 7/7 when given as text; Auto Ontology scores 1/7 as compiled and 3/7 with the
  definitions as descriptions (no SQL in a third of its runs, scored wrong); documents raise the rule questions from 9/11 to
  11/11 with BM25 or Nemotron; the GPU is slower at the example's size and 5.9 to 13.5 times faster at 50,000 issuers, with
  results agreeing within tolerance. After review (2026-11-03), runs with no SQL or no answer were rescored as wrong (they had
  been counted as provider failures) and one unqualified question was dropped. The retrieval study was first run on
  `nemotron-3-embed-1b`, because the hosted `nemotron-3.5-embed-1b` refused batches of 8 with HTTP 500; on 2026-11-04 it was
  rerun on `nemotron-3.5-embed-1b` (the one in `models.json`) with one input per request: the same 9/11, 11/11, 11/11, the
  needed section in the top 5 for every question, and no provider failures (the earlier run had 5).

## Not exercised

- **Scoring a model.** One recorded agent run (above) passed; one run by one agent is not a difficulty or pass rate, and no
  other model has been run.
- **Off vs on with an agent.** `--baseline` is tested on constructed answers; no pair of agent runs has been compared yet.

## Limits and soft spots

- **The checker cannot prove the host or authenticate a receipt.** Each analysis answer's `engine` receipt carries
  `host_gpu_usable`, what `accelerate.py` measured when it ran, and must match a run in `outputs/timings.jsonl`, so
  `environment.json` is not trusted alone, but a transcript or receipt can still be written by hand. The Kumo, retrieval and Auto Ontology receipts are checked for shape and consistency with the data and the anchor; the
  rubric judge reads the transcript evidence.
- **Question 3 is scored on planted truth, loosely.** At least 3 of the 12 planted shocks must be in the top 10. Per-issuer
  z-scores (robust or plain, max or sum over return, intraday range and log volume) find 4 to 7 and an isolation forest 7, so
  the bar admits reasonable methods; a PCA reconstruction error finds none (the shocks lie along the main component) and
  fails. Natural extremes such as one issuer's volume spike legitimately outrank some planted shocks. At scale there is no
  planted truth, so the check drops out.
- **Planted stories.** The tables carry no planted-story flag, but the story issuers are the 12 most liquid and their
  headlines are hand-written while background headlines come from templates.
- **Retrieval is simple.** In-memory cosine similarity plus the Nemotron reranker, not a vector database.
