# Eval kit for the cyber exposure triage example

> **NOTICE AND DISCLAIMER:** This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

Measures what the [example](../../examples/cyber-exposure-triage/README.md) can show: whether a run's answers are right against the
planted truth, and what **retrieval**, **ontology**, **GPU acceleration** and the **agent model** add. The example runs without this kit
and the agent never sees it: the sandbox policy keeps `evals/` and the generator's truth directory out of every run. Data is synthetic
(the public snapshots are real); 19 tasks, 15 graded in code and 4 by a judge, each tagged to the capability it measures.

The four headline metrics, computed against the planted truth for the run's seed, never from customer numbers:

| Metric | Definition | Compared against |
|---|---|---|
| False-positive rate | flagged-urgent assets that are not urgent ÷ flagged-urgent assets | the rule baselines `cvss9`, `cvss9_kev`, `kev_epss`, `bod26_3day` and the agent with each component off |
| Missed urgent | urgent assets not flagged ÷ urgent assets | same |
| Time to a correct answer | wall clock, tool calls, tokens and cost per run, from the Pi and NeMo Relay traces beside the run | per arm |
| Evidence completeness | share of urgent assets whose five checks each cite an evidence item that resolves in the run's data | per arm |

| Measure | Files | How it works |
|---|---|---|
| Gold per seed | [`tasks.json`](tasks.json), [`reference.py`](reference.py), [`make_questions.py`](make_questions.py) | `tasks.json` holds the 19 questions, grading modes, rubrics and `measures` tags; `make_questions.py` copies ids and texts into the example's `questions.json`. Gold depends on the seed, so `reference.py OUT OUT-truth` recomputes it from the data and documents alone and checks itself against the generator's truth |
| Run quality | [`grade.py`](grade.py), [`metrics.py`](metrics.py), [`judge_prompt.md`](judge_prompt.md), [`fixtures/`](fixtures/) | Grades `answers/<id>.json` against the gold: set, exact and numeric tasks in code, rubric tasks to `judge-episodes.json` for a judge that is not an arm model. `metrics.py` scores `urgent-remediation` for the agent and the baselines alike. Blocked and missing answers are counted apart from accuracy; a run with no sandbox record is refused without `--demo`. `fixtures/` holds the hand-built runs and traces the tests use |
| Judge | [`judge.py`](judge.py), [`judge_prompt.md`](judge_prompt.md) | Sends each episode in `judge-episodes.json` to the judge model (`nvidia/nemotron-3-ultra-550b-a55b`, the `judge` entry of [`eval_models.json`](eval_models.json); never an arm model) through the OpenAI-compatible chat endpoint with `judge_prompt.md` verbatim as the system message, and writes `judgments.json` for `grade.py --judgments`. `NVIDIA_API_KEY` comes from the environment and is never printed or written. 5xx, 429 and timeouts are retried with backoff; per-episode latency and token usage are recorded; a reply with no parseable verdict, or a call that fails every retry, is `blocked` with the raw excerpt, never a pass |
| Rule baselines | `baselines.py` | `cvss9`, `cvss9_kev`, `kev_epss` and `bod26_3day` (BOD 26-04 Table 1 applied mechanically: every KEV finding in a 3-day row) flag assets from the data with no agent, scored by the same `metrics.py`; their rows join the agent's |
| Evidence | [`check_evidence.py`](check_evidence.py) | Resolves every cited document chunk, table row, absence of a row and telemetry filter against the run's data; a fabricated chunk or a wrong count fails. Every telemetry filter a run cites against a class is evaluated in one pass over that class, per day partition, reading only the columns the filters name (on `large` a class is tens of millions of rows). `grade.py --evidence` records the completeness share |
| Arms and sandbox | [`arms.json`](arms.json), `sandbox_audit.py`, [`compare.py`](compare.py) | `arms.json` says what each arm means and which policy enforces it (retrieval `none`/`bm25`/`nemotron`; ontology `schema`/`auto_ontology`; gpu `cpu`/`gpu`; model `frontier`/`nemotron`). `sandbox_audit.py` reads `RUN-sandbox.log` and the receipts and lists any switched-off component that was used. `compare.py` tabulates accuracy per arm on the tasks whose `measures` name the capability, urgent metrics, evidence and efficiency, excludes void and demo runs, and writes the rows for a verdict |
| Eval-only models | [`eval_models.json`](eval_models.json) | The `model=frontier` comparison arm's model entry (id, route, endpoint placeholder, key variable) and the judge for the rubric tasks. They live here, not in the example's `models.json`, which names only NVIDIA-hosted services and is copied into every run for the agent to read; `run_agent.py` reads this file next to the example's `agent_models`. |
| Runner and sandbox | [`run_agent.py`](run_agent.py), [`sandbox/`](sandbox/) | Every run has a wall-clock budget (`--budget`, default 3600 s, recorded in `RUN-meta.json` as `budget_s`); a run that hits it is stopped, recorded `timed_out` with exit status 124, its outputs downloaded and graded on what it produced, never re-run with more time. The ontology arm needs `AUTO_ONTOLOGY_HOST` (environment or the example's `.env`): the runner renders it into the policy, exports it into the sandbox and records it in `RUN-meta.json`; without it the arm is blocked, never run against the placeholder; the token travels only through the OpenShell provider profile. Builds the run directory with the example's `prepare_run.py`, renders the arm's network policy, and runs Pi under NeMo Relay inside OpenShell, with traces beside the run. Pi only: arm comparisons hold the harness fixed. `sandbox/README.md` has the image, the policies and the manual sequence |
| Public data | [`fetch_public.py`](fetch_public.py), `requirements-fetch.txt` | For maintainers: refreshes the snapshots in the example's `data/public/` (KEV, EPSS, NVD, Vulnrichment, BOD 26-04 with its Table 1 transcription, the revoked BOD 22-01, NIST SP 800-40r4 excerpts) and writes `SOURCES.json` |
| GPU | `gpu_benchmark.py`, [`evidence/`](evidence/) | A fixed workload with no agent (lease join of 30 days of telemetry, indicator match, aggregation, reachability and betweenness), pandas and NetworkX against `cudf.pandas` and nx-cugraph on the same host, warm, parity asserted. Receipts land in `evidence/` |
| Studies | [`../studies/cyber-*.json`](../studies/), [`../shared/uplift_stats.py`](../shared/uplift_stats.py) | Four specs written before any run (retrieval, ontology, model, GPU runtime); `uplift_stats.py` gives each analysis a verdict from the rows |
| Definitions load | `load_definitions.py` | Loads the example's `ontology/semantic-model.json` into a running Auto Ontology deployment additively (term and column-attribute descriptions, SQL attributes, the three measures as custom analyses), after exporting the model as the rollback artifact; validates each SQL first, is idempotent by name and current text, and writes a receipt with previous values, created ids and rollback; dry run without `--apply`. The receipt is written after every write (`in_progress`); a description update makes the deployment re-embed the row through the catalog, so a PATCH can take minutes and fail with 500 when the embedding endpoint degrades; `--retry-failed` re-patches what the previous receipt recorded as failed even if the text already matches (the server re-embeds it), PUTs with the same content any SQL attribute or analysis whose creation returned an error after the object was saved (re-parse plus embedding refresh), and keeps the previous receipt beside the new one; `--force-path` does the same for one path, such as the write that was in flight when a run was interrupted (each write is printed before it is sent). Never `replace`, never a compilation reset (RUNBOOK, Auto Ontology) |
| Smoke run | `smoke_run.py` | One sandboxed eval run end to end: `run_agent.py`, then `grade.py --evidence` (whose evidence result is written as the run's evidence JSON; `check_evidence.py` runs separately only when the grade has none) and `compare.py`, with the traces, policy, grade output and JSON reports copied into an evidence directory (scanned for key material; a trace above 8 MB is stored gzipped, which `trace_metrics.py` reads) and `smoke.json` recording the smoke run's acceptance checks; `--grade-only` regrades an existing run, `--demo` is for laptop exercise only; `--budget` is passed to the runner |
| Arm matrix | `arm_matrix.py` | The arm pilot: from the base configuration (the smoke run's) one arm is varied at a time over every value in `arms.json`, one `smoke_run.py` per entry on the same generator output under one wall-clock budget, ontology arm last behind a preflight (deployment compiled and idle, three quick 200s from the catalog's embedding endpoint, credentials from the environment or the example's `.env`; a failed preflight records the arm blocked with the reason, never substituted); resumes from existing evidence (a completed run is kept, a failed or incomplete one repeated; `--redo` repeats all), `--only base`/`--only cap=value` selects entries; then `compare.py` over every grade directory into `arm-comparison.json` and `rows.jsonl`, and `matrix.json` with each run's status (ok, timed_out, void, failed, blocked, incomplete) and the pilot's verdict |
| Host evidence | `preset_sizes.py`, `spike/record_versions.py`, `spike/gpu_sample.py`, `spike/sp02_probe.py`, `spike/sp03_sandbox.py`, `spike/sp04_gpu.py`, `spike/ontology_placement.py`, [`evidence/spike/DECISIONS.md`](evidence/spike/DECISIONS.md) | `preset_sizes.py` generates the presets on the host and records wall clock, peak RSS, disk and rows against the size targets (`evidence/preset-sizes.json`); `record_versions.py` records the sandbox toolchain versions, or which tool is missing (`evidence/spike/versions.json`) |
| Harness probe | `spike/sp02_probe.py`, `sandbox/probe/`, `sandbox/pi/models.json` | The fixed three-step probe (read a file, run Python, write `answers/probe.json`) through Pi under NeMo Relay outside the sandbox, one model arm per run; `models.json` defines both arms' providers for Pi with keys as environment references; the script grades the answer, counts tool calls in Pi's trace and scope pairs in Relay's ATOF file, and writes `evidence/spike/sp-02-<arm>.json` |
| Sandbox probes | `spike/sp03_sandbox.py` | Builds or checks the sandbox image, creates the OpenShell providers from the environment, stages a probe run per retrieval arm with a planted truth sibling on the host, creates the sandbox under the rendered policy and runs the five denial and allow probes (truth read, documents root, embed, chat from python, key read), copies the sandbox log, pending rules and effective policy out, and writes `evidence/spike/sp-03-<arm>.json` |
| Ontology placement | `spike/ontology_placement.py` | Proves that the Auto Ontology Compose instance on the L40S host is reachable from inside a sandbox under the ontology=auto_ontology policy (bridge address, plain HTTP on port 3000), that the API token resolves through the provider placeholder in `x-api-key`, and with `--ask` that one semantic-model question answers through `utilities/ontology_qa.py` and grades against the gold SQL; renders and imports the `auto-ontology` profile with the real endpoint; writes `evidence/spike/ontology-placement.json` |
| GPU in the sandbox | `spike/sp04_gpu.py`, `sandbox/Dockerfile.gpu` | Builds the GPU image on the CPU image from the example's `requirements-gpu.txt`, creates a `--gpu` sandbox under the gpu=gpu policy and runs `nvidia-smi`, a cuDF groupby, an nx-cugraph BFS and `python -m cudf.pandas` inside it; records host CDI facts; writes `evidence/spike/sp-04-gpu.json` with `outcome` supported or not supported |
| GPU sample | `spike/gpu_sample.py` | The agent-style one-day analysis (attribute requests to assets by lease, match catalog indicators, count hits) that `utilities/gpu_probe.py --script` profiles under cudf.pandas on the host; plain pandas, checked against the benchmark's stages by `test_benchmark.py` |
| Gym | `gym/` | A NeMo Gym resources server for the deterministic single-shot questions, verified by recomputing gold through `reference.py` (last priority) |

```bash
python3.12 examples/cyber-exposure-triage/generate_data.py --preset large --seed 7 --out ~/cy-runs/cy-7      # truth lands in ~/cy-runs/cy-7-truth; large carries the studies, small is for tests and the demo
python3.12 evals/cyber-exposure-triage/reference.py ~/cy-runs/cy-7 ~/cy-runs/cy-7-truth --out ~/cy-runs/cy-7-gold.json
python3.12 evals/cyber-exposure-triage/run_agent.py ~/cy-runs/cy-7 --arms retrieval=nemotron,ontology=schema,gpu=cpu,model=frontier --run ~/cy-runs/r-7-a-1   # model=nemotron needs only NVIDIA_API_KEY; model=frontier needs FRONTIER_MODEL_API_KEY
python3.12 evals/cyber-exposure-triage/grade.py ~/cy-runs/r-7-a-1 ~/cy-runs/cy-7-truth ~/cy-runs/g-7-a-1 --evidence [--judgments FILE --judge-model NAME]
python3.12 evals/cyber-exposure-triage/check_evidence.py ~/cy-runs/r-7-a-1
set -a; . examples/cyber-exposure-triage/.env; set +a   # NVIDIA_API_KEY for the judge, from the git-ignored .env, never on the command line
python3.12 evals/cyber-exposure-triage/judge.py ~/cy-runs/g-7-a-1/judge-episodes.json ~/cy-runs/g-7-a-1/judgments.json   # the judge; exit 2 if any episode is blocked
python3.12 evals/cyber-exposure-triage/judge.py ~/cy-runs/g-7-a-1/judge-episodes.json ~/cy-runs/g-7-a-1/judgments-2.json --retry-blocked ~/cy-runs/g-7-a-1/judgments.json --timeout 90 --retries 12   # only if episodes were blocked: re-judges those alone
python3.12 evals/cyber-exposure-triage/grade.py ~/cy-runs/r-7-a-1 ~/cy-runs/cy-7-truth ~/cy-runs/g-7-a-1-judged --evidence --judgments ~/cy-runs/g-7-a-1/judgments.json --judge-model nvidia/nemotron-3-ultra-550b-a55b
python3.12 evals/cyber-exposure-triage/compare.py ~/cy-runs/g-* --json ~/cy-runs/cyber-compare.json --rows ~/cy-runs/cyber-rows.jsonl
python3.12 evals/cyber-exposure-triage/baselines.py ~/cy-runs/cy-7 ~/cy-runs/cy-7-truth --rows ~/cy-runs/cyber-rows.jsonl
python3.12 evals/cyber-exposure-triage/gpu_benchmark.py ~/cy-runs/cy-7 --repeats 5 --output evals/cyber-exposure-triage/evidence/gpu-benchmark-large-7.json --rows ~/cy-runs/cyber-gpu-rows-medium.jsonl   # GPU host
python3.12 evals/shared/uplift_stats.py evals/studies/cyber-retrieval.json ~/cy-runs/cyber-rows.jsonl
python3.12 evals/cyber-exposure-triage/preset_sizes.py --presets small medium large --runs runs --output evals/cyber-exposure-triage/evidence/preset-sizes.json   # host
python3.12 evals/cyber-exposure-triage/spike/record_versions.py --output evals/cyber-exposure-triage/evidence/spike/versions.json   # host
```

The harness is fixed: customers run the example in any harness, but every eval run is Pi inside an OpenShell sandbox with the
policy rendered for its arm combination, traced by
NeMo Relay, with `RUN-pi.jsonl`, `RUN-atof.jsonl`, `RUN-sandbox.log` and `RUN-meta.json` beside the run. The evidence directory
keeps the records and each run's trace metrics, not the raw traces (tens of MB each, with every prompt and response). Hold the other three arms
fixed while one is varied, repeat each arm three times, and let a study spec decide: one run per arm is an anecdote.

## Arm and void rules

- **Off means absent.** A switched-off component is unreachable from the sandbox (the policy removes its endpoint, host, mount or
  device and its line leaves `RUNTIMES.md`), not merely unlisted. Every denial is logged to `RUN-sandbox.log`.
- **Void runs.** A run whose audit lists a switched-off component in `switched_off_but_used` is void: `grade.py` marks the summary
  and every row, `compare.py` excludes it and lists it first with the reason, and the study re-runs it.
- **Demo runs** without the sandbox (`"sandbox": "none (demo, not eval)"`) are never compared. **Blocked** GPUs, deployments or
  endpoints are reported blocked; CPU numbers never stand in for GPU ones.

## What is and is not measured

- **The gated tasks are qualified, with two known flaws.** Every deterministic task except the BOD 26-04 Table 1 lookup
  (`bod-timelines`, which a model answering from memory of the revoked BOD 22-01 gets wrong) has a named shortcut whose answer
  differs from the gold, and the tests prove it for seeds 7, 11 and 23. Two tasks are flawed all the same and are kept as they
  are for now: the `blast-radius` gold is every high-value asset, so answering all of them passes, and the `exploit-attempts`
  gold includes retired assets that SOP-SEC-011 excludes (see [Known flaws in two tasks](#known-flaws-in-two-tasks)). One asset is planted as compromised per seed, so the intrusion
  questions have a single answer; the headline metrics are about the urgent set, which has several members and several decoys.
- **Accuracy comes from the deterministic tasks.** The four rubric tasks go to a judge and are reported apart; the judge is recorded
  and is never an arm model. Once judgments are folded in, `summary.json` counts both in `accuracy`; the results below keep them in
  separate columns, and an answer the judge could not settle is `blocked`, never a pass. Efficiency comes from the traces through `evals/shared/trace_metrics.py`, not from the agent's own account.
- **The GPU agent arm shows only that answers still agree;** speed comes from the benchmark, which runs outside the sandbox. Whether
  the L40S can be passed into the sandbox was settled on the host (`evidence/spike/sp-04-gpu.json`); after a host restart, check the
  CDI spec's uvm major first (`RUNBOOK.md`), or every CUDA call in the sandbox fails as it did in the arm pilot.
- **Not measured.** Analyst minutes saved: that needs a partner study, and no number is written until one exists. Real estates: the
  data is synthetic except the public snapshots. Actions: results are proposals marked `PROPOSED_FOR_REVIEW`; nothing is contained,
  patched or ticketed.

## Results

One run per arm so far, so these are observations, not rates; [`evals/RESULTS.md`](../RESULTS.md) has them beside the other
examples. Token counts below are from the `*-trace-metrics.json` files, which count cached input once.

- **Smoke run** ([`evidence/fa-01/`](evidence/fa-01/), small preset, frontier model, sandboxed): 19 of 19 answers, 13 of 15 deterministic
  tasks pass, the 4 rubric tasks pass the judge (17/19 in `summary.json` with both counted), urgent precision and recall 1.00, audit
  clean. 22 minutes, 47 model calls, 4.7M tokens.
  The embed endpoint returned 503s and timeouts inside the sandbox, so the agent read the documents itself.
- **Arm pilot** ([`evidence/fa-03/`](evidence/fa-03/), large preset, base `retrieval=nemotron,ontology=schema,gpu=cpu,model=frontier`,
  one run per arm, all six on the same kit and skill set, [`matrix.json`](evidence/fa-03/matrix.json) verdict pass):

  | Arm | Deterministic tasks pass | Rubric tasks, judged | Urgent set (precision / recall) | Wall clock | Model calls | Tokens | Status |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | base (Nemotron retrieval served, receipts in the run) | 12/15 | 4/4 pass | 1.00 / 1.00 | 22 min | 84 | 8.0M | ok |
  | `retrieval=none` | 12/14, 1 blocked (no documents) | 2/3 pass, 1 fail (`remediation-proposal`); 1 blocked by the agent (no documents), not sent to the judge | 1.00 / 0.92 (missed AS-25278) | 26 min | 61 | 6.1M | ok |
  | `retrieval=bm25` (the agent's own grep) | 13/15 | 4/4 pass | 1.00 / 1.00 | 31 min | 74 | 9.4M | ok |
  | `gpu=gpu` (cuDF 26.06 on the L40S, probe receipt, no fallback) | 13/15 | 4/4 pass | 1.00 / 1.00 | 53 min, hit the 60 min budget | 114 | 13.7M | timed_out, graded on what it produced |
  | `model=nemotron` (Nemotron 3.5 Super VL) | 0/6; 9 answer files were not JSON objects | 0/2 pass, 2 fail; 2 answer files were not JSON objects | not computable | 52 min | 177 | 12.9M | ok (the run completed; the answers did not grade) |
  | `ontology=auto_ontology` (3 questions through the deployment, receipts in the run) | 12/15 | 4/4 pass | 1.00 / 1.00 | 44 min | 83 | 9.4M | ok |

  The rubric column is the judge `nvidia/nemotron-3-ultra-550b-a55b`, which is never an arm model, over the 21 rubric answers the
  six runs produced: 18 pass, 3 fail, none left blocked or unjudged. Each verdict is one pass by one judge, kept in the run's
  `grade/judgments.json` and folded into its `grade/summary.json`, whose `accuracy` then counts both kinds of task: 16/19 for base
  and ontology, 17/19 for `retrieval=bm25` and `gpu=gpu`, 14/17 with 2 blocked for `retrieval=none`, 0/8 with 11 missing for
  `model=nemotron`. The three fails: the no-documents proposal does not list exactly the urgent assets with all five checks (the
  same run misses AS-25278 in the urgent set), the Nemotron agent's proposal misses three rubric items, and its decoy explanation
  does not recognise the authorized scanner. Judge health, apart from accuracy: six of the 21 episodes were left blocked by the
  first pass and got their verdict from a `--retry-blocked` pass (`retried` in `judgments.json`), and the 21 verdicts took 72
  judge calls in all.

  The deterministic frontier failures repeat across arms: `exploit-attempts` in every arm that graded it, `blast-radius` in every arm but
  `retrieval=none`, `hva-paths` in base and ontology, and without documents `urgent-remediation` as well. The two graded
  ontology questions pass in both the base run (hand-written SQL over the schema) and
  the ontology run, so Auto Ontology is not shown here. Evidence completeness is 0.0 in every run for a structural reason: the
  proposal's `mitigated` check asks for a row proving a control or exception is in force, and an urgent asset has none, so the agents
  cite rows that do not exist. The evidence schema of those runs had no way to cite an absence; `check_evidence.py` and `PROMPT.md` now
  have an `absence` item, and no recorded run used it, so the metric stays 0.0 until the arms are rerun. The runs waited
  out 1 to 30 rate-limited retries; `retrieval=none` is the 2026-11-23 run on the image before the patient retry policy, the other
  five ran 2026-12-01 on the image with it. Earlier attempts (sandbox names over OpenShell's 19-character limit, provider 429s with
  Pi's default retries, a GPU whose CDI spec went stale after a host restart, the ontology host never exported into the sandbox) are
  recorded in the dated `smoke.*.json` files beside each run and in the kit's history, not in these numbers.
- **Auto Ontology live check** ([`evidence/ontology-live-check/`](evidence/ontology-live-check/), small preset, seed 7,
  generator 1.0, before the switch to BOD 26-04): the definitions load and the three questions with and without the
  definitions, described in the example's `RUNBOOK.md`. A dated record: the estate has changed since, so rerun it before
  citing the numbers.
- **GPU benchmark** ([`evidence/`](evidence/), L40S, 5 repeats, outside the sandbox): the pipeline runs 0.3× at small, 2.7× at medium
  and 8.8× at large (226 s to 26 s), with the same results on both engines.

Still to run before any study verdict: three repeats per arm and the study specs in `evals/studies/cyber-*.json`; the Nemotron arm
with the answer-form check (`utilities/check_answers.py`, now in `PROMPT.md`; the pilot predates it); the arms
again with the `absence` evidence item, which the pilot's prompt did not have.

### Known flaws in two tasks

Reviewed 2026-12-10 on the large preset, seed 7, regenerated. The gold answers and the questions are kept as they are for now,
because changing either moves the pilot's pass counts and needs a rerun; read the `blast-radius` and `exploit-attempts` results
above with these flaws in mind.

- `blast-radius`: the gold is right. `reference.py`'s fixpoint over in-force allow rules and trust edges and the generator's own
  truth agree on 2,075 high-value assets, which at `large` is every high-value asset. The three arms that returned 309 stopped early:
  segment reachability from the compromised asset gives 308, and one pass of trust edges from the assets reached gives 309, with no
  further expansion (the GPU arm's 652 is another partial closure); `retrieval=none` matched all 2,075. The question does not say to
  repeat until nothing new is reached, and because the gold is the whole high-value set, answering every high-value asset would
  score (the same holds on the small preset: the gold is all 35 high-value assets).
  A rerun needs a question that says to repeat until no new asset is reached and a compromised host whose blast radius is a
  strict subset.
- `exploit-attempts`: the gold has 24 assets, including the two retired decoys AS-35260 and AS-39016, which received indicator
  requests while still in service. Every arm that graded it returned the other 22 and no extras. SOP-SEC-011 says findings on
  retired assets (CMDB status R) are excluded from exposure counts, and the neighbouring questions say "active assets"; this one
  says only "assets". The gold and the SOP disagree about retired assets: either the gold drops them or the question says
  "including retired assets". The base run also missed AS-151674, AS-159898 and AS-32020, which are agent misses.
