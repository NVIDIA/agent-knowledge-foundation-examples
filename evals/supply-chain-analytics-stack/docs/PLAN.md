# Plan: prompt-first, reusable, thin code

**Layout (current):** the lightweight, demo-facing example is
[`examples/supply-chain-analytics-stack`](../../../examples/supply-chain-analytics-stack/README.md) (prompt, runtimes
template, scenario, models, optional scale script). This eval kit holds the evals: Gym, memory,
ontology, retrieval, checks, evidence. The kit depends on the example, never the reverse; pieces move
upstream when they fit (Gym environments to NeMo Gym, `supply_mvp` to `ontology-sql-eval`).

**Decision:** use the existing agent harness. Prompts + existing skills define the
work; the agent writes small per-run NVIDIA analysis scripts. This example must
not become a planning application or another agent framework.

## Updated priors

**Working hypothesis:** memory is useful when scoped knowledge from earlier work
changes a later decision appropriately. Storage, tool attendance and eventual task
completion do not establish that. Keep the example prompt-first; improve the task
and verification design before adding infrastructure.

### Architecture / adoption

| Previously assumed | Revised direction |
| --- | --- |
| More orchestration code improves coverage | Prefer a clear runbook and observed native execution. |
| Every library needs a bespoke tool wrapper | Use native SDKs/CLIs through existing agent tools, guided by skills. |
| Preserve the custom registry, bindings and envelopes | Preserve evidence meaning: keys, units, cutoffs, assumptions, producer and literal status—not an internal ABI. |
| Encode gather/baseline/forecast/decide in Python | These are agent activities. Analysis/validation scripts belong to each run. |
| Route every question through every product | Use only justified methods; keep a full-flow demo prompt available. |
| Organize the runbook around skills/tools | Organize it around the analysis questions the decision needs; skills and libraries are supporting means. |
| A passing smoke test or model judge proves the decision | Native receipts prove access; reproducible outcome checks and answer review judge the decision. Preserve ambiguous/disagreeing judgments rather than treating one pass as ground truth. |
| GPU access gates the whole integration plan | Hosted Kumo/retrieval, ontology and Gym proceed now from CPU clients. Only local RAPIDS/cuOpt/cuVS execution or self-hosted GPU inference needs our GPU. |
| GPU analytics must wait for a GPU | Run CPU analogs now (pandas, NetworkX, scikit-learn, SciPy HiGHS), written so the same scripts run on GPU via `cudf.pandas`, nx-cugraph and `cuml.accel`, with saved LP/MILP arrays for cuOpt. The GPU machine reruns them; compare outputs. |

### Decision / memory evaluation

| Prior / weak proxy to retire | Revised direction from the memory example |
| --- | --- |
| A one-shot analytics answer adequately tests memory | Use a useful task sequence: establish knowledge, apply it to a new case, then test an exception/update. |
| A saved note or claimed recall is memory success | Inspect the first relevant later decision and its consequences, before new feedback enables correction. |
| All retained knowledge has the same authority | Separate user policy, observed feedback, inferred environmental behavior and ordinary lookup. Lookup is not retained memory. Preserve provenance, scope, exceptions and supersession. |
| Prompting the actor about the lesson tests memory | Do not reveal the lesson, exception or test in the transfer request. Keep case design evaluator-only; ask provenance after the first decision is recorded. |
| Correcting the same task proves learning | Change dates, quantities and component ratios; test stock-vs-custom boundaries. Reuse a rule, not the previous date or shipment amount. |
| Any constrained task demonstrates retained policy | Ensure several feasible actions exist and the earlier rule selects among them. A forced quantity or routine public lookup is not a memory challenge. |
| Eventual completion captures memory value | Report completion separately from retries, elapsed time and charges where explicitly requested. Do not invent budgets, retry limits or a required expensive action. |
| Tool success means the business decision was right | A physically valid action may violate a user budget/reserve. Independently check explicit user constraints and authorized outcomes. |
| Plans, estimates or prose establish execution | Use authoritative before/after state, stable event ordering and lifecycle-specific checks. Reservation, dispatch and receipt are different claims. Proposals remain proposals. |
| A memory-enabled success proves memory was necessary | Compare memory/no-memory with the same discoverable history. Reinvestigation may succeed; claim efficiency or policy-transfer benefit only when measured. |
| Saving notes means the agent will use them | Observed: notes existed but 2/3 agents never read them. Treat recall as a memory-interface responsibility; harness-side recall fixed 3/3 here. Evaluate write, recall and application separately. |
| History design is neutral | Observed: an earlier proposal's free-text rationale let the control re-derive the policy. Decide deliberately what the system of record retains; that choice determines whether memory is tested. |
| Unscored turns cannot leak | Observed: in an update turn, Opus 5.5 rewrote the earlier record and drafted the next proposal, so the no-memory control "knew" the update (2/3). Restore the system of record after unscored turns; only memory may carry them. |
| A distrust label is a safe default for recalled memory | Observed (n=10): with governed context present, Opus 4.8 discarded notes labeled "untrusted" (0/10) and applied the same notes labeled with their source (9/10). Nemotron Ultra, GPT-5.6 Sol and Opus 5.5 were unaffected. Carry provenance and scope with recalled items. |
| Observed outcomes are retained like stated policy | Observed: notes recorded both outcome amendments in 6/6 runs, but the inferred pattern was applied in 1/6. Write succeeded; application failed. Score write, recall and application separately, and decide whether an unconfirmed pattern should be applied or flagged. |

## First: remove adoption friction

- [x] Make [RUNBOOK.md](RUNBOOK-v1.md) the primary interface: six analysis questions are
  the workflow spine (answer, evidence, checks); skills/libraries support them.
- [x] Retire the custom loop, registry, binding layer, scripted tour and business handlers.
- [x] Keep only one-call model access and evaluation utilities; reuse host execution,
  sessions, skill loading and exports. No custom GPU runner, memory store or tool server.
- [x] Remove scripted calls from the fixture; retain prior evidence as historical.
- [x] Validate a fresh full prompt-first run: [run 1](../evidence/prompt-first-run-1/) answered
  all six questions in the existing Pi harness with hosted Kumo/Retriever calls; 21/21
  independent checks and a separate-judge pass. GPU libraries ran as labeled CPU controls
  (no local GPU), so native GPU execution remains open.
- [x] Build one replayable multi-task memory-transfer sequence: setup policy,
  uncued changed-ratio transfer, exempt boundary, equal-history control and
  first-decision scoring ([memory-transfer/](../memory/), [results](../memory/results.json)).
- [x] Second model family and a supersession case: the recall-vs-control pattern
  replicated on Claude Opus 5.5; supersession showed no stale memory but is
  non-discriminating for memory benefit (caught by task qualification).
- [x] Changed-rule and observed-feedback variants ([results](../memory/results.json)):
  a changed reserve (one kit → two) separates memory from both stale and default
  answers (control 0/6, recalled notes 6/6 across two models); observed feedback was
  written but rarely applied (1/6). Cross-model label replication at n=10 in Gym.
- [x] Add ontology and combined ontology+memory options to the memory-transfer tasks
  (authored seed, labeled): ontology fixed shared rules/boundary, memory supplied the
  customer reserve; both together 3/3 ([results](../memory/results.json)).
- [x] Package questions as Gym task rows and options as configs: memory/ontology
  options ([`gym/`](../gym/) `supply_decision`) and the six analysis questions
  (`analysis_questions`), each with a deterministic verifier.
- [x] Six questions under a memory option in Gym (customer priority policy, held out) and
  held-out memory families with real recalled notes ([Gym v3](../evidence/gym-v3.json)).
- [x] Full run on the current stack: [run 3](../evidence/prompt-first-run-3-full-stack/) (Opus 5.5;
  Nemotron 3.5 parse via the Retriever SDK; native Auto-Ontology; hosted Kumo; CPU analogs):
  32/32 independent checks, GPT-5.6 Sol judge pass.
- [x] CPU-analog lane: [run 2](../evidence/prompt-first-run-2-cpu-analogs/) answered all six
  questions with pandas/NetworkX/scikit-learn/HiGHS, scripts carrying GPU rerun commands
  and cuOpt-ready arrays; 27/27 independent checks, separate-judge pass.
- [ ] Rerun run 2's scripts on the GPU machine (accelerator modes + cuOpt) and diff outputs.

### Current validation

- 27 focused utility/document tests pass; adjacent subset: 71 passed, 3 deselected
  (the existing ontology source-pin failures). No retired application imports remain.
- The new model utility called the real Nemotron embedding API: two documents,
  2048 dimensions, matching model identity and four independent checks passed.
- Separate judge calls completed, but disagreed on sufficiency of the supplied
  skill-use evidence; the stricter verdict is retained, not overridden. This narrow
  utility smoke does not qualify a full prompt-first workflow or a model benchmark.
- Read-only review confirmed the slim/adoption direction. Utility review gaps
  (missing evidence and truncated verdict acceptance) were fixed with regressions;
  final bounded follow-up found no remaining must-fix issues.

## Parallel tracks: no global GPU gate

| Proceed now without our GPU | Next native proof / concrete dependency |
| --- | --- |
| **Kumo hosted inference** | Completed: official client/engine 1.0.2 returned three keyed site predictions through API Catalog (HTTP 200). CPU client only. Access/shape proof, not forecast accuracy or decision approval. |
| **Hosted retrieval** | Completed CPU-client access proofs: native Retriever 26.8.1 parsed one synthetic image and reranked two supplied notes (HTTP 200). Not end-to-end corpus search/accuracy. Native cuVS indexing is a separate GPU-dependent step. |
| **Auto-Ontology** | Completed on CPU: auto-ontology-server 1.1.0 (via `ontology-sql-eval` `uv sync`) on an isolated pgvector Postgres; ingested the example data with descriptions and two governed analyses, compiled the semantic layer and answered seven questions natively ([results](../evidence/native-ontology-sql/results.json)). Next: publish proposals as versioned facts; resolve the skill source-pin issue. |
| **NeMo Gym** | Completed on CPU: native Gym 0.7.0 rollouts of the memory-transfer questions under six context options, our verifier loaded from [`gym/`](../gym/) via `--search-dir` (36 rollouts/run, 0 failures; [evidence](../evidence/gym-supply-decision.json)). Next: six-question workflow rollouts, then training. |
| **GPU lane** | CPU analogs done ([run 2](../evidence/prompt-first-run-2-cpu-analogs/)): pandas/NetworkX/scikit-learn/HiGHS scripts with GPU rerun commands and cuOpt-ready arrays. Next, on the GPU machine: rerun those scripts under `cudf.pandas`, nx-cugraph and `cuml.accel`, feed the saved arrays to cuOpt, add cuVS, and diff outputs against the CPU run. |

[Sanitized receipts and scope](../evidence/cpu-access-review.json) distinguish these
proofs from full native workflows. Keep work as short per-run scripts/commands using
existing SDKs—not new framework code. Deploying a model NIM locally may need a GPU; calling an existing hosted NIM
does not. Run tracks in parallel and record their independent readiness.

## Main integration work

| Area | Lean implementation | Done when |
| --- | --- | --- |
| **1. Native analytics** | Agent uses cuDF/cuGraph, Kumo, cuML and cuOpt skills to write/run short scripts against native SDKs. Reuse approved GPU environments and isolated SDK environments. No permanent allocation/prediction handlers. | Real calls and receipts; stable keys/as-of/units; matched scenarios; independently replayed feasibility and metrics. Prior prototype had a cuDF shim, not a GPU execution receipt. |
| **2. Native retrieval** | Use real parsing/reranking endpoints and cuVS SDK examples. Build/query an index from actual embeddings; preserve source authority and access scope. Add a helper only if repeated API friction warrants it. | Query consumes the intended vectors; returned citations map to approved source/version; parsing/reranking are actually evidenced. Embedding API access is verified; native cuVS consumption is not. |
| **3. Native Auto-Ontology** | Use setup/query/management skills for source mapping, semantic queries/generated SQL and publication. Publish cuOpt outputs as versioned proposal facts in an approved catalog. | Source keys/definitions reviewed, native queries/publication receipts, lineage to results; no inferred authorization. Resolve existing ontology skill source-pin issues first. Current evidence used authored seed definitions and a local outbox only. |
| **4. NeMo Gym → post-training** | Adapt host-agent exports and independent graders to Gym's installed rollout interface. The example's analysis questions and memory sequence become the eval tasks; ontology/memory options become compared configurations (see below). Do not rebuild the business workflow. | Held-out changed-case/boundary tasks, versioned trajectories/verdicts, first-later-decision and outcome checks; separate completion/cost/time/retries where requested; reviewed training candidates; separately authorized training and held-out checkpoint evaluation. Gym-managed single-shot rollouts of the memory/ontology options have run; six-question workflow rollouts and training have not. |

Work on native runtimes and ontology readiness can proceed in parallel. After each
small integration, rerun the same prompt and adjacent/held-out questions. A missing
SDK, endpoint, source permission or integrity check is a blocker—not permission to
invent an API, silently use a CPU stand-in or claim product success.

## Next demonstration: transfer across useful tasks

**First replay (n=3 each, Nemotron Ultra via Pi):** with rationale in history, memory
and control both scored 3/3, so memory was not tested. With a quantities-only ledger,
control 0/3 transfer; notes-file 1/3 (unread notes); harness-recalled notes 3/3 for
transfer and boundary. Ontology alone: 0/3 transfer (no reserve) but 3/3 boundary;
ontology + recalled memory 3/3. All runs exited 0. Details: [results](../memory/results.json).

1. Freeze one tiny replayable sequence: approved inputs, initial state, user turns,
   script/tool results, events where available, and verifier outcomes.
2. Establish either an explicit customer allocation/reserve rule **or** an
   environmental pattern from observed attempts. Do not mix their authority or
   reveal hidden vendor/verifier configuration to the actor.
3. Start a fresh task on a new order with changed dates/ratios and multiple feasible
   choices. Do not cue the prior lesson. Check the first relevant decision, not a
   later repair after failure.
4. Add a boundary or supersession case: stocked vs custom goods, a changed rule,
   or a confusable vendor/site. Public receiving-detail lookup is not retained learning.
5. Compare memory/no-memory with identical history access. Report task completion,
   first-decision correctness, retries/time/cost separately; apply only stated goals
   and caps. Preserve earlier history and distinguish new actions by IDs/snapshots.

Keep actor-visible task, environment state and private verifier truth separate.
Use native scripts/artifact checks for the proposal-only MVP. If realized-action
state is needed, assess an existing external benchmark environment—do not create a
shipping simulator here. Harbor conversion is not native Gym integration.

Source: read-only review of `nemo-agent-memory-codex-inbound-supply-domain`, specifically
its internal-domain README, inbound `domain.py`, `tool_servers/state.py` and
`tests/test_inbound_supply.py`. Borrow these task-design/verification patterns,
not its SQLite/MCP engine, datagen pipeline, adapters, viewers or memory services.
No bundle setup, generation, shipment actions or source modifications were run.

## Calibration against existing eval practice

Checked (not mirrored) against the memory team's Harbor experiment skill and
`ontology-sql-eval` (pulled to `152cbe9`). Adopted, lightly:

- **Control vs treatment on identical tasks, one verifier, report the delta.** Same
  model, data and grader across arms; only the context option changes.
- **Health before accuracy.** Report exits, missing decisions and timeouts separately;
  an outage must not read as a weak model (`check.py` now does this).
- **Freeze and record the independent variable** (e.g., ontology file content). Extras
  given to one arm only (examples, anchors) confound the delta.
- **Qualify tasks before benchmarking.** Expected answers must differ from shortcut
  answers (now tested); an oracle should be able to pass.
- **Deterministic verifiers first;** model judges only for prose/answer quality.
- **Compose configurations, not code** (agent × model × task set × memory/ontology ×
  verifier). Not adopted: Harbor, W&B tagging or their dataset generation machinery.

## Comparative eval: ontology and memory options

The same tasks—six analysis questions plus the setup → transfer → boundary
sequence—are run under different context options. The questions *are* the evals;
only what the agent can draw on changes.

| Option | What the agent gets | Compare to |
| --- | --- | --- |
| Baseline | Approved raw source and earlier records only | — |
| + Ontology | Reviewed definitions, rules, relationships and lineage (native Auto-Ontology for SQL questions; authored seed, labeled, in the memory sequence) | Baseline |
| + Memory (file) | Agent-written notes it must choose to read | Baseline |
| + Memory (recalled) | The memory interface delivers relevant notes into context | Memory (file) |
| + Ontology + memory | Both | Each alone |

Hold the task, model, source, discoverable history and grader constant within a
comparison. Score each question's answer and the first later decision; report
completion, correctness, grounding and any requested cost/retries separately. Test
where options help *and* where they should not change the answer (boundary/exempt
cases, ordinary lookups). The first replay already compares three memory options;
adding ontology and combined options is a configuration change, not new code.

**NeMo Gym role:** each question/turn becomes a task row (`responses_create_params`
plus evaluator-only `verifier_metadata`); each option becomes an environment or
agent configuration; the existing checks become the verifier with separate reward
components. That gives reproducible, repeatable rollouts across models and options,
`gym eval reverify` on stored rollouts, and reviewed trajectories for later
post-training. Harbor or local replays are not Gym integration.

**Done so far** ([`gym/`](../gym/), loaded with `--search-dir`; Gym's own `simple_agent`):

*Memory/ontology options* (`supply_decision`, 12 rows: 6 options × transfer/boundary;
[evidence](../evidence/gym-supply-decision.json)). Transfer PO-202, n=10 per cell:

| Option | Nemotron 3 Ultra | GPT-5.6 Sol | Opus 4.8 | Opus 5.5 (answered) |
| --- | --- | --- | --- | --- |
| Baseline (quantities-only record) | 0/10 | 2/10 | 2/10 | 0/4 |
| + Ontology | 0/10 | 0/10 | 0/10 | 0/10 |
| + Memory ("untrusted; verify scope") | 10/10 | 10/10 | 10/10 | 0/0 |
| + Memory (provenance label) | 10/10 | 10/10 | 10/10 | 0/0 |
| + Ontology + memory ("untrusted") | 10/10 | 10/10 | **0/10** | 10/10 |
| + Ontology + memory (provenance) | 10/10 | 10/10 | **9/10** | 9/9 |

Boundary PO-203 was correct whenever a model answered. The label effect is
specific to Opus 4.8: with governed context present it refuses "untrusted" notes it
cannot corroborate. Opus 5.5 (Bedrock route) was stopped by provider content
filters in 52/120 rollouts, mostly baseline/memory rows; those are health, not
answers. Ontology alone never supplies the customer reserve, by design.

*Six analysis questions* (`analysis_questions`, single-shot, n=5;
[evidence](../evidence/gym-analysis-questions.json)): near ceiling for all four models
once Q3 states the current-plan frame (28–30/30). Two verifier bugs (nested JSON,
an exact status token) were found from rollouts, fixed and applied with native
`gym eval reverify`. Single-shot rows test framing and arithmetic; the decision
difficulty sits in the memory/ontology tasks and tool-using full runs.

*Gym v3* ([evidence](../evidence/gym-v3.json); 20 decision rows + 12 analysis rows, n=5, four
models, every row labeled train or held out):

| Held-out cell (correct/decided) | Nemotron Ultra | GPT-5.6 Sol | Opus 4.8 | Opus 5.5 |
| --- | --- | --- | --- | --- |
| Changed rule: no notes / recalled notes | 0/5 / 5/5 | 0/5 / 5/5 | 0/5 / 5/5 | 0/0 / 3/3 |
| Observed feedback: recalled notes (flagged) | 5/5 (0) | 5/5 (0) | 0/5 (5) | 0/0 |
| Priority policy Q4–Q6: no note / note | 0/15 / 13/15 | 4/15 / 15/15 | 0/15 / 15/15 | 1/15 / 5/15 |

Recalled memory carries changed rules and customer policies across models. Whether an
unconfirmed or recalled rule is *applied or flagged* is model behavior: Opus 4.8 and 5.5
ask for confirmation where Nemotron Ultra and GPT-5.6 Sol apply. Opus 5.5 hit
content-filter stops on 56/100 decision rollouts (none on analysis rows).

*Training prep* ([manifest](../evidence/training-prep.json)): native `gym eval profile` per
row, counted on decided rollouts only. Most cells are saturated or failing by design
(memory present vs absent). Three train-split cells and seven held-out cells are
informative. Strict ATIF export still rejects `simple_agent` rollouts. No training run.

**Native ontology SQL** ([results](../evidence/native-ontology-sql/results.json)):
1. *v1:* descriptive questions did not separate schema-only from Auto-Ontology
   (14/15 vs 15/15). Qualified questions showed rule use (Q6 3/3 vs 2/3) and
   over-application to a spare-parts order (Q7 1/3 each).
2. *Curation fix → re-measure (v2, n=5):* scoping the kit analysis to installation
   orders gave Auto-Ontology 35/35 vs schema-only 27/35 (Q7 5/5 vs 0/5).
3. *Held-out:* tie on an unmirrored question (Q8 4/5 each); Q9 5/5 vs 1/5 from
   value grounding ("spare parts" vs "spare-parts"). Gains concentrate where
   governed analyses or values exist.
4. *Latest Auto-Ontology* (`eb8dd062`) with the [`models.json`](../../../examples/supply-chain-analytics-stack/models.json) models
   (Opus 5.5 via Bedrock; Nemotron 3.5 embed/rerank), through `ontology-sql-eval`'s own
   Gym arms: Auto-Ontology 25/27 vs schema-only 21/27. Its two misses are provider
   stops; the control's six are spare-parts semantics (Q7, Q9). Without Gym's retries,
   Opus 5.5 content-filter stops left Auto-Ontology with no SQL on 10/27 (every produced
   query was correct), so report health apart from accuracy for this model. The Azure
   route is blocked by a gateway bug (see Next, item 5).

**Retrieval models for Auto-Ontology** ([results](../evidence/retrieval-models/results.json)):
Auto-Ontology builds ontologies from structured data only and uses just the embedding
model (no reranker, no parser). Both embeds called correctly (the hosted 3.5 embed needs
`query: ` / `passage: ` prefixes), on Auto-Ontology catalogs of WideWorldImporters
(41 questions, 48 tables): the 3.5 embed found gold tables less completely, with
recall@10 0.825 vs 0.915 and all-gold-in-top-10 0.634 vs 0.805 (both 95% CIs exclude 0).
First-hit MRR showed no significant difference. Misses were supporting lookup/join
tables (`sales.specialdeals`, `application.cities`). Keep the old embed for catalogs;
retest with descriptions and the compiled semantic layer, which this test omitted.
Outside Auto-Ontology, the 3.5 reranker and parse were improvements for the example's
document path.

## Next

1. **GPU machine:** rerun [run 2](../evidence/prompt-first-run-2-cpu-analogs/)'s scripts
   unchanged under `cudf.pandas`, nx-cugraph and `cuml.accel`; solve the saved arrays
   with cuOpt; add a cuVS index over the Nemotron 3.5 note embeddings. Diff every
   output against the CPU run; record GPU receipts.
2. **Six questions under options:** add ontology (native Auto-Ontology answers for
   Q1–Q3 definitions) and memory contexts as Gym option rows, as done for the memory
   tasks; run full tool-using sessions for a subset.
3. **Signal for training:** most single-shot cells are saturated. Grow the held-out
   families that do discriminate (changed rule, observed feedback, ontology Q8/Q9-style
   unmirrored questions) and rerun profiles; train only on informative, reviewed cells,
   with separate authorization.
4. **Apply vs flag:** models split on acting on unconfirmed or recalled rules (Gym v3). Decide
   the desired behavior per knowledge type (stated policy vs inferred pattern), then score it;
   `flagged` is already recorded separately.
5. **Upstream asks:** an external dataset registry in `ontology-sql-eval`; ATIF export
   for `simple_agent` rollouts; provider content-filter stops for Opus 5.5 on these prompts;
   the inference gateway's cache-marker bug on `azure/anthropic/*` for a system message after
   a user message (repro in [`model-notes.md`](model-notes.md)), which blocks Auto-Ontology on that route;
   Auto-Ontology prefix support for the 3.5 embed, and a reranker over retriever hits.

## Utility budget / evidence

Only repeated **access, recording and validation** belongs in utilities. Use native
API formats and ordinary JSON/CSV/Parquet artifacts; add no framework dependency.
The two current utilities are not an actor or decision engine. Their model-judge
output is an evaluation signal, not operational authorization or a security certificate.

Keep prompt, approved source snapshot, selected skill versions, host trace, per-run
scripts, native receipts, results, scoped knowledge provenance, initial/final state
or events where relevant, independent checks and rubric verdicts. Separate
semantic failure from unavailable-service/time-budget failure. Withhold rubric/gold
and historical answers from evaluated actors. Use existing harness memory, not a new
store; notes never confer authority. No purchases, bookings or ERP/MES writes.

## Iterate / share

Use independent read-only review, reproduce findings, rerun focused tests/native
smokes, update this plan and commit/push small changes. Preserve the original GB300
example and unrelated work. [ITERATION.md](ITERATION.md) is historical context;
[this plan](PLAN.md) supersedes its custom-harness implementation priorities.
