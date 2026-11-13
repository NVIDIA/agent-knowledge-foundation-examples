# Iteration history, learnings and issues

## Current direction: prompt-first reset

[PLAN.md](PLAN.md) is authoritative. The user explicitly prioritized slimming down
and reuse/adoption: an existing agent follows prompts/skills and writes per-run
native scripts—not a new planning application. The custom loop, registry, bindings,
scripted tour, reference business handlers and their tests are retired. Two generic
model-access/evaluation utilities remain; host tools, sessions and skill loading
are reused. Preserve artifact/provenance meaning, not the old internal tool ABI.

The records below describe the **previous prototype**, preserved at commit
`bab7da4` / diagram snapshot `3f7db63`. Its accepted examples and test counts do not
validate the new prompt-first path. Historical commands/handlers are not current
entry points. Native GPU, ontology/Gym readiness and source-pin issues still apply.

### Prompt-first refactor validation

- Active Python: only `utilities/models.py` and `utilities/evaluate.py` (about 100
  lines total). No actor loop, registry, bindings or business-specific handlers.
- 27 focused tests pass; adjacent subset 71 passed / 3 existing ontology-pin tests
  deselected. A real native embedding request returned two 2048-D
  vectors, checked by a small per-run validation script through existing tools.
- Independent model evaluation completed; repeat judgment found skill-use evidence
  insufficient. Preserve both outcomes; no full prompt-first or reliability claim.
- Read-only adoption review found no material omission. Utility review found missing
  source/evidence and truncated-verdict gaps; both now fail closed and are tested.
  Final bounded follow-up found no remaining must-fix issues. Scalar results False/0
  remain valid; empty evidence, incomplete judge responses and overwrite attempts fail.

### CPU-independent continuation and memory-domain inspiration

- Corrected the prior global-GPU assumption: Kumo, hosted retrieval, ontology
  readiness and Gym integration proceed independently. Only local accelerated
  library execution/self-hosted GPU inference needs that environment.
- Official Kumo client/engine 1.0.2 returned three keyed predictions through the
  hosted API (HTTP 200); no accuracy or production coefficient claim.
- Native Retriever 26.8.1 parsed a synthetic image and reranked two supplied notes
  from CPU clients; native metadata was error-free / HTTP 200, respectively.
- Native Gym 0.5.1 verifier scored a real hosted answer 1 and a deliberate negative
  control 0. This was not a Gym-managed model/agent rollout or training. The first
  short-budget hosted answer was incomplete; it was not accepted as verifier input.
- Ontology checkout/environment/settings exist; root gateway/token and a running
  approved local deployment are not established, and source pins still need review.
  Those are concrete service/integrity tasks, not a GPU gate.
- Reviewed the user-provided inbound-supply/memory bundle read-only. Borrow scoped
  lesson transfer, state/event outcome checks, explicit cost objectives and held-out
  task families; do not import its simulator/datagen/viewers or conflate Harbor
  conversion with native Gym integration. See current PLAN.md and optional runbook
  follow-up. No application Python or dependency was added.
- Current scoped native proofs: [evidence/cpu-access-review.json](../evidence/cpu-access-review.json).

### Cross-model replication, variants, CPU analogs, latest Auto-Ontology

- Label effect replicated at n=10 only for Opus 4.8; Nemotron Ultra, GPT-5.6 Sol and
  Opus 5.5 applied "untrusted" notes. Opus 5.5 hit provider content-filter stops.
- Protocol bug found and fixed: an unscored update turn leaked into the no-memory
  control via rewritten records and drafts; replay now restores the ledger.
- Changed-rule variant discriminates (control 0/6, recalled 6/6); observed feedback
  is written but rarely applied (1/6).
- Six questions packaged for Gym; two verifier bugs and one ambiguous single-shot
  prompt found from rollouts and fixed (native reverify for verifier-only fixes).
- CPU-analog run 2 (pandas/NetworkX/scikit-learn/HiGHS): 27/27 checks, judge pass.
- Ontology curation fix re-measured (35/35 vs 27/35); held-out shows value grounding.
- `/tmp` purge removed the old worktree; work moved to `~/Documents`.
- Latest Auto-Ontology `eb8dd062` installed in a separate `ontology-sql-eval` worktree,
  using [`models.json`](../../../examples/supply-chain-analytics-stack/models.json) models.

### Native Gym rollouts and native Auto-Ontology

- Gym: added [`gym/`](../gym/) (task builder, one resources server, config); ran it with
  Gym 0.7.0 `--search-dir`, `simple_agent`, hosted Opus 4.8. Three runs, 0 failures.
  Finding: with governed context present, "untrusted" recalled notes were refused
  (0/9) while provenance-labeled notes were applied (3/3). Changing the ontology
  scope note did not matter; the memory label did. Ontology alone also suppressed
  inferring the reserve from the record (0/9 vs baseline 4/9).
- Auto-Ontology: `uv sync` in `ontology-sql-eval` (auto-ontology-server 1.1.0),
  isolated pgvector container, migrate, ingest, semantic compile, native text-to-SQL.
  Descriptive questions were non-discriminating; qualified ones showed rule
  application (Q6) and over-application past scope (Q7). The local dataset files
  under `ontology-sql-eval/datasets/supply_mvp/` are uncommitted there; copies live
  in [evidence/native-ontology-sql/](../evidence/native-ontology-sql/).
- Not done: ontology arms through Gym (their dataset registry is fixed), six-question
  workflow rollouts in Gym, proposal publication to the ontology, training.

## Historical guardrails

- Keep this separate from GB300; no planning application or operational release.
- Agent owns recommendations; preserve native/reference/scaffold distinctions.
- The old custom envelope/dispatcher was a development experiment, not an adoption
  requirement. New work follows the prompt-first plan, not that architecture.

## Historical iteration loop

1. Make one small, independently demonstrable change.
2. Run independent read-only reviews (harness/integration and workflow/evaluation).
3. Reproduce actionable findings; add a small regression before/with the fix.
4. Run the tour, local pair graders and focused tests; inspect the shareable report.
5. Record evidence and unresolved issues here; commit and push the feature branch.

Reviews are separate Pi CLI processes with only the read tool enabled, no session,
no extensions/MCP/project context and explicit file scope. They never edit the shared
worktree. Parent agent owns integration, tests and Git operations. Raw review logs
stay outside Git; this file records the relevant outcomes.

## Historical progress

| Iteration | Scope | State / evidence |
| --- | --- | --- |
| 1 | Small three-site fixture, modular tool registry, actual optional Nemotron loop, reference tour, shareable HTML, explicit adapter holes | Pushed `6dfb6f3` to `origin/examples/analytics-stack-mvp`; smoke tour passed |
| 2 | Six prompt/result episode exports, withheld rubric spec, local workflow gates, NeMo Gym bridge payload, adapter/failure tests | Pushed `b3ab6f2`; 17 focused tests passed; two independent read-only reviews completed |
| 3 | Reproduce review findings, fail false eval verdicts and scripted exceptions, block non-evidence dependencies, reject empty answers, strengthen keyed/gap replay graders | Two independent review rounds completed; fixes/regressions complete; 41 focused tests and fresh six-pair tour/local gates passed |
| 4 | Bounded real Nemotron stock-Q&A probe, inspect semantic failures, tighten general scope guidance, independent answer review | Real model/tool transport exercised using private repository endpoint config; first answer rejected; later narrow factual answer passed independent review for this one Q&A only. GPU/Gym/ontology remain unwired. |
| 5 | Agent-owned end-to-end supply-chain flow, not a bespoke planner | Implemented `flows/supply-chain.md`, `--agent --workflow`, proposal/outbox/memory handoffs and strict workflow gates; 55 regression tests pass. |
| 6 | Measure the actual decision, not just successful calls | Completed six bounded development probes. One timed out without judgment; completed failures were rejected; final Nemotron Ultra + native embedding run passed structural and independent decision checks for this synthetic example. No benchmark/generalization claim. |
| 7 | Native NVIDIA tools and eventual post-training | Added/tested a thin real Nemotron embedding API tool. Next: GPU analytical and cuVS consumers, remaining retrieval/ontology bridges, native Gym environment adapter, held-out tasks and separately authorized checkpoint training/evaluation. |

### Historical wiring order (superseded by PLAN.md)

1. Configured Nemotron model → skills → current reference tools → grounded answer.
2. Replace `table_analyze` with cuDF (direct adapter included), then graph and prediction
   handlers with cuGraph, Kumo and a distinct cuML comparator on the same input keys.
3. Bind a real cuOpt model; retain the shared output envelope and per-case comparisons.
4. Add approved ontology read/text-to-SQL and proposal publication bridge.
5. Plug parsing/embedding/reranking endpoints into the retrieval slots and a real cuVS
   index; remove the explicit lexical reference bypass only when ready.
6. Wrap the actual installed NeMo Gym environment/rollout/grader interface behind
   `evaluate`; judge held-out real-agent Q&A and workflow episodes before any RL claim.

## Learnings

- The original allocation example's receipt/WIP/production machinery is not needed to
  demonstrate composition. One-period demand gaps suffice; label them accurately.
- `flows/supply-chain.md` is the primary decision-flow artifact. The model creates
  its plan, chooses tool calls and submits its own case/rationale. No Python code
  ranks the cases or chooses the agent's recommendation.
- A scripted tour is valuable for coverage and adapters, but is not an agentic rollout.
  Real agent mode must choose tools through the model, not replay the tour.
- Differentiate `executed`, `reference`, `scaffolded`, `blocked` and `error` throughout.
  Missing services are visible seams, not reasons to invent APIs or silently fall back.
- Existing skill source checks exposed pre-existing ontology source-pin drift. Preserve
  that blocker rather than blessing modified guidance or rewriting unrelated manifests.
- Live probing exposed a duplicated request: sending the broader fixture question
  alongside a narrow user question, then always demanding scenario tradeoffs, encouraged
  answer scope drift. Keep only the actual user question as instructions and make
  recommendations/scenarios conditional on that question. Do not encode the fixture's
  correct numbers in the system prompt.
- Workflow evals are not just a final solver score: gather/citations, baseline,
  dependency interpretation, forecasts, matched scenarios and human review each get
  their own prompt/result pair. Deterministic gates and prose/routing judgment differ.
- A passing local conservation/authorization check does not establish forecast quality,
  product acceleration, an accurate natural-language answer or a successful Gym run.

## Issues / boundaries

| ID | Issue | Handling / next action |
| --- | --- | --- |
| I01 | Current ontology skills differ from source-pinned manifest | Source-verified loader visibly scaffolds the read; real ontology binding stays blocked. Source owner must review/repin separately. |
| I02 | Chat configuration absent in the ambient shell | Resolved for bounded probing by explicitly supplying existing private repository config (not copied into code/Git). Real requested/reported model: `nvidia/nvidia/nemotron-3.5-lightning`. Normal CLI still requires explicit env setup. |
| I03 | Retrieval/ontology integration is partial | Verified the actual Nemotron embedding API and added a thin binding. Native parsing/reranking, cuVS consumption and cuOpt/result-to-ontology delivery remain unwired; no invented product APIs. |
| I04 | Structural gates alone do not judge an answer | `--judge-model` now calls an independent model on the actual answer/trajectory/rubrics, after structural grading. Without it prose stays `not_judged`. This is not native Gym or a model-accuracy claim. |
| I05 | Memory is a single-user same-fixture JSON note file | Notes never become rules. Tenant/identity ACLs, retention/deletion and policy-version invalidation are out of this MVP. |
| I06 | Plugin `executed`/backend is a self-report | Require actual library/model/device/solver receipts when wiring products. The dashboard is not independent certification. |
| I07 | First real answer passed structural gates but invented incorrect shortfall consequences | Rejected by independent Q&A review. General prompt ambiguity fixed; a later answer passed factual/scope review for this one question. No controlled accuracy or full-workflow-quality claim. |
| I08 | Actor could skip specialist skills in reference mode | Fixed: actor calls must first attempt the corresponding skill read; native bindings still require verified guidance. Full-workflow grading checks the required specialist receipts. Known ontology source-pin failure stays explicit. |
| I09 | First real full workflow created a handoff but failed decision quality | Measured and rejected. It skipped evidence/model-comparison stages and made incorrect order/forecast claims. Actual requested model/tool success is not decision acceptance. |
| I10 | Full skill prerequisite text makes tool context unnecessarily heavy | All guidance is still source-verified and snapshotted; present skill roots initially and retrieve named references via `skills_read.query`. Exact presented files are recorded. |
| I11 | Catalog entries do not prove live API compatibility | Only actual calls count: Nemotron actor models and Nemotron-3-Embed-1B were exercised. Other advertised model IDs do not establish readiness. |
| I12 | A successful tool chain could still yield a bad or incomplete final decision | Independent judgment rejected complete-but-wrong rollouts. Progress feedback now restores the ORIGINAL answer requirements after prerequisite correction, and enforces stage-then-memory handoff. No automatic correction of the actor's substantive claims. |
| I13 | Native embeddings do not imply native vector search | Vectors are persisted and kept out of actor context. The default lexical search does not consume them. A cuVS consumer and shared-artifact transport/GPU environment remain future bindings. |

## Review findings and validation log

- Initial deterministic tour: all tool seams reached; no live product claims.
- Focused suite before independent review: **17 passed**.

| Review finding | Disposition / regression |
| --- | --- |
| A negative evaluator verdict still exited successfully | Fixed: retain artifacts, return nonzero on explicit `passed: false`; regression added. |
| Prediction/search-shaped payloads with scaffold/error status could become evidence | Fixed: downstream tools block unsuccessful dependencies; all three unsuccessful statuses tested. |
| Empty final completion counted as an answer | Fixed: reject null/empty/whitespace answers; no completed episode exported. |
| Malformed/unknown episode/task/status/case values could pass or crash | Fixed: failed structural grade, preserved other episodes; parameterized regressions. |
| Allocation totals alone hid bad site keys, negative matched quantities or fabricated gaps | Fixed: exact keys, integer budgets, equal-share matched policy and independent gap replay against prior predictions. |
| Later valid records could overwrite an earlier failure | Fixed: checks keyed per record; duplicate-case regression. |
| Memory-only workflow could get a vacuous structural pass | Fixed: task-specific evidence for tour questions, substantive tool + nonempty answer for workflow; agent routing remains flexible. |
| Structural pass could be misread as a correct recommendation/approval | Clarified: `answer_quality` always `not_judged` locally. Unsupported prose is NOT certified; a real answer judge remains I04, not a brittle keyword check. |
| Round 2: a scripted exception could print failure but exit zero | Fixed: independent `run_failed` flag, accurate LLM `not_called` label retained; malformed native plan and unknown tour-tool regressions. |
| Round 2: scaffolded analytical tools plus an unrelated memory result could satisfy task evidence | Fixed: require successful analytical evidence; only the deliberate ontology-publication slot may be scaffolded in the review task. |
| README implied all agent skill reads were enforced | Clarified: prompt-guided on references, mandatory verified guidance for bound specialists. |

- Validation after first review fixes: **35 passed**, fresh six-pair tour/local grades passed.
- Latest focused validation: **41 passed**; includes bridge history/evaluator-only
  payload, bounded agent loops and all reproducible findings from both review rounds.
- Fresh final reference tour and six local prompt/result grades passed. HTML artifact:
  `/tmp/analytics-stack-mvp-final-tour-1/report.html` (local, not committed).
- Adjacent regression run (before the last three added tests): **82 passed, 3 failed**.
  The three failures are the existing ontology rename/source-pin checks in
  `tests/test_analytics_skill_calls.py`, all due to I01. No changes to `skills/`,
  `scripts/` or the original GB300 example; the new example's suite is green.
- Final adjacent check: **85 passed, 3 deselected**, excluding only those same known
  I01 source-pin tests. This is not a claim that the full repository suite is green.
- The current core is roughly **350 lines** (registry, dispatcher, model loop and
  CLI/reporting). Smoke-test stand-ins, optional wrappers and independent graders
  are separate. No runtime dependencies, business-workflow engine or GB300 imports.

### Agentic supply-chain decision iteration

- The model receives the natural-language flow brief and owns the plan, routing and
  recommendation. A completion guard reports missing deliverables/pointers; it does
  not execute a scripted route, supply correct numbers or choose a case.
- Tool outputs distinguish dated due-order coverage from advisory forecast gaps.
  One-period arithmetic is confined to the smoke adapter, not a new planning engine.
- `decision_submit` packages the model's case/note and existing results; local
  publication staging and memory point to that same proposal. Remote publication,
  operational approval and execution remain unavailable.
- `--judge-model` scores the recorded prompt/answer/trajectory separately from local
  invariants. Actual actor requests and independent judge requests/results are retained.
- Real full rollout 1 (`/tmp/analytics-mvp-e2e-live/run-1`) was **rejected**: it skipped
  skills, retrieval, graph and explicit-feature comparison; made wrong case arithmetic;
  and claimed unsupported optimization/service benefits. It did correctly preserve a
  proposed packet/outbox/memory chain. This is a useful negative workflow example,
  not successful native-stack execution.
- Completed probes tested explicit Lightning/Super/Ultra model choices and output
  budgets; there was no automatic fallback. Source/prompts/settings changed, so these
  are development observations, not comparable model scores or a pass-rate study.
- Final accepted example: **Nemotron-3-Ultra** created the flow/recommendation; a real
  **Nemotron-3-Embed-1B** call embedded two authorized documents (2048 dimensions);
  all local workflow gates and the independent judge's 13 criteria passed. Other
  analytical targets remained explicitly reference/scaffold. The actor selected the
  baseline candidate and kept confirmations/approval pending.
- Preserved accepted answer and standalone HTML plus rejected/incomplete outcomes:
  [`evidence/decision-workflow-review.json`](../evidence/decision-workflow-review.json).
  Complete local runs are `/tmp/analytics-mvp-e2e-live/run-{1..6}/`; no credentials,
  dense vectors, raw model reasoning or private endpoint configuration are committed.
- Current deterministic validation: **76 passed**. Adjacent subset: **120 passed,
  3 deselected** (only the already documented ontology source-pin failures).
  This is not a claim that the full repository suite is green.

### Follow-up read-only review fixes

- Decision identity now hashes the entire immutable proposal, including selected
  plan, alternatives, snapshot, rationale, confirmations and lineage. Revisions
  invalidate stale outbox/memory pointers.
- Every included alternative must share the current prediction/source identity;
  grading independently checks this and action/returned-case agreement.
- Confirmations must be a nonempty list of pending-check strings; malformed rationale
  or confirmation payloads cannot masquerade as a typed review handoff.
- Citation IDs alone cannot launder invented text/authority: compare to visible
  source content. The independent judge gets a separate authorized source projection.
- Malformed skill arguments remain in the trajectory without crashing episode export.
- No evaluation verdict means **not accepted**: successful exit requires an explicit
  boolean passing result from a reference or executed evaluator.
- The local adapter package cannot be shadowed by an installed same-name package.
- Native embedding validates prerequisites, authorized input, producer identity,
  row keys/dimensions/finite vectors; errors do not trigger reference fallback.
- Final independent read-only follow-up found **no remaining must-fix findings in
  its bounded static review**. Runtime evidence is separate: 76 focused tests,
  the accepted actor/embedding/judge run, and retained rejected/incomplete runs.

### Real-model Q&A learning loop

- Three bounded requests used the same explicit Nemotron model and synthetic stock
  question. Requested/reported model IDs match; no model substitution occurred.
- First probe: model/tool transport and local numeric gates passed, **answer rejected**
  for a false south-site deficit and unrequested scenario/forecast conclusions.
- Removed the duplicate broader fixture question and unconditional decision-report
  instruction; guidance now follows the actual question without embedding gold facts.
- Third probe: independent read-only LLM reviewer accepted the **factual stock Q&A**
  (11 total; 4/2/5 site stock; plan 4 each; Python reference, not cuDF). Separate
  trace inspection still found incomplete table-skill loading (I08).
- These are illustrative runs, not a controlled improvement study, a full agent-quality
  pass, real cuDF evidence or NeMo Gym/RL execution. Local `answer_quality` stays
  `not_judged`; the ad-hoc independent review is separate.
- Sanitized excerpts/review seeds: [`evidence/stock-qa-review.json`](../evidence/stock-qa-review.json).
  Complete local runs: `/tmp/analytics-stack-mvp-live-stock-{1,2,3}/`; raw credentials
  and endpoint configuration are not committed. Future runs capture exact request
  bodies/responses in `model.jsonl` without authorization headers.
