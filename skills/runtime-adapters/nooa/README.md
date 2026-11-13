# NOOA Analytics Workflow Runtime Adapter

**Status:** experimental runtime substrate

**Compatibility:** Python 3.12 or 3.13; validated with NOOA 0.0.10

This is an implementation adapter, **not a model-facing analytical skill**. An
analytics agent runs on this substrate; it does not route to or activate NOOA
as if NOOA were another analytical method.

Turn analytics methodology into executable agent software without turning
probabilistic output into unverified fact.

## Scope

Use this adapter to **implement an analytics agent**, not to perform the domain
analysis itself. The methodology skills remain authoritative for analytical
judgment. This adapter determines where that judgment lives in NOOA and where
ordinary Python must retain control.

Use alongside:

- `analytics-problem-discovery` for translation, discovery, routing, and synthesis;
- exactly the specialist skill required by the selected stage;
- the worked example's pre-results documentation and source data.

Do not use this adapter to modify the claim-bearing evaluation runner. A demo
workflow may later be evaluated, but its runtime architecture and the eval
control plane remain separate.

## Architecture rule

Build five separable layers:

1. **Methodology** — the SKILL.md files define analytical judgment and NVIDIA product semantics.
2. **Contracts** — Pydantic models define every stage input, output, status,
   evidence reference, and handoff.
3. **NOOA adapter** — agentic methods perform bounded judgment; a real Python
   orchestrator fixes order, branching, pause/resume, and acceptance.
4. **Executors** — deterministic dataframe, SQL, graph, ML, or solver code
   produces typed, content-addressed receipts.
5. **Presentation** — one bounded synthesis method translates only verified
   receipts into user language.

An example supplies data and a scenario. It must not define the runtime API.
Executors and contracts should therefore accept domain-neutral artifacts and
be reusable across example folders.

Read [`adapter.yaml`](adapter.yaml) for the machine-readable NOOA mapping and
[`patterns.md`](patterns.md) for implementation templates. Each analytical
skill's adjacent `runtime-contract.yaml` is the agent-framework-neutral source
of stage judgments, deterministic operations, artifacts, gates, and handoffs.

## Method boundary

Use an ellipsis method only for a judgment that genuinely benefits from an
LLM. Use one method for one judgment.

```python
@strategy(PredictStrategy(), ScopedContext(events=EventQuery.current_call()))
async def route(
    self,
    question: QuestionSpec,
    discovery: DiscoveryResult,
) -> RoutePlan:
    """Choose analytical stages without performing them."""
    ...
```

The method name, signature, docstring, and return type are the prompt contract.
Do not interpolate method arguments into the docstring; NOOA already renders
them as data.

Use a real, usually hidden, method for orchestration:

```python
@hidden
async def run(self, request: Request) -> FinalAnswer:
    question = await self.translate(request)
    discovery = await self.discover(question, request.catalog)
    self.verify_discovery(discovery, request.catalog)
    route = await self.route(question, discovery)
    receipt = self.execute(route)
    self.verify_receipt(receipt)
    return await self.synthesize(question, receipt)
```

The LLM may propose. Python decides whether the proposal advances.

## Strategy selection

Choose the lightest strategy that can do the work:

| Work | Default |
|---|---|
| Classification, extraction, translation, routing, grounded synthesis | `PredictStrategy` |
| Known arithmetic, joins, graph traversal, model fitting, solver execution, validation | ordinary Python executor |
| Unknown multi-step tool use or exploratory code | `CodeActStrategy`, only in an OS sandbox |
| Sequencing, retries, authorization, pause/resume, acceptance | ordinary Python orchestrator |

Do not use CodeAct merely because the task involves data. If the computation is
known, deterministic code is cheaper, safer, testable, and easier to certify.
NOOA's AST restrictions are defense in depth, not containment. A CodeAct worker
requires OS-level isolation, restricted mounts/network, least-privilege
credentials, resource limits, cancellation, and durable traces.

## Contract design

Every stage returns a named model rather than a raw dictionary. Prefer enums or
`Literal` values for identifiers the model must select, including approach,
interaction shape, skill name, status, and claim type. Bound list lengths to
keep retries and demo output manageable.

A reusable artifact envelope should include:

- artifact ID and schema version;
- producing stage and terminal status;
- source/configuration hashes;
- typed payload or a content-addressed payload reference;
- evidence IDs exposed to downstream stages;
- validation receipts and explicit unavailable fields;
- predecessor IDs for retries or revisions.

Pydantic validates structure, not truth. Follow every generated result with a
deterministic verifier. At minimum:

- reject unknown evidence, tool, stage, and skill IDs;
- require evidence for every `READY` opportunity and every factual claim;
- reconcile entity keys and row counts across handoffs;
- require terminal execution status before reading values;
- re-check constraints, joins, predictions, or graph invariants outside the
  model;
- verify that every reported numeric value is present in evidence cited by the
  same claim;
- preserve valid upstream artifacts when a later stage fails.

## Skills and context

Do not inject every methodology file into every call. Our live factual
synthesis used about 5,306 prompt tokens with two full skills versus 1,529 with
the same typed contract and no full skill text, with no observed answer-quality
benefit in that single smoke.

Apply guidance in this order:

1. Encode universal, non-negotiable rules in types and deterministic gates.
2. Put short task-specific instructions in the method docstring.
3. Pass current data through typed method arguments.
4. Add one bounded, stage-relevant methodology excerpt through
   `ScopedContext` only when judgment still requires it.
5. For CodeAct only, expose a `TextSkill` for on-demand `doc(self.skill)`
   discovery rather than eagerly rendering all nested references.

Treat skill hashes as runtime identity. Current full-guidance loaders hash the declared dependency bundle (stack, selected card and required references), not just a card. Record legacy requested names separately from canonical resolution; historical prompt hashes do not prove current-byte replay. Keep untrusted user/source content in
method arguments, never in the trusted methodology context.

## State and event history

Use explicit typed arguments as the default handoff. For independent jobs or
batch examples, use `EventQuery.current_call()` so a previous answer cannot
silently influence the next prompt. Construct one agent instance per concurrent
job.

Keep broader history only when sequence is part of the task, such as eliciting
latent constraints or revising a decision after user feedback. Even then,
materialize accepted decisions and constraints into typed authoritative state;
do not rely on conversational memory as the only record.

For a workflow that pauses for human input:

1. save completed typed artifacts on the agent;
2. record a typed pending-input request with a stable ID;
3. save a snapshot with `SQLiteStorageManager`;
4. release storage ownership before process handoff;
5. restore into a compatible fresh agent;
6. validate the supplied response and continue from the first unfinished step.

Never rerun completed expensive stages merely because a human handoff crossed a
process boundary.

## Evidence-first execution

An executor receives a typed request and returns a typed receipt. It must not
return prose as its primary interface. Keep exact computation and verification
inside traced methods so the call tree shows the complete workflow.

For factual tasks, use:

```text
run
├── execute              deterministic
│   └── verify           deterministic, fail closed
└── synthesize           one bounded Predict call
```

The synthesis method receives the verified receipt, not raw unrestricted
clients or hidden reference answers. It may translate evidence but cannot add
new results. Validate its evidence IDs and quantitative claims after return.

## Tracing

For unattended runs, explicitly configure a durable exporter; automatic viewer
tracing has no file fallback.

```python
from nooa.tracing import enable_tracing, exporters, flush_traces

enable_tracing(
    exporters=[exporters.journal_file("traces/workflow")],
    experiment="analytics-workflow",
)
try:
    result = await agent.run(request)
finally:
    flush_traces()
```

A useful trace contains the outer orchestrator, deterministic executor and
verifier, generation method, provider call, and tool calls as nested spans.
Associate session/task/run IDs outside secrets with the trace. Trace storage is
operational evidence; it does not replace content hashes, typed receipts, or
claim-bearing provenance.

## Human-facing behavior

Do not expose the framework as the product experience. Show the user:

- the translated question;
- what the data supports and what it does not;
- the selected route and current stage;
- required clarification or approval;
- verified results and evidence;
- caveats, tradeoffs, and next action.

Hide implementation plumbing and the outer `run` method from generated code.
For a factual insight, do not request a decision owner unless ownership changes
the analysis. Do not ask users to resolve distinctions that are mathematically
equivalent under the stated constraints.

## Tests required before a demo

Use `FakeLLMClient` for hermetic behavior tests and at least one bounded live
smoke. Test:

- malformed `Literal` output retries or fails closed;
- unknown evidence and skill IDs are rejected;
- `READY` without evidence is rejected;
- deterministic execution makes zero model calls;
- each numeric claim is supported by a cited metric;
- prior independent-call markers are absent with scoped event history;
- source mutation, unresolved references, cycles, infeasibility, or unhealthy
  status blocks synthesis;
- traces contain orchestrator, executor, verifier, generation, and provider
  spans;
- reference answers and expected-findings content never enter the runtime
  prompt;
- full-skill and distilled-context token costs are measured before choosing the
  production prompt shape.

## Stop conditions

Stop implementation or the demo when:

- the model can bypass execution or verification;
- stage outputs are untyped or lack stable identity;
- a factual answer can introduce uncited values;
- independent jobs share unfiltered event or mutable tool state;
- a required tool exposes write/admin authority unnecessarily;
- CodeAct runs without OS containment;
- reference answers leak into agent input;
- a plan is presented as an executed result;
- traces omit the first incorrect boundary.
