# NOOA adapter patterns

These templates consume the framework-neutral `runtime-contract.yaml` files.
Replace artifact types and verifiers with the selected skill's contract; do not
copy one example's domain schema into the shared runtime.

## Typed judgment with explicit history

```python
from nooa import Agent, strategy
from nooa.context_blocks import ScopedContext
from nooa.runtime import EventQuery
from nooa.strategies import PredictStrategy

class WorkflowAgent(Agent):
    @strategy(PredictStrategy(), ScopedContext(events=EventQuery.current_call()))
    async def route(
        self,
        question: QuestionSpec,
        discovery: DiscoveryResult,
    ) -> RoutePlan:
        """Choose stages and handoffs without performing the analysis."""
        ...
```

Use `current_call()` when arguments contain the complete handoff. Preserve
bounded history only for genuinely conversational elicitation.

## Deterministic executor and verifier

```python
class WorkflowAgent(Agent):
    def execute_graph(self, request: GraphRequest) -> GraphReceipt:
        """Execute the validated graph request and return a typed receipt."""
        return graph_executor.execute(request)

    def verify_graph(self, receipt: GraphReceipt) -> GraphReceipt:
        """Reject unresolved keys, invalid topology, or unreconciled output."""
        if receipt.status != "PASS":
            raise ValueError(receipt.status)
        if receipt.result_count != len(receipt.entity_keys):
            raise ValueError("result coverage does not reconcile")
        return receipt
```

The executor returns data, identity, and checks—not prose.

## Unskippable orchestration

```python
from nooa import hidden

class WorkflowAgent(Agent):
    @hidden
    async def run(self, request: Request) -> FinalAnswer:
        question = await self.translate(request)
        discovery = await self.discover(question, request.catalog)
        self.verify_discovery(discovery, request.catalog)

        route = await self.route(question, discovery)
        self.verify_route(route)

        receipt = self.execute(route)
        self.verify_receipt(receipt)

        answer = await self.synthesize(question, receipt)
        self.verify_answer(answer, receipt)
        return answer
```

A prompt may request verification, but only this Python control flow makes it
mandatory.

## Evidence-bearing synthesis

```python
class Claim(BaseModel):
    kind: Literal["fact", "calculation", "estimate", "recommendation"]
    statement: str
    evidence_ids: list[str] = Field(min_length=1, max_length=5)

class FinalAnswer(BaseModel):
    answer: str
    claims: list[Claim]
    caveats: list[str]

@strategy(PredictStrategy(), ScopedContext(events=EventQuery.current_call()))
async def synthesize(
    self,
    question: QuestionSpec,
    receipts: list[ExecutionReceipt],
) -> FinalAnswer:
    """Answer only from verified receipts and cite every factual claim."""
    ...
```

After return, reject unknown evidence IDs and numbers absent from metrics cited
by the same claim. Pydantic cannot establish this external truth by itself.

## Selective methodology context

```python
with ScopedContext(context={"active_methodology": bounded_skill_excerpt}):
    plan = await agent.formulate(question, evidence)
```

Use the specialist skill for the current judgment. Do not place all skills in a
class-level context block. Current source data belongs in method arguments.

## Durable human handoff

```python
storage = SQLiteStorageManager("workflow.db")
agent = WorkflowAgent(storage=storage, llm=llm)
try:
    await agent.run(request)
except NeedsHumanInput as pending:
    snapshot_id = storage.save_snapshot(agent)
finally:
    storage.close()
```

On resume, construct a compatible fresh agent, restore the snapshot, validate
the typed human response, and continue from the first unfinished stage. Release
the storage lock before process handoff.

## Durable traces

```python
enable_tracing(
    exporters=[exporters.journal_file("traces/workflow")],
    experiment="analytics-workflow",
)
try:
    result = await agent.run(request)
finally:
    flush_traces()
```

The expected tree is orchestrator → executor → verifier → synthesis → provider.
