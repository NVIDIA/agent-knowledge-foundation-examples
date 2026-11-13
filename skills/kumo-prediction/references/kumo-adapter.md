# Kumo client adapter reference

Product-specific companion to the evergreen predictive workflow. Verify these bindings against the **installed client version and endpoint** before use; this is not a guarantee about future releases.

Authoritative sibling-checkout references: `docs/get-started/quickstart.md`, `docs/reference/prediction-output.md`, and `e2e/AGENTIC_EVAL.md`. The repository integration uses `evals/configs/kumo-agentic-v1.json`, `evals/harness/kumo-agentic.md`, and `scripts/import_kumo_agentic_results.py`; reuse that adapter rather than inventing a second one.

## Current client path

`relational.Graph` → `RelationalClient(...).relational(graph).predict(...)` or `predict_task(...)` → prediction frame.

- Do not call the engine directly or invent `/v1/predictions` payloads.
- Declare/verify table roles, primary/foreign keys, time columns, target entity, PQL/typed task, anchor, lookback/window, units, and `indices`/predict population.
- For a dedicated NIM, check `client.health_ready()` against the actual endpoint. Client-side `models()` and `capabilities()` are not endpoint readiness evidence.
- NVIDIA API Catalog is a distinct transport boundary: its current artifact is `nvidia/kumo-relational`, served at `https://ai.api.nvidia.com/v1/structured-data/nvidia/kumo-relational/predictions` with Bearer authentication. It is not the OpenAI-compatible `integrate.api.nvidia.com/v1` route. For repository-only RelBench evaluation, `scripts/run_kumo_relbench.py` adapts path/auth while retaining SDK-owned graph sampling and payload construction; standalone examples do not require this runner. The loopback adapter's synthetic health response is not independent hosted-service readiness evidence; a successful hosted prediction is the live gate.
- Preserve endpoint/model/package identity and `ENTITY` plus `ANCHOR_TIMESTAMP` where supplied. Verify the full task-dependent key rather than joining by row position.
- Binary/regression outputs are typically per entity; multiclass adds class; temporal links add ranked item; forecasting adds step. Confirm the current task schema rather than hardcoding a universal one-row-per-entity gate.
- `return_embeddings=True` adds a column, not a new business-row population. Explanations are scoped to the selected entity via `indices=` in the documented path.

A cuML alternative is a separately labeled implementation, not a Kumo result. API availability does not establish model quality, and successful client execution does not establish point-in-time correctness.
