---
name: analytics-problem-discovery
version: "0.1.0"
description: Use for analytics translation, evidence discovery, NVIDIA data/ML/graph/optimization routing, and synthesis. Do NOT use for specialist execution.
license: Apache-2.0
status: nvidia-stack-adapted
metadata:
  author: "NVIDIA <opensource@nvidia.com>"
  tags:
    - analytics
    - discovery
    - routing
    - orchestration
    - nvidia
---

# Analytics Problem Discovery

## Purpose

Translate an ambiguous request into an answerable analytical question, inspect the actual evidence and capabilities, choose the smallest justified NVIDIA analytics workflow, define its handoffs and validation gates, and synthesize verified results.

This is a **meta skill**. It owns translation, discovery, routing, cross-stage contracts, and synthesis. It does not duplicate cuDF transformations, cuML fitting, cuGraph algorithms, cuOpt formulation/solving, source-specific querying, or publication.

Required local guidance: [problem framing](../shared/problem-framing.md), [result interpretation](../shared/result-interpretation.md), and the generalized [NVIDIA analytics routing map](references/nvidia-analytics-routing.md). The repository-wide [NVIDIA stack contract](../NVIDIA-STACK.md) remains the source for this workspace's optional semantic and relational extensions.

## Prerequisites

- The user's request and intended deliverable.
- Access to the relevant workspace, source catalog/schema, existing artifacts, and installed skill/tool catalog.
- Permission to inspect the required sources. Execution, write, or deployment permission is separate and must not be inferred.
- No API key is required by this reasoning skill itself; selected sources and runtimes may require their own credentials.

## When to use this skill

Use it when the request is ambiguous, spans multiple analytical stages, requires source/capability discovery, or needs an end-to-end plan or synthesis.

Examples:

- “Which operational problem can these tables answer, and what should we run?”
- “Predict late deliveries, then choose interventions under a budget.”
- “Do we need cuDF, cuGraph, cuML, cuOpt, or a combination?”
- “Review this analytics pipeline plan and identify unjustified stages or missing handoffs.”

Do **not** invoke the full discovery workflow for a narrow, already-specified implementation request such as “convert this tested pandas groupby to cuDF” or “fix this cuGraph BFS call.” Route directly to the matching product skill. Do not use this skill as permission to run every NVIDIA library.

## Instructions

### 1. Capture the user outcome

Restate what the user needs to understand, predict, compare, or decide. Record:

- intended use and audience or decision owner;
- entity/population and one-row grain;
- time horizon, prediction/planning origin, and units;
- requested measures, comparison baseline, and success criteria;
- constraints, preferences, uncertainty, and acceptable latency/cost;
- required output form: answer, code, validated dataset, model, graph result, or plan.

Ask only clarifications that could change the route, result, or authorization. If a noncritical assumption is needed, label it and make it testable. Relative dates need a reference date; “best,” “risk,” and “important” need operational definitions.

### 2. Inspect before asking or routing

Inspect the approved workspace and source/tool catalogs before asking the user to repeat information already available. Check:

- source tables/files, schemas, keys, row grain, units, timestamps, and sample values;
- source authority, snapshot/revision, access, and point-in-time availability;
- existing reports, models, graph outputs, optimization results, and their identities;
- installed product skills, interfaces, versions, GPU/runtime readiness, and supported capabilities;
- tests, acceptance criteria, and downstream consumers.

Distinguish four blockers:

1. **semantic** — a term, measure, relationship, or unit is undefined;
2. **data** — required rows/fields/history are absent or low quality;
3. **capability/runtime** — the needed API, hardware, package, or method is unavailable;
4. **authorization** — inspection, execution, write, or operational action is not permitted.

A field's presence is not an observed finding. Documentation that an API exists is not runtime evidence. A registered procedure is not an already executed result. Likewise, an existing scenario's parameters are not the current user's selected scope. Inspection can resolve factual questions about available data, but cannot supply a missing choice of intervention, amount, period or objective. When those choices could change the answer, ask a focused clarification. Do not restate an ambiguous request as if an existing example were already chosen. When material intent is unresolved, lead with the focused clarification and, if useful, briefly name available examples. Defer their numerical comparisons and operating recommendations until the user selects the scope; do not bury the clarification after a full answer to an unconfirmed question.

### 3. Translate to an answerable contract

Produce a concise contract:

```text
question
→ population / grain / horizon / origin
→ measures and baseline
→ available evidence
→ assumptions and blockers
→ required output and acceptance tests
```

Classify intended claims as descriptive, diagnostic, predictive, prescriptive, causal, or a combination. Keep evidence classes separate:

- observed source facts;
- deterministic computations;
- model estimates/predictions;
- scenario assumptions;
- optimization recommendations;
- approved or committed actions.

Prediction does not establish causality. Optimization chooses within an encoded model; it does not prove the model's assumptions or authorize execution.

### 4. Select the smallest justified route

Explain **what methods/libraries/tools are appropriate**, why they answer the unknown, what evidence they require, and how their output will be checked. Use the installed skill catalog rather than assuming a skill name or capability exists.

| Need | Primary route |
|---|---|
| Inspect, clean, join, aggregate, or validate tabular data | cuDF data-preparation/API skill |
| Supervised or unsupervised classical ML on explicit features | cuML machine-learning skill |
| Multi-hop topology, paths, components, centrality, or communities | cuGraph graph-analysis skill |
| Choose actions under explicit objectives and constraints | cuOpt formulation, then the matching API/solve skill |
| Explore unresolved objective tradeoffs | cuOpt multi-objective exploration after formulation |
| Retrieve semantically governed facts | Installed semantic/query skill, when a governed layer exists |
| Predict from a supported relational foundation model | Installed relational-prediction skill, when selected explicitly |

Routing tests:

- A one-hop join/count is tabular, not graph analysis.
- A relationship column alone does not justify cuGraph.
- A large table alone does not justify distributed execution or ML.
- A target/label plus future unknown can justify prediction; historical aggregation alone does not.
- One objective with interacting decisions and constraints can justify optimization.
- A hard limit is not automatically a second objective.
- **do not force every request through every product**; route only stages that answer a declared unknown.

If two methods are plausible, state the discriminating assumption or propose a bounded comparison. Do not silently substitute a generic backend when the user requested an NVIDIA implementation; an explicit CPU reference is a comparator, not evidence that the GPU product ran.

### 5. Define an executable stage plan

For each selected stage declare:

```yaml
id: unique-stage-id
owner: installed-skill-or-tool
status: planned | ready | blocked | completed | rejected
inputs: [stable, versioned artifacts]
operation: exact analytical purpose
outputs: [typed, stable-keyed artifacts]
validation: [deterministic and statistical gates]
stop_conditions: [missing evidence, unsupported runtime, failed quality]
handoff: [consumer plus key/time/unit contract]
```

A stage is `ready` only when its required inputs, semantics, capability, access, and acceptance gates are present. Keep operator permission, agent selection, execution authorization, and actual dispatch distinct.

Cross-stage handoffs use stable business keys, not row order. Include snapshot/origin time, units, population, producer/model identity, and uncertainty where applicable. Graph features and predictions handed to optimization remain evidence inputs, not constraints or causal effects unless the formulation explicitly makes them so.

### 6. Execute through specialists and preserve receipts

Delegate implementation to the selected product skill or tool. Require each stage to return:

- exact input/output identities and code/config version;
- runtime/backend/version and acceleration or fallback evidence;
- materialized keyed output location;
- validation results and literal status;
- unresolved limitations and failed attempts.

Do not claim a planned stage ran. Preserve valid upstream findings when a downstream stage fails. A rejected result may reveal a missing requirement; update/version the contract and reroute rather than silently changing policy.

### 7. Synthesize for the user

Lead with the translated question and the strongest verified finding. Then report:

1. what was observed, computed, predicted, or optimized;
2. implications for the user's decision or next action;
3. validation and sensitivity that support the claim;
4. failed/blocked stages and what remains unknown;
5. assumptions, scope, and required approval before action.

Match claim strength to evidence. Truncated, sampled, stale, failed, or fallback results stay visibly qualified. Recommendations remain uncommitted until the appropriate owner approves them.

## Examples

### Direct route

**Request:** “Convert this tested pandas CSV filter/groupby to explicit cuDF.”

**Route:** Directly use the cuDF implementation skill. The output contract and tests already exist; a multi-stage discovery plan adds no value.

### Composed route

**Request:** “Which accounts are likely to cancel next month, and which eligible retention offers should we select under a fixed budget?”

**Route:**

1. cuDF: create one leakage-safe feature row per `account_id × prediction_origin` and validate joins/time availability.
2. cuML: fit/evaluate cancellation probabilities against a baseline and return keyed predictions.
3. cuOpt: formulate offer decisions, budget/contact constraints, and an approved retention-value objective; solve and replay the saved plan.
4. Synthesis: separate observed account facts, predicted risk, and recommended interventions.

Do not add cuGraph unless multi-hop network structure actually answers part of the question.

### Stop instead of fabricate

If intervention cost units or the cancellation-label definition are missing, mark the affected stage blocked and ask the focused question. Do not insert a midpoint cost or redefine the target merely to complete the workflow.

## Troubleshooting

| Symptom | Cause | Solution |
|---|---|---|
| Every library appears in the plan | Routing followed the catalog rather than the question | Remove stages that do not resolve a declared unknown |
| User is asked for known schema details | Discovery skipped workspace inspection | Inspect approved sources first, then ask only material gaps |
| A stage is called complete without artifacts | Planned capability was confused with execution | Require a runtime receipt and validated keyed output; reset status |
| Handoff loses entities or changes totals | Row order or mismatched grain replaced stable keys | Define key/time/unit contracts and reconcile at both sides |
| Final brief implies an action is approved | Recommendation and commitment were conflated | Label evidence classes and name the required decision owner |
| Downstream failure hides useful findings | Pipeline was treated as all-or-nothing | Preserve validated upstream evidence and report the exact blocker |

## Limitations

- This skill cannot recover facts or definitions absent from accessible sources.
- It does not guarantee that an installed package has GPU hardware, memory, permissions, or supported methods at runtime.
- Its route is only as sound as the inspected catalog and stated analytical contract.
- It is not a causal-inference method, model validator, solver, deployment system, or approval authority.
- Product names, APIs, and skill IDs evolve; resolve them from the installed catalog and current repository documentation.

## Output

Return a `QuestionSpec`, `DiscoveryResult`, `RoutePlan`, and—after specialist execution—a `DecisionBrief`. Each must retain assumptions, source/artifact identities, evidence classes, validation state, and blockers. See [runtime-contract.yaml](runtime-contract.yaml) for this workspace's typed boundary.
