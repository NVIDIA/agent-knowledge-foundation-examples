# NVIDIA analytics stack contract

This repository's analytics skills target the NVIDIA semantic and RAPIDS analytics stack. Do not silently substitute a generic dataframe, graph package, AutoML package, or solver when the named NVIDIA surface is requested. An explicitly configured CPU comparison arm may use pandas/PyArrow, scikit-learn or HiGHS under the same business workflow and tool contracts, with matched task/inputs/quality and disclosed implementation differences. This is a comparator, not evidence that cuDF/cuML/cuOpt ran or an unannounced fallback.

| Reasoning stage | NVIDIA surface | Required output |
|---|---|---|
| Ontology discovery and descriptive/diagnostic Q&A | **GSF** semantic layer and MCP/API | readiness receipt, semantic evidence, generated SQL, rows, truncation state, and answer |
| GPU tabular preparation and deterministic verification | **NVIDIA cuDF** | source/schema hashes, row/null/dtype checks, operation identity, stable-keyed output, pandas/reference parity, and GPU/runtime identity |
| Explicit graph algorithms | **NVIDIA cuGraph** over cuDF edge/vertex tables | graph construction contract, algorithm/parameters, stable-keyed result, isolate/direction checks, and deterministic validation |
| Relational prediction | **NVIDIA Kumo Relational** through `kumo-relational-client` and a Universal TFM NIM | graph/schema fingerprint, PQL or typed task, keyed prediction frame, split/as-of contract, baseline metric, and endpoint identity |
| Explicit-feature machine learning and predictive baselines | **NVIDIA cuML** | feature/split identity, estimator and acceleration evidence, keyed predictions, baseline metrics, held-out metrics, and leakage checks |
| Prescriptive optimization | **NVIDIA cuOpt** | formulation identity, interface, solver settings, terminal status, objective, keyed decisions, feasibility check, and gap/diagnostics where supported |

## Routing and handoffs

1. In native GSF Q&A, check readiness/answerability and resolve terms/defined measures before asking. An external reader may instead consume a verified GSF export and its registered read-only SQL executor; a plain-schema comparator uses equivalent supplied definitions. Do not invent unavailable native calls. Scope grounding to actual context consumed and treat truncated results as incomplete evidence.
2. Use cuDF for GPU-resident ETL, feature/edge construction, and independent result verification. Small worked examples test correctness/integration, not general speedup; measure the declared boundary at representative scale rather than treating one row-count threshold as universal. Keep a pandas/SQL oracle for semantic parity.
3. Use cuGraph only for explicit graph algorithms. Record directedness, isolate and parallel-edge policy, weights, renumbering, and stable-key restoration. Use cuDF for cohort predicates around graph topology.
4. Use Kumo only for a future, unknown, or held-out target. Build `relational.Graph` from related source tables and issue predictions through `RelationalClient`; do not bypass the client with invented Universal TFM payloads. Join output by `ENTITY`, never row position. Preserve `ANCHOR_TIMESTAMP`.
5. Use cuML for explicit-feature models and GPU predictive baselines. Freeze temporal/entity splits before preprocessing, capture `cuml.accel` fallback evidence, and keep cuML evidence distinct from Kumo predictions.
6. Use cuOpt only when choices and constraints are explicit. Select its numerical API for LP/MILP/QP, routing API for VRP/TSP/PDP, and repeated single-objective solves for a frontier. Gate extraction on the product's actual status.
7. Materialize cross-stage data by stable business keys. Graph features and predictions used by cuOpt must include entity, snapshot/anchor time, value, units, aggregation rule, and provenance. GSF validates that the receiving entity and join path exist.
8. For reusable roundtrips, compose [`nvidia-ontology-management`](nvidia-ontology-management/SKILL.md): publish versioned derived rows to an approved source table, ingest/map them in isolated GSF first, and verify Q&A parity. Read-only MCP cannot perform this write.
9. When ontology structure must change, export scoped native GSF YAML, hash the rollback copy, edit ID-based terms/`represents`/`semantic_fks`, import to sandbox with replacement and embeddings, then re-export and run semantic/SQL regressions. Never edit the active ontology blindly or assume an omitted semantic FK was removed.

## Product boundaries

- GSF answers questions over connected structured data; it is not a dataframe engine, graph-algorithm runtime, predictive model, or optimization solver.
- cuDF executes tabular transformations; it does not provide semantic grounding or prove business meaning.
- cuGraph computes graph structure on a declared snapshot; it does not predict future links or outcomes.
- Kumo predicts over relational context; it does not answer historical aggregates or choose constrained actions.
- cuML fits explicit-feature models; it does not inherit Kumo's relational foundation-model semantics.
- cuOpt chooses actions for an encoded model; it does not discover ontology semantics or estimate unknown outcomes.
- Route historical SQL-expressible network questions to GSF, explicit graph algorithms to cuGraph, and future links to Kumo. If cuGraph lacks the required algorithm, report the capability gap rather than silently using an unapproved generic graph library.

## Existing product skills to compose, not duplicate

When installed, use the maintained `accelerated-computing-cudf` skill for cuDF API and performance guidance. Use `cugraph-graph-analysis`, `cuml-machine-learning` and `kumo-prediction` with pinned installed-library references. Check current product catalogs rather than assuming a historical packaging gap persists.

Use the maintained cuOpt skills for API syntax and product limits:

- `cuopt-numerical-optimization-formulation`
- `cuopt-numerical-optimization-api`
- `cuopt-routing-api-python`
- `cuopt-multi-objective-exploration`
- `cuopt-server-api-python` when the server interface is selected

The canonical library skill trees are pinned byte-for-byte in [upstream-sources.json](upstream-sources.json). Discovery, shared contracts and local runtime adapters supply cross-product routing and task-specific checks separately. Archived skills are inactive. Repository-relative links in `cuopt-developer` that leave its skill folder target the pinned upstream cuOpt repository, not this experiments repository; `upstream-sources.json` records their exact paths, hashes and URLs. Upstream version labels do not establish installed-library support; existing supply-chain executors remain pinned to their qualified 26.2 interfaces until separately tested. Installation, skill modification and business execution require explicit permission. The cuOpt product skills own exact API calls. Kumo's pinned client documentation defines the selected API and output shape. GSF's current native contract defines its API, while the separate [ontology evaluation operator](https://github.com/NVIDIA-dev/agentic-analytics-experiments/blob/568185e502585d3487a85b534a85ffd476859d86/evals/operators/gsf-ontology/OPERATOR.md) owns claim-bearing certification. Shared references and runtime adapters are not extra selectable skills.

## Fail-closed rules

- No actual definition/source binding and applicable interface-readiness evidence: do not represent an answer as GSF-grounded. A successful metadata fetch alone is not semantic answer correctness.
- No CPU/reference parity or GPU execution identity: do not represent a cuDF result as validated GPU acceleration.
- No graph-construction contract or stable-key mapping: do not represent a cuGraph result as semantically valid.
- No held-out label/time boundary or no baseline: do not represent a Kumo or cuML result as predictive quality evidence.
- No accelerator evidence: do not claim a cuML run used GPU rather than fallback.
- No terminal status or independent constraint check: do not represent a cuOpt plan as feasible or optimal.
- Empty rows, missing predictions, absent duals, and absent diagnostics are unknown/failure states, not zero or evidence of absence.
