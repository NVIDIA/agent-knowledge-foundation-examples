# Shared graph-to-optimization handoff

A required boundary contract of graph and formulation skills, not an independently selectable skill. [Portable contract](contracts/graph-to-optimization.yaml).

Read [NVIDIA-STACK.md](../NVIDIA-STACK.md), then use `cugraph-graph-analysis` for structural semantics and `cuopt-numerical-optimization-formulation` plus `cuopt-numerical-optimization-api` for optimization execution.

## Contract

1. Treat cuGraph labels and reachability as `structural_cugraph`, not observed facts or recommendations.
2. Restore a stable business key before handoff. For connected components, derive a deterministic party key from member business keys (for example, minimum record ID); never expose arbitrary component labels as durable IDs.
3. Materialize the handoff table with source snapshot, graph parameters, row counts, unique source key, stable derived key, and zero missing mappings.
4. Recompute downstream measures at the derived entity grain before formulating cuOpt. Validate no key loss, duplicate source keys, fanout, or accidental inclusion of review/rejected edges.
5. Build cuOpt decisions only over the validated downstream entity table. Preserve decision keys, objective, literal status/gap, and independent feasibility.
6. Keep evidence classes ordered and separate: computed edge/match evidence → structural graph result → computed derived-entity measure → `recommended_cuopt` action.
7. A pending review edge remains a conditional scenario, not an observed merge. Report how it could change downstream decisions without silently adding it to the certified graph.
8. For graph-derived set cover, materialize a unique `(factor_key, entity_key)` incidence table and compute screening statistics separately. Build coverage constraints only from screened factor keys; add explicit unexplained slack when the task permits residuals.
9. Independently verify that explained and unexplained entity-key sets are disjoint and their union equals the required population. A high-lift factor is not automatically a selected cause; optimization may prefer a deeper shared factor that subsumes carrier factors.

## Prerequisites belong to the requested analysis

For structural dependency reachability, establish the source graph/snapshot, edge direction, seed entities and stable output keys. On a time-collapsed graph, intervention magnitude and affected dates are not inputs to reachability. Do not demand those downstream scenario choices before tracing structural dependencies, and do not silently choose them. Keep exposure distinct from quantified shortage, service loss or feasibility.

A weighted, thresholded or time-expanded graph may require additional inputs; explain why the selected method needs them. Scenario magnitude, timing, demand policy and objective become necessary when estimating intervention effects or optimizing a response. A solver status is an output of that later solve, not a prerequisite to performing structural graph analysis.

## Failure behavior

Fail closed for missing inputs required by the requested method: graph direction/seeds, a threshold when filtering edges, isolate or pair-canonicalization policy when applicable, and stable-key derivation for a handoff. Check downstream aggregation and solver status when claiming derived measures or an optimization recommendation, not as blanket prerequisites to graph traversal. Valid graph evidence remains reportable if optimization fails; a recommendation is invalid if its graph handoff loses or duplicates business keys.
