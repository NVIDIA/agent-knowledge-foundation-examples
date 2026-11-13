# NVIDIA Analytics Routing Map

Use this reference to compose NVIDIA analytics libraries by the unknown being resolved. It is a capability map, not a mandatory pipeline. Product repositories and installed documentation own current APIs, platform requirements, and support matrices.

## Core library boundaries

| Unknown or operation | NVIDIA library | Typical validated output |
|---|---|---|
| Prepare tabular evidence | cuDF | Keyed table, schema/grain/time contract, quality and reconciliation results, runtime identity |
| Learn from explicit features | cuML | Fitted pipeline, split/feature identity, baseline and held-out quality, keyed output, acceleration/fallback evidence |
| Compute graph structure | cuGraph | Graph construction contract, algorithm/parameters, keyed result, direction/isolate/multiplicity checks |
| Choose constrained actions | cuOpt | Formulation identity, solver interface/settings/status, keyed decisions, independent feasibility/objective replay |

Optional products can extend this map when installed and selected:

- a semantic/ontology layer can ground definitions and answer governed descriptive queries;
- a relational foundation model can predict future/held-out targets from supported relational context;
- publication/governance tools can persist validated derived results after separate write approval.

Do not require these optional stages in a plain RAPIDS workflow.

## Route by question, not data shape

### cuDF

Choose cuDF for reading, filtering, cleaning, joining, grouping, reshaping, windowing, feature/edge construction, and deterministic tabular validation. A pandas-compatible API shape is not proof of GPU execution when an accelerator with fallback is used.

Do not ask cuDF to decide semantic meaning, fit a predictive model, compute graph topology, or choose constrained actions.

### cuML

Choose cuML when there is a defined learning task over explicit features: classification, regression, clustering, dimensionality reduction, nearest neighbors, or another currently supported estimator. Freeze feature availability and split boundaries before learned preprocessing.

Use direct cuML for GPU-native control, `cuml.accel` for compatible existing scikit-learn/UMAP/HDBSCAN code, and `cuml.dask` only for supported estimators with a capacity or measured throughput reason. Capture CPU fallback evidence.

Do not fit a model to answer an exact historical aggregate.

### cuGraph

Choose cuGraph when topology matters: paths, multi-hop reachability, components, centrality, communities, cores, graph similarity, random walks, or sampling. Define direction, weight meaning, parallel edges, self-loops, isolates, snapshot, and external key restoration first.

Do not build a graph for a one-hop relational join. Structural reachability or centrality is not a future prediction or causal effect.

### cuOpt

Choose cuOpt when the user controls decisions that interact through explicit objectives and constraints. Route first to formulation, then to the numerical, routing, or server API appropriate to the model. Use multi-objective exploration only when objectives genuinely compete and no tradeoff policy has been fixed.

A solver status describes the encoded model under solver tolerances. Independently replay bounds, constraints, objective, and stable keys before reporting a recommendation. Solving does not commit an action.

## Common compositions

### Tabular preparation → machine learning

```text
cuDF output
  keys: entity_id, prediction_origin
  features: named columns with dtype/unit/null policy
  split: immutable train/validation/test membership
  evidence: source snapshot and point-in-time availability
→ cuML
```

cuML returns predictions at the same key grain plus model, split, quality, and runtime evidence. Never recover keys from row order.

### Tabular preparation → graph analysis

```text
cuDF output
  vertices: complete required external IDs
  edges: source, destination, optional weight/edge ID/type
  policy: direction, multiplicity, self-loops, isolates, snapshot
→ cuGraph
```

cuGraph returns keyed structural results. Join domain attributes only at their declared grain and check for fanout.

### Prediction → optimization

```text
prediction
  decision entity and horizon
  value and units
  uncertainty/calibration if used
  model/split/source identity
  missing-key policy
→ cuOpt formulation
```

A forecast does not become a hard fact merely because it is a solver coefficient. State whether the model uses an expectation, quantile, scenario, or robust bound.

### Graph analysis → optimization

```text
graph result
  entity/relationship keys
  graph snapshot and construction identity
  algorithm/parameters
  structural meaning and limitations
→ cuOpt formulation
```

Potential reachability is not automatically a flow, capacity, disruption, or constraint. The formulation must define how structural evidence affects a decision.

### cuDF → cuML → cuOpt

Use when the request asks both “what is likely?” and “what should we do under limits?” Prepare point-in-time features, evaluate keyed predictions, then formulate actions. Keep observed facts, predicted outcomes, and optimized recommendations distinct in the final answer.

## Readiness matrix

A documented capability must pass separate gates:

| Gate | Evidence |
|---|---|
| Semantic | Defined entities, measures, units, relationships, and time meaning |
| Data | Required population, history, keys, quality, and availability |
| API | Installed interface supports the needed method/configuration |
| Runtime | Import/device/small-probe evidence under the actual environment |
| Authorization | Permission for read, execution, write, or action as applicable |
| Validation | Predeclared deterministic/statistical acceptance checks |

Do not collapse these into “available.” A package can be installed but unsupported for a method; an API can be supported but inaccessible; a result can execute but fail quality.

## Failure and claim discipline

- No key/grain/time contract: no trusted cross-stage handoff.
- No actual runtime/fallback evidence: no acceleration claim.
- No held-out design and baseline: no predictive-quality claim.
- No graph-construction contract: no semantically valid topology claim.
- No literal solver status and independent replay: no feasible/optimal recommendation claim.
- Empty, missing, truncated, timed-out, or rejected outputs are not zeros.
- A CPU reference can validate semantics but does not prove the NVIDIA GPU path executed.

Preserve useful upstream evidence when a downstream stage fails. Report the narrower supported result and the exact blocker rather than replacing the requested method silently.
