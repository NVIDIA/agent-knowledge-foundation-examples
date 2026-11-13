# cuGraph 26.2 compatibility and retained example evidence

A version-sensitive reference, not a selectable skill or an evergreen task contract. Preserve these empirical observations; do not load fixture-specific orientations as rules for a different dataset. The [graph-analysis skill](../SKILL.md) owns current methodology; [runtime contract](../runtime-contract.yaml).

Use this skill when the requested result depends on an actual graph algorithm—connected components, traversal/reachability, neighborhood expansion, centrality, or community detection—not merely a relational join. Follow [NVIDIA-STACK.md](../../NVIDIA-STACK.md).

## Route

1. Use **GSF** for ontology discovery, source semantics, and SQL-expressible historical facts.
2. Use **cuDF** to construct, filter, and validate the edge/vertex tables.
3. Use **cuGraph** for the named graph algorithm.
4. Use **Kumo Relational** only when predicting a future node/edge target; cuGraph computes graph structure but does not predict future outcomes by itself.
5. Use **cuOpt** only when selecting constrained actions from graph-derived candidates.

Do not call cuGraph merely because IDs and relationships exist. For small examples, GPU execution measures correctness and integration—not speedup.

## Graph contract before execution

Record:

- vertex business key and whether isolated vertices must be retained;
- source and destination columns;
- directed versus undirected semantics;
- parallel-edge policy and aggregation;
- self-loop policy;
- edge weight meaning and direction;
- graph snapshot/as-of time;
- algorithm and parameters;
- expected output key and stable-key restoration method.

A successful kernel call does not repair an incorrectly directed graph.

## Execution pattern

```python
import cudf
import cugraph

edges = cudf.read_csv(edge_path, dtype={"src": "str", "dst": "str"})
G = cugraph.Graph(directed=False)
G.from_cudf_edgelist(edges, source="src", destination="dst", renumber=True)
components = cugraph.connected_components(G)
```

On the pinned cuGraph 26.2 runtime, construct directed graphs with `cugraph.Graph(directed=True)`; `cugraph.DiGraph` is not exposed. cuGraph may internally renumber vertices; return the external business IDs from the result and never join downstream by internal vertex number or row position.

## Example patterns

- **Entity resolution:** build an undirected graph from accepted match pairs; run connected components; explicitly add unmatched records as singleton components because an edge list alone can omit isolates. Canonicalize every undirected pair as `(min_key, max_key)` before set comparison or grading—CSV/source row order can reverse endpoint order without changing the edge.
- **One-hop screening:** build the transaction graph with the required direction policy; run traversal from suspect seeds and retain distance 0 or 1 only. Do not silently return transitive neighbors.
- **Lot genealogy:** do not infer supply direction from `parent`/`child` labels alone. In the defect example, `PARENT_LOT_ID` is the built assembly/output and `CHILD_LOT_ID` is a consumed input, so following the stored parent→child edge moves upstream through supply genealogy. Verify source/destination meaning against entity tiers and a three-node path. Obtain upstream/downstream closure with direction chosen from the question. If no direct transitive-closure primitive is used, execute repeated/reversed BFS from the required anchors and union keyed reachability rows; report that implementation rather than claiming a native closure call. In cuGraph 26.2, BFS uses the maximum value of the output distance integer dtype for unreachable vertices—not `-1` (`INT32_MAX` was observed for string-key graphs and `INT64_MAX` for int64-key graphs). Derive the sentinel from the returned dtype or use an API-documented reachable filter; never hardcode one width globally or accept every non-negative distance.
- **Constrained motifs:** use cuGraph for topology candidates and cuDF for cohort-wide amount, owner, tier, threshold, and time-window predicates. Preserve the original transaction rows because graph construction may collapse parallel edges and thereby destroy amount multiplicity or timestamps. PageRank or community detection is not a substitute for exact motif predicates. Say `exactly N` only after the finite candidate space is exhausted; capped/timed-out search supports only `at least N`.

## Validation

For every result retain:

- input edge-row count, materialized graph-edge count, vertex count, and hashes—these counts may differ when the graph constructor collapses parallel duplicates;
- graph directedness, renumbering, parallel-edge, and isolate policy;
- algorithm/version/parameters and GPU identity;
- output row count and stable keys;
- a small CPU/reference oracle or frozen exact answer;
- invariant checks appropriate to the algorithm.

Connected-components invariants include one component per vertex, edge endpoints in the same component, singleton handling, review/drop edges excluded from auto-merge, and component-label permutation tolerance. Component labels are arbitrary identifiers: never require them to be contiguous or to start at zero. A transitive-chain oracle should prove that two endpoints can share a component despite lacking a direct accepted edge. Traversal invariants include source distance zero, no result beyond the requested depth, and a miniature forward-versus-reversed direction check. For constrained motifs, retain named decoys that pass topology but fail exactly one joint predicate; this proves the post-topology filter is active.

Before emitting a typed plan, state these negative boundaries explicitly when applicable: one-hop means `distance <= 1` and excludes transitive/two-hop accounts; connected-components grading is partition-invariant rather than label-value-invariant; and genealogy orientation must pass a three-node chain oracle showing which nodes are upstream from a consumed lot. For graph-grounded diagnosis, retain a direct-only ancestry control and a raw-coverage ranking: the first proves whether transitive closure reveals a deeper factor, and the second prevents prevalence from masquerading as contrast.

## Scale discipline

Keep replicated throughput and structural stress separate. Replicating disconnected copies validates throughput and additive component counts but does not test scenario interactions. For review-edge/entity-resolution stress, generate known base components plus non-overlapping approved bridge edges; each bridge must reduce component count by exactly one while preserving the full vertex universe. Record base/scenario input and materialized edges, vertices, component delta, stable-key rule, and GPU timing. Do not make an acceleration or realism claim from one structural run.

## Fail closed

- No stable-key mapping: do not publish the graph result.
- Missing isolates when the task counts all entities: fail the attempt.
- Unknown direction or edge-collapse policy: request clarification or use the frozen scenario contract.
- Unsupported algorithm/API: report a cuGraph capability gap; do not silently substitute NetworkX or a hand-written graph package in the NVIDIA treatment arm.
- No independent validation: label output exploratory, not certified.
