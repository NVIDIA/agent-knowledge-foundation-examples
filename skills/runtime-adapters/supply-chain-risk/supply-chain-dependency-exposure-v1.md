# Supply-chain dependency exposure v1: projection and qualified rehearsal

Versioned task reference, not a selectable skill. Methodology: [graph skill](../SKILL.md), [graph-to-optimization handoff](../../shared/graph-to-optimization.md). Task contract: [`dependency-exposure-v1.json`](https://github.com/NVIDIA-dev/agentic-analytics-experiments/blob/568185e502585d3487a85b534a85ffd476859d86/evals/configs/demo/supply-chain-forecast-to-commit/dependency-exposure-v1.json). Detailed retained evidence and commands: [run report](https://github.com/NVIDIA-dev/agentic-analytics-experiments/blob/568185e502585d3487a85b534a85ffd476859d86/user-testing/RUN-SUPPLY-CHAIN-DEPENDENCY-EXPOSURE-V1.md).

## Source-backed construction

The pinned synthetic network contains 10,000 products and 40,000 within-product stage edges, `0->1`, `1->2`, `1->4`, `2->3`. It is not a cross-product component BOM. Stage 4 is the sibling Stage 2 branch; stage 3 is final Stage 3 operation/output.

Add one shared `resource:stage1` vertex and directed edges to `product:p:stage:1`. Membership follows finite positive `products.hours_stage1`, independently matched to every coefficient of the parent LP's eight `resource_stage1_t` rows:

`sum_p hours_stage1[p] * stage1[p,t] <= resource_capacity[stage=0,t].capacity_hours`.

Resource index 0 is business Stage 1, distinct from the product graph's raw-input stage 0. Exact die/package/final balance equations establish downstream operation/output meanings and direction. The graph collapses time and does not propagate quantities or evaluate inventory/lead-time feasibility.

The full universe is all five stages per product plus resource; local integer IDs restore snapshot-qualified stable product-stage keys. Keep all vertices, including upstream raw-input nodes that are unreachable from the resource. Reject duplicate/self edges. The graph population exceeds the 1,500 forecast-selected products in the exact parent LP; the planning forecast's 120,000 keys/values are identity-bound to parent demand rows, not used to narrow or weight BFS.

## Runtime chronology: blocked r1, qualified r2

The first development A100 attempt (r1) stopped at import: `ModuleNotFoundError: No module named 'cugraph'` in the prescribed `$HOME/nvidia-analytics/.venv/bin/python` environment. No cuGraph method ran in r1. All 19 remote files (184,101,369 bytes) remain retained and SHA-verified. The worker stopped without provisioning/restart/install/retry at that checkpoint.

Parent subsequently authorized isolated environment repair into a separate graph virtual environment, with both old environments unchanged, then released the GPU slot. The graph wrapper now accepts `SUPPLY_CHAIN_GRAPH_REMOTE_PYTHON`: a validated, shell-quoted absolute interpreter path shared by dependency preflight and actual subprocess execution. Unsafe selectors fail before any work. Preflight imports are masked-device checks only; the actual solve does not inherit those masks. Selected interpreter and package versions are retained and reconciled with actual execution.

Fresh r2 **passed actual GPU execution and independent local validation**. The implementation lazily imports cuDF/cuGraph/CuPy inside `solve`. Actual construction was `cugraph.Graph(directed=True).from_cudf_edgelist(..., renumber=True)`, followed by `cugraph.bfs(..., start=0, return_predecessors=True)`. Literal versions: cuGraph `26.02.00`, cuDF `26.02.01`, CuPy `13.6.0`, Python `3.12.14`, on NVIDIA A100-PCIE-40GB. Raw distance dtype was `int64`, unreachable sentinel `9223372036854775807`; deriving it from dtype prevents false reachability. See also the [26.2 compatibility reference](cugraph-26.2-evidence.md).

Main synchronized construction: 0.12010213799658231 s; BFS: 0.042010224002297036 s. These exclude imports, reads and output transfers; no speedup is claimed. Complete graph: 50,001 vertices / 50,000 edges. Complete keyed GPU result: 40,001 reachable including resource, with 20,000 intermediate nodes, 10,000 finals and 10,000 siblings; 10,000 raw-input nodes unreachable, no isolates. Forward GPU control reached `{1:0, 2:1, 3:2}`; reverse reached `{1:0}` with the separate chain unreachable. Complete CPU/source/LP and predecessor-edge validation passed. No graph API repair, invariant weakening or further installation was needed.

Stable r2 mirror: 27 files / 191,474,675 bytes. Final manifest: `evals/results/nvidia-supply-chain-dependency-exposure-development-r2-v1/validated/manifest.json`, SHA-256 `35809d83f4257b0bf9b555b1cc72e2bc72160d5f46f06912f3796099aeaeafe4`. Full `nodes.csv`: `d5b1dec340cc4f6fdc6e31adb778a960577b9e06125f300ae632e59b77808f2b`; complete `reachable.csv`: `f52da1d3d641abc9c798a386cca4d9373e85b676b638fc8c799e7df3ff65b58b`. More hashes, exact commands and failure chronology are in the run report.

## Explicit CPU reference evidence

A complete independent business-key deque BFS from retained parquet produced:

- 50,001 vertices, 50,000 projected edges, no isolates;
- 40,001 reachable vertices including resource;
- 20,000 reachable intermediate stage nodes, 10,000 finals, 10,000 siblings;
- 10,000 unreachable raw-input nodes.

Every business ID, distance and predecessor edge was checked. CPU reference receipts remain explicitly `publishable_as_cugraph=false`; they are not relabeled GPU runs. After r2, a second source-business-key CPU traversal and readback proved all columns equal by node_key against actual saved GPU results for 50,001 full rows and 40,001 reachable rows. `evals/results/nvidia-supply-chain-dependency-exposure-r2-checks-v1/independent-keyed-parity.json` has SHA-256 `384262309536b91c31c6bb918a43542f4570c51a1f94df8b695b5afa84b12733`. Seventeen CPU regressions pass, including selector consistency, readiness failure and unsafe-path rejection.

Two declared sample explanations select the smallest product: resource -> stage 1 -> stage 2 -> stage 3, and resource -> stage 1 -> stage 4. Complete reachability plus predecessor evidence does not mean exhaustive path enumeration. Reachability is potential structural exposure, not shortage, actual capacity loss, customer impact, causality or a cuGraph speedup.

## Handoff gate

r2 has an actual GPU run, stable retained mirror and independent local validation, with source/network/parent/forecast identities intact. Parent integrates the typed read-only tool and Ontology publication; neither publication nor expanded-demo completion is claimed here. The graph worker has released its GPU slot and performs no more GPU work pending parent integration authorization. Any cuOpt scenario must retain the same parent/forecast identities and independently validate constrained consequences; it must not substitute exposed-output counts for service metrics.
