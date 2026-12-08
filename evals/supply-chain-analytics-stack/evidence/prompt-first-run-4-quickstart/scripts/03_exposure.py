# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3 - which sites fall short, when, why; supplier dependency.
Graph backend: networkx (CPU analog of cuGraph; cuGraph not installed, no GPU). Directed graph
vendor -> hub -> site from scenario.json edges; complete vertex universe supplied; no weights.
Outputs: outputs/q3_exposure.csv, outputs/q3_graph.json
"""
import json
import networkx as nx
import pandas as pd
from common import S, SITES, STOCK, ORDERS, OUT, coverage

G = nx.DiGraph()
G.add_nodes_from([S["vendor"], "hub", *SITES])
G.add_edges_from(S["edges"])
# construction checks
assert G.is_directed() and G.number_of_nodes() == 5 and G.number_of_edges() == len(S["edges"])
assert nx.has_path(G, "vendor-a", "north") and not nx.has_path(G, "north", "vendor-a")  # direction test
vendors = [n for n in G if G.in_degree(n) == 0]
depth = nx.single_source_shortest_path_length(G, S["vendor"])          # BFS hop distance
dep = {}
for k in SITES:
    upstream = nx.ancestors(G, k)
    srcs = sorted(v for v in vendors if v in upstream)
    paths = [p for p in nx.all_simple_paths(G, S["vendor"], k)]
    # nodes whose removal disconnects the site from every vendor (articulation on the supply path)
    def still_supplied(removed):
        H = G.subgraph(set(G) - {removed})
        return any(v in H and nx.has_path(H, v, k) for v in srcs)
    single_points = sorted(n for n in upstream if not still_supplied(n))
    dep[k] = {"upstream_sources": srcs, "hops_from_vendor": depth.get(k), "paths": paths,
              "single_points_of_failure": single_points, "depends_on_disrupted_vendor": S["vendor"] in srcs,
              "sole_source": srcs == [S["vendor"]]}

cov = coverage(S["current_plan"])
rows = []
for k in SITES:
    c = cov[k]
    rows.append({"site": k, "stock": STOCK[k], "orders_due": ORDERS[k],
                 "gap_before_any_receipt": max(ORDERS[k] - STOCK[k], 0),
                 "current_plan_alloc": c["allocated"], "gap_under_current_plan": c["order_gap"],
                 "surplus_under_current_plan": c["surplus_vs_orders"], "short_by_date": S["need_by"] if c["order_gap"] else None,
                 "exposed_under_current_plan": c["order_gap"] > 0,
                 "depends_on_vendor_a": dep[k]["depends_on_disrupted_vendor"], "sole_source": dep[k]["sole_source"],
                 "single_points_of_failure": ";".join(dep[k]["single_points_of_failure"])})
df = pd.DataFrame(rows)
df.to_csv(OUT / "q3_exposure.csv", index=False)
(OUT / "q3_graph.json").write_text(json.dumps({
    "backend": f"networkx {nx.__version__} (CPU analog of cuGraph)", "directed": True, "weighted": False,
    "vertices": list(G.nodes), "edges": [list(e) for e in G.edges], "source_vertices": vendors,
    "algorithms": ["BFS shortest-path length", "ancestors", "all_simple_paths", "node-removal reachability"],
    "by_site": dep, "interpretation": "structural reachability only; not a flow, capacity or quantified loss"}, indent=2))
print(df.to_string(index=False)); print(json.dumps(dep, indent=1))
