# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short, by how much, by when, and which depend on the disrupted vendor.

Graph: networkx DiGraph (CPU analog of cuGraph; dispatches to GPU via nx-cugraph backend
when installed: NX_CUGRAPH_AUTOCONFIG=True python scripts/q3_exposure.py).
Tabular: pandas (CPU analog of cuDF).
Structural reachability = exposure, not a quantified loss; the gap numbers come from the
coverage arithmetic (stock + receipts vs firm orders) separately.
"""
from __future__ import annotations

import networkx as nx
import pandas as pd

from common import load_scenario, scenario_identity, runtime_identity, write_json, OUT, now_utc
from coverage import evaluate

s = load_scenario()
site_ids = [x["id"] for x in s["sites"]]
G = nx.DiGraph()
G.add_nodes_from([s["vendor"], "hub", *site_ids])  # explicit vertex list (isolate check)
G.add_edges_from(s["edges"])
assert G.number_of_edges() == len(s["edges"]), "parallel edges collapsed unexpectedly"
assert nx.is_directed_acyclic_graph(G)

vendor = s["vendor"]
reach = nx.single_source_shortest_path_length(G, vendor)          # BFS hop distance
supplier_sources = {site: sorted(n for n in nx.ancestors(G, site) if G.in_degree(n) == 0) for site in site_ids}
# Single points of failure: nodes whose removal disconnects the vendor from each site
cut_nodes = {}
for site in site_ids:
    cut_nodes[site] = sorted(n for n in G.nodes if n not in (vendor, site)
                             and not nx.has_path(G.subgraph([m for m in G.nodes if m != n]), vendor, site))
paths = {site: [list(p) for p in nx.all_simple_paths(G, vendor, site)] for site in site_ids}

# Quantified exposure under three stock-only / current plan views (baseline case)
supply = s["cases"]["baseline"]["supply"]
no_receipt = evaluate(s, {i: 0 for i in site_ids}, supply)
current = evaluate(s, s["current_plan"], supply)
pre_cut = {"supply": 16}  # N1 says 'down from 16': equal-share reference at 16 for context only
from coverage import equal_share
pre_cut_eq, _ = equal_share(s, 16)
pre_cut_eval = evaluate(s, pre_cut_eq, 16)

rows = []
for site in site_ids:
    c = next(r for r in current["by_site"] if r["site"] == site)
    n = next(r for r in no_receipt["by_site"] if r["site"] == site)
    p = next(r for r in pre_cut_eval["by_site"] if r["site"] == site)
    rows.append({
        "site": site, "depends_on_vendor_a": vendor in nx.ancestors(G, site), "hops_from_vendor": reach.get(site),
        "upstream_sources": supplier_sources[site], "single_points_of_failure": cut_nodes[site],
        "orders_due": c["orders_due"], "stock": c["stock"],
        "gap_stock_only": n["order_gap"], "gap_current_plan_12": c["order_gap"],
        "surplus_current_plan_12": c["surplus_over_orders"],
        "gap_equal_share_at_16_reference": p["order_gap"],
        "exposed_under_current_plan": c["order_gap"] > 0,
        "shortfall_date": s["need_by"] if c["order_gap"] > 0 else None,
    })
df = pd.DataFrame(rows)
df.to_csv(OUT / "q3_exposure.csv", index=False)
write_json("q3_exposure.json", {
    "backend": {"graph": "networkx %s (CPU analog of cuGraph)" % nx.__version__, "tabular": "pandas (CPU analog of cuDF)"},
    "generated_at": now_utc(), "source": scenario_identity(), "runtime": runtime_identity(),
    "graph_contract": {"directed": True, "vertices": sorted(G.nodes), "edges": s["edges"], "weights": None,
                       "parallel_edge_policy": "none present (checked)", "isolates": list(nx.isolates(G)),
                       "algorithms": ["single_source_shortest_path_length (BFS)", "ancestors", "all_simple_paths",
                                      "node-removal reachability (single point of failure)"]},
    "evidence_class": "structural (graph) + computed coverage arithmetic; not observed delivery or backlog",
    "timing": {"as_of": s["as_of"], "receipt_on": s["receipt_on"], "need_by": s["need_by"],
               "slack_days_receipt_to_need_by": 1},
    "paths_from_vendor": paths, "sites": rows,
    "totals": {"gap_stock_only": no_receipt["order_gap_total"], "gap_current_plan_12": current["order_gap_total"],
               "surplus_current_plan_12": current["surplus_total"],
               "gap_equal_share_at_16_reference": pre_cut_eval["order_gap_total"]},
})
print(df.to_string(index=False))
