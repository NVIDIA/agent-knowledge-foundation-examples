# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short, by how much, by when, and which depend on the disrupted supplier.
Structural part: directed reachability from vendor-a over scenario edges (networkx = CPU control for
cuGraph BFS). Quantitative part: firm-order gaps under the current plan and under zero new supply.
Output: outputs/q3_exposure.json
"""
import networkx as nx

from alloc import evaluate
from common import backend_receipt, load_scenario, read_json, write_json

sc = load_scenario()
G = nx.DiGraph()
site_ids = [s["id"] for s in sc["sites"]]
G.add_nodes_from([sc["vendor"], "hub", *site_ids])
G.add_edges_from(sc["edges"])
# miniature direction check: vendor reaches hub, hub does not reach vendor
assert nx.has_path(G, sc["vendor"], "hub") and not nx.has_path(G, "hub", sc["vendor"])
depth = nx.single_source_shortest_path_length(G, sc["vendor"])  # BFS hop distance
paths = {s: nx.shortest_path(G, sc["vendor"], s) for s in site_ids if s in depth}
# alternative supply sources: any in-degree-0 node other than the vendor that reaches a site
sources = [n for n in G.nodes if G.in_degree(n) == 0]
alt_sources = {s: [src for src in sources if src != sc["vendor"] and nx.has_path(G, src, s)] for s in site_ids}
# single point of failure: removing hub disconnects every site from the vendor
H = G.copy(); H.remove_node("hub")
hub_is_cut = all(not nx.has_path(H, sc["vendor"], s) for s in site_ids)

plan_eval = evaluate(sc["current_plan"], sc["sites"])
zero_eval = evaluate({s: 0 for s in site_ids}, sc["sites"])
exposure = {}
for s in sc["sites"]:
    i = s["id"]
    exposure[i] = {
        "depends_on_vendor_a": i in depth, "path": paths.get(i), "hops_from_vendor": depth.get(i),
        "alternative_sources_in_network": alt_sources[i],
        "stock_cover_of_orders_pct": round(100 * s["stock"] / s["orders_due"], 1),
        "net_requirement_units": max(0, s["orders_due"] - s["stock"]),
        "gap_if_no_receipt": zero_eval["by_site"][i]["order_gap"],
        "gap_under_current_plan": plan_eval["by_site"][i]["order_gap"],
        "excess_under_current_plan": plan_eval["by_site"][i]["excess_over_orders"],
        "short_by_date": sc["need_by"] if plan_eval["by_site"][i]["order_gap"] > 0 else None,
    }
q2 = read_json("q2_current_plan.json")
assert q2["coverage"]["total_order_gap"] == plan_eval["total_order_gap"]
write_json("q3_exposure.json", {
    "backend": backend_receipt("cuGraph (BFS reachability)", "networkx 3.x single_source_shortest_path_length (CPU control)"),
    "graph_contract": {"directed": True, "vertices": sorted(G.nodes), "edges": sc["edges"], "weights": None,
                       "parallel_edges": "none", "isolates": [n for n in G.nodes if G.degree(n) == 0],
                       "snapshot": sc["as_of"], "meaning": "src supplies dst"},
    "hub_single_point_of_failure": hub_is_cut,
    "exposure": exposure,
    "totals": {"net_requirement_units": sum(e["net_requirement_units"] for e in exposure.values()),
               "baseline_supply": sc["cases"]["baseline"]["supply"],
               "structural_minimum_gap_baseline": max(0, sum(e["net_requirement_units"] for e in exposure.values()) - sc["cases"]["baseline"]["supply"]),
               "current_plan_total_gap": plan_eval["total_order_gap"], "current_plan_excess": plan_eval["total_excess_units"]},
    "timing": {"receipt_on": sc["receipt_on"], "need_by": sc["need_by"], "note": "Single-period coverage: gaps are measured at need-by; transit hub->site within one day is assumed, not supplied."},
    "interpretation_limits": "Reachability shows structural dependence only; it is not a flow, capacity or causal estimate.",
})
for k, v in exposure.items():
    print(k, v)
print("hub cut:", hub_is_cut)
