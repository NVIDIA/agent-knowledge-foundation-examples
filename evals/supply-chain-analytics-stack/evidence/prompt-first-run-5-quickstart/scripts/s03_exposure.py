# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short, by how much, by when, and supplier dependence (graph reachability)."""
import json, networkx as nx
from common import load, sites_frame, dump, OUT, BACKEND_DF
s, sha = load(); df = sites_frame(s)
plan = json.load(open(OUT / "s02_current_plan.json"))
gap = {r["site"]: r["order_gap"] for r in plan["by_site"]}
# Directed supply graph vendor -> hub -> sites, with complete vertex universe
G = nx.DiGraph(); G.add_nodes_from(["vendor-a", "hub"] + list(df.site)); G.add_edges_from(s["edges"])
assert G.number_of_edges() == len(s["edges"]) and G.is_directed()
# direction check on a known chain
assert nx.has_path(G, "vendor-a", "north") and not nx.has_path(G, "north", "vendor-a")
reach = nx.descendants(G, s["vendor"])
suppliers_per_site = {site: sorted(n for n in nx.ancestors(G, site) if G.in_degree(n) == 0) for site in df.site}
paths = {site: nx.shortest_path(G, s["vendor"], site) for site in df.site}
# single points of failure: removing node disconnects vendor from site
spof = {site: [n for n in paths[site][1:-1]
               if not nx.has_path(G.subgraph([m for m in G if m != n]), s["vendor"], site)] for site in df.site}
df["net_firm_requirement"] = (df.orders_due - df.stock).clip(lower=0)
df["current_order_gap"] = df.site.map(gap)
df["stock_only_gap"] = (df.orders_due - df.stock).clip(lower=0)
df["exposed_under_current_plan"] = df.current_order_gap > 0
df["exposure_date"] = s["need_by"]
df["depends_on_disrupted_vendor"] = df.site.isin(reach)
df["upstream_sources_in_data"] = df.site.map(suppliers_per_site)
df["single_point_of_failure_nodes"] = df.site.map(spof)
sup = s["cases"]["baseline"]["supply"]; net = int(df.net_firm_requirement.sum())
decomp = {"orders_due_total": int(df.orders_due.sum()), "stock_total": int(df.stock.sum()),
          "net_firm_requirement_total": net, "baseline_supply": sup, "pre_cut_supply_per_N1": 16,
          "unavoidable_gap_at_12 (any allocation)": max(0, net - sup),
          "unavoidable_gap_at_16 (pre-cut)": max(0, net - 16),
          "current_plan_gap": int(df.current_order_gap.sum()),
          "gap_from_allocation_rule (current - unavoidable)": int(df.current_order_gap.sum()) - max(0, net - sup),
          "units_beyond_firm_orders_under_current": plan["totals"]["excess_over_firm_orders"]}
out = {"backend": f"networkx {nx.__version__}, CPU control for cuGraph; " + BACKEND_DF,
       "graph_contract": {"directed": True, "edge_meaning": "supply flows source->destination", "weights": None,
                          "vertices": list(G.nodes), "edges": s["edges"], "isolates": list(nx.isolates(G)),
                          "algorithm": "descendants/ancestors/shortest_path reachability; node-removal SPOF test"},
       "scenario_sha256": sha, "by_site": df.to_dict("records"), "decomposition": decomp,
       "timeline": {"as_of": s["as_of"], "receipt_on": s["receipt_on"], "need_by": s["need_by"],
                    "note": "single-period coverage; no intra-period consumption data, so shortfall dates resolve only to need_by"}}
dump("s03_exposure.json", out)
print(df.drop(columns=["history"], errors="ignore").to_string(index=False)); print(json.dumps(decomp, indent=2))
