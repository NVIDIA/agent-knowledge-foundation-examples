# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short, when, why; which depend on the disrupted supplier.

Graph part (networkx = cuGraph analog; GPU rerun dispatches via nx-cugraph backend where supported):
  directed graph vendor-a -> hub -> {north, south, west} from scenario.edges. Edge meaning: supply flows
  src -> dst. Unweighted, no parallel edges, no self-loops; vertex universe = edge endpoints + all sites.
Tabular part (pandas = cuDF analog): per-site gaps at need_by under the current plan and stock-only.
Run: python3.12 scripts/q3_exposure.py
"""
import networkx as nx
from common import scenario, scenario_sha256, site_frame, pandas_backend, dump, OUT

sc = scenario()
df = site_frame(sc)
vendor = sc["vendor"]

# ---- graph construction contract ------------------------------------------------
G = nx.DiGraph()
G.add_nodes_from([vendor, "hub"] + list(df["site_id"]))
G.add_edges_from([tuple(e) for e in sc["edges"]])
assert G.is_directed() and nx.number_of_selfloops(G) == 0
assert len(G.edges) == len(sc["edges"]), "duplicate edges would be dropped silently"
# direction sanity on a known chain
assert nx.has_path(G, vendor, "north") and not nx.has_path(G, "north", vendor)

sources = [n for n in G.nodes if G.in_degree(n) == 0]          # supply origins in the snapshot
reach_from_vendor = nx.descendants(G, vendor)
hops = dict(nx.single_source_shortest_path_length(G, vendor))
graph_rows = []
for s in df["site_id"]:
    ups = nx.ancestors(G, s)
    up_sources = sorted(u for u in ups if u in sources)
    # node cut between vendor and site: any node on every vendor->site path
    paths = list(nx.all_simple_paths(G, vendor, s))
    common_nodes = sorted(set.intersection(*[set(p[1:-1]) for p in paths])) if paths else []
    graph_rows.append({"site_id": s, "reachable_from_vendor": s in reach_from_vendor, "hops_from_vendor": hops.get(s),
                       "upstream_sources": up_sources, "single_sourced_on_vendor": up_sources == [vendor],
                       "n_vendor_paths": len(paths), "mandatory_intermediate_nodes": common_nodes})
nx_backend = {"library": "networkx (CPU analog of cuGraph via nx-cugraph)", "networkx_version": nx.__version__,
              "backend_priority": str(getattr(getattr(nx, "config", None), "backend_priority", "n/a")),
              "note": "Executed on CPU networkx; no GPU dispatch claimed."}

# ---- tabular exposure -------------------------------------------------------------
df["net_firm_need_units"] = (df["orders_due_units"] - df["stock_units"]).clip(lower=0)  # gap if nothing arrives
df["current_plan_gap_units"] = (df["orders_due_units"] - df["stock_units"] - df["current_plan_units"]).clip(lower=0)
df["current_plan_surplus_units"] = (df["stock_units"] + df["current_plan_units"] - df["orders_due_units"]).clip(lower=0)
df["stock_cover_ratio"] = (df["stock_units"] / df["orders_due_units"]).round(4)
df["exposure_date"] = sc["need_by"]
df["supply_receipt_date"] = sc["receipt_on"]
g = {r["site_id"]: r for r in graph_rows}
df["single_sourced_on_vendor"] = df["site_id"].map(lambda s: g[s]["single_sourced_on_vendor"])
df["path"] = df["site_id"].map(lambda s: " -> ".join(nx.shortest_path(G, vendor, s)))

supply = sc["cases"]["baseline"]["supply"]
total_need = int(df["net_firm_need_units"].sum())
structural_gap = max(0, total_need - supply)
equal_share_extra = int(df["current_plan_gap_units"].sum()) - structural_gap

df.to_csv(OUT / "q3_exposure_by_site.csv", index=False)
rec = {"script": "scripts/q3_exposure.py", "scenario_sha256": scenario_sha256(), **pandas_backend(), "graph_backend": nx_backend,
       "graph_contract": {"vertices": sorted(G.nodes), "edges": [list(e) for e in G.edges], "directed": True, "weighted": False,
                          "edge_meaning": "supply flows src -> dst", "parallel_edges": "none in input", "self_loops": 0,
                          "isolates": [n for n in G.nodes if G.degree(n) == 0], "snapshot": sc["as_of"],
                          "supply_origins": sources},
       "graph_result_class": "structural (reachability/dependence), not a flow or quantified shortage",
       "graph_by_site": graph_rows,
       "exposure_by_site": df.drop(columns=["hist_p1", "hist_p2", "hist_p3"]).to_dict(orient="records"),
       "baseline_supply_units": supply, "total_net_firm_need_units": total_need,
       "structural_gap_units_any_allocation": structural_gap,
       "extra_gap_from_equal_share_units": equal_share_extra,
       "timing": {"as_of": sc["as_of"], "receipt_on": sc["receipt_on"], "need_by": sc["need_by"],
                  "buffer_days": 1, "if_receipt_slips_past_need_by_gap_units": total_need}}
dump("q3_exposure.json", rec)
print(df.drop(columns=["hist_p1", "hist_p2", "hist_p3"]).to_string(index=False))
print(graph_rows); print(total_need, structural_gap, equal_share_extra)
