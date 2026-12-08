# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2+Q3: current equal-share plan coverage at need_by, per-site exposure, and vendor dependency.
CPU CONTROL: pandas-free arithmetic + networkx reachability (cuGraph not installed; no GPU)."""
import networkx as nx
from common import load, write, coverage, equal_share

sc, sha = load()
sites = sc["sites"]; ids = [s["id"] for s in sites]
plan = sc["current_plan"]
assert plan == equal_share(sc["cases"]["baseline"]["supply"], ids), "current_plan != equal-share rule"
cov = coverage(plan, sites)
tot = {k: sum(r[k] for r in cov.values()) for k in ("allocation", "available_by_need_by", "orders_due", "covered_orders", "order_gap", "unused_units")}
q2 = {"evidence_class": "calculation on observed stock + firm orders + proposed (unapproved) plan",
      "scenario_sha256": sha, "receipt_on": sc["receipt_on"], "need_by": sc["need_by"],
      "allocation": plan, "per_site": cov, "totals": tot,
      "fill_rate_total": tot["covered_orders"] / tot["orders_due"]}
write("q2_current_plan_coverage.json", q2)

# Graph: directed vendor -> hub -> sites. Explicit construction contract.
G = nx.DiGraph(); G.add_edges_from(sc["edges"])
contract = {"directed": True, "nodes": sorted(G.nodes), "edges": sorted(map(list, G.edges)),
            "isolates": list(nx.isolates(G)), "parallel_edges": "none (DiGraph)", "weights": "none",
            "keys": "business ids used directly; no renumbering"}
dep = {}
for s in ids:
    paths = list(nx.all_simple_paths(G, sc["vendor"], s))
    other_sources = [n for n in G.nodes if G.in_degree(n) == 0 and n != sc["vendor"] and nx.has_path(G, n, s)]
    dep[s] = {"reachable_from_vendor": nx.has_path(G, sc["vendor"], s), "paths": paths,
              "alternate_sources": other_sources, "single_source_dependent": not other_sources,
              "all_paths_via_hub": all("hub" in p for p in paths)}
exposure = {}
for s in sites:
    r = cov[s["id"]]
    exposure[s["id"]] = {"stock_only_gap": max(0, s["orders_due"] - s["stock"]),
                         "gap_under_current_plan": r["order_gap"], "unused_under_current_plan": r["unused_units"],
                         "exposed": r["order_gap"] > 0, "gap_date": sc["need_by"],
                         "depends_on_vendor_a": dep[s["id"]]["single_source_dependent"]}
q3 = {"execution": "CPU control (networkx " + nx.__version__ + "); cuGraph not available",
      "graph_contract": contract, "dependency": dep, "exposure": exposure,
      "supply_cut_units": 16 - sc["cases"]["baseline"]["supply"],
      "note": "Exposure = firm orders due need_by not covered by stock + allocation; single-period, no backlog modeled."}
write("q3_exposure.json", q3)
for s in ids: print(s, cov[s], exposure[s])
print(tot)
