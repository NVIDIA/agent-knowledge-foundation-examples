# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short and why; dependence on the disrupted supplier (Kestrel, sup_id 1).
Graph part: supplier -> hub -> site -> customer reachability per item family (networkx CPU control for cuGraph)."""
import json
import numpy as np
from common import *

try:
    import nx_cugraph  # noqa: F401
    GBACK = "networkx + nx-cugraph (GPU)"
except Exception:
    GBACK = None
import networkx as nx
GBACK = GBACK or f"networkx {nx.__version__}, CPU control for cuGraph"

t = Timer()
d = pd.read_csv(OUT / "current_plan_by_site_item.csv").drop(columns=["backend", "seconds"])
a = pd.read_csv(OUT / "arrivals.csv")
fl = pd.read_csv(OUT / "firm_order_lines.csv")
hub = read_sql("select * from dim_hub"); sup = read_sql("select * from dim_supplier"); src = read_sql("select * from sourcing")
sh = read_sql("select site_id,item_id,wk_start,qty_sold from sales_hist_wk where wk_start>='2026-09-28'")
rr = sh.groupby(["site_id", "item_id"]).qty_sold.mean().rename("runrate_4wk").reset_index()  # observed, descriptive

hs = a.groupby(["hub_id", "item_id"]).agg(n_asn=("asn_id", "size"), first_eta=("eta_dt", "min"),
                                         by_cutoff=("arrives_by_cutoff", "any"), kestrel=("kestrel", "any"),
                                         asn_qty_by_cutoff=("qty_ship", lambda s: int(s[a.loc[s.index, "arrives_by_cutoff"]].sum())),
                                         rev_qty_by_cutoff=("qty_plan", lambda s: int(s[a.loc[s.index, "arrives_by_cutoff"]].sum()))).reset_index()
d = d.merge(hs, on=["hub_id", "item_id"], how="left").merge(rr, on=["site_id", "item_id"], how="left")
d["short"] = d.firm_due - d.covered_alloc_rule_on_revised
d["kestrel"] = d.kestrel.astype("boolean").fillna(False).astype(bool)
d["by_cutoff"] = d.by_cutoff.astype("boolean").fillna(False).astype(bool)
d["kestrel_alloc_revised"] = d.alloc_rule_on_revised.where(d.kestrel, 0)
d["p1_short"] = np.maximum(0, d.p1_due - np.minimum(d.p1_due, d.usable_ea + d.alloc_rule_on_revised))
d["cause"] = np.select([d.short <= 0, d.n_asn.isna(), ~d.by_cutoff],
                       ["covered", "no inbound ASN for this hub-item", "inbound ASN only after 2026-11-01"], "inbound by cutoff but equal split too small")
d["kestrel_family"] = d.family_cd.isin(["FRAME", "SENSOR"])
d["weeks_cover_after_plan"] = (d.usable_ea + d.alloc_rule_on_revised) / d.runrate_4wk.replace(0, np.nan)
d["weeks_cover_plan_as_released"] = (d.usable_ea + d.qty_alloc) / d.runrate_4wk.replace(0, np.nan)

short = d[d.short > 0]
by_cause = short.groupby("cause").agg(site_items=("short", "size"), units=("short", "sum"), sites=("site_id", "nunique")).reset_index()
hubn = dict(zip(hub.hub_id, hub.hub_nm))
by_hub_fam = d.groupby(["hub_id", "family_cd"]).agg(firm_due=("firm_due", "sum"), short=("short", lambda s: int(s.clip(lower=0).sum())),
                                                   p1_short=("p1_short", "sum"), usable=("usable_ea", "sum"),
                                                   alloc_revised=("alloc_rule_on_revised", "sum"), plan_alloc=("qty_alloc", "sum"),
                                                   runrate=("runrate_4wk", "sum")).reset_index()
by_hub_fam["hub_nm"] = by_hub_fam.hub_id.map(hubn)
by_hub_fam["weeks_cover_revised"] = ((by_hub_fam.usable + by_hub_fam.alloc_revised) / by_hub_fam.runrate).round(2)
by_hub_fam["weeks_cover_as_released"] = ((by_hub_fam.usable + by_hub_fam.plan_alloc) / by_hub_fam.runrate).round(2)
by_site = d.groupby(["site_id", "site_nm", "hub_id"]).agg(firm_due=("firm_due", "sum"), short=("short", lambda s: int(s.clip(lower=0).sum())),
                                                        p1_short=("p1_short", "sum"),
                                                        kestrel_inbound_asn=("kestrel_alloc_revised", "sum"),
                                                        inbound_revised=("alloc_rule_on_revised", "sum"),
                                                        plan_alloc=("qty_alloc", "sum")).reset_index()
by_site["kestrel_share_of_inbound_revised"] = (by_site.kestrel_inbound_asn / by_site.inbound_revised.replace(0, np.nan)).round(3)
by_site = by_site.sort_values(["short", "p1_short"], ascending=False)

# Kestrel cut effect, plan-as-released vs what arrives, Kestrel families
kfam = d[d.kestrel_family].groupby(["hub_id", "family_cd"]).agg(plan_alloc=("qty_alloc", "sum"), revised=("alloc_rule_on_revised", "sum")).reset_index()
kfam["cut_units"] = kfam.plan_alloc - kfam.revised
kfam["cut_pct"] = (100 * kfam.cut_units / kfam.plan_alloc.replace(0, np.nan)).round(1)

# ---- graph: supplier -> hub -> site -> customer, per family ----
G = nx.MultiDiGraph()
for r in src.itertuples():
    G.add_edge(f"SUP:{r.sup_id}", f"HUB:{r.hub_id}", family=r.family_cd)
carry = d[["hub_id", "site_id", "family_cd"]].drop_duplicates()
for r in carry.itertuples():
    G.add_edge(f"HUB:{r.hub_id}", f"SITE:{r.site_id}", family=r.family_cd)
fli = fl.merge(read_sql("select item_id,family_cd from dim_item"), on="item_id")
for r in fli[["site_id", "cust_id", "family_cd"]].drop_duplicates().itertuples():
    G.add_edge(f"SITE:{r.site_id}", f"CUST:{r.cust_id}", family=r.family_cd)
reach = {}
for fam in ["FRAME", "SENSOR"]:
    H = nx.DiGraph([(u, v) for u, v, f in G.edges(data="family") if f == fam])
    desc = nx.descendants(H, f"SUP:{DISRUPTED_SUPPLIER}") if f"SUP:{DISRUPTED_SUPPLIER}" in H else set()
    reach[fam] = desc
allk = reach["FRAME"] | reach["SENSOR"]
cust = read_sql("select * from dim_customer")
p1names = set(json.loads((OUT / "q1_inputs_summary.json").read_text())["priority_one_customers"])
kcust = cust[cust.cust_id.isin([int(n.split(":")[1]) for n in allk if n.startswith("CUST:")])]
graph = {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(), "direction": "material flow supplier->hub->site->customer(firm order)",
         "edge_policy": "one edge per (u,v,family); customers linked only via firm due order lines; isolates excluded (not reachable)",
         "hubs_reached": sorted(n for n in allk if n.startswith("HUB:")), "sites_reached": sum(n.startswith("SITE:") for n in allk),
         "customers_with_firm_frame_or_sensor_orders_reached": int(len(kcust)),
         "p1_customers_reached": sorted(set(kcust.cust_nm) & p1names, key=lambda n: int(n.split()[-1])),
         "single_source_check": bool(src.groupby(["hub_id", "family_cd"]).sup_id.nunique().max() == 1)}
# validation: tabular cross-check of graph reachability
tab = fli[fli.family_cd.isin(["FRAME", "SENSOR"])].cust_id.nunique()
graph["tabular_crosscheck_customers"] = int(tab); assert tab == len(kcust)

s = t.s()
write_csv("exposure_by_site_item.csv", d, DF_BACKEND, s)
write_csv("exposure_by_site.csv", by_site, DF_BACKEND, s)
write_csv("exposure_by_hub_family.csv", by_hub_fam, DF_BACKEND, s)
fam = d.groupby("family_cd").agg(firm_due=("firm_due", "sum"), short=("short", lambda x: int(x.clip(lower=0).sum())), p1_short=("p1_short", "sum")).reset_index()
write_json("q3_exposure.json", {"short_by_cause": by_cause.to_dict("records"), "short_by_family": fam.to_dict("records"),
                                "kestrel_cut_vs_plan_by_hub_family": kfam.to_dict("records"),
                                "top_sites_short": by_site.head(15).to_dict("records"),
                                "p1_short_lines": d[d.p1_short > 0][["site_nm", "item_cd", "usable_ea", "firm_due", "p1_due", "alloc_rule_on_revised", "p1_short", "cause"]].to_dict("records"),
                                "graph": graph}, f"{DF_BACKEND}; graph: {GBACK}", s)
print(by_cause.to_string()); print(fam.to_string()); print(json.dumps(graph, indent=1, default=str))
print(by_hub_fam.pivot(index="hub_id", columns="family_cd", values="weeks_cover_revised").to_string())
print(by_site.head(10).to_string())
