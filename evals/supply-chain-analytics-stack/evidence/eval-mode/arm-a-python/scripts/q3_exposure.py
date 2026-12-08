# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short and why? Exposure by site, hub, family; dependence on Kestrel (sup_id 1).
Baseline = current rule (REL v3 equal split) applied to actual (formally revised) arrivals."""
from common import *
from policies import *
import networkx as nx

T = Timer()
k = site_item_frame()
arr = arrivals("base")
sup = hub_supply(arr)
cur, stranded = equal_split(k, sup)
_, d = score(cur, "alloc")
# original (pre-cut) supply counterfactual, same rule: isolates the Kestrel cut's effect
orig, _ = equal_split(k, hub_supply(arr.assign(plan_qty=arr.qty_ship)))
_, d0 = score(orig, "alloc")
d["short_firm_if_no_cut"] = d0.short_firm.values

# observed run-rate (descriptive, not a forecast): mean weekly sales of last 4 weeks
h = q("select site_id, item_id, avg(qty_sold) rr4 from sales_hist_wk where wk_start>='2026-09-28' group by 1,2")
d = d.merge(h, how="left")
st = usable_stock()[["site_id", "item_id", "stat_20_ea", "stat_30_ea", "stat_40_ea"]]
d = d.merge(st, how="left").fillna({"stat_20_ea": 0, "stat_30_ea": 0, "stat_40_ea": 0, "rr4": 0})

# hub-level firm need vs supply
hi = d.groupby(["hub_id", "item_id"]).agg(hub_need=("need_firm", "sum")).reset_index().merge(sup, how="left").fillna({"supply": 0})
d = d.merge(hi, how="left")


def cause(r):
    if r.short_firm <= 0:
        return ""
    if r.supply == 0:
        return "no in-window arrival of this item at the hub"
    if r.supply < r.hub_need:
        return "hub arrivals below hub firm net need"
    return "rule spreads arrivals to sites without need (supply sufficient at hub)"


d["cause"] = d.apply(cause, axis=1)
d["kestrel_family"] = d.family_cd.isin(["FRAME", "SENSOR"])
d["kestrel_cut_caused"] = (d.short_firm > d.short_firm_if_no_cut)
short = d[d.short_firm > 0].copy()
short["held_not_usable_ea"] = short.stat_20_ea + short.stat_30_ea + short.stat_40_ea
cols = ["site_id", "site_nm", "hub_cd", "item_id", "item_cd", "family_cd", "usable_ea", "firm_due", "firm_due_p1", "alloc",
        "short_firm", "short_p1", "short_firm_if_no_cut", "cause", "kestrel_family", "kestrel_cut_caused", "supply", "hub_need",
        "stat_20_ea", "stat_30_ea", "stat_40_ea"]
write_csv(short[cols].sort_values(["short_p1", "short_firm"], ascending=False), "q3_short_site_items.csv", BACKEND["pandas"], T,
          {"baseline": "current rule (REL v3 equal split) on formally revised arrivals"})

by_site = short.groupby(["site_id", "site_nm", "hub_cd"]).agg(short_units=("short_firm", "sum"), p1_short=("short_p1", "sum"),
                                                              items_short=("item_id", "size")).reset_index()
by_site = by_site.merge(d.groupby("site_id").firm_due.sum().rename("firm_due").reset_index())
by_site["fill_pct"] = (100 * (1 - by_site.short_units / by_site.firm_due)).round(1)
write_csv(by_site.sort_values("short_units", ascending=False), "q3_exposure_by_site.csv", BACKEND["pandas"], T)

by_hf = d.groupby(["hub_cd", "family_cd"]).agg(firm_due=("firm_due", "sum"), short=("short_firm", "sum"),
                                               p1_short=("short_p1", "sum"), alloc=("alloc", "sum"),
                                               usable=("usable_ea", "sum"), rr4=("rr4", "sum")).reset_index()
by_hf["weeks_cover_after_alloc_vs_runrate"] = ((by_hf.usable + by_hf.alloc) / by_hf.rr4).round(2)
write_csv(by_hf, "q3_exposure_by_hub_family.csv", BACKEND["pandas"], T)
cause_tbl = short.groupby(["cause", "kestrel_family"]).agg(site_items=("item_id", "size"), units=("short_firm", "sum"),
                                                          p1_units=("short_p1", "sum")).reset_index()

# ---- dependence graph (networkx = CPU control for cuGraph)
T2 = Timer()
G = nx.DiGraph()
w = arr[arr.in_window]
for r in w.groupby(["sup_nm", "hub_cd", "family_cd"]).agg(asn=("qty_ship", "sum"), plan=("plan_qty", "sum")).reset_index().itertuples():
    G.add_edge(f"SUP:{r.sup_nm}", f"HUB:{r.hub_cd}|{r.family_cd}", asn=int(r.asn), plan=int(r.plan))
for r in cur[cur.alloc > 0].groupby(["hub_cd", "family_cd", "site_nm"]).alloc.sum().reset_index().itertuples():
    G.add_edge(f"HUB:{r.hub_cd}|{r.family_cd}", f"SITE:{r.site_nm}", alloc=int(r.alloc))
kes = "SUP:Kestrel Components Ltd"
desc = nx.descendants(G, kes)
hub_nodes = [n for n in G if n.startswith("HUB:")]
indeg = {n: G.in_degree(n) for n in hub_nodes}
single = all(v == 1 for v in indeg.values())
site_nodes = [n for n in G if n.startswith("SITE:")]
dep = []
for s in site_nodes:
    tot = sum(G[u][s]["alloc"] for u in G.predecessors(s))
    kk = sum(G[u][s]["alloc"] for u in G.predecessors(s) if kes in G.predecessors(u))
    dep.append({"site_nm": s[5:], "inbound_alloc": tot, "kestrel_inbound": kk, "kestrel_share": round(kk / tot, 3) if tot else None})
dep = pd.DataFrame(dep).merge(k[["site_nm", "hub_cd"]].drop_duplicates(), how="left")
write_csv(dep.sort_values("kestrel_share", ascending=False), "q3_kestrel_dependence_by_site.csv", BACKEND["networkx"], T2,
          {"graph": "directed supplier->hub|family->site, weights = in-window units; no parallel edges; isolates none",
           "single_sourced_hub_families": single})
hubdep = w.assign(k=w.sup_id == 1).groupby("hub_cd").apply(
    lambda g: pd.Series({"in_window_plan": g.plan_qty.sum(), "kestrel_plan": g.loc[g.k, "plan_qty"].sum(),
                         "kestrel_asn": g.loc[g.k, "qty_ship"].sum(), "cut_units": (g.qty_ship - g.plan_qty).sum()}),
    include_groups=False).reset_index()
hubdep["kestrel_share_after_cut"] = (hubdep.kestrel_plan / hubdep.in_window_plan).round(3)

summary = {
    "baseline": "current equal-split rule on actual arrivals (KCL-2026-118 + R1)",
    "firm_short_units": int(short.short_firm.sum()), "site_items_short": int(len(short)),
    "sites_with_shortfall": int(short.site_id.nunique()), "p1_short_units": int(short.short_p1.sum()),
    "by_cause": cause_tbl.to_dict("records"),
    "by_family": short.groupby("family_cd").short_firm.sum().astype(int).to_dict(),
    "by_hub": short.groupby("hub_cd").short_firm.sum().astype(int).to_dict(),
    "kestrel_cut_attributable_short_units": int((short.short_firm - short.short_firm_if_no_cut).sum()),
    "short_units_if_no_cut_same_rule": int(d.short_firm_if_no_cut.sum()),
    "held_not_usable_at_short_site_items_ea": int(short.held_not_usable_ea.sum()),
    "top_sites": by_site.sort_values("short_units", ascending=False).head(10).to_dict("records"),
    "kestrel_by_hub": hubdep.to_dict("records"),
    "graph": {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(), "single_sourced_hub_families": single,
              "kestrel_downstream_sites": len([n for n in desc if n.startswith("SITE:")]),
              "backend": BACKEND["networkx"], "seconds": T2.s()},
    "weeks_cover_vs_runrate_by_family": by_hf.groupby("family_cd").apply(
        lambda g: round((g.usable.sum() + g.alloc.sum()) / g.rr4.sum(), 2), include_groups=False).to_dict(),
}
write_json(summary, "q3_summary.json", BACKEND["pandas"] + " + " + BACKEND["networkx"], T)
print(json.dumps(summary, indent=1, default=str))
