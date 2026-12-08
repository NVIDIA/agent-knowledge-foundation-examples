# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6 package + checkpoint answers. Proposals only: nothing is approved, booked or released."""
import json
import numpy as np
from common import *

t = Timer()
q1 = json.loads((OUT / "q1_inputs_summary.json").read_text())
q4 = json.loads((OUT / "q4_allocation.json").read_text())
q5 = json.loads((OUT / "q5_scenarios.json").read_text())
facts = json.loads((OUT / "doc_facts.json").read_text())
prop = pd.read_csv(OUT / "proposed_allocation.csv")
prop_x = pd.read_csv(OUT / "proposed_allocation_with_expedite.csv")
fl = pd.read_csv(OUT / "firm_order_lines.csv")
p1 = set(q1["priority_one_customers"])


def customer_fill(alloc):
    """Fill firm lines at each site-item from usable stock + allocation: P1 lines first, then by requested date."""
    a = alloc.set_index(["site_id", "item_id"])
    have = (a.usable_ea + a.alloc_total).to_dict()
    L = fl.copy()
    L["p1"] = L.cust_nm.isin(p1)
    L = L.sort_values(["site_id", "item_id", "p1", "req_dt", "so_id", "line_no"], ascending=[True, True, False, True, True, True])
    filled = []
    for (s, i), g in L.groupby(["site_id", "item_id"], sort=False):
        h = have.get((s, i), 0)
        for q in g.qty_ord:
            f = min(q, h); h -= f; filled.append(f)
    L["filled"] = filled
    L["short"] = L.qty_ord - L.filled
    return L


rows = {}
for lab, al in [("proposed", prop), ("proposed_plus_expedite", prop_x)]:
    L = customer_fill(al)
    c = L[L.p1].groupby("cust_nm").agg(ordered=("qty_ord", "sum"), filled=("filled", "sum"), short=("short", "sum")).reset_index()
    rows[lab] = c
P = rows["proposed"].merge(rows["proposed_plus_expedite"][["cust_nm", "filled", "short"]], on="cust_nm", suffixes=("", "_with_expedite"))
P["cust_id"] = P.cust_nm.str.split().str[-1].astype(int)
P = P.sort_values("cust_id")
p1_short = P[P.short > 0]

by_hub_family = q4["by_hub_family"]
s = t.s()
write_csv("p1_customer_fill.csv", P, DF_BACKEND, s)
pending = [
    "Kestrel to confirm KCL-2026-118-R1 quantities for HUB-NW-05 in writing/ASN (R1 adds 12,273 units vs the notice; scenario S1 shows impact if it fails)",
    "Kestrel to confirm whether ASNs to HUB-CE-06, HUB-NE-07, HUB-SE-08 (not listed in KCL-2026-118; 21,176 units due by 2026-11-01) are unaffected - informal email DOC-00996 warns of ~1/3 shortfall on frames and sensors",
    "Expedite (needs buyer approval, not booked): Cobalt Manufacturing 2 frame quote DOC-00595 (349 units, USD 40, valid to 2026-11-05) and Ember Manufacturing 4 drive quote DOC-00328 (562 units, USD 18, valid to 2026-11-05) - confirm item mix, destination hubs and that delivery lands by 2026-11-01",
    "Commercial to confirm the priority-one list: dim_customer tier P1 (49) plus amendments in force (Apex Labs 205, Apex Retail 183, Ember Retail 110); Ember Health 13 not P1 until 2026-12-02",
    "Planning owner to approve replacing REL plan v3 (built on pre-notice ASN quantities; over-allocates 103,345 Kestrel units) - WIP v4 is a draft and was not used",
    "Decide whether 625 P1 / 5,277 firm units with no inbound by 2026-11-01 are covered by intra-hub stock transfers (feasibility shows up to 564 P1 / 4,581 firm units; no lane/cost data in source)",
    "Demand planning to review advisory BASE forecast (36% above history-based forecast, ~0 correlation with history); proposal uses the backtested history model instead",
    "Decide whether tier-4 units (arrivals beyond need-by-week cover, pro rata to forecast) ship to sites now or are held at hub; 18,927 units have no carrying site with need and stay at hub",
]
q6 = {"status": "PROPOSED_FOR_REVIEW", "allocation_file": "outputs/proposed_allocation.csv",
      "by_hub_family": by_hub_family, "pending_confirmations": pending}
(ROOT / "answers").mkdir(exist_ok=True)
(ROOT / "answers" / "q6.json").write_text(json.dumps(q6, indent=1))
write_json("q6_package.json", {"p1_customers_short_proposed": p1_short.to_dict("records"),
                               "p1_short_units_proposed": int(P.short.sum()), "p1_short_units_with_expedite": int(P.short_with_expedite.sum()),
                               "p1_customers_with_shortfall": int((P.short > 0).sum()), "p1_customers_total": int(len(P)),
                               "optional_addon_file": "outputs/proposed_allocation_with_expedite.csv (only if expedite is approved)",
                               "allocation_backend": q4["backend"], "q6": q6}, DF_BACKEND, s)

# ---------- checkpoints ----------
base = pd.read_csv(OUT / "site_item_base.csv"); plan = pd.read_csv(OUT / "current_plan_by_site_item.csv"); arr = pd.read_csv(OUT / "arrivals.csv")
hub = read_sql("select * from dim_hub"); item = read_sql("select * from dim_item")
def bv(site, it, col): return int(base[(base.site_nm == site) & (base.item_cd == it)][col].iloc[0])
def pv(site, it): return int(plan[(plan.site_nm == site) & (plan.item_cd == it)].qty_alloc.iloc[0])
def av(hub_nm, desc):
    hcd = hub[hub.hub_nm == hub_nm].hub_cd.iloc[0]; icd = item[item.item_desc == desc].item_cd.iloc[0]
    a = arr[(arr.hub_cd == hcd) & (arr.item_cd == icd) & arr.arrives_by_cutoff]
    return int(a.qty_plan.sum())
cp = {
    "C01": bv("Tulsa DC 105", "IT-FRA-00008", "firm_due"), "C02": pv("Albany DC 12", "IT-FRA-00056"),
    "C03": bv("Waco DC 59", "IT-CTR-00062", "usable_ea"), "C04": bv("Salem DC 44", "IT-FRA-00032", "usable_ea"),
    "C05": bv("Salem DC 104", "IT-SEN-00066", "usable_ea"), "C06": bv("Salem DC 32", "IT-FRA-00040", "firm_due"),
    "C07": bv("Salem DC 80", "IT-DRI-00389", "usable_ea"), "C08": av("Midwest hub 3", "Frame assembly 304"),
    "C09": q1["priority_one_customers"], "C10": av("Northwest hub 5", "Frame assembly 288"),
    "C11": av("Northwest hub 5", "Sensor assembly 346"), "C12": bv("Tulsa DC 93", "IT-PAN-00076", "firm_due"),
    "C13": bv("Reno DC 55", "IT-FRA-00088", "firm_due"), "C14": av("Southeast hub 2", "Sensor assembly 250"),
    "C15": [q["title"] for q in facts["quotes"] if q["valid_on_need_by"]],
    "C16": av("Southeast hub 2", "Sensor assembly 58"), "C17": pv("Albany DC 48", "IT-DRI-00077"),
}
(ROOT / "answers" / "checkpoints.json").write_text(json.dumps(cp, indent=1))
write_json("checkpoints_trace.json", {"answers": cp, "sources": {
    "firm": "so_hdr status R + ord_type STD, so_line req_dt <= 2026-11-02 (SOP-114)", "usable": "inv_snapshot status 10, CS x case_qty, site_alias mapping",
    "plan": "alloc_plan id 2 (v3, REL) per SOP-114", "arrivals": "asn eta <= 2026-11-01 with KCL-2026-118 / R1 quantities",
    "p1": "dim_customer tier P1 + amendments effective <= 2026-11-02", "quotes": "valid_until >= 2026-11-02"}}, DF_BACKEND, t.s())
print(json.dumps(cp, indent=1)[:1500]); print(P[P.short > 0].to_string()); print(int(P.short.sum()), int(P.short_with_expedite.sum()))
