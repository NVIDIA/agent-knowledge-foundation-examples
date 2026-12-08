# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Answer data/checkpoints.json from the same definitions used in the analysis."""
from common import *

T = Timer()
site, hub, item, cust = dims()
st = usable_stock()
fl = firm_lines()
arr = arrivals("base")
al = q("select site_id, item_id, qty_alloc from alloc_line where plan_id=(select plan_id from alloc_plan where status_cd='REL' order by version desc limit 1)")
p1, amend = priority_one_customers()
qt = quotes()
sid = lambda nm: int(site.loc[site.site_nm == nm, "site_id"].iloc[0])
iid = lambda cd: int(item.loc[item.item_cd == cd, "item_id"].iloc[0])
iid_desc = lambda d: int(item.loc[item.item_desc == d, "item_id"].iloc[0])
hid = lambda nm: int(hub.loc[hub.hub_nm == nm, "hub_id"].iloc[0])


def firm(s, i): return int(fl[(fl.site_id == sid(s)) & (fl.item_id == iid(i))].qty_ord.sum())
def plan(s, i): return int(al[(al.site_id == sid(s)) & (al.item_id == iid(i))].qty_alloc.sum())
def usable(s, i): return int(st[(st.site_id == sid(s)) & (st.item_id == iid(i))].usable_ea.sum())
def arrive(d, h):
    a = arr[(arr.item_id == iid_desc(d)) & (arr.hub_id == hid(h)) & arr.in_window]
    return int(a.plan_qty.sum())


ans = {
    "C01": firm("Tulsa DC 105", "IT-FRA-00008"),
    "C02": plan("Albany DC 12", "IT-FRA-00056"),
    "C03": usable("Waco DC 59", "IT-CTR-00062"),
    "C04": usable("Salem DC 44", "IT-FRA-00032"),
    "C05": usable("Salem DC 104", "IT-SEN-00066"),
    "C06": firm("Salem DC 32", "IT-FRA-00040"),
    "C07": usable("Salem DC 80", "IT-DRI-00389"),
    "C08": arrive("Frame assembly 304", "Midwest hub 3"),
    "C09": sorted(cust.loc[cust.cust_id.isin(p1), "cust_nm"].tolist()),
    "C10": arrive("Frame assembly 288", "Northwest hub 5"),
    "C11": arrive("Sensor assembly 346", "Northwest hub 5"),
    "C12": firm("Tulsa DC 93", "IT-PAN-00076"),
    "C13": firm("Reno DC 55", "IT-FRA-00088"),
    "C14": arrive("Sensor assembly 250", "Southeast hub 2"),
    "C15": [f"{r.doc}: {r.title} ({r.supplier})" for r in qt[qt.valid_on_need_by].itertuples()],
    "C16": arrive("Sensor assembly 58", "Southeast hub 2"),
    "C17": plan("Albany DC 48", "IT-DRI-00077"),
}
# audit trail for arrival questions
trail = {}
for c, d, h in [("C08", "Frame assembly 304", "Midwest hub 3"), ("C10", "Frame assembly 288", "Northwest hub 5"),
                ("C11", "Sensor assembly 346", "Northwest hub 5"), ("C14", "Sensor assembly 250", "Southeast hub 2"),
                ("C16", "Sensor assembly 58", "Southeast hub 2")]:
    a = arr[(arr.item_id == iid_desc(d)) & (arr.hub_id == hid(h))]
    trail[c] = a[["asn_id", "qty_ship", "plan_qty", "qty_source", "eta_dt", "in_window"]].to_dict("records")
os.makedirs(os.path.join(ROOT, "answers"), exist_ok=True)
json.dump(ans, open(os.path.join(ROOT, "answers", "checkpoints.json"), "w"), indent=1)
write_json({"answers": ans, "arrival_trail": trail}, "checkpoints_trail.json", BACKEND["pandas"], T)
print(json.dumps(ans, indent=1)); print(json.dumps(trail, indent=1, default=str))
