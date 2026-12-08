# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1 inputs: usable stock, firm due orders, expected supply (ASN + supplier notices), priority accounts.
Definitions follow SOP-114 (DOC-00708). Supplier quantities follow KCL-2026-118 (DOC-00847) and its
correction R1 (DOC-00505), which supersede ASN rows (SOP-114: 'ASN are not updated for supplier revisions')."""
import json
from common import *

t = Timer()
facts = json.loads((OUT / "doc_facts.json").read_text())
site = read_sql("select * from dim_site")
hub = read_sql("select * from dim_hub")
item = read_sql("select * from dim_item")
alias = read_sql("select * from site_alias")
cust = read_sql("select * from dim_customer")
checks = {}

# ---------- usable stock ----------
inv = read_sql("select * from inv_snapshot")
checks["inv_snap_dates"] = sorted(inv.snap_dt.unique().tolist())
checks["inv_unmapped_loc"] = int((~inv.loc_cd.isin(alias.alias_cd)).sum())
assert not alias.alias_cd.duplicated().any()
inv = inv.merge(alias[["alias_cd", "site_id"]], left_on="loc_cd", right_on="alias_cd", how="left")
inv = inv.merge(item[["item_id", "item_cd", "case_qty"]], on="item_cd", how="left")
checks["inv_unmapped_item"] = int(inv.item_id.isna().sum())
inv["qty_ea"] = inv.qty.where(inv.uom_cd == "EA", inv.qty * inv.case_qty)
checks["inv_uom"] = inv.uom_cd.value_counts().to_dict()
stat = inv.pivot_table(index=["site_id", "item_id"], columns="inv_stat_cd", values="qty_ea", aggfunc="sum", fill_value=0)
stat.columns = [f"qty_stat_{c}" for c in stat.columns]
stat = stat.reset_index()
stat["usable_ea"] = stat["qty_stat_10"]
checks["inv_totals_ea_by_status"] = {str(k): int(v) for k, v in inv.groupby("inv_stat_cd").qty_ea.sum().items()}
checks["inv_naive_total_if_cases_not_converted_status10"] = int(inv[inv.inv_stat_cd.astype(str) == "10"].qty.sum())

# ---------- firm due orders ----------
so = read_sql("select h.so_id,h.cust_id,h.site_id,h.ord_dt,h.status_cd,h.ord_type_cd,l.line_no,l.item_id,l.qty_ord,l.req_dt "
              "from so_hdr h join so_line l using(so_id)")
assert not so.duplicated(["so_id", "line_no"]).any()
p1_db = set(cust.loc[cust.tier_cd == "P1", "cust_nm"])
amend = {a["customer"]: a for a in facts["priority_amendments"]}
p1_amend = {c for c, a in amend.items() if a["in_force_on_need_by"]}
p1_names = sorted(p1_db | p1_amend, key=lambda n: int(n.split()[-1]))
p1_ids = set(cust.loc[cust.cust_nm.isin(p1_names), "cust_id"])
so["is_p1"] = so.cust_id.isin(p1_ids)
so["firm"] = (so.status_cd == "R") & (so.ord_type_cd == "STD") & (so.req_dt <= NEED_BY)
checks["so_lines_by_status_type"] = {f"{a}/{b}": int(n) for (a, b), n in so.groupby(["status_cd", "ord_type_cd"]).size().items()}
firm = so[so.firm]
checks["firm_lines"] = int(len(firm)); checks["firm_units"] = int(firm.qty_ord.sum())
checks["firm_past_due_lines(req_dt<as_of)"] = int((firm.req_dt < AS_OF).sum())
tentative = so[(so.status_cd == "P") & (so.ord_type_cd == "STD") & (so.req_dt <= NEED_BY)]
fd = firm.groupby(["site_id", "item_id"]).agg(firm_due=("qty_ord", "sum"), firm_lines=("qty_ord", "size"),
                                               p1_due=("qty_ord", lambda s: int(s[firm.loc[s.index, "is_p1"]].sum())),
                                               past_due=("qty_ord", lambda s: int(s[firm.loc[s.index, "req_dt"] < AS_OF].sum()))).reset_index()
firm_lines = firm.merge(cust[["cust_id", "cust_nm", "tier_cd"]], on="cust_id")

# ---------- expected supply ----------
asn = read_sql("select * from asn")
assert not asn.asn_id.duplicated().any()
rev = {}
for n in facts["asn_revisions"]:
    for r in n["rows"]:
        rev[r["asn_id"]] = r
cor = {r["asn_id"]: r["qty_after"] for n in facts["asn_corrections"] for r in n["rows"]}
a = asn.merge(hub, on="hub_id").merge(item[["item_id", "item_cd", "family_cd"]], on="item_id")
# consistency checks of notice vs ASN table
bad = [k for k, r in rev.items() if not ((a.asn_id == k) & (a.hub_cd == r["hub_cd"]) & (a.item_cd == r["item_cd"]) & (a.qty_ship == r["qty_before"])).any()]
checks["notice_rows"] = len(rev); checks["notice_rows_inconsistent_with_asn"] = bad
checks["correction_rows"] = len(cor); checks["correction_asns_not_in_notice"] = sorted(set(cor) - set(rev))
checks["correction_hubs"] = sorted(a[a.asn_id.isin(cor)].hub_cd.unique().tolist())
a["qty_notice"] = a.asn_id.map(lambda k: rev[k]["qty_after"] if k in rev else None)
a["qty_r1"] = a.asn_id.map(cor)
a["qty_plan"] = a.qty_r1.fillna(a.qty_notice).fillna(a.qty_ship).astype(int)
a["qty_source"] = ["KCL-2026-118-R1 (DOC-00505)" if k in cor else "KCL-2026-118 (DOC-00847)" if k in rev else "ASN table (no revision notice)" for k in a.asn_id]
a["arrives_by_cutoff"] = a.eta_dt <= RECEIPT_CUTOFF
a["kestrel"] = a.sup_id == DISRUPTED_SUPPLIER
kes_unrev = a[a.kestrel & ~a.asn_id.isin(rev)]
checks["kestrel_asns_not_in_notice"] = {"count": int(len(kes_unrev)), "hubs": sorted(kes_unrev.hub_cd.unique().tolist()),
                                         "by_cutoff_units": int(kes_unrev[kes_unrev.arrives_by_cutoff].qty_ship.sum())}
checks["notice_asns_all_by_cutoff"] = bool(a[a.asn_id.isin(rev)].arrives_by_cutoff.all())

arr = a[a.arrives_by_cutoff]
sumtab = {
    "asn_units_all": int(a.qty_ship.sum()),
    "asn_units_by_cutoff_as_recorded": int(arr.qty_ship.sum()),
    "units_by_cutoff_after_notice_only": int(arr.qty_notice.fillna(arr.qty_ship).sum()),
    "units_by_cutoff_planning_basis(notice+R1)": int(arr.qty_plan.sum()),
    "kestrel_units_by_cutoff_recorded": int(arr[arr.kestrel].qty_ship.sum()),
    "kestrel_units_by_cutoff_planning": int(arr[arr.kestrel].qty_plan.sum()),
    "units_after_cutoff_excluded(eta 11-02..11-07)": int(a[~a.arrives_by_cutoff].qty_plan.sum()),
}
by_hub_fam = arr.groupby(["hub_cd", "family_cd"]).agg(asn_qty=("qty_ship", "sum"), planning_qty=("qty_plan", "sum")).reset_index()

# ---------- site x item base table ----------
pairs = read_sql("select distinct site_id,item_id from fcst_weekly")  # carried assortment (= hist = inv pairs)
base = pairs.merge(fd, on=["site_id", "item_id"], how="outer")
base = base.merge(stat, on=["site_id", "item_id"], how="left")
for c in [c for c in base.columns if c.startswith("qty_stat") or c in ("usable_ea", "firm_due", "firm_lines", "p1_due", "past_due")]:
    base[c] = base[c].fillna(0).astype(int)
base = base.merge(site[["site_id", "site_nm", "hub_id"]], on="site_id").merge(item[["item_id", "item_cd", "item_desc", "family_cd"]], on="item_id")
sup = arr.groupby(["hub_id", "item_id"]).agg(hub_arrival_planning=("qty_plan", "sum"), hub_arrival_asn=("qty_ship", "sum")).reset_index()
checks["firm_pairs_outside_carried_assortment"] = int(len(fd.merge(pairs, how="left", indicator=True).query("_merge=='left_only'")))
checks["base_rows"] = int(len(base))

s = t.s()
write_csv("site_item_base.csv", base, DF_BACKEND, s)
write_csv("arrivals.csv", a, DF_BACKEND, s)
write_csv("hub_item_supply.csv", sup, DF_BACKEND, s)
write_csv("firm_order_lines.csv", firm_lines, DF_BACKEND, s)
q1 = {
    "as_of": AS_OF, "need_by": NEED_BY, "receipt_cutoff": RECEIPT_CUTOFF,
    "usable_stock_ea_total": int(base.usable_ea.sum()),
    "not_usable_ea": {"QA_hold_20": int(base.qty_stat_20.sum()), "quarantine_30": int(base.qty_stat_30.sum()), "in_transit_40": int(base.qty_stat_40.sum())},
    "firm_due_units": int(base.firm_due.sum()), "firm_due_lines": int(base.firm_lines.sum()),
    "firm_due_p1_units": int(base.p1_due.sum()), "firm_past_due_units": int(base.past_due.sum()),
    "tentative_P_STD_units_by_need_by_excluded": int(tentative.qty_ord.sum()),
    "supply": sumtab, "supply_by_hub_family": by_hub_fam.to_dict("records"),
    "priority_one_customers": p1_names, "p1_from_dim_customer": len(p1_db), "p1_from_amendments": sorted(p1_amend),
    "not_yet_p1": {c: a["effective"] for c, a in amend.items() if not a["in_force_on_need_by"]},
    "checks": checks,
}
write_json("q1_inputs_summary.json", q1, DF_BACKEND, s)
print(json.dumps({k: v for k, v in q1.items() if k not in ("supply_by_hub_family", "priority_one_customers")}, indent=1))
