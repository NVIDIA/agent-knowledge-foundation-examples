# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: what do we have to work with? Stock, firm due orders, expected supply, supplier updates."""
from common import *

T = Timer()
site, hub, item, cust = dims()

# ---- stock
st = usable_stock()
st = st.merge(site[["site_id", "site_nm", "hub_id"]], on="site_id").merge(item[["item_id", "item_cd", "family_cd"]], on="item_id")
raw = q("select uom_cd, inv_stat_cd, count(*) n, sum(qty) qty from inv_snapshot group by 1,2")
write_csv(st, "q1_stock_by_site_item.csv", BACKEND["pandas"], T,
          {"definition": "SOP-114 (DOC-00708): usable = inv_stat_cd 10; CS->EA via dim_item.case_qty; loc via site_alias",
           "snapshot": AS_OF})

# ---- firm demand
p1, amend = priority_one_customers()
fl = firm_lines()
fl["priority_one"] = fl.cust_id.isin(p1)
fd = fl.groupby(["site_id", "item_id"]).agg(firm_due=("qty_ord", "sum"), lines=("qty_ord", "size")).reset_index()
fp = fl[fl.priority_one].groupby(["site_id", "item_id"]).qty_ord.sum().rename("firm_due_p1").reset_index()
fd = fd.merge(fp, how="left").fillna({"firm_due_p1": 0})
fd = fd.merge(site[["site_id", "site_nm", "hub_id"]], on="site_id").merge(item[["item_id", "item_cd", "family_cd"]], on="item_id")
write_csv(fd, "q1_firm_due_by_site_item.csv", BACKEND["pandas"], T,
          {"definition": f"SOP-114: so_hdr.status_cd='R' and ord_type_cd='STD' and so_line.req_dt <= {NEED_BY}",
           "priority_one_rule": "dim_customer.tier_cd='P1' union contract amendments effective <= need-by"})
write_csv(amend, "q1_priority_amendments.csv", BACKEND["pandas"], T)

hdr = q(f"""select h.status_cd, h.ord_type_cd, count(distinct h.so_id) orders, count(*) lines, sum(l.qty_ord) qty,
                   sum(case when l.req_dt<='{NEED_BY}' then l.qty_ord else 0 end) qty_due_by_need_by
            from so_hdr h join so_line l using(so_id) group by 1,2""")

# ---- supply
a = arrivals("base")
write_csv(a, "q1_arrivals_by_asn.csv", BACKEND["pandas"], T,
          {"authority": "DOC-00847 (formal notice, binding) then DOC-00505 (correction R1, HUB-NW-05) over asn table",
           "window": f"eta_dt <= {ARRIVE_BY}"})
w = a[a.in_window]
sup = (a.assign(in_win_asn=np.where(a.in_window, a.qty_ship, 0), in_win_plan=np.where(a.in_window, a.plan_qty, 0))
       .groupby(["sup_id", "sup_nm", "family_cd"]).agg(asn_lines=("asn_id", "size"), asn_qty_all=("qty_ship", "sum"),
                                                        asn_qty_in_window=("in_win_asn", "sum"),
                                                        plan_qty_in_window=("in_win_plan", "sum")).reset_index())
kes = a[a.sup_id == 1].assign(inw=lambda d: d.in_window)
kes_hub = kes.groupby(["hub_cd", "qty_source"]).agg(asns=("asn_id", "size"), asn_qty=("qty_ship", "sum"),
                                                     plan_qty=("plan_qty", "sum")).reset_index()

# ---- documents (authority register)
docs = [
    ("DOC-00708", "SOP-114 Replenishment data definitions", "Planning Excellence", "2026-04-09", "governing definitions (SOP)", "used: stock/firm/plan/ASN rules"),
    ("DOC-00996", "Re: next week volumes", "j.ortiz@kestrel-components.example", "2026-10-22", "informal e-mail, not binding", "context only: ~1/3 short on frames & sensors"),
    ("DOC-00847", "Formal notice KCL-2026-118", "Kestrel Components Ltd - Supply Planning", "2026-10-24", "formal supplier notice, 'binding for planning'", "used: 500 ASN revisions hubs 1-5 (~60% of ASN)"),
    ("DOC-00505", "Correction KCL-2026-118-R1", "Kestrel Components Ltd - Supply Planning", "2026-10-25", "formal correction, latest", "used: supersedes 100 HUB-NW-05 quantities; 'all other revisions stand'"),
    ("DOC-01107", "Fuel surcharge update", "Kestral Logistics (carrier KSTL)", "2026-10-23", "carrier notice; different company (name look-alike)", "not a supply change; ignored"),
    ("DOC-00014", "Amendment: Apex Labs 205", "Commercial Contracts", "2026-10-07", "contract amendment", "P1 effective 2026-10-24 -> in force"),
    ("DOC-00353", "Amendment: Apex Retail 183", "Commercial Contracts", "2026-09-20", "contract amendment", "P1 effective 2026-10-24 -> in force"),
    ("DOC-01006", "Amendment: Ember Retail 110", "Commercial Contracts", "2026-09-29", "contract amendment", "P1 effective 2026-10-24 -> in force"),
    ("DOC-00659", "Amendment: Ember Health 13", "Commercial Contracts", "2026-10-23", "contract amendment", "P1 effective 2026-12-02 -> NOT in force on need-by"),
]
qt = quotes()
for r in qt.itertuples():
    docs.append((r.doc, r.title, r.supplier, r.date, "supplier quotation (offer, not booked)",
                 f"{r.units} {r.family_cd} @ USD {r.usd_per_unit}, valid until {r.valid_until} -> "
                 + ("VALID on need-by" if r.valid_on_need_by else "EXPIRED before need-by")))
dreg = pd.DataFrame(docs, columns=["doc", "title", "from", "date", "authority", "use"])
write_csv(dreg, "q1_document_register.csv", BACKEND["pandas"], T,
          {"note": "1,200 other docs are routine templates (staffing, scorecards, bulletins...) with no quantities; screened by title/body pattern"})

fc = q("select wk_start, model_cd, count(*) n, sum(qty_fcst) qty from fcst_weekly group by 1,2")
plans = q("select p.*, (select sum(qty_alloc) from alloc_line l where l.plan_id=p.plan_id) total from alloc_plan p")

summary = {
    "as_of": AS_OF, "need_by": NEED_BY, "arrive_by": ARRIVE_BY, "db_sha256": db_sha(),
    "stock": {
        "usable_ea_status10": int(st.usable_ea.sum()),
        "not_usable_ea": {c: int(st[c].sum()) for c in st.columns if c.startswith("stat_") and c != "stat_10_ea"},
        "rows_reported_in_cases": int(raw[raw.uom_cd == "CS"].n.sum()),
        "naive_sum_qty_all_status_no_case_conversion": int(raw.qty.sum()),
        "site_items_with_usable_rows": int((st.usable_ea > 0).sum()),
    },
    "orders_by_status_type": hdr.to_dict("records"),
    "firm_due": {"units": int(fd.firm_due.sum()), "site_items": int(len(fd)), "lines": int(fd.lines.sum()),
                 "priority_one_units": int(fd.firm_due_p1.sum()),
                 "priority_one_customers": len(p1),
                 "overdue_req_before_as_of_units": int(fl[fl.req_dt < AS_OF].qty_ord.sum())},
    "supply_by_supplier_family": sup.to_dict("records"),
    "kestrel_by_hub_and_source": kes_hub.to_dict("records"),
    "arrivals_in_window": {"asn_qty": int(w.qty_ship.sum()), "plan_qty": int(w.plan_qty.sum()),
                           "kestrel_asn_qty": int(w[w.sup_id == 1].qty_ship.sum()),
                           "kestrel_plan_qty": int(w[w.sup_id == 1].plan_qty.sum()),
                           "kestrel_unnoticed_hubs_6_8_in_window_qty": int(w[w.kestrel_unnoticed].plan_qty.sum())},
    "forecast_table": fc.to_dict("records"),
    "alloc_plans": plans.to_dict("records"),
    "quotes": qt.to_dict("records"),
}
write_json(summary, "q1_summary.json", BACKEND["pandas"], T)
print(json.dumps(summary, indent=1, default=str))
