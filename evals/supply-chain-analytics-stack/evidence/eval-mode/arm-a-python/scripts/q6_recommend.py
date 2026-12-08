# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: what to take forward. Final proposal = base MILP allocation of formally revised arrivals (no expedite);
expedite shown as an approval-gated add-on. Priority-one coverage at order-line level."""
from common import *

T = Timer()
site, hub, item, cust = dims()
p1, amend = priority_one_customers()
base = pd.read_csv(os.path.join(OUT, "q4_proposed_allocation_base.csv"))
exp = pd.read_csv(os.path.join(OUT, "q5_allocation_base_with_expedite.csv"))
qmeta = json.load(open(os.path.join(OUT, "q4_proposed_allocation_base.meta.json")))

alloc = base[base.alloc > 0][["hub_cd", "site_id", "site_nm", "item_id", "item_cd", "family_cd", "alloc",
                              "y_p1", "y_other_firm", "z_fair_share", "usable_ea", "firm_due", "firm_due_p1", "fc_2wk",
                              "current_rule_alloc"]].copy()
alloc["status"] = "PROPOSED_FOR_REVIEW"
write_csv(alloc, "q6_final_allocation.csv", BACKEND["highs"], T,
          {"source_run": "outputs/q4_proposed_allocation_base.csv", "solver_checks": qmeta["solver_meta"]["checks"],
           "phases": qmeta["solver_meta"]["phases"], "units": "EA of in-window (ETA<=2026-11-01) hub arrivals",
           "not_included": "expedite units (quotes not accepted); usable stock already at sites"})
byhf = alloc.groupby(["hub_cd", "family_cd"]).alloc.sum().astype(int)
by_hub_family = {h: {f: int(v) for f, v in g.droplevel(0).items()} for h, g in byhf.groupby(level=0)}

# ---- order-line coverage: position (stock + alloc) consumed P1 first, then earliest req_dt
fl = firm_lines().merge(cust, on="cust_id")
fl["p1"] = fl.cust_id.isin(p1)
lines = []
for nm, df in (("proposal", base), ("proposal_plus_expedite", exp)):
    pos = df[["site_id", "item_id", "usable_ea", "alloc"]].assign(pos=lambda d: d.usable_ea + d.alloc)
    f = fl.merge(pos[["site_id", "item_id", "pos"]], how="left").fillna({"pos": 0})
    f = f.sort_values(["site_id", "item_id", "p1", "req_dt", "so_id", "line_no"], ascending=[True, True, False, True, True, True])
    f["cum"] = f.groupby(["site_id", "item_id"]).qty_ord.cumsum()
    f["covered"] = np.clip(f.pos - (f.cum - f.qty_ord), 0, f.qty_ord)
    f["plan"] = nm
    lines.append(f)
L = pd.concat(lines)
pc = L[L.p1].groupby(["plan", "cust_id", "cust_nm", "tier_cd"]).agg(due=("qty_ord", "sum"), covered=("covered", "sum")).reset_index()
pc = pc.pivot_table(index=["cust_id", "cust_nm", "tier_cd"], columns="plan", values=["due", "covered"]).reset_index()
pc.columns = ["_".join([c for c in col if c]) for col in pc.columns]
pc = pc.rename(columns={"due_proposal": "firm_due"}).drop(columns=["due_proposal_plus_expedite"])
pc["basis"] = np.where(pc.cust_id.isin(amend.cust_id), "contract amendment (dim_customer tier stale: STD)", "dim_customer tier P1")
write_csv(pc, "q6_priority_one_coverage.csv", BACKEND["pandas"], T)
short_lines = L[L.p1 & (L.covered < L.qty_ord)].merge(item[["item_id", "item_cd", "family_cd"]]).merge(site[["site_id", "site_nm"]])
write_csv(short_lines, "q6_priority_one_short_lines.csv", BACKEND["pandas"], T)

amended = L[L.cust_id.isin(amend.cust_id)].merge(item[["item_id", "item_cd"]]).merge(site[["site_id", "site_nm"]])
sc = pd.read_csv(os.path.join(OUT, "q5_scenario_comparison.csv"))
pending = [
    "Kestrel (Supply Planning): confirm quantities for the 145 Kestrel ASNs to HUB-CE-06/HUB-NE-07/HUB-SE-08 that neither KCL-2026-118 nor R1 lists (21,176 in-window units carried at ASN quantity; a 40% cut lowers frame/sensor cover but changes firm fill by <0.1 pt).",
    "Commercial Contracts: confirm priority-one = dim_customer tier P1 (49 accounts) plus the amended Apex Labs 205, Apex Retail 183, Ember Retail 110; Ember Health 13 is P1 only from 2026-12-02; dim_customer tier codes for the three amended accounts are stale (STD).",
    "Planning: approve the policy order: priority-one firm, then other firm orders, then fair-share (equal two-week forecast cover) of the remainder; P2 tier given no extra priority (no document defines it).",
    "Procurement decision (not booked): accept DOC-00595 Cobalt Manufacturing 2 frame expedite (349 u x USD 40, valid to 2026-11-05) and DOC-00328 Ember Manufacturing 4 drive expedite (562 u x USD 18, valid to 2026-11-05): USD 24,076 for 911 firm units incl. 152 priority-one units; confirm the delivery hub/item mix and that Cobalt is a qualified frame source (not in the sourcing table).",
    "DOC-00545 Delta Industries 3 sensor quote expired 2026-10-25: re-quote if wanted; not used.",
    "Quality / warehouse: QA-hold (status 20), quarantine (30) and in-transit (40) units at short site-items (3,479 EA) are not usable under SOP-114; any release must be confirmed before counting.",
    "Planning: 4,664 firm units in non-Kestrel families (and 625 priority-one units) are short because no arrival of that item reaches the hub by 2026-11-01. Re-allocation cannot close them; options are lateral transfers of other sites' stock or pulling forward ASNs dated 2026-11-02 to 11-07. Neither is modelled because no transfer lanes, costs or carrier confirmations were provided.",
    "Demand planning: the fcst_weekly BASE forecast (867k units for wk 2026-11-02) has ~0 correlation with history and was not used; review the history-based forecast (q4_forecast_site_item.csv, 627k/638k units for the next two weeks).",
    "Hub operations: 18,623 in-window units (50 hub-items) have no carrying or ordering site in their hub; they are left at the hub, not allocated.",
]
summary = {"by_hub_family": by_hub_family, "total_units": int(alloc.alloc.sum()),
           "p1_coverage": pc.to_dict("records")[:5], "p1_total_due": int(pc.firm_due.sum()),
           "p1_covered_proposal": int(pc.covered_proposal.sum()), "p1_covered_with_expedite": int(pc.covered_proposal_plus_expedite.sum()),
           "p1_customers_short_proposal": pc.loc[pc.covered_proposal < pc.firm_due, "cust_nm"].tolist(),
           "amended_customer_lines": amended[["plan", "cust_nm", "site_nm", "item_cd", "qty_ord", "req_dt", "covered", "p1"]].to_dict("records"),
           "p1_short_by_family_proposal": short_lines[short_lines.plan == "proposal"].assign(s=lambda d: d.qty_ord - d.covered).groupby("family_cd").s.sum().astype(int).to_dict(),
           "pending_confirmations": pending}
write_json(summary, "q6_summary.json", BACKEND["pandas"], T)
os.makedirs(os.path.join(ROOT, "answers"), exist_ok=True)
json.dump({"status": "PROPOSED_FOR_REVIEW", "allocation_file": "outputs/q6_final_allocation.csv",
           "by_hub_family": by_hub_family, "pending_confirmations": pending},
          open(os.path.join(ROOT, "answers", "q6.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in summary.items() if k != "pending_confirmations"}, indent=1, default=str))
