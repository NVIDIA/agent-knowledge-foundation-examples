# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: package the proposal for review: answers/q6.json + outputs/q6_priority_exceptions.csv.

Also checks (read-only) whether priority firm shortfalls that arrivals cannot reach could be covered by
usable stock surplus at sibling sites of the same hub (a transfer option for humans to review; not executed).
"""
import numpy as np
from common import *

site, cust, item, hub = table('dim_site'), table('dim_customer'), table('dim_item'), table('dim_hub')
alloc = pd.read_csv(OUT / 'q4_allocation.csv')
det = pd.read_csv(OUT / 'q4_allocation_detail.csv')
s4 = json.load(open(OUT / 'q4_allocation_summary.json'))
stock = pd.read_csv(OUT / 'q1_usable_stock.csv')
fl = pd.read_csv(OUT / 'q1_firm_lines.csv')
pc = pd.read_csv(OUT / 'q1_priority_customers.csv')
quotes = pd.read_csv(OUT / 'q1_quotes.csv')
prio_ids = set(cust.loc[cust.tier_cd == 'P1', 'cust_id']) | set(pc.loc[pc.in_force_by_need_by, 'cust_id'].astype(int))

# reconcile allocation file against supply and summary
sup = pd.read_csv(OUT / 'q1_supply.csv')
S = int(sup[sup.arrives_by_cutoff].revised_qty.sum())
a = alloc.merge(site[['site_id', 'hub_id']], on='site_id').merge(item[['item_id', 'family_cd']], on='item_id').merge(hub[['hub_id', 'hub_cd']], on='hub_id')
bhf = a.groupby(['hub_cd', 'family_cd']).units.sum()
by_hub_family = {h: {f: int(v) for f, v in g.droplevel(0).items()} for h, g in bhf.groupby(level=0)}
assert int(alloc.units.sum()) == S == sum(sum(v.values()) for v in by_hub_family.values())
assert not alloc.duplicated(['site_id', 'item_id']).any()

# priority firm shortfall after stock + proposed allocation
f = fl[fl.cust_id.isin(prio_ids)].groupby(['site_id', 'item_id']).qty_ord.sum().rename('prio').reset_index()
allf = fl.groupby(['site_id', 'item_id']).qty_ord.sum().rename('firm').reset_index()
x = f.merge(allf, on=['site_id', 'item_id']).merge(stock[['site_id', 'item_id', 'usable_ea']], on=['site_id', 'item_id'], how='left') \
    .merge(alloc, on=['site_id', 'item_id'], how='left').fillna(0).merge(site[['site_id', 'hub_id']], on='site_id')
x['prio_short'] = (x.prio - (x.usable_ea + x.units)).clip(lower=0)
x = x[x.prio_short > 0]
# sibling surplus: usable - firm at other sites of the same hub, same item
st = stock.merge(allf, on=['site_id', 'item_id'], how='left').fillna(0).merge(site[['site_id', 'hub_id']], on='site_id')
st['surplus'] = (st.usable_ea - st.firm).clip(lower=0)
hs = st.groupby(['hub_id', 'item_id']).surplus.sum().rename('hub_surplus').reset_index()
x = x.merge(hs, on=['hub_id', 'item_id'], how='left').fillna({'hub_surplus': 0})
x['sibling_surplus'] = x.hub_surplus  # own site has no surplus (it is short)
x['transfer_could_cover'] = x.sibling_surplus >= x.prio_short
later = sup[~sup.arrives_by_cutoff].groupby(['hub_id', 'item_id']).agg(next_eta=('eta_dt', 'min'), later_units=('revised_qty', 'sum')).reset_index()
x = x.merge(later, on=['hub_id', 'item_id'], how='left')
named = fl[fl.cust_id.isin(pc.loc[pc.in_force_by_need_by, 'cust_id'])][['site_id', 'item_id', 'cust_id']]
x = x.merge(named.drop_duplicates(['site_id', 'item_id']).rename(columns={'cust_id': 'contract_amendment_cust'}), on=['site_id', 'item_id'], how='left')
x.to_csv(OUT / 'q6_priority_exceptions.csv', index=False)

nm = x[x.contract_amendment_cust.notna()]
pending = [
    'Human approval of the allocation in outputs/q4_allocation.csv (status PROPOSED_FOR_REVIEW; nothing released, booked or approved).',
    'Kestrel Components: confirm KCL-2026-118 / R1 quantities at receipt; confirm whether the 2,116 Kestrel ASNs at hubs HUB-NE-19..HUB-CE-30 (not named in the notice, ASN quantities used) are really unaffected (informal email DOC-05746 says ~1/3 short on frames and sensors).',
    'Planning: confirm the REL plan v3 (plan_id 2) is superseded for these receipts and that WIP v4 (plan_id 3) is not about to be released.',
    'Master data: dim_customer tier_cd is stale for Harbor Retail 137, Ember Retail 2445 (P2) and Ember Labs 1640 (STD), which are priority-one under contract amendments effective 2026-10-24; Harbor Health 1313 becomes priority-one only on 2026-12-02 (not applied).',
    f'Priority firm lines that arrivals cannot reach ({len(x)} site-items, {int(x.prio_short.sum())} units, incl. Harbor Retail 137 item 888 at site 534 and Ember Retail 2445 item 904 at site 1225): decide on sibling-site transfers ({int(x.transfer_could_cover.sum())} could be covered by same-hub usable surplus) or customer communication; not executed.',
    'Expedite (optional, not booked): Cobalt Supply 2 frame quote DOC-07509 (445 units, USD 24, valid to 2026-11-05) and Ember Manufacturing 4 drive quote DOC-05942 (365 units, USD 24, valid to 2026-11-05) need item/hub/site designation, supplier qualification (neither supplier is in the sourcing table) and budget approval; Delta sensor quote DOC-01889 expired 2026-10-25 and needs re-quote.',
    'Forecast owner: accept/reject the ridge forecast for week 2026-11-02 (22.55M units total) used instead of vendor BASE (26.98M, +19.6%, which continues the ramp past the 13-week cycle reset); it drives only the discretionary (non-firm) share.',
]
q6 = {'status': 'PROPOSED_FOR_REVIEW', 'allocation_file': 'outputs/q4_allocation.csv',
      'by_hub_family': by_hub_family, 'pending_confirmations': pending,
      'totals': {'units_allocated': int(alloc.units.sum()), 'rows': len(alloc), 'arriving_units_revised': S},
      'backend': backend()}
(RUN / 'answers').mkdir(exist_ok=True)
json.dump(q6, open(RUN / 'answers' / 'q6.json', 'w'), indent=1)
write_json('q6_summary.json', {'backend': backend(), 'priority_exceptions': len(x), 'priority_short_units': float(x.prio_short.sum()),
                               'transfer_could_cover': int(x.transfer_could_cover.sum()),
                               'transfer_could_cover_units': float(x.loc[x.transfer_could_cover, 'prio_short'].sum()),
                               'with_later_asn': int(x.next_eta.notna().sum()),
                               'named_amendment_exceptions': nm[['site_id', 'item_id', 'contract_amendment_cust', 'prio', 'usable_ea', 'prio_short', 'sibling_surplus', 'next_eta', 'later_units']].to_dict('records')})

# backend manifest for files that cannot carry a backend field themselves (CSV / NPZ)
cpu = f'pandas {pd.__version__}, CPU control for cuDF'
from alloc_lib import SCIPY
man = {f: cpu for f in ['q1_usable_stock.csv', 'q1_firm_demand.csv', 'q1_firm_lines.csv', 'q1_supply.csv', 'q1_quotes.csv',
                        'q1_priority_customers.csv', 'q2_plan_coverage.csv', 'q3_site_item_short.csv', 'q3_site_exposure.csv',
                        'q3_hub_family.csv', 'q6_priority_exceptions.csv']}
man['doc_register.csv'] = man['doc_embeddings.npz'] = 'hosted NVIDIA embed/rerank (models.json) + numpy CPU cosine'
man['q4_forecast.csv'] = json.load(open(OUT / 'q4_forecast_backtest.json'))['backend']
man['q4_allocation.csv'] = man['q4_allocation_detail.csv'] = man['q5_scenarios.csv'] = SCIPY + '; ' + cpu
man['lp/lp_hub_XX.npz'] = 'arrays written by SciPy HiGHS run (CPU control for cuOpt); cuOpt not run'
write_json('backend_manifest.json', {'backend': cpu, 'files': man})
print(json.dumps(json.load(open(OUT / 'q6_summary.json')), indent=1, default=str))
