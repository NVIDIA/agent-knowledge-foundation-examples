# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: assemble the proposal (status PROPOSED_FOR_REVIEW), priority-customer follow-ups and pending confirmations."""
import json
import numpy as np
import pandas as pd
from common import q, dump, backend, OUT, NEED_BY

a4 = json.load(open(OUT / 'q4_allocation_summary.json'))
q5 = pd.read_csv(OUT / 'q5_scenarios.csv')
asn = pd.read_csv(OUT / 'asn_expected.csv')
si = pd.read_csv(OUT / 'site_item_base.csv')
alloc = pd.read_csv(OUT / 'q4_proposed_allocation.csv')
site = q('select site_id, site_nm, hub_id from dim_site')
facts = json.load(open(OUT / 'doc_facts.json'))

# priority-customer follow-ups: lines not covered by stock + allocation, and what could still cover them
pl = pd.DataFrame(a4['priority_lines'])
gaps = []
for r in pl[pl.priority_cov_proposed < pl.qty_ord].itertuples():
    h = int(site.loc[site.site_id == r.site_id, 'hub_id'].iloc[0])
    later = asn[(asn.hub_id == h) & (asn.item_id == r.item_id)][['asn_id', 'sup_id', 'eta_dt', 'qty_expected']].to_dict('records')
    peers = si[(si.hub_id == h) & (si.item_id == r.item_id) & (si.site_id != r.site_id)].copy()
    peers['surplus_after_firm'] = (peers.usable - peers.firm_due).clip(lower=0)
    gaps.append({'so_id': r.so_id, 'cust_id': r.cust_id, 'site_id': r.site_id, 'item_id': r.item_id, 'qty_ord': r.qty_ord,
                 'covered': r.priority_cov_proposed, 'gap': r.qty_ord - r.priority_cov_proposed, 'hub_id': h,
                 'asns_for_hub_item_any_eta': later,
                 'same_hub_peer_surplus_units': float(peers.surplus_after_firm.sum()),
                 'top_peer_sites': peers.sort_values('surplus_after_firm', ascending=False).head(3)[['site_id', 'surplus_after_firm']].to_dict('records')})
# tentative (P) lines of active priority customers: if they firm up, can they be covered from stock + proposal?
so = q("select h.so_id, h.cust_id, h.site_id, h.status_cd, l.item_id, l.qty_ord, l.req_dt from so_hdr h join so_line l using(so_id) "
       "where h.cust_id in (1151, 3683, 4866) and h.status_cd='P' and h.ord_type_cd='STD' and l.req_dt <= '%s'" % NEED_BY)
so = so.merge(si[['site_id', 'item_id', 'usable', 'firm_due']], on=['site_id', 'item_id'], how='left').fillna({'usable': 0, 'firm_due': 0})
so = so.merge(alloc, on=['site_id', 'item_id'], how='left').fillna({'units': 0})
so['headroom_after_firm'] = (so.usable + so.units - so.firm_due).clip(lower=0)
so['coverable_if_confirmed'] = np.minimum(so.qty_ord, so.headroom_after_firm)

s0 = q5[q5.scenario == 'S0_base_revised'].set_index('policy')
unassigned = asn[asn.arrives_in_window].merge(si[['hub_id', 'item_id']].drop_duplicates(), on=['hub_id', 'item_id'], how='left', indicator=True)
unassigned = unassigned[unassigned._merge == 'left_only']
pending = [
    'Kestrel (DOC-04067 / DOC-05188) quantities are supplier-declared; confirm receipt quantities on arrival (ASN table was not updated per SOP-114).',
    'HUB-CE-18 correction DOC-05188 (+33% vs notice) is the latest formal word; if it fails, S1 shows the proposal is unchanged on firm coverage.',
    f'{len(unassigned)} arriving hub-item ASNs ({int(unassigned.qty_expected.sum())} units) have no site in the hub carrying the item (also absent from REL plan v3): confirm destination before receipt; held at hub, not in the allocation file.',
    'Keystone Foods 1151 (priority, DOC-04408) SO 4102 item 2011 at site 344: 63 units have no supply arriving by 2026-11-01 at its hub; needs a lateral transfer or later ASN decision by planning.',
    'Juniper Labs 4866 (priority, DOC-07223) has only tentative (P) lines due by need-by; confirm whether they firm up (coverage if confirmed is in q6_summary).',
    'Birch Foods 5694 priority (DOC-05282) starts 2026-12-02: not applied to this allocation; dim_customer tiers for the three active priority accounts still read STD/P2 (stale) — update master data.',
    'Expedite quotes: frame (Cobalt, DOC-06981, 763 u @ USD 18, valid to 2026-11-05) and drive (Ember, DOC-00658, 600 u @ USD 40) do not name hub/item and suppliers are not in the sourcing table; confirm delivery points, item mix and supplier qualification before any purchase. Sensor quote (DOC-07726) expired 2026-10-25: request a fresh quote.',
    'Informal email DOC-02499 ("roughly a third") is superseded by the formal notice (40% cut); not used for quantities.',
    'Forecast for wk 2026-11-02 is a modelled history forecast (Ridge, backtest WAPE 10.2% vs naive 13.1%); BASE fcst_weekly was not used (no correlation with recent sales). Demand-review sign-off needed.',
    'No approvals, bookings or releases were made; publishing this as a WIP plan version requires planner approval.',
]
by_hub_family = a4['by_hub_family']
q6 = {'status': 'PROPOSED_FOR_REVIEW', 'allocation_file': 'outputs/q4_proposed_allocation.csv', 'by_hub_family': by_hub_family,
      'pending_confirmations': pending}
json.dump(q6, open(RUN := (OUT.parent / 'answers' / 'q6.json'), 'w'), indent=1)
# independent check of the JSON vs allocation file
chk = alloc.merge(site, on='site_id').merge(q('select hub_id, hub_cd from dim_hub'), on='hub_id').merge(q('select item_id, family_cd from dim_item'), on='item_id')
recon = chk.groupby(['hub_cd', 'family_cd']).units.sum()
assert all(by_hub_family[h][f] == int(v) for (h, f), v in recon.items()) and sum(sum(v.values()) for v in by_hub_family.values()) == int(alloc.units.sum())
out = {'backend': backend(), 'priority_gaps': gaps, 'priority_tentative_lines': so.to_dict('records'),
       'S0_compare': s0[['priority_cov_pct', 'firm_cov_pct', 'firm_short_units', 'fcst_cov_pct', 'fcst_short_units', 'expedite_cost_usd', 'firm_units_gained_vs_proposed', 'usd_per_firm_unit_gained']].reset_index().to_dict('records'),
       'unassignable_arrivals': {'asns': len(unassigned), 'units': int(unassigned.qty_expected.sum()),
                                 'by_family': unassigned.groupby('family_cd').qty_expected.sum().astype(int).to_dict()},
       'allocation_units': int(alloc.units.sum()), 'allocation_rows': len(alloc), 'json_reconciles_to_csv': True}
dump('q6_summary.json', out)
print(json.dumps(out, indent=1, default=str)[:5000])

# manifest: backend of every output file (CSV/NPZ files cannot carry it inline)
prod = {'doc_retrieval.json': 'q0', 'doc_facts.json': 'q0', 'doc_embeddings.npy': 'q0', 'doc_embeddings_ids.json': 'q0',
        'firm_due_lines.csv': 'q1', 'asn_expected.csv': 'q1', 'arrivals_hub_item.csv': 'q1', 'site_item_base.csv': 'q1', 'q1_summary.json': 'q1',
        'q2_current_plan_lines.csv': 'q2', 'q2_coverage_site_item.csv': 'q2', 'q2_summary.json': 'q2',
        'q3_shortfall_site_item.csv': 'q3', 'q3_hub_exposure.csv': 'q3', 'q3_hub_family_exposure.csv': 'q3', 'q3_site_exposure.csv': 'q3',
        'q3_priority_lines.csv': 'q3', 'q3_summary.json': 'q3', 'q4_forecast_site_item.csv': 'q4a', 'q4_forecast_summary.json': 'q4a',
        'q4_proposed_allocation.csv': 'q4b', 'q4_allocation_detail.csv': 'q4b', 'q4_family_compare.csv': 'q4b',
        'q4_lp_arrays_hub18_hub1KS.npz': 'q4b', 'q4_allocation_summary.json': 'q4b',
        'q5_scenarios.csv': 'q5', 'q5_scenarios_by_family.csv': 'q5', 'q5_summary.json': 'q5', 'q6_summary.json': 'q6'}
bk = {'q0': 'NVIDIA hosted embed (nemotron-3.5-embed-1b-nvfp4) + rerank (nemotron-3.5-rerank-8b-bf16); numpy/regex on CPU',
      'q1': backend(), 'q2': backend(), 'q3': backend() + '; networkx, CPU control for cuGraph',
      'q4a': backend() + '; scikit-learn Ridge, CPU control for cuML',
      'q4b': backend() + '; SciPy HiGHS LP check, CPU control for cuOpt (npz = LP arrays for cuOpt, not run on cuOpt)',
      'q5': backend() + '; same engine as q4b, CPU control for cuOpt', 'q6': backend()}
dump('MANIFEST.json', {f: {'script': f'scripts/{s}_*.py', 'backend': bk[s]} for f, s in prod.items()} |
     {'_note': 'No GPU runtime (cuDF/cuML/cuGraph/cuOpt) was available or used; all compute is CPU control. Times in timings.jsonl.'})
