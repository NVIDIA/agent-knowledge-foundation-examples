# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: package the proposal for review (no approvals, bookings or releases)."""
import json
import pandas as pd
from common import *

alloc = pd.read_csv(OUT / 'q4_proposed_allocation_base.csv')
assert list(alloc.columns) == ['site_id', 'item_id', 'units'] and not alloc.duplicated(['site_id', 'item_id']).any()
assert (alloc.units > 0).all()
sites = q('select site_id, hub_id from dim_site'); hubs = q('select hub_id, hub_cd from dim_hub'); items = q('select item_id, family_cd from dim_item')
a = alloc.merge(sites, on='site_id').merge(hubs, on='hub_id').merge(items, on='item_id')
# independent check: per hub-item allocation <= expected arrivals (base)
asn = arrivals('base')
arr = asn[asn.in_window].groupby(['hub_id', 'item_id']).qty_expected.sum()
chk = a.groupby(['hub_id', 'item_id']).units.sum().to_frame().join(arr)
assert (chk.units <= chk.qty_expected).all() and chk.qty_expected.notna().all()
by = {h: {f: int(v) for f, v in g.groupby('family_cd').units.sum().items()} for h, g in a.groupby('hub_cd')}
s4 = json.load(open(OUT / 'q4_allocation_summary.json'))
s5 = json.load(open(OUT / 'q5_summary.json'))
s1 = json.load(open(OUT / 'q1_summary.json'))
pending = [
    'Kestrel: confirm quantities for the 2,031 in-window Kestrel ASNs at hubs 19-30 that KCL-2026-118 (DOC-05691) does not name; treated as arriving at ASN quantity.',
    'Kestrel: confirm KCL-2026-118-R1 (DOC-01483) partial recovery for HUB-CE-18 (80% of original); "worse" case shows impact if it fails.',
    'Expedite (optional, needs purchasing approval): DOC-02556 FRAME 344 u @ USD 18 (Cobalt Supply 2) and DOC-05578 DRIVE 749 u @ USD 31 (Ember Supply 4), USD 29,411 total, closes 1,093 firm-order units; confirm item mix and hub delivery. Not included in the allocation file.',
    'Expedite: DOC-00109 SENSOR quote (Delta Industries 3) expired 2026-10-25; re-quote needed before it can be used.',
    'Priority: Keystone Labs 3910, Apex Retail 3254 and Cobalt Retail 2672 are priority-one from 2026-10-24 (DOC-07345/03383/03824). Only Keystone has a firm due line (SO 13634, item 1404, 69 u, site 1719), and it is fully covered. dim_customer.tier_cd does not match these contracts (STD/STD/P2); the master data needs updating.',
    'Priority: Harbor Retail 3322 becomes priority-one only on 2026-12-02 (DOC-06057), so it is not prioritized for this need-by date; Commercial to confirm.',
    'Forecast: advisory fcst_weekly (BASE) is uncorrelated with sales history (r = -0.0006) and is not used; demand planning to review. Proposal uses the backtested Ridge forecast (WAPE 10.3% vs 11.4% MA4).',
    'Surplus: 2,839,579 arriving units exceed every site need through 2026-11-09 and are spread pro rata to the 2-week forecast; planner may prefer to hold them at the hub. 380,795 units have no carrying site and stay as hub reserve.',
    'Firm-order gaps not solvable by allocation: about 76.9k firm units (1.3k sites) are for items with no inbound to the site hub by 2026-11-01; these need lateral transfers or other sourcing, which is outside this proposal.',
    'GPU runtime ($GPU_PYTHON) not available in this run; all results are CPU controls (pandas/scikit-learn/networkx/SciPy-HiGHS). LP arrays saved as outputs/lp_*.npz for a cuOpt re-run.',
]
out = {'status': 'PROPOSED_FOR_REVIEW', 'allocation_file': 'outputs/q4_proposed_allocation_base.csv',
       'by_hub_family': by, 'pending_confirmations': pending}
json.dump(out, open(RUN / 'answers' / 'q6.json', 'w'), indent=1)
# hub-family comparison vs current rule (base), frame/sensor
cur = pd.read_csv(OUT / 'q2_current_rule_executed_base.csv').merge(sites, on='site_id').merge(hubs, on='hub_id').merge(items, on='item_id')
cmp = a.groupby(['hub_cd', 'family_cd']).units.sum().rename('proposed').to_frame().join(cur.groupby(['hub_cd', 'family_cd']).units.sum().rename('current_rule'))
cmp.reset_index().to_csv(OUT / 'q6_hub_family_proposed_vs_current.csv', index=False)
json.dump({'backend': backend(), 'rows': len(alloc), 'units': int(alloc.units.sum()), 'sites': int(alloc.site_id.nunique()),
           'items': int(alloc.item_id.nunique()), 'checks': 'unique keys, positive units, per hub-item <= expected arrivals: pass'},
          open(OUT / 'q6_package_check.json', 'w'), indent=1)
print(len(alloc), alloc.units.sum(), alloc.site_id.nunique())
print(cmp.reset_index().query("family_cd in ['FRAME','SENSOR']").head(12).to_string())
