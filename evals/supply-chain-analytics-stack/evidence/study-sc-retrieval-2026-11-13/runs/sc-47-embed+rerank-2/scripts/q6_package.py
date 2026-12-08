# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: package the proposal (answers/q6.json), verify the allocation file, and write a backend manifest for every output."""
import hashlib, json
import pandas as pd
from common import OUT, RUN, backend, dump

a = pd.read_csv(OUT / 'q4_proposed_allocation.csv')
assert list(a.columns) == ['site_id', 'item_id', 'units'] and not a.duplicated(['site_id', 'item_id']).any() and (a.units > 0).all()
s4 = json.loads((OUT / 'q4_allocation_summary.json').read_text())
s5 = json.loads((OUT / 'q5_scenarios_summary.json').read_text())
assert sum(sum(v.values()) for v in s4['by_hub_family'].values()) == int(a.units.sum())
q6 = {'status': 'PROPOSED_FOR_REVIEW', 'allocation_file': 'outputs/q4_proposed_allocation.csv',
      'by_hub_family': {h: {f: u for f, u in v.items() if u > 0} for h, v in s4['by_hub_family'].items()},
      'pending_confirmations': [
          'Supply planning: accept KCL-2026-118 (DOC-06881) as corrected by KCL-2026-118-R1 (DOC-02853, HUB-CE-18 at ~80%) as the binding receipt quantities; ASN table still shows pre-cut quantities',
          'Kestrel: confirm that its 2,116 FRAME/SENSOR ASNs arriving by 2026-11-01 that no notice lists (hubs 19-30 plus eta 2026-11-01) ship in full; informal email DOC-05746 suggests ~1/3 short',
          'Procurement (approval required, not given): frame expedite DOC-07509 (Cobalt Supply 2, 445 units @ USD 24, valid to 2026-11-05) and drive expedite DOC-05942 (Ember Manufacturing 4, 365 units @ USD 24); total USD 19,440; confirm delivery hubs and that units arrive by 2026-11-01; sensor quote DOC-01889 expired 2026-10-25 and needs a fresh quote',
          'Customer service: priority-one firm lines for Harbor Retail 137 (SO 478 item 888, 11 units net short at site 534) and Ember Retail 2445 (SO 8534 item 904, 68 units net short at site 1225) have no inbound supply by 2026-11-01; covered only by the frame expedite or a stock transfer',
          'Master data: dim_customer.tier_cd does not reflect the contract amendments (137, 2445 = P2; 1640 = STD); Harbor Health 1313 becomes priority-one only on 2026-12-02 (DOC-02553)',
          'Planning: 345,084 arriving units on 1,010 hub-items have no eligible site (no forecast row) and stay at the hub pending a cross-hub/transfer decision',
          'Planning: 77,663 firm units (2,728 site-items) remain short because their hub has no receipt of that item by 2026-11-01; needs transfers or expedites, which this proposal does not book',
          'Demand planning: forecast for week 2026-11-02 is advisory (history Ridge model, 4.5% of site-items fall back to BASE fcst_weekly); firm orders were not netted from it']}
(RUN / 'answers').mkdir(exist_ok=True)
(RUN / 'answers' / 'q6.json').write_text(json.dumps(q6, indent=2))

producers = {'q1_doc_retrieval.json': 'q1_retrieve_docs.py', 'doc_embeddings.npy': 'q1_retrieve_docs.py'}
for p in sorted(OUT.iterdir()):
    if p.name.startswith('q') and p.name not in producers:
        producers[p.name] = {'q1': 'q1_inputs.py', 'q2': 'q2_current_plan.py', 'q3': 'q3_exposure.py', 'q5': 'q5_scenarios.py'}.get(p.name[:2], '')
        if p.name.startswith('q4'):
            producers[p.name] = 'q4_forecast.py' if 'forecast' in p.name else 'q4_allocate.py'
man = {}
for p in sorted(OUT.iterdir()):
    if p.name in ('timings.jsonl', 'MANIFEST.json'):
        continue
    b = backend()
    if p.name.endswith('.json'):
        b = json.loads(p.read_text()).get('backend', b)
    if p.name.startswith('q4_lp'):
        b = 'numpy/scipy arrays for cuOpt; solved with scipy HiGHS, CPU control for cuOpt'
    if p.name == 'doc_embeddings.npy':
        b = 'NVIDIA hosted nemotron-3.5-embed-1b-nvfp4 (remote); numpy CPU'
    man[p.name] = {'script': 'scripts/' + producers.get(p.name, ''), 'backend': b, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()[:16]}
dump('MANIFEST.json', {'note': 'CSV/NPZ outputs carry their backend here; all tabular work ran on pandas (CPU control for cuDF). No GPU runtime was available.', 'files': man})
print(json.dumps(q6)[:600], len(man))
