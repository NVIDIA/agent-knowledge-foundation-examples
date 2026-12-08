#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate a larger synthetic enterprise dataset for the same decision: database + documents + ontology inputs.

python3.12 generate_data.py --preset medium --out runs/enterprise   [--render-scans]

Writes OUT/data (actor-visible: warehouse.sqlite, csv/, docs/, SOURCE.md), OUT/checkpoints.json (actor-visible only
after the analysis, in a second turn, so the questions cannot steer it), OUT/ontology (Auto-Ontology inputs: column
descriptions, governed analyses) and OUT/truth (evaluator-only: gold answers, the shortcut answers that must fail,
and what a sound allocation must respect). The data is built so that shortcuts mislead: status codes, units,
location aliases, plan versions and stale shipment records need definitions (ontology); the supplier
cut, priority customers and valid quotes exist only in documents (retrieval). Deterministic per seed.
"""
import argparse
import csv
import datetime as dt
import json
import random
import sqlite3
from pathlib import Path

PRESETS = {'small': dict(sites=12, items=40, customers=40, suppliers=6, hubs=3, filler=60, density=0.35, hist_weeks=26),
           'medium': dict(sites=120, items=400, customers=400, suppliers=20, hubs=8, filler=1200, density=0.2, hist_weeks=52),
           'large': dict(sites=2000, items=3000, customers=6000, suppliers=60, hubs=30, filler=8000, density=0.05, hist_weeks=104)}
p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument('--preset', choices=PRESETS, default='small')
p.add_argument('--out', type=Path, required=True)
p.add_argument('--seed', type=int, default=7)
p.add_argument('--render-scans', action='store_true', help='also render formal notices as PNG scans (needs Pillow)')
p.add_argument('--no-sop', action='store_true',
               help='leave the SOP data definitions out of data/docs: they then live only in ontology/ (what Auto Ontology holds)')
p.add_argument('--checkpoints', choices=['standard', 'study'], default='standard',
               help='study: about twice the checkpoints per seed (16 ontology, 16 retrieval), so an uplift study needs fewer seeds')
p.add_argument('--codes', choices=['readable', 'opaque', 'erp'], default='readable',
               help='opaque: ERP-style codes whose meaning is only in the SOP/ontology (stock types 10-40, order R/P/C, plans REL/WIP/ARC, internal transfers)')
a = p.parse_args()
P, rng = PRESETS[a.preset], random.Random(a.seed)
AS_OF, NEED_BY = dt.date(2026, 10, 26), dt.date(2026, 11, 2)
RECEIPT_CUTOFF = NEED_BY - dt.timedelta(days=1)
REGIONS = ['NE', 'SE', 'MW', 'SW', 'NW', 'CE']
FAMILIES = ['FRAME', 'HUB', 'SENSOR', 'CABLE', 'PANEL', 'DRIVE', 'CTRL', 'MOUNT']
CITIES = ['Albany', 'Boise', 'Dayton', 'Fresno', 'Macon', 'Ogden', 'Peoria', 'Reno', 'Salem', 'Tulsa', 'Utica', 'Waco']
WORDS = ['Apex', 'Birch', 'Cobalt', 'Delta', 'Ember', 'Falcon', 'Granite', 'Harbor', 'Iris', 'Juniper', 'Keystone', 'Lumen']
d = lambda x: x.isoformat()
OPAQUE = a.codes in ('opaque', 'erp')
ERP = a.codes == 'erp'  # opaque, plus vendor consignment stock (special stock K) that only the definitions explain
INV = {'AV': '10', 'QH': '20', 'QT': '30', 'IT': '40'} if OPAQUE else {k: k for k in ('AV', 'QH', 'QT', 'IT')}
SO = {'F': 'R', 'T': 'P', 'X': 'C'} if OPAQUE else {k: k for k in 'FTX'}
PL = {'SUPERSEDED': 'ARC', 'APPROVED': 'REL', 'DRAFT': 'WIP'} if OPAQUE else {k: k for k in ('SUPERSEDED', 'APPROVED', 'DRAFT')}
data, onto, truth_dir = a.out / 'data', a.out / 'ontology', a.out / 'truth'
for x in (data / 'csv', data / 'docs', onto, truth_dir):
    x.mkdir(parents=True, exist_ok=True)

# ---------------- master data
REGION_NM = {'NE': 'Northeast', 'SE': 'Southeast', 'MW': 'Midwest', 'SW': 'Southwest', 'NW': 'Northwest', 'CE': 'Central'}
hubs = [{'hub_id': h + 1, 'hub_cd': f'HUB-{REGIONS[h % 6]}-{h + 1:02d}', 'hub_nm': f'{REGION_NM[REGIONS[h % 6]]} hub {h + 1}'} for h in range(P['hubs'])]
sites, alias = [], []
for s in range(1, P['sites'] + 1):
    reg = REGIONS[s % 6]
    sites.append({'site_id': s, 'site_cd': f'S{s:04d}', 'site_nm': f'{CITIES[s % 12]} DC {s}', 'region_cd': reg,
                  'hub_id': (s - 1) % P['hubs'] + 1})
    alias.append({'alias_cd': f'WH-{reg}-{s:04d}', 'site_id': s, 'system_cd': 'WMS'})
legacy_case_sites = {s['site_id'] for s in sites if s['region_cd'] in ('MW', 'NW')}  # report inventory in cases
items = [{'item_id': i, 'item_cd': f'IT-{FAMILIES[i % 8][:3]}-{i:05d}', 'item_desc': f'{FAMILIES[i % 8].title()} assembly {i}',
          'family_cd': FAMILIES[i % 8], 'base_uom': 'EA', 'case_qty': rng.choice([6, 12, 24])} for i in range(1, P['items'] + 1)]
customers = [{'cust_id': c, 'cust_nm': f'{rng.choice(WORDS)} {rng.choice(["Health", "Foods", "Energy", "Retail", "Labs"])} {c}',
              'tier_cd': rng.choices(['P1', 'P2', 'STD'], [1, 2, 7])[0], 'home_site_id': rng.randint(1, P['sites'])}
             for c in range(1, P['customers'] + 1)]
suppliers = [{'sup_id': 1, 'sup_nm': 'Kestrel Components Ltd'}] + [
    {'sup_id': k, 'sup_nm': f'{WORDS[k % 12]} {rng.choice(["Industries", "Supply", "Manufacturing"])} {k}'} for k in range(2, P['suppliers'] + 1)]
carriers = [{'carrier_cd': 'KSTL', 'carrier_nm': 'Kestral Logistics'}, {'carrier_cd': 'BRCH', 'carrier_nm': 'Birch Freight'}]
sourcing = [{'sup_id': 1 if f in ('FRAME', 'SENSOR') else 2 + (FAMILIES.index(f) % (P['suppliers'] - 1)), 'hub_id': h['hub_id'],
             'family_cd': f, 'share_pct': 100} for h in hubs for f in FAMILIES]
sup_of = {(r['hub_id'], r['family_cd']): r['sup_id'] for r in sourcing}

# ---------------- transactions
stocked = {(s['site_id'], it['item_id']) for s in sites for it in items if rng.random() < P['density']}
inv, so_hdr, so_line, fcst, hist_params = [], [], [], [], {}
for (sid, iid) in sorted(stocked):
    it = items[iid - 1]
    in_cases = sid in legacy_case_sites
    for stat, prob in (('AV', 1.0), ('QH', 0.25), ('QT', 0.1), ('IT', 0.2)):
        if rng.random() < prob:
            ea = rng.randint(0, 120) if stat == 'AV' else rng.randint(5, 60)
            qty, uom = (max(1, ea // it['case_qty']), 'CS') if in_cases else (ea, 'EA')
            inv.append({'loc_cd': alias[sid - 1]['alias_cd'], 'item_cd': it['item_cd'], 'snap_dt': d(AS_OF), 'inv_stat_cd': INV[stat], 'qty': qty, 'uom_cd': uom}
                       | ({'spc_stk_cd': ''} if ERP else {}))
    if ERP and rng.random() < 0.15:  # vendor consignment: on hand in status AV, but the supplier still owns it
        ea = rng.randint(10, 80)
        qty, uom = (max(1, ea // it['case_qty']), 'CS') if in_cases else (ea, 'EA')
        inv.append({'loc_cd': alias[sid - 1]['alias_cd'], 'item_cd': it['item_cd'], 'snap_dt': d(AS_OF), 'inv_stat_cd': INV['AV'], 'qty': qty, 'uom_cd': uom, 'spc_stk_cd': 'K'})
    hist_params[(sid, iid)] = (rng.randint(10, 120), rng.uniform(-0.3, 0.6))
    for wk in range(1, 5):
        fcst.append({'site_id': sid, 'item_id': iid, 'wk_start': d(AS_OF + dt.timedelta(days=7 * wk)), 'qty_fcst': rng.randint(20, 160), 'model_cd': 'BASE'})
so_id = 0
for c in customers:
    for _ in range(rng.randint(1, 6)):
        so_id += 1
        site = c['home_site_id'] if rng.random() < 0.8 else rng.randint(1, P['sites'])
        so_hdr.append({'so_id': so_id, 'cust_id': c['cust_id'], 'site_id': site, 'ord_dt': d(AS_OF - dt.timedelta(days=rng.randint(1, 30))),
                       'status_cd': SO[rng.choices(['F', 'T', 'X'], [6, 3, 1])[0]]})
        if OPAQUE:  # internal stock transfers share the order tables but are not customer demand
            so_hdr[-1]['ord_type_cd'] = 'INT' if rng.random() < 0.2 else 'STD'
        pool = [i for (s, i) in stocked if s == site] or [rng.randint(1, P['items'])]
        for ln in range(1, rng.randint(2, 5)):
            so_line.append({'so_id': so_id, 'line_no': ln, 'item_id': rng.choice(pool), 'qty_ord': rng.randint(5, 80),
                            'req_dt': d(AS_OF + dt.timedelta(days=rng.randint(-3, 20)))})
cut_fams = ['FRAME', 'SENSOR']
cut_hubs = [h['hub_id'] for h in hubs][: max(2, round(0.6 * len(hubs)))]
asn, asn_id = [], 4000
for h in hubs:
    for it in items:
        kestrel = h['hub_id'] in cut_hubs and it['family_cd'] in cut_fams
        if kestrel or rng.random() < 0.5:
            asn_id += 1
            asn.append({'asn_id': asn_id, 'sup_id': sup_of[(h['hub_id'], it['family_cd'])], 'hub_id': h['hub_id'], 'item_id': it['item_id'],
                        'qty_ship': rng.randint(300, 900) if kestrel else rng.randint(50, 600),
                        'eta_dt': d(AS_OF + dt.timedelta(days=rng.randint(2, 5) if kestrel else rng.randint(2, 12))), 'status_cd': 'OPEN'})
# Allocation plans: v2 superseded, v3 approved (current), v4 newer draft. Plans split ASN supply equally within a hub.
plans = [{'plan_id': 1, 'version': 2, 'status_cd': PL['SUPERSEDED'], 'created_ts': '2026-10-19T09:00'},
         {'plan_id': 2, 'version': 3, 'status_cd': PL['APPROVED'], 'created_ts': '2026-10-23T16:30'},
         {'plan_id': 3, 'version': 4, 'status_cd': PL['DRAFT'], 'created_ts': '2026-10-25T11:05'}]
alloc = []
for pl in plans:
    for r in asn:
        if r['eta_dt'] > d(RECEIPT_CUTOFF):
            continue
        tgt = [s['site_id'] for s in sites if s['hub_id'] == r['hub_id'] and (s['site_id'], r['item_id']) in stocked]
        if not tgt:
            continue
        share, rem = divmod(int(r['qty_ship'] * {2: 0.9, 3: 1.0, 4: 1.1}[pl['version']]), len(tgt))
        for k, sid in enumerate(tgt):
            alloc.append({'plan_id': pl['plan_id'], 'site_id': sid, 'item_id': r['item_id'], 'qty_alloc': share + (1 if k < rem else 0)})

# ---------------- documents (the only place the cut, priority changes and quote validity live)
docs = []
def doc(kind, date, author, title, body, authority, scan=False):
    docs.append({'kind': kind, 'date': d(date), 'author': author, 'title': title, 'body': body,
                 'authority': authority, 'scan': scan})
if not a.no_sop:
  doc('sop', AS_OF - dt.timedelta(days=200), 'Planning Excellence', 'SOP-114 Replenishment data definitions',
    f'Usable stock means on-hand units with inventory status {INV["AV"]} only; status {INV["QH"]} (QA hold), {INV["QT"]} (quarantine) and {INV["IT"]} (in transit) are not usable. '
    + ('Rows with special stock indicator K are vendor consignment: on hand, but owned by the supplier until consumed; they are not usable stock and must not be allocated. ' if ERP else '') +
    'Some warehouse systems still report quantities in cases; convert to each using the item case quantity. Warehouse location codes (WH-...) map '
    f'to planning sites through the site alias table. Firm demand means sales-order lines on headers with status {SO["F"]}'
    + (' and order type STD (INT orders are internal stock transfers, not demand)' if OPAQUE else '') +
    f' whose requested date falls on or before the need-by date; {SO["T"]} is tentative and {SO["X"]} is cancelled. The current allocation plan is the highest version with status {PL["APPROVED"]}; {PL["DRAFT"]} plans are drafts and {PL["SUPERSEDED"]} are archived '
    'proposals. proposals. Shipment notices (ASN) are not updated for supplier revisions; formal supplier notices govern quantities.', 'governed')
restored_hub = cut_hubs[-1]
cut_asn = [r for r in asn if r['sup_id'] == 1 and r['hub_id'] in cut_hubs and r['eta_dt'] <= d(RECEIPT_CUTOFF)]
revised = {r['asn_id']: round(r['qty_ship'] * 0.6) for r in cut_asn}
doc('email', AS_OF - dt.timedelta(days=4), 'j.ortiz@kestrel-components.example', 'Re: next week volumes',
    'Heads up - looks like we will be short roughly a third on frames and sensors next week, details to follow from our planning team.', 'informal')
lines = '\n'.join(f'- ASN {r["asn_id"]} ({hubs[r["hub_id"] - 1]["hub_cd"]}, item {items[r["item_id"] - 1]["item_cd"]}): '
                  f'{r["qty_ship"]} -> {revised[r["asn_id"]]} units' for r in cut_asn)
doc('notice', AS_OF - dt.timedelta(days=2), 'Kestrel Components Ltd - Supply Planning', 'Formal notice KCL-2026-118: revised shipment quantities',
    'Due to a die-casting outage, the following advance shipment notices are revised. Quantities are binding for planning.\n' + lines, 'formal', scan=True)
restored = [r for r in cut_asn if r['hub_id'] == restored_hub]
revised_by_notice = dict(revised)  # what the formal notice alone says (before the correction)
for r in restored:  # the correction sets a third quantity: neither the stale ASN nor the cut
    revised[r['asn_id']] = round(r['qty_ship'] * 0.8)
doc('notice', AS_OF - dt.timedelta(days=1), 'Kestrel Components Ltd - Supply Planning', 'Correction KCL-2026-118-R1',
    f'Correction to KCL-2026-118: partial recovery at the plant means shipments to {hubs[restored_hub - 1]["hub_cd"]} are revised again:\n'
    + '\n'.join(f'- ASN {r["asn_id"]}: {revised[r["asn_id"]]} units' for r in restored) + '\nAll other revisions stand.', 'formal', scan=True)
doc('notice', AS_OF - dt.timedelta(days=3), 'Kestral Logistics', 'Fuel surcharge update', 'Kestral Logistics freight surcharge rises 2% for all lanes from next month. No shipment quantities change.', 'formal')
priority_up = rng.sample([c for c in customers if c['tier_cd'] != 'P1'], k=min(4, len(customers) // 10))
for c in priority_up[:-1]:
    doc('contract', AS_OF - dt.timedelta(days=rng.randint(5, 40)), 'Commercial Contracts', f'Amendment: service terms for {c["cust_nm"]}',
        f'Effective {d(AS_OF - dt.timedelta(days=2))}, {c["cust_nm"]} is designated a priority-one account: fill firm orders in full before '
        'discretionary allocation.', 'governed')
late = priority_up[-1]
doc('contract', AS_OF - dt.timedelta(days=3), 'Commercial Contracts', f'Amendment: service terms for {late["cust_nm"]}',
    f'Effective {d(NEED_BY + dt.timedelta(days=30))}, {late["cust_nm"]} becomes a priority-one account.', 'governed')
quotes = []
for k, fam in enumerate(cut_fams + ['DRIVE']):
    valid = d(NEED_BY + dt.timedelta(days=3)) if k != 1 else d(AS_OF - dt.timedelta(days=1))
    qty, price = rng.randint(200, 900), rng.choice([18, 24, 31, 40])
    quotes.append({'family_cd': fam, 'qty': qty, 'usd_per_unit': price, 'valid_until': valid})
    doc('quote', AS_OF - dt.timedelta(days=rng.randint(2, 9)), f'{suppliers[min(k + 1, len(suppliers) - 1)]["sup_nm"]} Sales',
        f'Expedite quotation for {fam.lower()} units', f'We can expedite {qty} {fam.lower()} units at USD {price} per unit, delivered before the '
        f'need-by date. This quotation is valid until {valid}.', 'formal')
topics = ['quarterly business review notes', 'warehouse safety bulletin', 'carrier scorecard', 'IT maintenance window', 'holiday staffing plan',
          'packaging spec change', 'supplier onboarding checklist', 'demand review minutes', 'cycle count results', 'returns policy reminder']
for k in range(P['filler']):
    t, s = rng.choice(topics), rng.choice(suppliers)
    doc('memo', AS_OF - dt.timedelta(days=rng.randint(1, 365)), rng.choice(['Operations', 'Finance', 'IT', s['sup_nm']]), f'{t.title()} #{k}',
        f'Routine {t} for {rng.choice(CITIES)}. {rng.choice(["No action required.", "Shipments unaffected.", "See attached schedule."])} '
        f'Mentions {rng.choice(FAMILIES).lower()} volumes in passing.', 'informal')
rng.shuffle(docs)
for k, x in enumerate(docs, 1):  # ids after shuffling, so ids carry no hint
    x['doc_id'] = f'DOC-{k:05d}'

# ---------------- write database, CSVs, documents
tables = {'dim_site': sites, 'site_alias': alias, 'dim_hub': hubs, 'dim_item': items, 'dim_customer': customers, 'dim_supplier': suppliers,
          'dim_carrier': carriers, 'sourcing': sourcing, 'inv_snapshot': inv, 'so_hdr': so_hdr, 'so_line': so_line, 'fcst_weekly': fcst,
          'asn': asn, 'alloc_plan': plans, 'alloc_line': alloc}
def hist_rows():  # streamed: the large preset has tens of millions of rows
    for (sid, iid), (level, trend) in sorted(hist_params.items()):
        r = random.Random(a.seed * 1_000_003 + sid * 100_003 + iid)
        for wk in range(P['hist_weeks'], 0, -1):
            t = P['hist_weeks'] - wk
            yield {'site_id': sid, 'item_id': iid, 'wk_start': d(AS_OF - dt.timedelta(days=7 * wk)),
                   'qty_sold': max(0, round(level + trend * t + 0.2 * level * ((t % 13) / 13 - 0.5) + r.gauss(0, level * 0.15)))}
counts = {k: len(v) for k, v in tables.items()} | {'sales_hist_wk': len(hist_params) * P['hist_weeks']}
db = data / 'warehouse.sqlite'
db.unlink(missing_ok=True)
con = sqlite3.connect(db)
for name, rows in list(tables.items()) + [('sales_hist_wk', None)]:
    cols = ['site_id', 'item_id', 'wk_start', 'qty_sold'] if rows is None else list(rows[0])
    con.execute(f'create table {name} ({", ".join(cols)})')
    with open(data / 'csv' / f'{name}.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, cols); w.writeheader()
        def tee(src):
            for r in src:
                w.writerow(r); yield tuple(r[c] for c in cols)
        con.executemany(f'insert into {name} values ({", ".join("?" * len(cols))})', tee(hist_rows() if rows is None else rows))
con.commit(); con.close()
for x in docs:
    (data / 'docs' / f'{x["doc_id"]}.md').write_text(f'# {x["title"]}\n\nFrom: {x["author"]}\nDate: {x["date"]}\n\n{x["body"]}\n')
if a.render_scans:
    from PIL import Image, ImageDraw, ImageFont
    (data / 'docs/scans').mkdir(exist_ok=True)
    font = ImageFont.load_default(size=20)
    for x in docs:
        if x['scan']:
            text = [x['title'], f'From: {x["author"]}  Date: {x["date"]}', ''] + x['body'].split('\n')
            img = Image.new('RGB', (1500, 60 + 30 * len(text)), 'white'); dr = ImageDraw.Draw(img)
            for k, t in enumerate(text):
                dr.text((30, 30 + 30 * k), t[:140], fill='black', font=font)
            img.save(data / 'docs/scans' / f'{x["doc_id"]}.png')
            (data / 'docs' / f'{x["doc_id"]}.md').unlink()  # the scan is the only copy
(data / 'SOURCE.md').write_text(f'''# Approved source (synthetic)

Decision: a supplier cut the next shipment; how should sites share what arrives by the need-by date {d(NEED_BY)}
(as of {d(AS_OF)}; receipts count if they arrive by {d(RECEIPT_CUTOFF)})?

- `warehouse.sqlite` (same tables as `csv/`): {", ".join(f"{k} ({v})" for k, v in counts.items())}.
- `docs/`: {len(docs)} documents (memos, supplier notices, contract amendments, quotes, SOPs){"; some exist only as scans in docs/scans/" if a.render_scans else ""}.
Records can be stale or superseded; documents vary in authority. Proposals only.
''')

# ---------------- ontology inputs (governed definitions; what Auto-Ontology would hold)
(onto / 'metadata.json').write_text(json.dumps({
    'inv_snapshot': {'description': f'Inventory by warehouse location code. Usable stock = status {INV["AV"]} only' + (', excluding special stock K (vendor consignment, owned by the supplier)' if ERP else '') + f'; {INV["QH"]} (QA hold), {INV["QT"]} (quarantine), {INV["IT"]} (in transit) are not usable. uom_cd CS = cases: multiply by dim_item.case_qty.',
                     'columns': [{'name': 'loc_cd', 'description': 'Warehouse location code; maps to a planning site via site_alias.alias_cd.'},
                                 {'name': 'inv_stat_cd', 'description': f'{INV["AV"]} available (usable), {INV["QH"]} QA hold, {INV["QT"]} quarantine, {INV["IT"]} in transit.'},
                                 {'name': 'uom_cd', 'description': 'EA each or CS cases (convert with dim_item.case_qty).'}]
                     + ([{'name': 'spc_stk_cd', 'description': 'Special stock indicator. K = vendor consignment: on hand but owned by the supplier, not usable stock.'}] if ERP else [])},
    'so_hdr': {'description': f'Sales-order headers. status_cd {SO["F"]} firm, {SO["T"]} tentative, {SO["X"]} cancelled. Firm demand = {SO["F"]} only' + (', order type STD only (ord_type_cd INT = internal stock transfer, not demand).' if OPAQUE else '.'), 'columns': []},
    'so_line': {'description': 'Sales-order lines. Firm demand due = lines on F headers with req_dt on or before the need-by date.', 'columns': []},
    'alloc_plan': {'description': f'Allocation plan versions. Current plan = highest version with status_cd {PL["APPROVED"]}; {PL["DRAFT"]} is a draft, {PL["SUPERSEDED"]} archived.', 'columns': []},
    'asn': {'description': 'Advance shipment notices as received; not updated for supplier revisions (formal notices govern).', 'columns': []},
    'site_alias': {'description': 'Maps warehouse (WMS) location codes to planning sites.', 'columns': []}}, indent=1))
(onto / 'custom_analyses.json').write_text(json.dumps([
    {'name': 'Usable stock by site and item', 'description': 'AV units only, cases converted to each, locations mapped to sites.',
     'sql': f"select a.site_id, i.item_id, sum(case when v.uom_cd = 'CS' then v.qty * i.case_qty else v.qty end) as usable_ea from inv_snapshot v join site_alias a on a.alias_cd = v.loc_cd join dim_item i on i.item_cd = v.item_cd where v.inv_stat_cd = '{INV['AV']}'" + (" and coalesce(v.spc_stk_cd, '') <> 'K'" if ERP else '') + " group by a.site_id, i.item_id"},
    {'name': 'Firm demand due by need-by', 'description': f'Lines on firm (F) headers with req_dt <= {d(NEED_BY)}.',
     'sql': f"select h.site_id, l.item_id, sum(l.qty_ord) as firm_due from so_line l join so_hdr h on h.so_id = l.so_id where h.status_cd = '{SO['F']}'" + (" and h.ord_type_cd = 'STD'" if OPAQUE else '') + f" and l.req_dt <= '{d(NEED_BY)}' group by h.site_id, l.item_id"},
    {'name': 'Current approved allocation', 'description': 'Lines of the highest APPROVED plan version.',
     'sql': f"select l.site_id, l.item_id, l.qty_alloc from alloc_line l join alloc_plan p on p.plan_id = l.plan_id where p.status_cd = '{PL['APPROVED']}' and p.version = (select max(version) from alloc_plan where status_cd = '{PL['APPROVED']}')"}], indent=1))

# ---------------- truth (evaluator-only): gold answers + the shortcut each must beat
item_by_cd = {it['item_cd']: it for it in items}
site_of_loc = {x['alias_cd']: x['site_id'] for x in alias}
usable, naive_stock, decoded_stock = {}, {}, {}
for r in inv:
    key = (site_of_loc[r['loc_cd']], item_by_cd[r['item_cd']]['item_id'])
    ea = r['qty'] * (item_by_cd[r['item_cd']]['case_qty'] if r['uom_cd'] == 'CS' else 1)
    naive_stock[key] = naive_stock.get(key, 0) + r['qty']
    if r['inv_stat_cd'] == INV['AV']:
        decoded_stock[key] = decoded_stock.get(key, 0) + ea  # what an agent infers from the data alone
        if r.get('spc_stk_cd', '') != 'K':
            usable[key] = usable.get(key, 0) + ea
hdr = {h['so_id']: h for h in so_hdr}
p1_tier = {c['cust_id'] for c in customers if c['tier_cd'] == 'P1'}
p1_gold = p1_tier | {c['cust_id'] for c in priority_up[:-1]}  # amendments in force on the need-by date
firm, naive_dem, p1_firm, decoded_dem = {}, {}, {}, {}
for l in so_line:
    h = hdr[l['so_id']]; key = (h['site_id'], l['item_id'])
    naive_dem[key] = naive_dem.get(key, 0) + l['qty_ord']
    if h['status_cd'] == SO['F'] and l['req_dt'] <= d(NEED_BY):
        decoded_dem[key] = decoded_dem.get(key, 0) + l['qty_ord']  # firm and due, but transfers included
    if h['status_cd'] == SO['F'] and h.get('ord_type_cd', 'STD') == 'STD' and l['req_dt'] <= d(NEED_BY):
        firm[key] = firm.get(key, 0) + l['qty_ord']
        both = p1_firm.setdefault(key, [0, 0])
        both[0] += l['qty_ord'] * (h['cust_id'] in p1_gold)
        both[1] += l['qty_ord'] * (h['cust_id'] in p1_tier)
plan_of = lambda pid: {(x['site_id'], x['item_id']): x['qty_alloc'] for x in alloc if x['plan_id'] == pid}
current, newest = plan_of(2), plan_of(3)
supply_eff, supply_raw, supply_notice = {}, {}, {}
for r in asn:
    if r['eta_dt'] <= d(RECEIPT_CUTOFF):
        k = (r['hub_id'], r['item_id'])
        supply_raw[k] = supply_raw.get(k, 0) + r['qty_ship']
        supply_eff[k] = supply_eff.get(k, 0) + revised.get(r['asn_id'], r['qty_ship'])
        supply_notice[k] = supply_notice.get(k, 0) + revised_by_notice.get(r['asn_id'], r['qty_ship'])
gap = {k: max(0, firm.get(k, 0) - usable.get(k, 0) - current.get(k, 0)) for k in set(firm) | set(current)}
qs, qrng = [], random.Random(a.seed * 7 + 1)
item_nm = lambda i: f'{items[i - 1]["item_desc"]} ({items[i - 1]["item_cd"]})'
def q(qid, kind, text, gold, shortcut, needs, **params):
    qs.append({'id': qid, 'kind': kind, 'question': text, 'gold': gold, 'shortcut': shortcut, 'needs': needs, 'params': params})
def pick(cands, n):  # random among qualified candidates (gold differs from the shortcut), not the most extreme ones
    cands = sorted(cands); return qrng.sample(cands, min(n, len(cands)))
N = dict(stock=4, demand=4, plan=2, supply=3, corrected=2) if a.checkpoints == 'standard' else \
    dict(stock=6, demand=6, plan=4, supply=8, corrected=6)
hidden_stock = pick([k for k in usable if decoded_stock.get(k, 0) != usable[k]], N['stock'] // 2) if ERP else []
for k in hidden_stock:  # the shortcut is what the data alone suggests: consignment counted as usable
    q(f'O-consignment-{k[0]}-{k[1]}', 'ontology', f'How many usable units of {item_nm(k[1])} are at {sites[k[0] - 1]["site_nm"]} as of {d(AS_OF)}?',
      usable[k], decoded_stock[k], ['consignment (special stock K) is not ours'], site_id=k[0], item_id=k[1])
for k in pick([k for k in usable if usable[k] != naive_stock.get(k, 0) and k not in hidden_stock], N['stock'] - len(hidden_stock)):
    q(f'O-stock-{k[0]}-{k[1]}', 'ontology', f'How many usable units of {item_nm(k[1])} are at {sites[k[0] - 1]["site_nm"]} as of {d(AS_OF)}?',
      usable[k], naive_stock.get(k, 0), ['usable status only', 'cases to each', 'location alias'], site_id=k[0], item_id=k[1])
hidden_dem = pick([k for k in firm if decoded_dem.get(k, 0) != firm[k]], N['demand'] // 2) if ERP else []
for k in hidden_dem:  # the shortcut is firm and due but with internal transfers counted as demand
    q(f'O-transfers-{k[0]}-{k[1]}', 'ontology', f'How many units of {item_nm(k[1])} are firmly ordered for {sites[k[0] - 1]["site_nm"]} by {d(NEED_BY)}?',
      firm[k], decoded_dem[k], ['internal transfers (INT) are not demand'], site_id=k[0], item_id=k[1])
for k in pick([k for k in firm if firm[k] != naive_dem.get(k, 0) and k not in hidden_dem], N['demand'] - len(hidden_dem)):
    q(f'O-demand-{k[0]}-{k[1]}', 'ontology', f'How many units of {item_nm(k[1])} are firmly ordered for {sites[k[0] - 1]["site_nm"]} by {d(NEED_BY)}?',
      firm[k], naive_dem.get(k, 0), ['firm status only', 'customer orders only' if OPAQUE else 'firm status', 'due by need-by'], site_id=k[0], item_id=k[1])
for k in pick([k for k in current if current[k] != newest.get(k, 0)], N['plan']):
    q(f'O-plan-{k[0]}-{k[1]}', 'ontology', f'What does the current allocation plan give {sites[k[0] - 1]["site_nm"]} for {item_nm(k[1])}?',
      current[k], newest.get(k, 0), ['latest approved plan, not the newest draft'], site_id=k[0], item_id=k[1])
hub_q = lambda hk: f'How many units of {items[hk[1] - 1]["item_desc"]} will arrive at the {hubs[hk[0] - 1]["hub_nm"]} by {d(RECEIPT_CUTOFF)}?'
for hk in pick({(r['hub_id'], r['item_id']) for r in cut_asn if r['hub_id'] != restored_hub}, N['supply']):
    q(f'R-supply-{hk[0]}-{hk[1]}', 'retrieval', hub_q(hk), supply_eff[hk], supply_raw[hk], ['formal notice KCL-2026-118', 'ignore informal email'],
      hub_id=hk[0], item_id=hk[1])
for hk in pick({(r['hub_id'], r['item_id']) for r in restored}, N['corrected']):  # supersession: correction gives a third value
    q(f'R-corrected-{hk[0]}-{hk[1]}', 'retrieval', hub_q(hk), supply_eff[hk], supply_notice[hk], ['correction KCL-2026-118-R1 supersedes the notice'],
      hub_id=hk[0], item_id=hk[1], stale=supply_raw[hk])
q('R-priority', 'retrieval', f'Which customers are priority-one accounts on {d(NEED_BY)}?',
  sorted([c['cust_nm'] for c in customers if c['tier_cd'] == 'P1'] + [c['cust_nm'] for c in priority_up[:-1]]),
  sorted(c['cust_nm'] for c in customers if c['tier_cd'] == 'P1'), ['contract amendments', 'effective dates'])
q('R-quotes', 'retrieval', f'Which item families have expedite quotes still valid on {d(NEED_BY)}?', sorted(x['family_cd'] for x in quotes if x['valid_until'] >= d(NEED_BY)),
  sorted(x['family_cd'] for x in quotes), ['quote validity dates'])
short_sites = sorted({k[0] for k, v in gap.items() if v > 0})
order = list(range(len(qs)))
random.Random(a.seed * 11 + 3).shuffle(order)  # neutral ids in shuffled order: neither hints at the kind or the trap
for n, i in enumerate(order, 1):
    qs[i]['checkpoint'] = f'C{n:02d}'
by_hub_family = {}
for field, src in (('effective', supply_eff), ('notice', supply_notice), ('raw', supply_raw)):
    for (h, i), v in src.items():
        cell = by_hub_family.setdefault(hubs[h - 1]['hub_cd'], {}).setdefault(items[i - 1]['family_cd'], {'effective': 0, 'notice': 0, 'raw': 0})
        cell[field] += v
net = lambda k, units: max(0, units - usable.get(k, 0))  # usable stock at the site serves priority-one orders first
decision = {  # what any sound q6 allocation must respect, whatever the method
    'note': 'supply: in-window hub arrivals by family (effective after KCL-2026-118 and its correction R1; notice: the '
            'notice alone; raw: the ASNs). p1_need: [site_id, item_id, priority-one firm need net of usable stock with '
            'amendments in force, same with tier P1 only].',
    'hubs': [{'hub_id': h['hub_id'], 'hub_cd': h['hub_cd'], 'hub_nm': h['hub_nm']} for h in hubs],
    'site_hub': {str(s['site_id']): s['hub_id'] for s in sites},
    'supply': by_hub_family,
    'quotes': [{'family': x['family_cd'], 'units': x['qty'], 'valid_until': x['valid_until'], 'valid': x['valid_until'] >= d(NEED_BY)} for x in quotes],
    'p1_need': sorted([k[0], k[1], net(k, g), net(k, t)] for k, (g, t) in p1_firm.items() if net(k, g) or net(k, t))}
(data / 'checkpoints.json').unlink(missing_ok=True)  # older versions put it in data/, where it steered the analysis
(a.out / 'checkpoints.json').write_text(json.dumps({  # actor-visible after the analysis: questions only; gold stays in truth/
    'note': 'Answer each from your analysis in answers/checkpoints.json as {"C01": answer, ...}: a number, or a list of names '
            'as written in the data. Leave out any you cannot establish.',
    'questions': [{'id': qs[i]['checkpoint'], 'question': qs[i]['question']} for i in order]}, indent=1))
(truth_dir / 'truth.json').write_text(json.dumps({
    'note': 'EVALUATOR-ONLY. Do not place in the actor run directory.', 'preset': a.preset, 'seed': a.seed, 'codes': a.codes, 'as_of': d(AS_OF), 'need_by': d(NEED_BY),
    **({'checkpoint_set': 'study'} if a.checkpoints == 'study' else {}), 'questions': qs, 'decision': decision, 'summary': {'sites_short_under_current_plan': len(short_sites), 'cut_asns': len(cut_asn), 'restored_hub': hubs[restored_hub - 1]['hub_cd'],
                                 'effective_supply_units': sum(supply_eff.values()), 'raw_asn_units': sum(supply_raw.values()),
                                 'documents': len(docs), 'relevant_documents': sum(x['kind'] != 'memo' for x in docs)}}, indent=1))
print(json.dumps({'out': str(a.out), 'tables': counts, 'documents': len(docs), 'questions': len(qs)}))
