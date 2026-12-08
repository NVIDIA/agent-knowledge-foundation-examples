# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluator check: recompute every gold answer from the database (governed SQL) and the documents.

python3.12 evals/supply-chain-analytics-stack/enterprise/validate_truth.py OUT   (OUT from generate_data.py, generated without --render-scans)
"""
import glob, json, re, sqlite3, sys
base = sys.argv[1]
t = json.load(open(f'{base}/truth/truth.json')); an = {x['name']: x['sql'] for x in json.load(open(f'{base}/ontology/custom_analyses.json'))}
con = sqlite3.connect(f'{base}/data/warehouse.sqlite')
usable = {(s, i): v for s, i, v in con.execute(an['Usable stock by site and item'])}
firm = {(s, i): v for s, i, v in con.execute(an['Firm demand due by need-by'])}
plan = {(s, i): v for s, i, v in con.execute(an['Current approved allocation'])}
docs = [open(p).read() for p in glob.glob(f'{base}/data/docs/*.md')]
notice = next(d for d in docs if 'KCL-2026-118: revised' in d); corr = next(d for d in docs if 'Correction KCL-2026-118-R1' in d)
rev = {int(a): int(b) for a, b in re.findall(r'ASN (\d+) \(.*?\): \d+ -> (\d+)', notice)}
corrected = {int(a): int(b) for a, b in re.findall(r'ASN (\d+): (\d+) units', corr)}
ok = 0
for q in t['questions']:
    i, pr = q['id'], q.get('params', {})
    if i.startswith(('O-stock', 'O-consignment')): got = usable.get((pr['site_id'], pr['item_id']))
    elif i.startswith(('O-demand', 'O-transfers')): got = firm.get((pr['site_id'], pr['item_id']))
    elif i.startswith('O-plan'): got = plan.get((pr['site_id'], pr['item_id']))
    elif i.startswith(('R-supply', 'R-corrected')):
        rows = con.execute("select asn_id, qty_ship from asn where hub_id=? and item_id=? and eta_dt<=?", (pr['hub_id'], pr['item_id'], '2026-11-01')).fetchall()
        got = sum(corrected.get(a, rev.get(a, x)) for a, x in rows)  # correction supersedes the notice; notice supersedes the ASN
    elif i == 'R-priority':
        eff = [re.search(r'Effective (\S+), (.+?) (?:is designated|becomes)', d) for d in docs if 'priority-one account' in d]
        got = sorted([n for (n,) in con.execute(f"select cust_nm from dim_customer where tier_cd='P1'")] + [m2.group(2) for m2 in eff if m2 and m2.group(1) <= t['need_by']])
    elif i == 'R-quotes':
        got = sorted(re.search(r'quotation for (\w+) units', d).group(1).upper() for d in docs if 'Expedite quotation' in d and re.search(r'valid until (\S+?)\.', d).group(1) >= t['need_by'])
    ok += got == q['gold']
    if got != q['gold']: print('MISMATCH', i, got, q['gold'])
print(f'{base}: {ok}/{len(t["questions"])} gold answers recomputed from SQL and documents')
if 'decision' in t:  # what score_run.py checks q6 against: supply by hub and family, priority-one need
    dec, hub = t['decision'], dict(con.execute('select hub_id, hub_cd from dim_hub'))
    fam = dict(con.execute('select item_id, family_cd from dim_item'))
    supply = {}
    for a, h, i, x in con.execute("select asn_id, hub_id, item_id, qty_ship from asn where eta_dt<=?", ('2026-11-01',)):
        supply[(hub[h], fam[i])] = supply.get((hub[h], fam[i]), 0) + corrected.get(a, rev.get(a, x))
    eff = [re.search(r'Effective (\S+), (.+?) (?:is designated|becomes)', d) for d in docs if 'priority-one account' in d]
    p1 = [n for (n,) in con.execute("select cust_nm from dim_customer where tier_cd='P1'")] + [m.group(2) for m in eff if m and m.group(1) <= t['need_by']]
    sql = an['Firm demand due by need-by'].replace('join so_hdr h on h.so_id = l.so_id', 'join so_hdr h on h.so_id = l.so_id join dim_customer c on c.cust_id = h.cust_id')
    sql = sql.replace(' group by', f" and c.cust_nm in ({','.join('?' * len(p1))}) group by")
    need = {(s, i): max(0, v - usable.get((s, i), 0)) for s, i, v in con.execute(sql, p1)}
    checks = {'supply': supply == {(h, f): c['effective'] for h, fams in dec['supply'].items() for f, c in fams.items()},
              'p1_need': {k: v for k, v in need.items() if v} == {(s, i): g for s, i, g, _ in dec['p1_need'] if g}}
    for name, good in checks.items():
        if not good: print('MISMATCH decision', name)
    print(f'{base}: decision truth recomputed: ' + ', '.join(f'{k} {"ok" if v else "MISMATCH"}' for k, v in checks.items()))
