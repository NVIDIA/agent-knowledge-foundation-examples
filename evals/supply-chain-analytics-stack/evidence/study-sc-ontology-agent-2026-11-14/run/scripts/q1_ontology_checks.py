# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1 cross-check: ask Auto Ontology (database `warehouse`) the headline Q1 facts and compare with the pandas
results in outputs/q1_summary.json. Receipts (question, SQL, rows, answer) go to outputs/q1_ontology_receipts.json.
Credentials come from the environment and are never written."""
import json
import os
from concurrent.futures import ThreadPoolExecutor

import requests

from common import OUT, save_json

URL = os.environ.get('AUTO_ONTOLOGY_API_URL', '').rstrip('/')
TOKEN = os.environ.get('AUTO_ONTOLOGY_API_TOKEN')

QUESTIONS = {
    'current_plan': 'Which allocation plan is current: the highest version with status REL? Return plan_id and version.',
    'usable_stock': ('Total usable on-hand inventory in eaches from inv_snapshot: only inv_stat_cd 10; rows with '
                     'uom_cd CS must be multiplied by dim_item.case_qty (join on item_cd); EA rows as is. One number.'),
    'firm_due': ('Total ordered units on sales order lines whose header has status_cd R and ord_type_cd STD and whose '
                 'req_dt is on or before 2026-11-02. Return line count and unit sum.'),
    'kestrel_asn': ('Sum of asn.qty_ship and count of ASNs for supplier Kestrel Components Ltd with eta_dt on or before '
                    '2026-11-01.'),
    'named_customers': ('For customers Lumen Energy 4430, Cobalt Energy 5442, Cobalt Retail 2005 and Iris Health 5652: '
                        'customer tier_cd and the sum of qty_ord on lines of headers with status R, type STD and '
                        'req_dt on or before 2026-11-02.'),
}


def ask(item):
    key, q = item
    rec = {'key': key, 'question': q}
    try:
        s = requests.Session()
        s.headers['x-api-key'] = TOKEN
        r = s.post(f'{URL}/api/chat/completions', json={'question': q}, stream=True, timeout=900)
        rec['http_status'] = r.status_code
        for raw in r.iter_lines(decode_unicode=True):
            if not raw or not raw.startswith('data: '):
                continue
            body = raw[6:]
            if body == '[DONE]':
                break
            ev = json.loads(body)
            if ev.get('type') == 'sql':
                rec.setdefault('sql_attempts', []).append(ev.get('sql'))
            elif ev.get('type') == 'result':
                ans = ev['answer']
                rec.update(answer=ans.get('response'), sql=ans.get('sql_code'),
                           rows=ans.get('sql_response_from_db'))
            elif ev.get('type') == 'error':
                rec['error'] = ev
    except Exception as e:  # report, never invent
        rec['error'] = repr(e)
    return rec


if not URL or not TOKEN:
    save_json('q1_ontology_receipts.json', {'backend': 'Auto Ontology', 'blocker': 'AUTO_ONTOLOGY_API_URL/TOKEN not set'})
    raise SystemExit('Auto Ontology not configured')

status = requests.get(f'{URL}/api/semantic-compilation/status', headers={'x-api-key': TOKEN}, timeout=60).json()
with ThreadPoolExecutor(5) as ex:
    receipts = list(ex.map(ask, QUESTIONS.items()))

local = json.load(open(OUT / 'q1_summary.json'))
expected = {'current_plan': 'plan_id 2, version 3', 'usable_stock': local['usable_stock_ea_total'],
            'firm_due': f"{local['firm_due']['lines']} lines, {local['firm_due']['units']} units",
            'kestrel_asn': 'see q1_supply_asn.csv (kestrel & arrives_by_cutoff, qty_ship)',
            'named_customers': local['amended_customers_firm_due']}
for r in receipts:
    r['pandas_value'] = expected[r['key']]
save_json('q1_ontology_receipts.json', {'backend': 'Auto Ontology REST gateway (/api/chat/completions), database warehouse',
                                         'readiness': status, 'receipts': receipts})
for r in receipts:
    print(r['key'], '|', r.get('rows'), '|', r.get('error'), '\n  SQL:', (r.get('sql') or '').replace('\n', ' '))
