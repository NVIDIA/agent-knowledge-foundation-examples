# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the SQLite source Auto-Ontology ingests: the example's scenario.json plus the memory sequence's orders."""
import json
import sqlite3
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
sc = json.loads((KIT.parents[1] / 'examples/supply-chain-analytics-stack/scenario.json').read_text())
mo = json.loads((KIT / 'memory/inputs/orders.json').read_text())
db = Path(sys.argv[1] if len(sys.argv) > 1 else '/tmp/ontology-mvp/supply_mvp.sqlite')
db.unlink(missing_ok=True)
c = sqlite3.connect(db)
c.executescript('''
create table sites(site_id text primary key, stock_units integer not null, orders_due_units integer not null, current_plan_units integer not null);
create table demand_history(site_id text references sites(site_id), period integer, units integer, primary key(site_id, period));
create table supply_cases(case_name text primary key, supply_units integer, premium_usd integer, basis text);
create table supplier_notes(note_id text primary key, note_text text, authority text);
create table kits(kit_id text primary key);
create table kit_components(kit_id text references kits(kit_id), sku text, units_per_kit integer, primary key(kit_id, sku));
create table purchase_orders(reference text primary key, purpose text, site text, kit_id text references kits(kit_id));
create table order_ready_units(reference text references purchase_orders(reference), sku text, ready_units integer, primary key(reference, sku));
''')
for s in sc['sites']:
    c.execute('insert into sites values(?,?,?,?)', (s['id'], s['stock'], s['orders_due'], sc['current_plan'][s['id']]))
    for i, u in enumerate(s['history'], 1):
        c.execute('insert into demand_history values(?,?,?)', (s['id'], i, u))
for k, v in sc['cases'].items():
    c.execute('insert into supply_cases values(?,?,?,?)', (k, v['supply'], v['premium_usd'], v['basis']))
for d in sc['documents']:
    c.execute('insert into supplier_notes values(?,?,?)', (d['id'], d['text'], d['authority']))
for k, comp in mo['kits'].items():
    c.execute('insert into kits values(?)', (k,))
    for sku, u in comp.items():
        c.execute('insert into kit_components values(?,?,?)', (k, sku, u))
for o in mo['orders']:
    c.execute('insert into purchase_orders values(?,?,?,?)', (o['reference'], o['purpose'], o['site'], o['kit']))
    for sku, u in o['ready_units'].items():
        c.execute('insert into order_ready_units values(?,?,?)', (o['reference'], sku, u))
c.commit()
print(db)
