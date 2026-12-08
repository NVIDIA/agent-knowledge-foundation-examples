#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional: write a larger scenario with the same schema as scenario.json (e.g. for GPU demos).

python3.12 scale_scenario.py --sites 5000 --periods 104 --hubs 40 > runs/big/scenario.json
"""
import argparse
import json
import random
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument('--sites', type=int, default=2000)
p.add_argument('--periods', type=int, default=52, help='completed demand periods per site')
p.add_argument('--hubs', type=int, default=20, help='hubs; about a quarter also source from vendor-b')
p.add_argument('--seed', type=int, default=0)
a = p.parse_args()
rng = random.Random(a.seed)
base = json.loads((Path(__file__).with_name('scenario.json')).read_text())
sites, edges = [], [['vendor-a', f'hub-{h:03d}'] for h in range(a.hubs)]
edges += [['vendor-b', f'hub-{h:03d}'] for h in range(0, a.hubs, 4)]  # alternate supplier for some hubs
for i in range(a.sites):
    sid, level = f'site-{i:05d}', rng.randint(4, 60)
    history = [max(0, round(level * (1 + 0.15 * ((t % 13) / 13 - 0.5)) + rng.gauss(0, level * 0.1) + 0.02 * t)) for t in range(a.periods)]
    sites.append({'id': sid, 'stock': rng.randint(0, level // 2), 'orders_due': max(1, round(history[-1] * rng.uniform(0.9, 1.15))), 'history': history})
    edges.append([f'hub-{i % a.hubs:03d}', sid])
need = sum(max(0, s['orders_due'] - s['stock']) for s in sites)
supply = {'baseline': round(need * 0.7), 'shortfall': round(need * 0.5), 'expedite': round(need * 0.85)}
share, extra = divmod(supply['baseline'], a.sites)
scenario = {**base, 'name': f"{base['name']} (scaled: {a.sites} sites, seed {a.seed})", 'edges': edges, 'sites': sites,
            'history_scope': f'{a.periods} earlier completed periods per site; no held-out future labels.',
            'current_plan': {s['id']: share + (1 if i < extra else 0) for i, s in enumerate(sites)},
            'cases': {'baseline': {'supply': supply['baseline'], 'premium_usd': 0, 'basis': 'N1: reduced shipment'},
                      'shortfall': {'supply': supply['shortfall'], 'premium_usd': 0, 'basis': 'Assume deeper cut; same stock and order book'},
                      'expedite': {'supply': supply['expedite'], 'premium_usd': 10 * (supply['expedite'] - supply['baseline']),
                                   'basis': 'Assume extra items arrive before due date; fee hypothetical, not booked'}},
            'documents': [{'id': 'N1', 'text': f"Supplier shipment cut: {supply['baseline']} items available next week.",
                           'authority': 'Synthetic planning note, not a real supplier confirmation'},
                          {'id': 'N2', 'text': f"Expedite option: {supply['expedite'] - supply['baseline']} extra items before next week's demand. Confirm availability before selection.",
                           'authority': 'Synthetic option, not a quote or booking'}]}
print(json.dumps(scenario))
