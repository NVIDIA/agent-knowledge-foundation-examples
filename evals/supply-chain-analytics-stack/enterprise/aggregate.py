#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Aggregate uplift runs: one unit per (seed, question), scored by majority over its decided repeats.

python3.12 aggregate.py RESULTS_DIR...   -> per study/arm/model: units correct, bootstrap 95% CI over units,
paired difference vs the study's baseline arm, and health (provider failures) reported apart from accuracy.
"""
import json, random, sys
from collections import defaultdict
from pathlib import Path

BASELINE = {'ontology': 'schema_profile', 'retrieval': 'none'}
units = defaultdict(lambda: defaultdict(list))  # (study, model) -> arm -> {(seed, q): [correct...]}
health = defaultdict(int); reps = defaultdict(int)
for d in map(Path, sys.argv[1:]):
    for f in sorted(d.glob('*-uplift-*.json')):
        r = json.loads(f.read_text())
        study, model = r.get('study') or f.name.split('-')[0], r['model'].rsplit('/', 1)[-1]
        for row in r['rows']:
            key = (study, model, row['arm']); reps[key] += 1
            if row.get('health'):
                health[key] += 1
                continue
            units[(study, model)].setdefault(row['arm'], defaultdict(list))[(r.get('seed_dir', str(d)), row['q'])].append(row['correct'])
rng = random.Random(0)
boot = lambda vals: sorted(sum(rng.choice(vals) for _ in vals) / len(vals) for _ in range(2000)) if vals else None
out = {}
for (study, model), arms in sorted(units.items()):
    maj = {arm: {u: sum(v) * 2 > len(v) for u, v in us.items()} for arm, us in arms.items()}
    base = maj.get(BASELINE[study], {})
    for arm, m in sorted(maj.items()):
        vals = [float(x) for x in m.values()]; b = boot(vals)
        row = {'units_correct': f'{int(sum(vals))}/{len(vals)}', 'rate': round(sum(vals) / len(vals), 2),
               'ci95': [round(b[50], 2), round(b[1949], 2)], 'health_failures': f'{health[(study, model, arm)]}/{reps[(study, model, arm)]} runs'}
        common = sorted(set(m) & set(base))
        if arm != BASELINE[study] and common:
            diffs = [float(m[u]) - float(base[u]) for u in common]; db = boot(diffs)
            row['vs_baseline'] = {'diff': round(sum(diffs) / len(diffs), 2), 'ci95': [round(db[50], 2), round(db[1949], 2)], 'paired_units': len(common)}
        out[f'{study} | {model} | {arm}'] = row
print(json.dumps(out, indent=1))
