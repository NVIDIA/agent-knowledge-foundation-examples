#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Aggregate uplift runs: one unit per question, scored by majority over its decided repeats.

  python3 evals/market-analysis/uplift/aggregate.py RESULT.json [RESULT.json ...] > results.json

Per study and arm: units correct, a bootstrap 95% interval over units, the paired difference against the study's baseline
arm, and health (transport and provider errors) reported apart from accuracy. A run that returns no SQL or no answer is
wrong, not health. A tie between correct and wrong repeats counts as wrong. Only questions in the current question files
count, so a question dropped after review leaves its recorded runs in the evidence but out of the totals. Ontology rows
also count answers equal to the shortcut; retrieval rows add recall@5 of the needed section and the subset of questions the no-documents arm gets wrong (where
retrieval can matter at all). Adapted from the supply-chain eval kit's aggregator.
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

BASELINE = {'ontology': 'schema_profile', 'retrieval': 'none'}
HERE = Path(__file__).resolve().parent
CURRENT = {'ontology': {q['id'] for q in json.loads((HERE / 'ontology_questions.json').read_text())['questions']},
           'retrieval': {q['id'] for q in json.loads((HERE / 'retrieval_questions.json').read_text())['questions']}}
rng = random.Random(0)


def boot(values):
    if not values:
        return None
    draws = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(2000))
    return [round(draws[50], 2), round(draws[1949], 2)]


def main():
    by_study = defaultdict(list)
    for path in sys.argv[1:]:
        result = json.load(open(path))
        by_study[(result['study'], result['model'])] += result['rows']
    out = {}
    for (study, model), rows in sorted(by_study.items()):
        arms = defaultdict(lambda: defaultdict(list))
        health, runs, extra = defaultdict(int), defaultdict(int), defaultdict(lambda: defaultdict(list))
        for r in rows:
            if r['q'] not in CURRENT[study]:  # a question dropped from the set (recorded runs stay in the evidence)
                continue
            runs[r['arm']] += 1
            if r['health']:
                health[r['arm']] += 1
                continue
            arms[r['arm']][r['q']].append(r['correct'])
            if 'shortcut_answer' in r:
                extra[r['arm']]['shortcut'].append(r['shortcut_answer'])
            if r.get('needed_recall@5') is not None:
                extra[r['arm']]['recall'].append(r['needed_recall@5'])
        majority = {arm: {q: sum(v) * 2 > len(v) for q, v in qs.items()} for arm, qs in arms.items()}
        base = majority.get(BASELINE[study], {})
        hard = sorted(q for q, ok in base.items() if not ok)  # questions the baseline arm gets wrong
        section = {}
        for arm, units in sorted(majority.items()):
            vals = [float(v) for v in units.values()]
            row = {'units_correct': f'{int(sum(vals))}/{len(vals)}', 'rate': round(sum(vals) / len(vals), 2), 'ci95': boot(vals),
                   'health_failures': f'{health[arm]}/{runs[arm]} runs'}
            if extra[arm]['shortcut']:
                row['shortcut_answers'] = f"{sum(extra[arm]['shortcut'])}/{len(extra[arm]['shortcut'])} runs"
            if extra[arm]['recall']:
                row['needed_section_in_top5'] = round(sum(extra[arm]['recall']) / len(extra[arm]['recall']), 2)
            common = sorted(set(units) & set(base))
            if arm != BASELINE[study] and common:
                diffs = [float(units[q]) - float(base[q]) for q in common]
                row['vs_baseline'] = {'diff': round(sum(diffs) / len(diffs), 2), 'ci95': boot(diffs), 'paired_units': len(common)}
                if study == 'retrieval':
                    row['on_questions_memory_misses'] = f'{sum(units[q] for q in hard if q in units)}/{len(hard)}'
            section[arm] = row
        out[f'{study} | {model}'] = section
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
