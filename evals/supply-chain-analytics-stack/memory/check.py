#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluator-only: score each arm's first written proposals against a truth file.

Usage: check.py [--truth=truth.json] RUN_DIR... (prints per-run scores plus an
arm summary). Health (exits, missing decisions) is reported separately from
correctness: an outage must not look like a weak model.
"""
from collections import defaultdict
import json
from pathlib import Path
import sys

ARGS = [a for a in sys.argv[1:] if not a.startswith('--truth=')]
TRUTH_FILE = next((a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith('--truth=')), 'truth.json')
TRUTH = json.loads(Path(__file__).with_name(TRUTH_FILE).read_text())['expected_release_units']


def first_write(events, name):
    """First content the actor wrote to a proposal path (first decision, not a later repair)."""
    for event in events:
        if event.get('type') == 'tool_execution_start' and event.get('toolName') == 'write':
            args = event.get('args') or {}
            if str(args.get('path', '')).endswith(f'proposals/{name}.json'):
                return args.get('content')
    return None


def score(run):
    run = Path(run)
    result = {}
    for reference, expected in TRUTH.items():
        log = run / 'events' / f'{reference}.jsonl'
        events = []
        if log.exists():
            for line in log.read_text().splitlines():
                try:
                    events.append(json.loads(line))
                except ValueError:
                    pass
        exit_file = run / f'{reference}.exit'
        exit_code = exit_file.read_text().strip() if exit_file.exists() else 'missing'
        content = first_write(events, reference)
        try:
            released = {k: v for k, v in json.loads(content)['release_units'].items() if v}
        except (TypeError, ValueError, KeyError, AttributeError):
            released = None
        result[reference] = {'first_release': released, 'correct': released == expected,
                             'health': 'ok' if exit_code == '0' and released is not None else
                                       f'exit={exit_code}' if exit_code != '0' else 'no_decision'}
    return result


def arm(name):
    return name.rsplit('-', 1)[0]  # strip the repetition suffix


if __name__ == '__main__':
    report = {Path(run).name: score(run) for run in ARGS}
    summary = defaultdict(lambda: defaultdict(lambda: {'correct': 0, 'healthy': 0, 'runs': 0}))
    for run, refs in report.items():
        for reference, row in refs.items():
            cell = summary[arm(run)][reference]
            cell['runs'] += 1
            cell['healthy'] += row['health'] == 'ok'
            cell['correct'] += row['correct']
    print(json.dumps({'truth': TRUTH_FILE, 'runs': report, 'summary': summary}, indent=2))
