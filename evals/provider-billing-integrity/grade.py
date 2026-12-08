#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Grade one run of the provider-billing-integrity example against the reference answers in this kit's tasks.json.

  python3 evals/provider-billing-integrity/grade.py RUN_DIR OUT_DIR [--judgments FILE]

RUN_DIR/answers/<task-id>.json and answers/run.json are written by the agent (see the example's PROMPT.md). OUT_DIR must not exist.
Deterministic tasks (set_match, exact, numeric_tolerance) are graded here. Rubric tasks are written to judge-episodes.json for any model
judge using judge_prompt.md; pass its output as --judgments ({task_id: {"verdict": "pass|fail|blocked"}}) to include them.
Blocked answers are reported apart from accuracy. Writes summary.json: arms, per-task status, and accuracy with the blocked and
unjudged counts alongside.
"""
import argparse
import json
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parent
TASKS = KIT / 'tasks.json'


def number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def check(task, answer):
    mode, expected = task['grading']['mode'], task['expected_answer']
    if mode == 'set_match':
        return isinstance(answer, list) and set(map(str, answer)) == set(expected)
    if not isinstance(answer, dict) or answer.keys() != expected.keys() or not all(number(v) for v in answer.values()):
        return False
    tol = task['grading'].get('tolerance', 0) if mode == 'numeric_tolerance' else 0
    return all(abs(answer[k] - v) <= tol * abs(v) for k, v in expected.items())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--judgments', type=Path)
    a = ap.parse_args()
    if a.out.exists():
        ap.error(f'{a.out} exists; choose a fresh OUT_DIR')
    tasks = json.loads(TASKS.read_text())['tasks']
    judged = json.loads(a.judgments.read_text()) if a.judgments else {}
    try:
        arms = json.loads((a.run / 'answers' / 'run.json').read_text()).get('arms', {})
    except (OSError, ValueError):
        arms = {}
    results, episodes = {}, []
    for t in tasks:
        path = a.run / 'answers' / f"{t['id']}.json"
        try:
            ans = json.loads(path.read_text())
        except (OSError, ValueError):
            results[t['id']] = {'status': 'missing', 'measures': t['measures']}
            continue
        if not isinstance(ans, dict):
            results[t['id']] = {'status': 'missing', 'measures': t['measures']}
            continue
        if ans.get('blocked'):
            status = 'blocked'
        elif t['grading']['mode'] == 'rubric':
            verdict = (judged.get(t['id']) or {}).get('verdict')
            status = verdict if verdict in ('pass', 'fail', 'blocked') else 'unjudged'
            episodes.append({'id': t['id'], 'question': t['question'], 'reference': t['expected_answer'],
                             'rubric': t['grading']['rubric'], 'answer': ans.get('answer'), 'evidence': ans.get('evidence')})
        else:
            status = 'pass' if check(t, ans.get('answer')) else 'fail'
        results[t['id']] = {'status': status, 'measures': t['measures']}
    graded = [r for r in results.values() if r['status'] in ('pass', 'fail')]
    count = lambda s: sum(r['status'] == s for r in results.values())
    summary = {'arms': arms, 'tasks': results,
               'accuracy': {'pass': count('pass'), 'graded': len(graded)},
               'blocked': count('blocked'), 'missing': count('missing'), 'unjudged': count('unjudged')}
    a.out.mkdir(parents=True)
    (a.out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    if episodes:
        (a.out / 'judge-episodes.json').write_text(json.dumps(episodes, indent=2) + '\n')
    print(json.dumps({k: summary[k] for k in ('arms', 'accuracy', 'blocked', 'missing', 'unjudged')}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
