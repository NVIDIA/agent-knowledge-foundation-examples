#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare graded cyber-exposure-triage runs arm by arm for each capability.

  python3.12 evals/cyber-exposure-triage/compare.py OUT_DIR [OUT_DIR ...] [--json OUT.json] [--rows ROWS.jsonl]

Each OUT_DIR is a grade.py output (summary.json and rows.jsonl). Void runs (the sandbox audit found a switched-off
component in use, summary 'void' or audit.switched_off_but_used non-empty) and demo runs (sandbox 'none (demo, not
eval)' or no sandbox record) are excluded from every table and listed first with the reason. For each capability in
arms.json (retrieval, ontology, gpu, model) the remaining runs are grouped by the arm they recorded, and the tasks whose
tasks.json 'measures' names the capability or says 'all' count; the model comparison counts every graded task. Per arm:
runs, pass, fail, blocked, unjudged+missing and accuracy = pass / (pass + fail) over all repeats, then the mean over the
runs of urgent precision, recall, fp_rate and missed, of evidence completeness and of the efficiency metrics where a run
has them. Where runs share seed and every arm but the compared one, the paired count per capability is noted. --json
writes the same report as JSON; --rows concatenates the included runs' rows.jsonl lines (void and demo runs skipped)
into one file for evals/shared/uplift_stats.py. Few runs are directional, not significant.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

KIT = Path(__file__).resolve().parent
ARMS_FILE = KIT / 'arms.json'
CAPABILITIES = ('retrieval', 'ontology', 'gpu', 'model')
STATUSES = ('pass', 'fail', 'blocked', 'unjudged', 'missing', 'ungraded')
URGENT = ('precision', 'recall', 'fp_rate', 'missed')
EFFICIENCY = ('wall_clock_s', 'tool_calls', 'tokens', 'cost_usd')
FOOTER = ('Few runs are directional, not significant. Accuracy is pass / (pass + fail) over all repeats; blocked and unjudged '
          'are health, not accuracy; a blocked GPU stays blocked. Means are over the runs that carry the metric. A verdict '
          'needs evals/shared/uplift_stats.py with a study spec over the --rows file.')


def capability_measures():
    """{capability: list of 'measures' values that count, or None for every graded task} from arms.json."""
    arms = json.loads(ARMS_FILE.read_text())
    return {cap: arms[cap].get('measures') for cap in CAPABILITIES if isinstance(arms.get(cap), dict)}


def load_summary(out_dir):
    path = Path(out_dir) / 'summary.json'
    if not path.is_file():
        raise FileNotFoundError(f'{out_dir} has no summary.json: pass grade.py output directories')
    return json.loads(path.read_text())


def exclusion_reason(summary):
    """Why a run is never compared, or None when it is valid."""
    audit = summary.get('audit') if isinstance(summary.get('audit'), dict) else {}
    used = audit.get('switched_off_but_used') or []
    if summary.get('void') or used:
        return f"void: switched-off component used ({', '.join(map(str, used)) or 'audit marked the run void'})"
    sandbox = summary.get('sandbox')
    if sandbox is None or str(sandbox).strip().lower().startswith('none'):
        return f'demo run (sandbox {sandbox!r}): nothing enforced the arm, never compared'
    return None


def measured(entry, measures):
    if measures is None:
        return True
    return bool(set(entry.get('measures') or []) & set(measures))


def mean(values):
    xs = [float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return (round(sum(xs) / len(xs), 4), len(xs)) if xs else (None, 0)


def new_arm_stats():
    return {'runs': 0, **{s: 0 for s in STATUSES}, 'graded': 0, 'accuracy': None,
            'urgent': {k: None for k in URGENT} | {'runs': 0}, 'evidence_completeness': None, 'evidence_runs': 0,
            'efficiency': {k: None for k in EFFICIENCY} | {'runs': 0}}


def paired_groups(runs, cap, seeds_arms):
    """How many (seed, other arms) groups hold more than one value of this capability's arm."""
    groups = defaultdict(set)
    for seed, arms in seeds_arms:
        others = tuple((c, arms.get(c)) for c in CAPABILITIES if c != cap)
        groups[(str(seed), others)].add(arms.get(cap))
    return sum(1 for values in groups.values() if len(values) > 1)


def compare(summaries, measures_by_cap=None):
    """The report for a list of (label, summary) pairs: excluded runs, then per-capability per-arm tables."""
    measures_by_cap = measures_by_cap or capability_measures()
    runs, excluded, included = [], [], []
    for label, s in summaries:
        reason = exclusion_reason(s)
        record = {'dir': str(label), 'run': s.get('run'), 'seed': s.get('seed'), 'arm': s.get('arm'), 'arms': s.get('arms') or {},
                  'sandbox': s.get('sandbox'), 'void': bool(s.get('void')), 'included': reason is None, 'reason': reason}
        runs.append(record)
        if reason is None:
            included.append((label, s))
        else:
            excluded.append({'dir': str(label), 'run': s.get('run'), 'reason': reason})

    capabilities = {}
    for cap, measures in measures_by_cap.items():
        arms = defaultdict(new_arm_stats)
        collect = defaultdict(lambda: defaultdict(list))
        for label, s in included:
            arm = (s.get('arms') or {}).get(cap, 'unknown')
            row = arms[arm]
            row['runs'] += 1
            for entry in (s.get('tasks') or {}).values():
                if measured(entry, measures) and entry.get('status') in STATUSES:
                    row[entry['status']] += 1
            urgent = s.get('urgent_metrics') if isinstance(s.get('urgent_metrics'), dict) else {}
            for k in URGENT:
                collect[arm][f'urgent.{k}'].append(urgent.get(k))
            collect[arm]['evidence_completeness'].append(s.get('evidence_completeness'))
            eff = s.get('efficiency') if isinstance(s.get('efficiency'), dict) else {}
            for k in EFFICIENCY:
                collect[arm][f'efficiency.{k}'].append(eff.get(k))
        for arm, row in arms.items():
            row['graded'] = row['pass'] + row['fail']
            row['accuracy'] = round(row['pass'] / row['graded'], 4) if row['graded'] else None
            for k in URGENT:
                row['urgent'][k], n = mean(collect[arm][f'urgent.{k}'])
                row['urgent']['runs'] = max(row['urgent']['runs'], n)
            row['evidence_completeness'], row['evidence_runs'] = mean(collect[arm]['evidence_completeness'])
            for k in EFFICIENCY:
                row['efficiency'][k], n = mean(collect[arm][f'efficiency.{k}'])
                row['efficiency']['runs'] = max(row['efficiency']['runs'], n)
        capabilities[cap] = {
            'measures': measures if measures is not None else 'every graded task',
            'paired': paired_groups(included, cap, [(s.get('seed'), s.get('arms') or {}) for _, s in included]),
            'arms': dict(sorted(arms.items())),
        }
    seeds = sorted({str(s.get('seed')) for _, s in included})
    return {'runs': runs, 'excluded': excluded, 'included': len(included), 'seeds': seeds, 'capabilities': capabilities, 'note': FOOTER}


def fmt(x, nd=2):
    if x is None:
        return 'n/a'
    if isinstance(x, float) and nd == 0:
        return f'{x:.0f}'
    return f'{x:.{nd}f}' if isinstance(x, float) else str(x)


def render(report):
    lines = ['# cyber-exposure-triage arm comparison', '']
    if report['excluded']:
        lines += ['Excluded runs (never compared):', '', '| run | dir | reason |', '|---|---|---|']
        lines += [f"| {e['run']} | {e['dir']} | {e['reason']} |" for e in report['excluded']]
    else:
        lines.append('No runs excluded.')
    lines += ['', f"Compared: {report['included']} run(s) over seed(s) {', '.join(report['seeds']) or 'none'}."]
    for cap, block in report['capabilities'].items():
        measures = block['measures']
        counts = measures if isinstance(measures, str) else f"tasks whose measures include {' or '.join(measures)}"
        lines += ['', f'## {cap}', '',
                  f"Counts {counts}. Paired: {block['paired']} seed and configuration group(s) differ only in the {cap} arm.", '',
                  '| arm | runs | pass | fail | blocked | unjudged+missing | accuracy |', '|---|---|---|---|---|---|---|']
        for arm, r in block['arms'].items():
            lines.append(f"| {arm} | {r['runs']} | {r['pass']} | {r['fail']} | {r['blocked']} | {r['unjudged'] + r['missing']} | {fmt(r['accuracy'])} |")
        lines += ['', '| arm | urgent precision | urgent recall | urgent fp_rate | urgent missed | evidence | wall_clock_s | tool_calls | tokens | cost_usd |',
                  '|---|---|---|---|---|---|---|---|---|---|']
        for arm, r in block['arms'].items():
            u, e = r['urgent'], r['efficiency']
            lines.append(f"| {arm} | {fmt(u['precision'])} | {fmt(u['recall'])} | {fmt(u['fp_rate'])} | {fmt(u['missed'])} | "
                         f"{fmt(r['evidence_completeness'])} | {fmt(e['wall_clock_s'], 1)} | {fmt(e['tool_calls'], 0)} | "
                         f"{fmt(e['tokens'], 0)} | {fmt(e['cost_usd'], 4)} |")
    lines += ['', report['note']]
    return '\n'.join(lines) + '\n'


def write_rows(report, out_dirs, path):
    """Concatenate the included runs' rows.jsonl into one file; void and demo runs are skipped. Returns the line count."""
    included = {r['dir'] for r in report['runs'] if r['included']}
    n = 0
    with Path(path).open('w') as out:
        for d in out_dirs:
            if str(d) not in included:
                continue
            rows = Path(d) / 'rows.jsonl'
            if not rows.is_file():
                print(f'warning: {d} has no rows.jsonl; nothing added for it', file=sys.stderr)
                continue
            for line in rows.read_text().splitlines():
                if not line.strip():
                    continue
                if json.loads(line).get('void'):
                    continue
                out.write(line.rstrip('\n') + '\n')
                n += 1
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out_dirs', nargs='+', metavar='OUT_DIR', help='grade.py output directories')
    ap.add_argument('--json', type=Path, metavar='OUT.json', help='write the report as JSON')
    ap.add_argument('--rows', type=Path, metavar='ROWS.jsonl', help='concatenate the included runs\' rows.jsonl here for uplift_stats.py')
    a = ap.parse_args(argv)
    try:
        summaries = [(d, load_summary(d)) for d in a.out_dirs]
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    report = compare(summaries)
    print(render(report), end='')
    if a.json:
        a.json.write_text(json.dumps(report, indent=2) + '\n')
    if a.rows:
        n = write_rows(report, a.out_dirs, a.rows)
        print(f'\n{n} row(s) from {report["included"]} run(s) written to {a.rows}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
