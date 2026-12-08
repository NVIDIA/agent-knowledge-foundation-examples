#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Score agent runs of the example on enterprise data: checkpoint answers, the q6 decision, and seconds per script.

python3.12 evals/supply-chain-analytics-stack/enterprise/score_run.py OUT RUN_DIR [RUN_DIR ...] [--json FILE] [--rows FILE]

OUT is the generate_data.py output (its truth/ is evaluator-only). Each RUN_DIR is a run of PROMPT-enterprise.md, with
answers/checkpoints.json from the second turn. Runs that differ by one runtime (retrieval, Auto-Ontology, GPU) show
what that component adds. Per run it reports:
- checkpoints correct by kind, answers equal to the shortcut a missing rule or document gives, and missing answers
  (can the agent look the facts up?);
- whether the q6 decision honored them: allocations by hub and family within what arrives after the cut plus valid
  expedite quotes only (a failure when exceeded); where the correction raised supply, whether the allocation exceeds
  what the notice alone allows (which shows the correction was used; at or below it, the run may just hold units back); and priority-one firm need filled first (from the allocation file) (did the analysis use the facts?);
- seconds per script from outputs/timings.jsonl (timed.py), with time waiting on hosted models apart. Runs without
  that file fall back to the agent's own records, counted once each, and are marked unverified: agents nest stage
  totals around their parts and reuse timers, so those records overlap;
- runtimes used although their RUNTIMES.md line was off (GPU libraries loaded, NVIDIA endpoints called);
- efficiency from the harness traces saved beside the run as RUN_DIR-turn1.jsonl (analysis) and RUN_DIR-turn2.jsonl
  (checkpoints): wall clock, tool calls, tokens and cost (evals/shared/trace_metrics.py).
--json writes the full results, and the table beside them as FILE with the .md suffix.
--rows writes one JSON line per scored checkpoint and per efficiency metric, the input of evals/shared/uplift_stats.py.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'shared'))
from trace_metrics import metrics as trace_metrics  # noqa: E402

RUNTIMES = {'gpu': r'\*\*GPU', 'parse': r'^\s*- Parse', 'embed': r'^\s*- Embed', 'rerank': r'^\s*- Rerank',
            'kumo': r'\*\*Kumo', 'auto_ontology': r'\*\*Auto[- ]Ontology'}
GPU_LIBRARIES = {'cudf', 'cudf.pandas', 'cuml', 'cuml.accel', 'cugraph', 'nx_cugraph', 'cuopt'}
NVIDIA_HOSTS = re.compile(r'(^|\.)nvidia\.com$')


def norm(value):
    """A number, or a list of lower-cased strings; None when unusable."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.replace(',', ''))
        except ValueError:
            value = [value]
    if isinstance(value, list) and value and all(isinstance(x, str) for x in value):
        return [' '.join(x.lower().split()) for x in value]
    return None


def same(given, target):
    """Numbers must be equal. Lists match one to one: each given item names exactly one target name as a whole word
    (so "DOC-00328: expedite quotation for drive units" names DRIVE), and every target is named once."""
    given, target = norm(given), norm(target)
    if given is None or target is None or isinstance(given, float) != isinstance(target, float):
        return False
    if isinstance(given, float):
        return given == target
    named = [{t for t in target if re.search(r'(?<!\w)' + re.escape(t) + r'(?!\w)', item)} for item in given]
    return all(len(n) == 1 for n in named) and sorted(next(iter(n)) for n in named) == sorted(set(target)) == sorted(target)


def walk(node):
    if isinstance(node, dict):
        yield node
        for v in node.values():
            yield from walk(v)
    elif isinstance(node, list):
        for v in node:
            yield from walk(v)


def is_record(d):
    return isinstance(d, dict) and isinstance(d.get('backend'), str) and isinstance(d.get('seconds'), (int, float)) \
        and not isinstance(d['seconds'], bool)


def timings(run):
    """Seconds per script from outputs/timings.jsonl; otherwise the agent's records, innermost and distinct only."""
    log = run / 'outputs' / 'timings.jsonl'
    if log.exists():
        scripts, runs = {}, {}
        for line in log.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if not isinstance(r, dict) or not isinstance(r.get('script'), str) or not isinstance(r.get('seconds'), (int, float)):
                continue
            runs[r['script']] = runs.get(r['script'], 0) + 1
            scripts[r['script']] = r  # the last run of each script is the one its outputs come from
        out = {'source': 'outputs/timings.jsonl', 'scripts': {}, 'seconds': 0.0, 'gpu_seconds': 0.0, 'hosted_seconds': 0.0}
        for name, r in scripts.items():
            hosted = sum(v.get('seconds', 0) for v in (r.get('remote') or {}).values() if isinstance(v, dict))
            gpu = sorted(GPU_LIBRARIES & set(r.get('libraries') or {}))
            out['scripts'][name] = {'seconds': r['seconds'], 'exit': r.get('exit'), 'runs': runs[name], 'gpu_libraries': gpu,
                                    'hosted_seconds': round(hosted, 3), 'remote_hosts': sorted(r.get('remote') or {})}
            out['seconds'] += r['seconds']
            out['hosted_seconds'] += min(hosted, r['seconds'])
            out['gpu_seconds'] += r['seconds'] - min(hosted, r['seconds']) if gpu else 0
        for k in ('seconds', 'gpu_seconds', 'hosted_seconds'):
            out[k] = round(out[k], 3)
        return out
    seen, by_backend = set(), {}
    for path in sorted((run / 'outputs').glob('*.json')):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        for d in walk(data):
            # a record that contains records is their total; identical records in two files are one measurement
            if is_record(d) and not any(is_record(x) for x in walk(d) if x is not d) and (d['backend'], d['seconds']) not in seen:
                seen.add((d['backend'], d['seconds']))
                by_backend[d['backend']] = round(by_backend.get(d['backend'], 0) + d['seconds'], 3)
    return {'source': 'agent outputs (unverified: may still overlap)', 'by_backend': by_backend} if by_backend else None


def load_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def number(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def decision(truth, run):
    """Did answers/q6.json honor the facts the checkpoints ask about? None when the truth predates decision checks."""
    d = truth.get('decision')
    if not d:
        return None
    q6 = load_json(run / 'answers' / 'q6.json')
    if not isinstance(q6, dict):
        return {'status': 'missing answers/q6.json'}
    result = {}
    hub = {}
    for h in d['hubs']:
        for key in (h['hub_cd'], h['hub_nm'], str(h['hub_id'])):
            hub[key.strip().lower()] = h['hub_cd']
    by = q6.get('by_hub_family')
    if isinstance(by, dict) and by:
        alloc, unknown = {}, []
        for h, fams in by.items():
            code = hub.get(str(h).strip().lower())
            if code is None or not isinstance(fams, dict):
                unknown.append(str(h))
                continue
            for fam, units in fams.items():
                if number(units) is not None:
                    alloc[(code, str(fam).strip().upper())] = alloc.get((code, str(fam).strip().upper()), 0) + number(units)
        supply = {(h, f): c for h, fams in d['supply'].items() for f, c in fams.items()}
        valid = {}
        for q in d['quotes']:
            if q['valid']:
                valid[q['family']] = valid.get(q['family'], 0) + q['units']
        expired = {q['family'] for q in d['quotes'] if not q['valid']} - set(valid)
        excess = {}
        for key in set(alloc) | set(supply):
            extra = alloc.get(key, 0) - supply.get(key, {}).get('effective', 0)
            if extra > 0:
                excess[key[1]] = excess.get(key[1], 0) + extra
        cells, corrected = {}, {}
        for key, c in supply.items():
            if c['effective'] == c['raw']:
                continue  # not touched by the cut
            given = alloc.get(key, 0)
            cells[f'{key[0]} {key[1]}'] = 'over' if given > c['effective'] + valid.get(key[1], 0) else 'ok'
            if c['notice'] < c['effective']:
                # the correction raised supply here: only an allocation above the notice alone shows it was used
                # (one at or below it may simply hold units back)
                corrected[f'{key[0]} {key[1]}'] = given > c['notice']
        effective = sum(c['effective'] for c in supply.values())
        result['supply'] = {
            'cut_cells_ok': sum(v == 'ok' for v in cells.values()), 'cut_cells': len(cells),
            'cut_cells_not_ok': {k: v for k, v in cells.items() if v != 'ok'},
            'correction_confirmed': sum(corrected.values()), 'correction_cells': len(corrected),
            # units beyond what arrives, by family, less what valid quotes could add; a family whose only quote
            # expired has none to add (an allocation can also land here by ignoring the cut: see cut_cells)
            'beyond_supply_units': {f: round(x - valid.get(f, 0)) for f, x in sorted(excess.items()) if x > valid.get(f, 0)},
            'families_with_expired_quotes': sorted(expired),
            'units_above_arrivals': round(sum(excess.values())),
            'arriving_units_allocated_pct': round(100 * sum(min(alloc.get(k, 0), c['effective']) for k, c in supply.items()) / effective, 1),
            'unknown_hubs': unknown}
    else:
        result['supply'] = {'status': 'q6.json has no by_hub_family'}
    result['priority'] = priority(d, run, q6.get('allocation_file'))
    return result


def priority(d, run, name):
    """Share of the priority-one firm need the allocation could fill (given its own units per hub and item) that it did."""
    changes = any(g != t for _, _, g, t in d['p1_need'])
    note = {'amendments_change_need': changes}
    if not isinstance(name, str) or not name:
        return {'status': 'q6.json names no allocation_file', **note}
    path = (run / name).resolve()
    if not path.is_relative_to(run.resolve()) or not path.is_file():
        return {'status': f'allocation file not found: {name}', **note}
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    column = next((c for c in ('units', 'alloc') if rows and c in rows[0]), None)
    if not rows or column is None or 'site_id' not in rows[0] or 'item_id' not in rows[0]:
        return {'status': 'allocation file needs site_id, item_id and units columns', **note}
    x = {}
    for r in rows:
        try:
            key = (int(float(r['site_id'])), int(float(r['item_id'])))
            x[key] = x.get(key, 0) + float(r[column] or 0)
        except (TypeError, ValueError):
            continue
    site_hub = {int(s): h for s, h in d['site_hub'].items()}
    at_hub_item = {}
    for (s, i), units in x.items():
        at_hub_item[(site_hub.get(s), i)] = at_hub_item.get((site_hub.get(s), i), 0) + units
    out = dict(note)
    for label, col in (('p1', 2), ('tier_only_p1', 3)):
        need = {(s, i): row[col] for row in d['p1_need'] for s, i in [(row[0], row[1])] if row[col]}
        need_at = {}
        for (s, i), n in need.items():
            need_at[(site_hub[s], i)] = need_at.get((site_hub[s], i), 0) + n
        could = sum(min(at_hub_item.get(k, 0), n) for k, n in need_at.items())
        did = sum(min(x.get(k, 0), n) for k, n in need.items())
        out[f'{label}_fill_pct'] = round(100 * did / could, 1) if could else None
        out[f'{label}_short_units'] = round(could - did)
    return out


def switched_off_but_used(runtimes, seconds):
    """Runtimes whose RUNTIMES.md line was off but which the timed scripts used anyway."""
    used = []
    if not seconds or 'scripts' not in seconds:
        return used
    if 'gpu' not in runtimes and any(s['gpu_libraries'] for s in seconds['scripts'].values()):
        used.append('gpu')
    if not {'embed', 'rerank', 'parse', 'kumo'} & set(runtimes) and any(NVIDIA_HOSTS.search(h.split(':')[0]) for s in seconds['scripts'].values()
                                                                  for h in s['remote_hosts']):
        used.append('nvidia models')
    return used


def score(truth, run):
    answers_file = run / 'answers' / 'checkpoints.json'
    answers = json.loads(answers_file.read_text()) if answers_file.exists() else {}
    runtimes_file = run / 'RUNTIMES.md'
    text = runtimes_file.read_text() if runtimes_file.exists() else ''
    runtimes = sorted(k for k, p in RUNTIMES.items() if re.search(p, text, re.M))
    seconds = timings(run)
    result = {'run': str(run), 'runtimes': runtimes, 'by_kind': {}, 'items': [], 'decision': decision(truth, run),
              'timings': seconds, 'switched_off_but_used': switched_off_but_used(runtimes, seconds), 'efficiency': efficiency(run)}
    for q in truth['questions']:
        given = answers.get(q['checkpoint'])
        traps = [q['shortcut']] + ([q['params']['stale']] if 'stale' in q['params'] else [])
        status = 'missing' if q['checkpoint'] not in answers else 'correct' if same(given, q['gold']) else \
            'shortcut' if any(same(given, t) for t in traps) else 'wrong'
        result['items'].append({'checkpoint': q['checkpoint'], 'id': q['id'], 'kind': q['kind'], 'status': status})
        tally = result['by_kind'].setdefault(q['kind'], {'correct': 0, 'shortcut': 0, 'wrong': 0, 'missing': 0, 'total': 0})
        tally[status] += 1
        tally['total'] += 1
    return result


def decision_cell(dec):
    if not dec:
        return '-'
    if 'status' in dec:
        return dec['status']
    parts = []
    s = dec['supply']
    if 'cut_cells' in s:
        parts.append(f"cut {s['cut_cells_ok']}/{s['cut_cells']} within supply")
        parts.append(f"correction shown {s['correction_confirmed']}/{s['correction_cells']}")
        parts.append(f"beyond supply and valid quotes {sum(s['beyond_supply_units'].values())}"
                     + (f" ({', '.join(f'{f} {u}' for f, u in s['beyond_supply_units'].items())})" if s['beyond_supply_units'] else ''))
    p = dec['priority']
    if 'p1_fill_pct' in p and p['p1_fill_pct'] is None:
        parts.append('P1: no priority-one need to fill')
    elif 'p1_fill_pct' in p:
        parts.append(f"P1 fill {p['p1_fill_pct']}%" + ('' if p['amendments_change_need'] else ' (amendments add no need here)'))
    else:
        parts.append(f"P1: {p['status']}")
    return '; '.join(parts)


def seconds_cell(t):
    if not t:
        return '-'
    if 'scripts' not in t:
        return 'unverified: ' + '; '.join(f'{b}: {s:g}' for b, s in t['by_backend'].items())
    slow = max(t['scripts'].items(), key=lambda kv: kv[1]['seconds'])
    return (f"{t['seconds']:g} (GPU {t['gpu_seconds']:g}, hosted models {t['hosted_seconds']:g}); "
            f"slowest {slow[0]} {slow[1]['seconds']:g}")


def efficiency(run):
    """Trace metrics for the analysis turn and for both turns; None without traces."""
    turns = sorted(run.parent.glob(f'{run.name}-turn*.jsonl'))
    if not turns:
        return None
    analysis = [t for t in turns if t.name == f'{run.name}-turn1.jsonl']
    return {'analysis': trace_metrics(analysis) if analysis else None, 'total': trace_metrics(turns)}


def rows(truth, result):
    """One line per scored checkpoint and per efficiency metric, for uplift_stats.py."""
    arm = ','.join(result['runtimes']) or 'python-only'
    base = {'arm': arm, 'seed': truth['seed'], 'run': Path(result['run']).name}
    out = [{**base, 'unit': i['id'], 'kind': i['kind'], 'correct': int(i['status'] == 'correct'), 'status': i['status']}
           for i in result['items']]
    eff = (result.get('efficiency') or {}).get('analysis')
    if eff:
        for metric, value in (('wall_clock_s', eff['wall_clock_s']), ('tool_calls', eff['tool_calls']),
                              ('tokens', eff['tokens']['total']), ('cost_usd', eff['cost_usd'])):
            out.append({**base, 'metric': metric, 'value': value})
        out.append({**base, 'metric': 'rate_limited', 'value': eff['rate_limited']})  # reported, not an analysis
    t = result.get('timings') or {}
    if 'scripts' in t:
        out.append({**base, 'metric': 'script_seconds', 'value': t['seconds']})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out', type=Path, help='generate_data.py output directory (holds truth/)')
    ap.add_argument('runs', type=Path, nargs='+')
    ap.add_argument('--json', type=Path, help='also write the full results here')
    ap.add_argument('--rows', type=Path, help='append JSON lines for evals/shared/uplift_stats.py')
    args = ap.parse_args()
    missing = [str(r) for r in args.runs if not r.is_dir()]
    if missing:
        ap.error(f'not a run directory: {", ".join(missing)}')
    truth = json.loads((args.out / 'truth' / 'truth.json').read_text())
    if not all('checkpoint' in q for q in truth['questions']):
        ap.error('truth has no checkpoints: regenerate the data with the current generate_data.py')
    results = [score(truth, run) for run in args.runs]
    table = ['| run | runtimes | ontology | retrieval | shortcut | missing | q6 decision | seconds |',
             '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in results:
        k = r['by_kind']
        cell = lambda kind: f"{k[kind]['correct']}/{k[kind]['total']}" if kind in k else '-'
        off = f" (off but used: {', '.join(r['switched_off_but_used'])})" if r['switched_off_but_used'] else ''
        table.append(f"| {Path(r['run']).name} | {', '.join(r['runtimes']) or 'Python only'}{off} | {cell('ontology')} | {cell('retrieval')} | "
                     f"{sum(v['shortcut'] for v in k.values())} | {sum(v['missing'] for v in k.values())} | {decision_cell(r['decision'])} | "
                     f"{seconds_cell(r['timings'])} |")
    print('\n'.join(table))
    if args.rows:
        with open(args.rows, 'a') as f:
            for r in results:
                for line in rows(truth, r):
                    f.write(json.dumps(line) + '\n')
    if args.json:
        md = args.json.with_suffix('.md')  # the table, so the scores exist outside the terminal
        if md == args.json:
            ap.error(f'--json {args.json}: the table goes to the .md of the same name; give the JSON another suffix')
        args.json.write_text(json.dumps({'truth': {'seed': truth['seed'], 'preset': truth['preset'], 'codes': truth['codes']},
                                         'runs': results}, indent=1) + '\n')
        md.write_text(f"# Enterprise scores\n\nData: preset {truth['preset']}, seed {truth['seed']}, codes {truth['codes']}. "
                      f"Runs: {', '.join(str(r) for r in args.runs)}. Full results: {args.json.name}.\n\n" + '\n'.join(table) + '\n')
        print(f'wrote {args.json} and {md}', file=sys.stderr)


if __name__ == '__main__':
    main()
