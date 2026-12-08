#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure the generator's presets on the host (task DG-08, scenario I-DG-2).

  python3 evals/cyber-exposure-triage/preset_sizes.py --presets small medium large --seed 7 --runs runs \\
      --output evals/cyber-exposure-triage/evidence/preset-sizes.json

Generates each preset with examples/cyber-exposure-triage/generate_data.py into RUNS/cy-SEED-PRESET (the evaluator-only
sibling lands beside it as the generator always does) and records, per preset: wall clock, the generator process's
peak RSS (measured by a wrapper around the child so each preset is measured alone), rows per table from the run's
manifest, disk use of the run and of its truth sibling, the open share of the scanner findings (states O and F under
SOP-SEC-011), and the ratio of assets, scanner findings (all states), documents and telemetry rows to the targets in the
PRD's preset table (within 25% is the acceptance band; outside it is recorded, not hidden).
`large` must stay under 60 GB on disk; that check is recorded as a boolean. An existing output directory is reused only
with --reuse (the measurement is then disk and rows only, with wall clock and RSS null). Standard library only in this
file; the generator needs numpy and pyarrow in the interpreter named by --python (default: this one).
"""
import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
GENERATOR = HERE.parent.parent / 'examples' / 'cyber-exposure-triage' / 'generate_data.py'

# Targets from prd features/data.md (preset table). Findings are scanner_findings rows of every state; telemetry is the
# sum of the telemetry.* rows.
TARGETS = {
    'small': {'assets': 600, 'findings': 5_000, 'documents': 150, 'telemetry_rows': 2_000_000},
    'medium': {'assets': 5_000, 'findings': 40_000, 'documents': 1_500, 'telemetry_rows': 40_000_000},
    'large': {'assets': 50_000, 'findings': 400_000, 'documents': 8_000, 'telemetry_rows': 400_000_000},
}
BAND = 0.25
LARGE_DISK_LIMIT_GB = 60

WRAPPER = (
    "import json, resource, subprocess, sys\n"
    "r = subprocess.run(sys.argv[1:])\n"
    "ru = resource.getrusage(resource.RUSAGE_CHILDREN)\n"
    "print('PRESET_SIZES_WRAPPER ' + json.dumps({'exit_status': r.returncode, 'ru_maxrss': ru.ru_maxrss, "
    "'platform': sys.platform}))\n"
)


def du_bytes(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += (Path(root) / f).stat().st_size
            except FileNotFoundError:
                pass
    return total


def maxrss_bytes(ru_maxrss: int, plat: str) -> int:
    # Linux reports kilobytes, macOS bytes.
    return ru_maxrss * 1024 if plat.startswith('linux') else ru_maxrss


def generate(python: str, preset: str, seed: int, out: Path):
    argv = [python, '-c', WRAPPER, python, str(GENERATOR), '--preset', preset, '--seed', str(seed), '--out', str(out)]
    started = time.monotonic()
    proc = subprocess.run(argv, capture_output=True, text=True)
    seconds = time.monotonic() - started
    marker = [l for l in (proc.stdout or '').splitlines() if l.startswith('PRESET_SIZES_WRAPPER ')]
    info = json.loads(marker[-1].split(' ', 1)[1]) if marker else {'exit_status': proc.returncode, 'ru_maxrss': None, 'platform': sys.platform}
    tail = (proc.stdout or '').splitlines()[-3:] + (proc.stderr or '').splitlines()[-10:]
    return seconds, info, tail


def measure(preset: str, seed: int, out: Path, seconds, info):
    manifest = json.loads((out / 'manifest.json').read_text())
    rows = manifest.get('rows', {})
    truth = out.parent / f'{out.name}-truth'
    telemetry = sum(v for k, v in rows.items() if k.startswith('telemetry.'))
    with (out / 'data' / 'csv' / 'scanner_findings.csv').open(newline='') as fh:
        states = [r['state_code'] for r in csv.DictReader(fh)]
    open_findings = sum(1 for s in states if s in ('O', 'F'))
    actual = {'assets': rows.get('cmdb_assets'), 'findings': rows.get('scanner_findings'),
              'documents': rows.get('documents'), 'telemetry_rows': telemetry}
    target = TARGETS[preset]
    ratios = {k: (actual[k] / target[k] if actual.get(k) else None) for k in target}
    within = {k: (r is not None and abs(r - 1) <= BAND) for k, r in ratios.items()}
    disk_run = du_bytes(out)
    disk_truth = du_bytes(truth) if truth.exists() else None
    rec = {
        'preset': preset, 'seed': seed, 'out': str(out), 'truth': str(truth) if truth.exists() else None,
        'generator_version': manifest.get('generator_version'), 'as_of': manifest.get('as_of'),
        'seconds': round(seconds, 1) if seconds is not None else None,
        'peak_rss_gb': (round(maxrss_bytes(info['ru_maxrss'], info.get('platform', sys.platform)) / 1e9, 2)
                        if info and info.get('ru_maxrss') else None),
        'disk_gb': round(disk_run / 1e9, 3), 'truth_disk_gb': round(disk_truth / 1e9, 3) if disk_truth is not None else None,
        'rows': rows, 'actual': actual, 'target': target,
        'open_findings': open_findings, 'open_share': round(open_findings / len(states), 3) if states else None,
        'ratio_to_target': {k: (round(r, 3) if r is not None else None) for k, r in ratios.items()},
        'within_25pct': within,
        'note': 'findings compares the scanner_findings table size (all states) to the target; open_findings counts states O and F (SOP-SEC-011)',
    }
    if preset == 'large':
        rec['under_60gb'] = disk_run / 1e9 < LARGE_DISK_LIMIT_GB
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--presets', nargs='+', default=['small', 'medium', 'large'], choices=list(TARGETS))
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--runs', type=Path, default=Path('runs'), help='directory that receives cy-SEED-PRESET and its truth sibling')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--python', default=sys.executable, help='interpreter with numpy and pyarrow for the generator')
    ap.add_argument('--reuse', action='store_true', help='measure an existing output directory instead of regenerating')
    args = ap.parse_args()

    host = {'platform': platform.platform(), 'machine': platform.machine(), 'cpus': os.cpu_count(),
            'python': args.python}
    try:
        host['memory_gb'] = round(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9, 1)
    except (ValueError, OSError, AttributeError):
        pass

    results, failures = [], []
    for preset in args.presets:
        out = args.runs / f'cy-{args.seed}-{preset}'
        if out.exists() and not args.reuse:
            print(f'{preset}: {out} exists; pass --reuse to measure it or remove it first', file=sys.stderr)
            failures.append({'preset': preset, 'error': 'output exists'})
            continue
        if out.exists():
            print(f'{preset}: measuring existing {out}')
            seconds, info = None, None
        else:
            print(f'{preset}: generating into {out} ...', flush=True)
            seconds, info, tail = generate(args.python, preset, args.seed, out)
            if info.get('exit_status') != 0 or not (out / 'manifest.json').exists():
                print(f'{preset}: generation failed (exit {info.get("exit_status")})', file=sys.stderr)
                for line in tail:
                    print('   ', line, file=sys.stderr)
                failures.append({'preset': preset, 'error': f'generator exit {info.get("exit_status")}', 'tail': tail})
                continue
        rec = measure(preset, args.seed, out, seconds, info)
        results.append(rec)
        print(f"{preset}: {rec['seconds']} s, peak RSS {rec['peak_rss_gb']} GB, disk {rec['disk_gb']} GB, "
              f"ratios {rec['ratio_to_target']}", flush=True)

    record = {
        'tool': 'preset_sizes.py', 'task': 'DG-08', 'scenario': 'I-DG-2',
        'recorded_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'host': host, 'band': BAND, 'large_disk_limit_gb': LARGE_DISK_LIMIT_GB,
        'presets': results, 'failures': failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=1) + '\n')
    print(f'wrote {args.output}')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
