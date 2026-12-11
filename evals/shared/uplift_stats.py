#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decide whether a component's uplift is shown, from a study spec written before the runs and the scored rows.

  python3 evals/shared/uplift_stats.py SPEC ROWS [ROWS ...] [--json OUT]
  python3 evals/shared/uplift_stats.py --sample-size P_OFF P_ON [--alpha 0.05 --power 0.8]

SPEC is one evals/studies/*.json. ROWS are JSON-lines files with one object per scored item:
  accuracy:  {"arm", "seed", "unit", "run", "correct": 0|1}   (score_run.py --rows writes these)
  continuous: {"arm", "seed", "run", "metric", "value"}       (seconds, tokens, tool calls; lower is better unless
                                                                  the spec says "direction": "higher")
Accuracy: each (seed, unit) is scored by majority over its runs in an arm (a tie is wrong), arms are paired on the units
they share, and the difference gets an exact McNemar p-value and a bootstrap interval that resamples seeds (units from
one seed are not independent). Continuous metrics: each seed's median per arm, paired as a ratio (treatment / baseline),
summarized by the geometric mean, with a bootstrap over seeds and over runs within each seed (at least 3 runs per arm
to call it shown). Verdicts:
  shown        the interval excludes no effect (and p < alpha for accuracy)
  worse        the interval excludes no effect in the other direction: the component made it worse
  not shown    it does not, with at least the planned number of units
  underpowered it does not, with fewer units than planned
Standard library only.
"""
import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist, median

BOOT = 10000


def sample_size(p_off, p_on, alpha=0.05, power=0.8):
    """Paired units for a two-sided McNemar test, assuming the arms err independently given the unit."""
    z = NormalDist().inv_cdf
    p10, p01 = p_on * (1 - p_off), p_off * (1 - p_on)
    discordant, d = p10 + p01, p10 - p01
    if d <= 0:
        raise ValueError('the treatment rate must exceed the baseline rate')
    return math.ceil((z(1 - alpha / 2) * math.sqrt(discordant) + z(power) * math.sqrt(discordant - d * d)) ** 2 / d ** 2)


def mcnemar_exact(b, c):
    """Two-sided exact p-value for b and c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def load_rows(paths):
    rows = []
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def bootstrap(seeds, statistic, rng):
    """Percentile interval of statistic(resampled seeds), resampling seeds with replacement."""
    values = []
    for _ in range(BOOT):
        value = statistic([rng.choice(seeds) for _ in seeds])
        if value is not None:
            values.append(value)
    values.sort()
    if not values:
        return None, None
    return values[int(0.025 * len(values))], values[min(len(values) - 1, int(0.975 * len(values)))]


def accuracy(spec, rows, rng):
    base, treat = spec['baseline_arm'], spec['treatment_arm']
    votes = defaultdict(list)  # (arm, seed, unit) -> correct per run
    for r in rows:
        # a row of kind "all" (a task every component comparison counts, such as the cyber urgent set) joins any kind filter
        if r.get('arm') in (base, treat) and 'correct' in r and (not spec.get('kind') or r.get('kind') in (spec['kind'], 'all')):
            votes[(r['arm'], str(r['seed']), str(r['unit']))].append(int(bool(r['correct'])))
    majority = {k: int(sum(v) * 2 > len(v)) for k, v in votes.items()}
    units = sorted({(s, u) for (a, s, u) in majority if (base, s, u) in majority and (treat, s, u) in majority})
    by_seed = defaultdict(list)
    for s, u in units:
        by_seed[s].append((majority[(base, s, u)], majority[(treat, s, u)]))
    pairs = [p for s in sorted(by_seed) for p in by_seed[s]]
    n = len(pairs)
    if not n:
        return {'units': 0, 'verdict': 'no paired units'}
    b = sum(1 for x, y in pairs if y and not x)  # treatment right, baseline wrong
    c = sum(1 for x, y in pairs if x and not y)
    diff = (b - c) / n

    def stat(seeds):
        sample = [p for s in seeds for p in by_seed[s]]
        return (sum(y - x for x, y in sample) / len(sample)) if sample else None

    low, high = bootstrap(sorted(by_seed), stat, rng)
    p = mcnemar_exact(b, c)
    planned = sample_size(spec['planned']['baseline'], spec['planned']['treatment'], spec.get('alpha', 0.05), spec.get('power', 0.8))
    shown = low is not None and low > 0 and p < spec.get('alpha', 0.05)
    worse = high is not None and high < 0 and p < spec.get('alpha', 0.05)
    return {'units': n, 'seeds': len(by_seed), 'planned_units': planned,
            'baseline': round(sum(x for x, _ in pairs) / n, 4), 'treatment': round(sum(y for _, y in pairs) / n, 4),
            'difference': round(diff, 4), 'interval': [round(low, 4), round(high, 4)] if low is not None else None,
            'mcnemar_p': round(p, 6), 'discordant': {'treatment_only': b, 'baseline_only': c},
            'verdict': 'shown' if shown else 'worse' if worse else 'not shown' if n >= planned else 'underpowered'}


def continuous(spec, rows, rng):
    base, treat, metric = spec['baseline_arm'], spec['treatment_arm'], spec['metric']
    higher = spec.get('direction') == 'higher'
    values = defaultdict(list)  # (arm, seed) -> values over runs
    for r in rows:
        if r.get('arm') in (base, treat) and r.get('metric') == metric and isinstance(r.get('value'), (int, float)):
            values[(r['arm'], str(r['seed']))].append(float(r['value']))
    seeds = sorted(s for s in {s for (a, s) in values} if (base, s) in values and (treat, s) in values
                   and median(values[(base, s)]) > 0 and median(values[(treat, s)]) > 0)
    if not seeds:
        return {'seeds': 0, 'verdict': 'no paired seeds'}
    ratio = lambda s, b, t: median(t) / median(b)
    geo = lambda rs: math.exp(sum(math.log(r) for r in rs) / len(rs))
    point = geo([ratio(s, values[(base, s)], values[(treat, s)]) for s in seeds])
    # two-stage bootstrap: resample seeds, then each arm's runs within a seed, so repeat-to-repeat noise counts
    # even with one seed
    boots = []
    for _ in range(BOOT):
        rs = []
        for s in (rng.choice(seeds) for _ in seeds):
            b, t = values[(base, s)], values[(treat, s)]
            rb, rt = [rng.choice(b) for _ in b], [rng.choice(t) for _ in t]
            if median(rb) > 0 and median(rt) > 0:
                rs.append(ratio(s, rb, rt))
        if rs:
            boots.append(geo(rs))
    boots.sort()
    low, high = boots[int(0.025 * len(boots))], boots[min(len(boots) - 1, int(0.975 * len(boots)))]
    better = (low > 1) if higher else (high < 1)
    worse = (high < 1) if higher else (low > 1)
    planned = spec.get('planned', {}).get('seeds', 3)
    runs = min(min(len(values[(base, s)]), len(values[(treat, s)])) for s in seeds)
    return {'seeds': len(seeds), 'planned_seeds': planned, 'min_runs_per_arm': runs,
            'ratio': round(point, 4), 'speedup': round(1 / point, 3) if not higher else None,
            'interval': [round(low, 4), round(high, 4)],
            'per_seed': {s: round(ratio(s, values[(base, s)], values[(treat, s)]), 4) for s in seeds},
            'verdict': 'shown' if better and runs >= 3 else 'worse' if worse and runs >= 3 else
                       'underpowered' if runs < 3 or len(seeds) < planned else 'not shown'}


def analyze(spec, rows, seed=0):
    rng = random.Random(seed)
    result = (accuracy if spec['measure'] == 'accuracy' else continuous)(spec, rows, rng)
    return {'study': spec['id'], 'measure': spec['measure'], 'baseline_arm': spec['baseline_arm'],
            'treatment_arm': spec['treatment_arm'], **result}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('spec', nargs='?', type=Path)
    ap.add_argument('rows', nargs='*', type=Path)
    ap.add_argument('--json', type=Path)
    ap.add_argument('--sample-size', nargs=2, type=float, metavar=('P_OFF', 'P_ON'))
    ap.add_argument('--alpha', type=float, default=0.05)
    ap.add_argument('--power', type=float, default=0.8)
    a = ap.parse_args()
    if a.sample_size:
        print(sample_size(*a.sample_size, a.alpha, a.power))
        return
    if not a.spec or not a.rows:
        ap.error('give SPEC and ROWS, or --sample-size')
    spec = json.loads(a.spec.read_text())
    analyses = spec['analyses'] if 'analyses' in spec else [spec]
    results = [analyze({**spec, **x, 'id': f"{spec['id']}:{x.get('name', x.get('metric', x['measure']))}"}, load_rows(a.rows))
               for x in analyses]
    for r in results:
        print(json.dumps(r))
    if a.json:
        a.json.write_text(json.dumps(results, indent=1) + '\n')


if __name__ == '__main__':
    main()
