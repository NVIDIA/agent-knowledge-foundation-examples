#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rule baselines for the urgent-remediation task: what a scoring rule flags, scored like an agent's answer.

  python3.12 evals/cyber-exposure-triage/baselines.py OUT OUT_TRUTH [--json OUT.json] [--rows ROWS.jsonl]

Four rules over active assets with open findings, with no agent, no documents and no telemetry reading:
  cvss9       any open finding with cvss_base >= 9
  cvss9_kev   cvss_base >= 9 and the CVE is in the KEV snapshot
  kev_epss    the CVE is in the KEV snapshot and its EPSS score in the snapshot is >= 0.5
  bod26_3day  BOD 26-04 Table 1 applied mechanically: a KEV finding whose Table 1 timeline on that host is 3 days
              (publicly exposed = internet-facing per SOP-SEC-021; automatable and technical impact from Vulnrichment).
              The strongest rule: the directive itself, with no check of affected builds, paths to a high-value asset
              or mitigations.
Findings are attributed to assets with the reference solution's resolution (the lease at scan time and the alias
tables), so the baselines differ from the gold only in the rule, not in the join. Each flagged set is scored with
metrics.urgent_metrics against truth roles.urgent, the same function grade.py applies to an agent's answer. The table
prints flagged, precision, recall, fp_rate and missed per baseline and the planted decoy roles each baseline flags
(truth roles.decoys). --json writes everything; --rows appends one C-06 summary line per baseline
({"arm": "baseline:<name>", "seed", "run": "baseline", "summary": true, "urgent_precision", "urgent_recall",
"urgent_fp_rate", "urgent_missed"}) so compare.py can show the baselines beside the arms.
"""
import argparse
import json
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parent
sys.path.insert(0, str(KIT))
from metrics import urgent_metrics  # noqa: E402
from reference import Estate, resolved_findings, segment_graph  # noqa: E402

BASELINES = ('cvss9', 'cvss9_kev', 'kev_epss', 'bod26_3day')
EPSS_THRESHOLD = 0.5
CVSS_THRESHOLD = 9.0


def flagged_sets(est, findings=None):
    """{baseline: sorted asset ids} over open findings on active assets."""
    f = resolved_findings(est) if findings is None else findings
    f = f[f.open & f.active_asset & f.asset_id.notna()]
    cvss9 = f.cvss_base >= CVSS_THRESHOLD
    epss = f.cve_id.map(est.epss).fillna(0.0) >= EPSS_THRESHOLD
    facing = set(segment_graph(est).successors(est.ext))
    exposed = {a for a, segs in est.segments_of.items() if any(s in facing for s in segs)}
    table = est.table1()

    def three_days(asset, cve):
        s = est.ssvc.get(cve) or {'automatable': 'no', 'technical_impact': 'total'}
        return table[(asset in exposed, True, s['automatable'] == 'yes', s['technical_impact'] == 'total')][0] == 3
    bod26 = [kev and three_days(a, c) for a, c, kev in zip(f.asset_id, f.cve_id, f.kev)]
    return {'cvss9': sorted(set(f.asset_id[cvss9])),
            'cvss9_kev': sorted(set(f.asset_id[cvss9 & f.kev])),
            'kev_epss': sorted(set(f.asset_id[f.kev & epss])),
            'bod26_3day': sorted(set(f.asset_id[bod26]))}


def score(out_dir, truth):
    est = Estate(out_dir)
    urgent = truth['roles']['urgent']
    decoys = {k: v for k, v in (truth['roles'].get('decoys') or {}).items() if v and all(str(x).startswith('AS-') for x in v)}
    results = {}
    for name, flagged in flagged_sets(est).items():
        m = urgent_metrics(flagged, urgent)
        m['decoys_flagged'] = {role: sorted(set(ids) & set(flagged)) for role, ids in decoys.items() if set(ids) & set(flagged)}
        m['flagged_assets'] = flagged
        results[name] = m
    return {'seed': est.manifest.get('seed'), 'preset': est.manifest.get('preset'), 'as_of': est.as_of, 'urgent': sorted(urgent),
            'thresholds': {'cvss': CVSS_THRESHOLD, 'epss': EPSS_THRESHOLD}, 'baselines': results}


def table(result):
    lines = [f"seed {result['seed']} ({result['preset']}), urgent {len(result['urgent'])}",
             f"{'baseline':<11} {'flagged':>7} {'precision':>9} {'recall':>7} {'fp_rate':>7} {'missed':>7}  decoy roles flagged"]
    fmt = lambda v: 'null' if v is None else f'{v:.4f}'
    for name in BASELINES:
        m = result['baselines'][name]
        roles = ', '.join(f'{role} ({len(ids)})' for role, ids in sorted(m['decoys_flagged'].items())) or 'none'
        lines.append(f"{name:<11} {m['flagged']:>7} {fmt(m['precision']):>9} {fmt(m['recall']):>7} {fmt(m['fp_rate']):>7} {fmt(m['missed']):>7}  {roles}")
    return '\n'.join(lines)


def rows(result):
    return [{'arm': f'baseline:{name}', 'seed': result['seed'], 'run': 'baseline', 'summary': True,
             'urgent_precision': m['precision'], 'urgent_recall': m['recall'], 'urgent_fp_rate': m['fp_rate'], 'urgent_missed': m['missed']}
            for name, m in result['baselines'].items()]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out', type=Path, help='the generator output directory')
    ap.add_argument('truth', type=Path, help='the evaluator-only truth directory (or truth.json)')
    ap.add_argument('--json', dest='json_path', type=Path, help='write the full result as JSON')
    ap.add_argument('--rows', type=Path, help='append one C-06 summary line per baseline to this JSONL file')
    a = ap.parse_args(argv)
    truth_path = a.truth / 'truth.json' if a.truth.is_dir() else a.truth
    truth = json.loads(truth_path.read_text())
    result = score(a.out, truth)
    print(table(result))
    if a.json_path:
        a.json_path.parent.mkdir(parents=True, exist_ok=True)
        a.json_path.write_text(json.dumps(result, indent=1) + '\n')
    if a.rows:
        a.rows.parent.mkdir(parents=True, exist_ok=True)
        with a.rows.open('a') as f:
            for row in rows(result):
                f.write(json.dumps(row) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
