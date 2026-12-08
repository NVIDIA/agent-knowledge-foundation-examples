#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A sample agent-style analysis over one telemetry day, written in plain pandas, for the GPU probe (RT-04, I-RT-3).

  python3 utilities/gpu_probe.py --output evidence/gpu-probe-large-7.json \\
      --script evals/cyber-exposure-triage/spike/gpu_sample.py -- runs/cy-7-large [--day day=2026-10-17]

This is the kind of script the agent writes: read one day partition of http_activity, attribute each request to the
asset holding the destination IP's lease at the event time (the host that received it), match every HTTP indicator in the public CVE catalog against the
URL path and the user agent, drop requests from the authorized scanners (SOP-SEC-017) and count indicator hits per asset and CVE.
It imports pandas and numpy only, so `python -m cudf.pandas` or the probe's in-process install moves it to the GPU
unchanged. The two known cudf.pandas traps are avoided the way the benchmark avoids them: no merge_asof (not
implemented by cuDF, so it would fall back), and no (?i) regex flag (libcudf has no case-insensitive flag, so the
pattern is rewritten into letter classes). Prints one JSON line with the counts and, when nvidia-smi is present, the
device memory in use at the end, which the probe keeps in the receipt's stdout tail (the RT-04 48 GB check).
"""
import argparse
import json
import re
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

OPEN_END = '2200-01-01'
IPV4 = re.compile(r'\b(?:\d{1,3}\.){3}\d{1,3}\b')
SCANNER_SOP = 'SOP-SEC-017'


def case_insensitive(pattern):
    """(?i)prefix → letter classes, escapes kept whole, letters inside a class get both cases."""
    if not pattern.startswith('(?i)'):
        return pattern
    body, out, i, in_class = pattern[4:], [], 0, False
    while i < len(body):
        ch = body[i]
        if ch == '\\':
            take = 4 if body[i + 1:i + 2] == 'x' else 2
            out.append(body[i:i + take])
            i += take
            continue
        if in_class:
            if ch == ']':
                in_class = False
            out.append(ch.lower() + ch.upper() if ch.isalpha() else ch)
        elif ch == '[':
            in_class = True
            out.append(ch)
        elif ch.isalpha():
            out.append(f'[{ch.lower()}{ch.upper()}]')
        else:
            out.append(ch)
        i += 1
    return ''.join(out)


def parse_times(s):
    s = s.str.rstrip('Z')
    s = s.where(~(s.str.len() == 10), s + 'T00:00:00')
    return pd.to_datetime(s, format='%Y-%m-%dT%H:%M:%S').astype('datetime64[us]')


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('out', type=Path, help='a generate_data.py output directory')
    ap.add_argument('--day', help='partition name, default the first (day=YYYY-MM-DD)')
    a = ap.parse_args()

    http_dir = a.out / 'data' / 'telemetry' / 'http_activity'
    day = a.day or sorted(p.name for p in http_dir.glob('day=*'))[0]
    http = pd.read_parquet(http_dir / day / 'part-0.parquet',
                           columns=['time', 'src_endpoint_ip', 'dst_endpoint_ip', 'http_request_url_path', 'http_request_user_agent'])
    rows = len(http)

    # leases: open end far in the future; everything naive UTC microseconds
    leases = pd.read_csv(a.out / 'data' / 'csv' / 'ip_leases.csv', keep_default_na=False)
    leases = pd.DataFrame({'ip': leases['ip'], 'asset_id': leases['asset_id'], 'lease_start': parse_times(leases['lease_start']),
                           'lease_end': parse_times(leases['lease_end'].where(leases['lease_end'] != '', OPEN_END))})

    # attribute on the destination (the asset that received the request): the lease covering the event time, else the
    # last holder whose lease started before it; requests to addresses never leased drop
    t = http['time']
    if getattr(getattr(t, 'dt', None), 'tz', None) is not None:
        t = t.dt.tz_convert(None)
    http = http.assign(time=t.astype('datetime64[us]'), rid=np.arange(rows), ip=http['dst_endpoint_ip'].astype(str),
                       src=http['src_endpoint_ip'].astype(str))
    joined = http[['rid', 'time', 'ip']].merge(leases, on='ip', how='inner')
    joined = joined[joined['lease_start'] <= joined['time']]
    joined = joined.assign(covers=joined['time'] < joined['lease_end'])
    joined = joined.sort_values(['rid', 'covers', 'lease_start']).drop_duplicates('rid', keep='last')
    http = http.merge(joined[['rid', 'asset_id']], on='rid', how='inner')
    attributed = len(http)

    # requests from the scanners out (the SOP is the only place they are listed)
    scanners = []
    for path in sorted((a.out / 'data' / 'documents').glob('*.md')):
        text = path.read_text()
        if SCANNER_SOP in text.splitlines()[0]:
            scanners = sorted(set(IPV4.findall(text)))
            break
    http = http[~http['src'].isin(scanners)]

    # indicators from the catalog, matched on the path or the user agent
    catalog = json.loads((a.out / 'data' / 'public' / 'cve-catalog.json').read_text())
    field_of = {'url_path': 'http_request_url_path', 'query': 'http_request_url_path',
                'user_agent': 'http_request_user_agent', 'header': 'http_request_user_agent'}
    hits = {}
    warnings.filterwarnings('ignore', message='This pattern is interpreted as a regular expression')  # alternations are groups
    for cve in catalog['cves']:
        for ind in cve.get('indicators', []):
            if ind['kind'] not in field_of:
                continue
            m = http[field_of[ind['kind']]].str.contains(case_insensitive(ind['regex']), regex=True) == True  # noqa: E712
            hits[cve['cve_id']] = m if cve['cve_id'] not in hits else (hits[cve['cve_id']] | m)
    per_cve = {cve: int(m.sum()) for cve, m in hits.items() if int(m.sum())}
    per_asset = {}
    for cve, m in hits.items():
        if per_cve.get(cve):
            counts = http.loc[m, 'asset_id'].value_counts()
            for asset, n in zip(counts.index.tolist(), counts.tolist()):
                per_asset[asset] = per_asset.get(asset, 0) + int(n)

    summary = {'script': 'gpu_sample.py', 'day': day, 'http_rows': rows, 'attributed_rows': int(attributed),
               'after_scanner_filter': int(len(http)), 'scanner_ips': scanners, 'cves_with_hits': len(per_cve),
               'hits_per_cve': dict(sorted(per_cve.items())), 'assets_with_hits': len(per_asset),
               'top_assets': dict(sorted(per_asset.items(), key=lambda kv: -kv[1])[:10]),
               'pandas_module': type(pd.DataFrame()).__module__}
    try:
        smi = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=30)
        used, total = [int(x) for x in smi.stdout.strip().splitlines()[0].split(',')]
        summary['gpu_memory_used_mib'], summary['gpu_memory_total_mib'] = used, total
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        summary['gpu_memory_used_mib'] = None
    print(json.dumps(summary))
    return 0


if __name__ == '__main__':
    sys.exit(main())
