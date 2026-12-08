#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Headline metrics for the urgent-remediation task: precision, recall, false-positive rate and missed share.

  python3.12 evals/cyber-exposure-triage/metrics.py FLAGGED.json URGENT.json     # two JSON lists of asset ids

Imported by grade.py (the agent's answer against the gold urgent set) and by baselines.py (a rule's flagged set against
the same gold), so both are scored by one definition. fp_rate = flagged non-urgent / flagged; missed = urgent not
flagged / urgent. A ratio whose denominator is zero is null. Standard library only.
"""
import json
import sys


def urgent_metrics(flagged, urgent):
    """Metrics of a flagged set against the urgent set. Both are iterables of asset ids; duplicates are ignored."""
    flagged, urgent = {str(x) for x in flagged}, {str(x) for x in urgent}
    hits = flagged & urgent
    ratio = lambda n, d: round(n / d, 4) if d else None
    return {'precision': ratio(len(hits), len(flagged)), 'recall': ratio(len(hits), len(urgent)),
            'fp_rate': ratio(len(flagged - urgent), len(flagged)), 'missed': ratio(len(urgent - flagged), len(urgent)),
            'flagged': len(flagged), 'urgent': len(urgent), 'true_positives': len(hits),
            'false_positives': sorted(flagged - urgent), 'missed_assets': sorted(urgent - flagged)}


def main(argv):
    if len(argv) != 3:
        print(__doc__.strip().splitlines()[2].strip(), file=sys.stderr)
        return 2
    with open(argv[1]) as f:
        flagged = json.load(f)
    with open(argv[2]) as f:
        urgent = json.load(f)
    print(json.dumps(urgent_metrics(flagged, urgent), indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
