#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare graded runs arm by arm for each capability.

  python3 evals/provider-billing-integrity/compare.py OUT_DIR [OUT_DIR ...]

Each OUT_DIR is a grade.py output. For every capability (retrieval, ontology, gpu) the runs are grouped by the arm they recorded, and
only the tasks tagged with that capability in this kit's tasks.json ('measures') count. A repeat run is a separate OUT_DIR; accuracy is
pass / (pass + fail) over all repeats, and blocked and unjudged are shown beside it (health is not accuracy). With few tasks and
repeats the differences are directional, not significant.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    table = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    for d in sys.argv[1:]:
        s = json.loads((Path(d) / 'summary.json').read_text())
        for cap, arm in s['arms'].items():
            row = table[cap][arm]
            row['runs'] += 1
            for r in s['tasks'].values():
                if cap in r['measures']:
                    row[r['status']] += 1
    for cap, arms in table.items():
        print(f'\n{cap}\n| arm | runs | pass | fail | blocked | unjudged | accuracy |\n|---|---|---|---|---|---|---|')
        for arm, r in sorted(arms.items()):
            graded = r['pass'] + r['fail']
            acc = f"{r['pass'] / graded:.2f}" if graded else 'n/a'
            print(f"| {arm} | {r['runs']} | {r['pass']} | {r['fail']} | {r['blocked']} | {r['unjudged'] + r['missing']} | {acc} |")


if __name__ == '__main__':
    main()
