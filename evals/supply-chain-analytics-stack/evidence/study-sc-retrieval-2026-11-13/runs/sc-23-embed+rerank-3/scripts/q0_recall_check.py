# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent lexical check of retrieval recall: titles that occur once in the corpus (non-template documents)
versus the documents selected by q0_retrieve_docs.py. Pure Python, no model calls."""
import json, re
from collections import Counter
from pathlib import Path
RUN = Path(__file__).resolve().parents[1]
titles = {p.stem: p.read_text().splitlines()[0].lstrip('# ').strip() for p in sorted((RUN / 'data' / 'docs').glob('*.md'))}
tmpl = Counter(re.sub(r'\s*#\d+$', '', t) for t in titles.values())
unique = {d: t for d, t in titles.items() if tmpl[re.sub(r'\s*#\d+$', '', t)] == 1}
sel = json.load(open(RUN / 'outputs' / 'doc_retrieval.json'))['selected_docs']
res = {'backend': 'python stdlib (lexical title census)', 'template_families': {k: v for k, v in tmpl.items() if v > 1},
       'non_template_docs': unique, 'retrieved': sorted(sel), 'missed': sorted(set(unique) - set(sel)),
       'extra': sorted(set(sel) - set(unique))}
json.dump(res, open(RUN / 'outputs' / 'doc_recall_check.json', 'w'), indent=1)
print(json.dumps({k: res[k] for k in ('missed', 'extra')}), len(unique))
