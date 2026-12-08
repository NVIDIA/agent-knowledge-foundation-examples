# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-run: old hosted Nemotron Parse (NeMo Retriever SDK) vs nemotron-3.5-parse on synthetic documents with known text."""
import base64
import difflib
import io
import json
import os
import re
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from nemo_retriever.operators.extract.parse.nemotron_parse import nemotron_parse_pages

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
F = lambda s: ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', s)


def page(w, h):
    img = Image.new('RGB', (w, h), 'white'); return img, ImageDraw.Draw(img)


docs = {}
img, d = page(1400, 300)
note = ['SYNTHETIC SUPPLIER NOTE N1', 'Shipment cut from 16 to 12 items next week.', 'Planning note only. Not a real supplier confirmation.']
for i, t in enumerate(note): d.text((30, 30 + i * 80), t, fill='black', font=F(34))
docs['note'] = (img, note, [])
img, d = page(1600, 520)
memo = ['Allocation policy memo (draft for review)', 'Installation orders release whole complete kits only.',
        'Hold back one complete kit per installation order as a commissioning spare.', 'Spare-parts orders release ready units as loose components.',
        'Expedite option: four extra items before 2026-11-02 for USD 40, not booked.', 'Owner: planning team. Version 3, effective 2026-10-26.']
for i, t in enumerate(memo): d.text((30, 30 + i * 78), t, fill='black', font=F(32))
docs['memo'] = (img, memo, [])
img, d = page(1400, 420)
rows = [['Site', 'Stock', 'Orders due', 'Current plan'], ['north', '4', '10', '4'], ['south', '2', '10', '4'], ['west', '5', '8', '4']]
xs = [30, 380, 680, 1000, 1370]
for r, row in enumerate(rows):
    y = 30 + r * 90
    for c, cell in enumerate(row): d.text((xs[c] + 15, y + 22), cell, fill='black', font=F(34))
    d.line([(xs[0], y), (xs[-1], y)], fill='black', width=2)
d.line([(xs[0], 30 + 4 * 90), (xs[-1], 30 + 4 * 90)], fill='black', width=2)
for x in xs: d.line([(x, 30), (x, 30 + 4 * 90)], fill='black', width=2)
docs['table'] = (img, [' '.join(r) for r in rows], [r for r in rows[1:]])
img, d = page(1600, 360)
form = [('Purchase order', 'PO-202'), ('Kit', 'install-b'), ('Site', 'lakeside'), ('Ready FRAME', '13'), ('Ready HUB', '7'), ('Ready SENSOR', '5')]
for i, (k, v) in enumerate(form):
    x = 30 if i % 2 == 0 else 820; y = 30 + (i // 2) * 100
    d.text((x, y), k + ':', fill='black', font=F(32)); d.text((x + 330, y), v, fill='black', font=F(32))
docs['form'] = (img, [f'{k}: {v}' for k, v in form], [[k, v] for k, v in form])
img, d = page(1500, 560)
dense = [f'{i:02d}  SKU-{100 + i * 7}  qty {3 * i + 2}  lot L{2026 + i}-{i * 13 % 97:02d}  due 2026-11-{(i % 9) + 1:02d}' for i in range(1, 15)]
for i, t in enumerate(dense): d.text((30, 20 + i * 37), t, fill='black', font=F(22))
docs['dense'] = (img, dense, [t.split() for t in dense])


def b64(img):
    buf = io.BytesIO(); img.save(buf, format='PNG'); return base64.b64encode(buf.getvalue()).decode()


def env(name):
    if os.environ.get(name):
        return os.environ[name]
    dotenv = Path(__file__).resolve().parents[3] / '.env'  # repository root
    for line in (dotenv.read_text().splitlines() if dotenv.exists() else []):
        if line.strip().startswith(name + '='):
            return line.split('=', 1)[1].strip().strip('"').strip("'")


def sdk_parse(img, url, key, model=None):
    kw = {'nemotron_parse_model': model} if model else {}
    frame = nemotron_parse_pages(pd.DataFrame([{'page_image': {'image_b64': b64(img)}, 'page_number': 1}]),
                                 invoke_url=url, api_key=key, request_timeout_s=90, extract_text=True, extract_tables=True, **kw)
    parts = []
    for rec in frame.to_dict('records'):
        for k, v in rec.items():
            if k in ('page_image', 'metadata', 'page_number') or k.endswith(('_b64', 'error')):
                continue
            if isinstance(v, str) and v.strip():
                parts.append(v)
            elif isinstance(v, list):
                parts += [x.get('text', '') for x in v if isinstance(x, dict) and x.get('text')]
    return '\n'.join(dict.fromkeys(p.strip() for p in parts if p.strip()))


def old_parse(img):
    return sdk_parse(img, 'https://integrate.api.nvidia.com/v1/chat/completions', env('NV_DEV_KEY'))


def new_parse_sdk(img):
    return sdk_parse(img, env('NVIDIA_INFERENCE_ENDPOINT').rstrip('/') + '/chat/completions', env('NVIDIA_INFERENCE_API_KEY'),
                     'nvidia/nvidia/nemotron-3.5-parse')


def new_parse(img):
    body = {'model': 'nvidia/nvidia/nemotron-3.5-parse', 'max_tokens': 2000,
            'messages': [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + b64(img)}}]}]}
    req = Request(env('NVIDIA_INFERENCE_ENDPOINT').rstrip('/') + '/chat/completions', json.dumps(body).encode(),
                  {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + env('NVIDIA_INFERENCE_API_KEY')})
    with urlopen(req, timeout=120) as r:
        return json.load(r)['choices'][0]['message']['content']


clean = lambda s: re.sub(r'\s+', ' ', re.sub(r'<[^>]*>|[|*#`]|\\', ' ', s)).strip().lower()
toks = lambda s: re.findall(r'[a-z0-9]+(?:[-.][a-z0-9]+)*', s.lower())


def score(text, truth, cells):
    out, gt = clean(text), clean('\n'.join(truth))
    ot = toks(out); pool = list(ot)
    hit = 0
    for t in toks(gt):
        if t in pool: pool.remove(t); hit += 1
    nums = [t for t in toks(gt) if re.search(r'\d', t)]
    lines = [clean(l) for l in re.split(r'\n|<class_[^>]*>|\|\s*\n', text) if clean(l)]
    rows_ok = sum(any(all(c.lower() in toks(l) or c.lower() in l for c in cell) for l in lines) for cell in cells)
    return {'word_recall': round(hit / max(1, len(toks(gt))), 3),
            'number_recall': round(sum(n in ot for n in nums) / max(1, len(nums)), 3),
            'char_similarity': round(difflib.SequenceMatcher(None, gt, out).ratio(), 3),
            'row_integrity': None if not cells else round(rows_ok / len(cells), 3)}


results = {}
for name, (img, truth, cells) in docs.items():
    img.save(OUT / f'{name}.png')
    for arm, fn in (('old:nemotron-parse (SDK)', old_parse), ('new:nemotron-3.5-parse (SDK v1.2 contract)', new_parse_sdk),
                 ('newbare:nemotron-3.5-parse (bare chat call)', new_parse)):
        t0 = time.monotonic()
        try:
            text = fn(img); s = score(text, truth, cells)
        except Exception as e:
            text, s = '', {'error': f'{type(e).__name__}: {str(e)[:120]}'}
        s['seconds'] = round(time.monotonic() - t0, 1)
        (OUT / f"{name}.{arm.split(':')[0]}.txt").write_text(text)
        results.setdefault(name, {})[arm] = s
        print(name, arm, s, flush=True)
(OUT / 'results.json').write_text(json.dumps(results, indent=1) + '\n')
