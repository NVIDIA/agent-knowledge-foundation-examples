#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One configured model API call. No agent loop, tool registry or fallback.

Adapted from the supply-chain analytics stack example (formerly analytics-stack-mvp): each kind's URL and model come from ../models.json, and the one key every endpoint takes
is NVIDIA_API_KEY (a build.nvidia.com key), sent as a Bearer token.
"""
import argparse
import json
import os
from pathlib import Path
import time
from urllib.request import Request, urlopen

MODELS = json.loads((Path(__file__).resolve().parent.parent / 'models.json').read_text())
KINDS = ('chat', 'embed', 'rerank')


def call(body, kind='chat'):
    if not isinstance(body, dict) or not isinstance(body.get('model'), str) or not body['model'].strip():
        raise ValueError('Specify an endpoint-supported model explicitly')
    key = os.environ.get('NVIDIA_API_KEY')
    if not key:
        raise RuntimeError('Set NVIDIA_API_KEY (a build.nvidia.com key)')
    started = time.monotonic()
    request = Request(MODELS[kind]['url'], json.dumps(body).encode(), {'Content-Type': 'application/json',
                      'Accept': 'application/json', 'Authorization': 'Bearer ' + key})
    with urlopen(request, timeout=120) as response:
        result = json.load(response)
    return {'requested_model': body['model'], 'returned_model': result.get('model'),
            'elapsed_ms': round((time.monotonic() - started) * 1000), 'request': body, 'response': result}


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:  # Never overwrite receipts; call() excludes authentication headers.
        json.dump(value, stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=KINDS)
    parser.add_argument('--request', type=Path, required=True, help='Native API JSON body, including model')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output path')
    try:
        save(args.output, call(json.loads(args.request.read_text()), args.kind))
        print(args.output)
    except Exception as exc:
        parser.exit(1, f'Model call not recorded: {type(exc).__name__}; no fallback.\n')
