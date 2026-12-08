#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One configured model API call. No agent loop, tool registry or fallback.

The endpoint comes from the environment: build.nvidia.com with NVIDIA_API_KEY, the one key the example uses, or another
OpenAI-compatible endpoint when NVIDIA_INFERENCE_ENDPOINT and NVIDIA_INFERENCE_API_KEY are both set. The judge uses chat;
on build.nvidia.com rerank has its own URL (see the example's models.json), so the rerank route needs the second form.
"""
import argparse
import json
import os
from pathlib import Path
import time
from urllib.request import Request, urlopen

ROUTES = {'chat': '/chat/completions', 'embed': '/embeddings', 'rerank': '/rerank'}  # parse = chat with an image
BUILD = 'https://integrate.api.nvidia.com/v1'


def endpoint():
    """(base URL, key) from the environment; raises when neither form is set."""
    if os.environ.get('NVIDIA_INFERENCE_ENDPOINT') and os.environ.get('NVIDIA_INFERENCE_API_KEY'):
        return os.environ['NVIDIA_INFERENCE_ENDPOINT'], os.environ['NVIDIA_INFERENCE_API_KEY']
    if os.environ.get('NVIDIA_API_KEY'):
        return BUILD, os.environ['NVIDIA_API_KEY']
    raise RuntimeError('Set NVIDIA_API_KEY (a build.nvidia.com key), or NVIDIA_INFERENCE_ENDPOINT and '
                       'NVIDIA_INFERENCE_API_KEY for another OpenAI-compatible endpoint')


def call(body, kind='chat'):
    if not isinstance(body, dict) or not isinstance(body.get('model'), str) or not body['model'].strip():
        raise ValueError('Specify an endpoint-supported model explicitly')
    base, key = endpoint()
    started = time.monotonic()
    request = Request(base.rstrip('/') + ROUTES[kind], json.dumps(body).encode(),
                      {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key})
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
    parser.add_argument('kind', choices=ROUTES)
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
