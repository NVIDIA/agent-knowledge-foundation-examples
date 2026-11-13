#!/usr/bin/env python3
"""One configured model API call. No agent loop, tool registry or fallback."""
import argparse
import json
import os
from pathlib import Path
import time
from urllib.request import Request, urlopen

ROUTES = {'chat': '/chat/completions', 'embed': '/embeddings', 'rerank': '/rerank'}  # parse = chat with an image


def call(body, kind='chat'):
    if not isinstance(body, dict) or not isinstance(body.get('model'), str) or not body['model'].strip():
        raise ValueError('Specify an endpoint-supported model explicitly')
    started = time.monotonic()
    request = Request(os.environ['NVIDIA_INFERENCE_ENDPOINT'].rstrip('/') + ROUTES[kind],
                      json.dumps(body).encode(), {'Content-Type': 'application/json',
                      'Authorization': 'Bearer ' + os.environ['NVIDIA_INFERENCE_API_KEY']})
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
