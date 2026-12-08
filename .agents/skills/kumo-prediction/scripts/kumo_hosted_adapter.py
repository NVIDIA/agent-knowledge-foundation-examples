#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Loopback adapter for the hosted Kumo model on build.nvidia.com (nvidia/kumo-relational).

kumo-relational-client posts to <url>/v1/predictions with no key; the hosted model takes the same request at
https://ai.api.nvidia.com/v1/structured-data/nvidia/kumo-relational/predictions with a Bearer key. This adapter
listens on 127.0.0.1, forwards that one route and adds the key, so the client runs unchanged. It drops
inference.inference_config, which client 1.0.2 fills and the hosted model rejects. Standard library only.

    from kumo_hosted_adapter import HostedRouteAdapter
    with HostedRouteAdapter(os.environ['NVIDIA_API_KEY'], HOSTED_URL) as route:
        with RelationalClient(url=route.url, timeout=300, max_retries=0) as client:
            frame = client.relational(graph).predict(PQL, ids, anchor_time=anchor, run_mode='fast')
        print(route.calls)   # status and seconds per hosted call, for the receipt
"""
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

HOSTED_URL = 'https://ai.api.nvidia.com/v1/structured-data/nvidia/kumo-relational'


class _Handler(BaseHTTPRequestHandler):
    """Translate the client's deployment-local Universal TFM routes to the API Catalog route."""

    def log_message(self, *args):
        return

    def _send(self, status, body, content_type='application/json'):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == '/v1/health/ready':
            self._send(200, b'{"status": "ready"}')  # synthetic: not evidence that the hosted service is ready
        elif self.path == '/v1/models':
            self._send(200, b'{"data": [{"id": "kumo-relational"}]}')
        else:
            self._send(404, b'{"detail": "unsupported loopback route"}')

    def do_POST(self):
        length = int(self.headers.get('Content-Length', '0'))
        if self.path != '/v1/predictions' or not 0 < length <= self.server.max_bytes:
            self._send(404 if self.path != '/v1/predictions' else 413, b'{"detail": "unsupported or oversized request"}')
            return
        try:  # kumo-relational-client 1.0.2 fills inference.inference_config, which the hosted model rejects (HTTP 400)
            body = json.loads(self.rfile.read(length))
            body.get('inference', {}).pop('inference_config', None)
        except (ValueError, AttributeError):
            self._send(400, b'{"detail": "the request body is not a JSON object"}')
            return
        request = urllib.request.Request(self.server.hosted_url + '/predictions', json.dumps(body).encode(), method='POST',
                                         headers={'Authorization': f'Bearer {self.server.api_key}', 'Accept': 'application/json',
                                                  'Content-Type': 'application/json'})
        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=self.server.timeout) as response:
                body, status, kind = response.read(), response.status, response.headers.get('Content-Type', 'application/json')
        except urllib.error.HTTPError as error:
            body, status, kind = error.read(), error.code, error.headers.get('Content-Type', 'application/json')
        except (urllib.error.URLError, OSError):
            self.server.calls.append({'status': 502})
            self._send(502, b'{"detail": "hosted Kumo transport failure"}')
            return
        self.server.calls.append({'status': status, 'seconds': round(time.monotonic() - started, 3)})
        self._send(status, body, kind)


class HostedRouteAdapter:
    """Loopback adapter for the API Catalog path and Bearer authentication; the key never leaves this process."""

    def __init__(self, api_key, hosted_url=HOSTED_URL, timeout=300, max_bytes=64 * 1024 * 1024):
        parsed = urlparse(hosted_url)
        if parsed.scheme not in ('https', 'http') or not parsed.hostname:
            raise ValueError('The hosted Kumo URL must be absolute')
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), _Handler)
        self.server.daemon_threads = True
        self.server.api_key, self.server.hosted_url = api_key, hosted_url.rstrip('/')
        self.server.timeout, self.server.max_bytes, self.server.calls = timeout, max_bytes, []

    @property
    def url(self):
        return f'http://127.0.0.1:{self.server.server_port}'

    @property
    def calls(self):
        return self.server.calls

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
