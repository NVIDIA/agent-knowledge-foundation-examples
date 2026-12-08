# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cyber exposure triage, retrieval utility (RT-01): offline checks with a fake model call. No network."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.error

import pytest

ROOT = Path(__file__).resolve().parents[2]
UTILITIES = ROOT / 'examples/cyber-exposure-triage/utilities'
C05_FIELDS = {'tool', 'embed_model', 'rerank_model', 'embed_url', 'rerank_url', 'query', 'started_utc', 'seconds',
              'chunks_indexed', 'candidates', 'cache_hit', 'passages'}
PASSAGE_FIELDS = {'rank', 'document', 'chunk', 'doc_id', 'type', 'title', 'issued', 'supersedes', 'rerank_score',
                  'embed_similarity', 'text'}


def load_retrieve():
    spec = importlib.util.spec_from_file_location('cyber_retrieve', UTILITIES / 'retrieve.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.RETRY_SLEEP = 0
    return module


@pytest.fixture
def corpus(tmp_path):
    """A run-shaped tree: RUN/data/documents with a manifest, DOC-00002 superseding DOC-00001, DOC-00005 unlisted."""
    documents = tmp_path / 'run' / 'data' / 'documents'
    documents.mkdir(parents=True)
    texts = {
        'DOC-00001.md': '# Bulletin SB-2026-014 rev 1\n\nCVE-2026-1111 in the gateway appliance must be patched within 14 days.\n\n'
                        'Assets in environment E1 are exempt until the next maintenance window.\n\nContact the platform team.',
        'DOC-00002.md': '# Bulletin SB-2026-014 rev 2\n\nCVE-2026-1111 in the gateway appliance is now on the KEV list and must be '
                        'patched within 72 hours.\n\nThe E1 exemption from rev 1 is withdrawn.\n\nContact the platform team.',
        'DOC-00003.md': '# SOP HVA designation\n\nAn asset is a high value asset when its tier_code is T0.\n\n'
                        'The hva_designation column on business_services is advisory only.\n\n' + ('Long paragraph. ' * 200),
        'DOC-00004.md': '# Exception memo\n\nException EX-7 covers hosts gw-01 and gw-02 until 2026-09-30.\n\nIt does not cover KEV findings.',
        'DOC-00005.md': '# Public advisory\n\nVendor advisory for the gateway appliance, build 4.2.1 fixes the issue.',
    }
    for name, text in texts.items():
        (documents / name).write_text(text)
    manifest = {'documents': [
        {'doc_id': 'DOC-00001', 'type': 'bulletin', 'title': 'SB-2026-014 rev 1', 'issued': '2026-08-01', 'supersedes': None, 'file': 'DOC-00001.md'},
        {'doc_id': 'DOC-00002', 'type': 'bulletin', 'title': 'SB-2026-014 rev 2', 'issued': '2026-08-15', 'supersedes': 'DOC-00001', 'file': 'DOC-00002.md'},
        {'doc_id': 'DOC-00003', 'type': 'sop', 'title': 'HVA designation', 'issued': '2026-01-10', 'supersedes': None, 'file': 'DOC-00003.md'},
        {'doc_id': 'DOC-00004', 'type': 'exception_memo', 'title': 'EX-7', 'issued': '2026-07-01', 'supersedes': None, 'file': 'DOC-00004.md'},
    ]}
    (documents / 'manifest.json').write_text(json.dumps(manifest))
    return documents


class FakeModels:
    """Deterministic stand-in for models.call: vectors from keyword presence, rerank by a fixed rule."""

    def __init__(self, retrieve, rerank_shape='rankings'):
        self.retrieve = retrieve
        self.rerank_shape = rerank_shape
        self.embed_calls = []
        self.rerank_requests = []

    def vector(self, text):
        lower = text.lower()
        return [1.0, float('kev' in lower), float('72 hours' in lower), float('hva' in lower), float(len(text) > 1000)]

    def __call__(self, body, kind):
        assert 'Authorization' not in json.dumps(body)
        if kind == 'embed':
            assert body['model'] == self.retrieve.MODELS['embed']['model'] and len(body['input']) == 1
            assert body['input_type'] in ('passage', 'query')
            self.embed_calls.append(body['input_type'])
            return {'response': {'data': [{'embedding': self.vector(body['input'][0])}]}}
        if kind == 'rerank':
            assert body['model'] == self.retrieve.MODELS['rerank']['model'] and body['query']['text']
            self.rerank_requests.append(body)
            # best passage: the one that says 72 hours; then by length descending, so the order differs from the embed order
            scores = [(10.0 if '72 hours' in p['text'] else 0.0) + len(p['text']) / 10000 for p in body['passages']]
            if self.rerank_shape == 'rankings':
                return {'response': {'rankings': [{'index': i, 'logit': s} for i, s in enumerate(scores)], 'usage': {}}}
            return {'response': {'results': [{'index': i, 'relevance_score': s} for i, s in enumerate(scores)]}}
        raise AssertionError(kind)


def test_chunker_is_deterministic_and_splits_long_paragraphs(corpus):
    retrieve = load_retrieve()
    first, second = retrieve.chunks(corpus), retrieve.chunks(corpus)
    assert first == second and first
    assert all(len(c['text']) <= retrieve.MAX_CHARS for c in first)
    sop = [c for c in first if c['document'] == 'DOC-00003.md']
    assert len(sop) >= 3 and [c['chunk'] for c in sop] == list(range(len(sop)))
    assert ''.join(c['text'] for c in sop).count('Long paragraph.') == 200
    assert all(c['doc_id'] == 'DOC-00003' and c['type'] == 'sop' for c in sop)
    unlisted = [c for c in first if c['document'] == 'DOC-00005.md']
    assert unlisted and all(c[f] is None for c in unlisted for f in retrieve.MANIFEST_FIELDS)
    assert retrieve.corpus_key([c['text'] for c in first]) == retrieve.corpus_key([c['text'] for c in second])
    assert retrieve.corpus_key(['a', 'b']) != retrieve.corpus_key(['ab', ''])
    assert retrieve.corpus_key(['a'], 'model-x') != retrieve.corpus_key(['a'], 'model-y')


@pytest.mark.parametrize('shape', ['rankings', 'results'])
def test_passages_follow_rerank_order_with_manifest_fields_and_the_cache(corpus, shape):
    retrieve = load_retrieve()
    fake = FakeModels(retrieve, shape)
    cache_dir = corpus.parent.parent / 'outputs' / 'retrieval-cache'
    receipt = retrieve.retrieve('how fast must the KEV gateway CVE be patched', 4, 6, fake, corpus, cache_dir)
    assert set(receipt) == C05_FIELDS
    assert receipt['tool'] == 'nemotron_embed_rerank' and receipt['cache_hit'] is False
    assert receipt['embed_url'].startswith('https://') and receipt['rerank_url'].startswith('https://')
    assert 'Authorization' not in json.dumps(receipt) and 'Bearer' not in json.dumps(receipt)
    assert receipt['started_utc'].endswith('Z') and receipt['seconds'] >= 0
    assert receipt['chunks_indexed'] == len(retrieve.chunks(corpus)) and receipt['candidates'] == 6
    passages = receipt['passages']
    assert len(passages) == 4 and [p['rank'] for p in passages] == [1, 2, 3, 4]
    assert all(set(p) == PASSAGE_FIELDS for p in passages)
    scores = [p['rerank_score'] for p in passages]
    assert scores == sorted(scores, reverse=True)
    sent = [p['text'] for p in fake.rerank_requests[0]['passages']]
    assert all(p['text'] in sent for p in passages)
    top = passages[0]
    assert top['document'] == 'DOC-00002.md' and '72 hours' in top['text']
    assert (top['doc_id'], top['type'], top['title'], top['issued'], top['supersedes']) == (
        'DOC-00002', 'bulletin', 'SB-2026-014 rev 2', '2026-08-15', 'DOC-00001')
    chunks_indexed = receipt['chunks_indexed']
    assert fake.embed_calls.count('passage') == chunks_indexed and fake.embed_calls.count('query') == 1
    cached = list(cache_dir.glob('*.json'))
    assert len(cached) == 1 and cached[0].stem == retrieve.corpus_key([c['text'] for c in retrieve.chunks(corpus)])
    # second retrieve into the same outputs dir: only the query is embedded
    again = retrieve.retrieve('what is the HVA rule', 3, 6, fake, corpus, cache_dir)
    assert again['cache_hit'] is True
    assert fake.embed_calls.count('passage') == chunks_indexed and fake.embed_calls.count('query') == 2
    assert again['passages'][0]['rerank_score'] >= again['passages'][-1]['rerank_score']


def test_embed_retries_server_errors_then_gives_up(corpus):
    retrieve = load_retrieve()
    attempts = []

    def flaky(body, kind):
        attempts.append(kind)
        if len(attempts) < 3:
            raise urllib.error.HTTPError('https://example.invalid', 500, 'boom', {}, None)
        return {'response': {'data': [{'embedding': [1.0, 0.0]}]}}

    assert retrieve.embed(flaky, ['x'], 'passage') == [[1.0, 0.0]] and len(attempts) == 3

    def forbidden(body, kind):
        raise urllib.error.HTTPError('https://example.invalid', 403, 'nope', {}, None)

    with pytest.raises(urllib.error.HTTPError):
        retrieve.embed(forbidden, ['x'], 'passage')

    def down(body, kind):
        raise urllib.error.HTTPError('https://example.invalid', 503, 'down', {}, None)

    with pytest.raises(urllib.error.HTTPError):
        retrieve.embed(down, ['x'], 'passage')
    assert len(attempts) == 3  # the retry loop never swallowed a client error or a final server error


def test_cli_without_a_key_exits_blocked_and_writes_nothing(corpus):
    env = {k: v for k, v in os.environ.items() if k != 'NVIDIA_API_KEY'}
    output = corpus.parent.parent / 'receipts' / 'q07-retrieval.json'
    done = subprocess.run([sys.executable, str(UTILITIES / 'retrieve.py'), '--query', 'patch deadline', '--output', str(output),
                           '--documents', str(corpus)], capture_output=True, text=True, env=env)
    assert done.returncode == 1, done.stdout + done.stderr
    assert 'blocked' in done.stderr and 'no fallback' in done.stderr and 'NVIDIA_API_KEY' in done.stderr
    assert not output.exists() and not (corpus.parent.parent / 'outputs').exists()
    # an existing output path is refused before any call
    output.parent.mkdir(parents=True)
    output.write_text('{}')
    done = subprocess.run([sys.executable, str(UTILITIES / 'retrieve.py'), '--query', 'x', '--output', str(output),
                           '--documents', str(corpus)], capture_output=True, text=True, env=env)
    assert done.returncode == 2 and 'fresh output path' in done.stderr and output.read_text() == '{}'
