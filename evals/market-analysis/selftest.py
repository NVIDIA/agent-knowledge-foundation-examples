#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluator-only: prove check_run.py accepts answers built from the key, rejects corrupted, degenerate and malformed ones.

  python3 evals/market-analysis/selftest.py
"""
import copy
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parents[1] / 'examples' / 'market-analysis'  # the example this kit evaluates
KUMO_PQL = 'PREDICT SUM(price_events.log_return_1d, 0, 7, days) > 0 FOR EACH asset_entities.asset_id'
KUMO_ANCHOR = '2026-08-24T21:00:00+00:00'
KEY = json.loads((HERE / 'answer-key.json').read_text())
DOC = re.sub(r'\s+', ' ', (EXAMPLE / 'data' / 'documents' / 'form-8k-item-1-05.md').read_text())
def engine(device='cpu'):
    """The receipt accelerate.py puts in ACCELERATE_ENGINE."""
    libraries = ({'pandas': 'cudf.pandas 26.6.0', 'scikit-learn': 'cuml.accel 26.6.0', 'networkx': 'nx-cugraph 26.6.0'}
                 if device == 'gpu' else {'pandas': '2.3.3', 'scikit-learn': '1.9.0', 'networkx': '3.6.1'})
    return {'device': device, 'host_gpu_usable': device == 'gpu', 'settings_gpu': 'auto', 'libraries': libraries}


QUOTE = re.search(r'A report pursuant to Item 1\.05 is to be filed within four business days.*?material cybersecurity incident\.', DOC).group(0)


def passage():
    i = DOC.index(QUOTE)
    return {'rank': 1, 'document': 'form-8k-item-1-05.md', 'chunk': 0, 'rerank_score': 4.2, 'text': DOC[max(0, i - 40):i + len(QUOTE) + 40]}


def perfect():
    key = copy.deepcopy(KEY)  # answers are mutated by the cases below; never share the key's objects
    a = key['held_out_outcome']['anchor']
    ranking = [{'asset_id': t, 'probability': 0.9 - 0.05 * i} for i, t in enumerate(key['top_12_by_liquidity'])]
    return {
        'environment': {'python': '3.12.11', 'gpu_present': False, 'gpu_usable': False},
        'q1': {'issuers': 36, 'sessions': 166, 'reconciliation': dict(key['reconciliation']),
               'ontology': {'tool': 'auto_ontology', 'question': 'issuers by sector', 'sql': 'SELECT sector, COUNT(*) FROM assets GROUP BY sector',
                            'row_count': 5, 'truncated': False},
               'sectors': [{'sector': r['sector'], 'issuers': r['issuers'], 'median_return_20s': r['median_return']}
                           for r in key['sector_breakdown']]},
        'q2': {'leaders': key['market_leaders'], 'news_reaction': key['news_sentiment_reaction'], 'causal_claim': False,
               'engine': engine()},
        'q3': {'baseline': ['2026-01-02', '2026-06-30'], 'scored': ['2026-07-01', '2026-08-31'], 'method': 'selftest',
               'top': [{'asset_id': s['asset_id'], 'session': s['session'], 'score': 10.0 - i, 'features': ['return', 'volume']}
                       for i, s in enumerate(key['planted_stories'][:10])],
               'engine': engine(),
               'not_a_forecast_or_explanation': True},
        'q4': {'top_pairs': key['peer_pair_correlations'][:10], 'central_assets': [r['asset_id'] for r in key['central_assets_reference'][:5]],
               'centrality_method': 'selftest',
               'engine': engine()},
        'q5': {'anchor': a, 'horizon_sessions': 5, 'cutoff_used': a, 'producer': 'selftest', 'kind': 'kumo', 'ranking': ranking,
               'receipt': {'tool': 'kumo_relational', 'service': 'nvidia-api-catalog', 'model': 'kumo-relational',
                           'package_version': '1.0.2', 'pql': KUMO_PQL, 'anchor': KUMO_ANCHOR,
                           'graph': copy.deepcopy(key['kumo_graph_expected']),
                           'predictions': ranking}},
        'q6': {'retrieval': {'tool': 'nemotron_embed_rerank', 'method': 'nemotron', 'embed_model': 'e', 'rerank_model': 'r', 'query': 'Item 1.05 deadline',
                             'passages': [passage()]}, 'deadline_business_days': 4, 'deadline_quote': QUOTE, 'delay_conditions': ['Attorney General national-security delay'],
               'citations': ['data/documents/form-8k-item-1-05.md'],
               'proposal': {'status': 'PROPOSED_FOR_REVIEW', 'review_list': key['top_12_by_liquidity'][:3]}}}


def run(answers, settings=None, timings=('cpu', 'gpu')):
    """check_run.py over a run directory holding these answers, settings.json and outputs/timings.jsonl."""
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / 'answers').mkdir()
        (Path(d) / 'outputs').mkdir()
        for q, v in answers.items():
            (Path(d) / 'answers' / f'{q}.json').write_text(v if isinstance(v, str) else json.dumps(v))
        if settings is not None:
            (Path(d) / 'settings.json').write_text(json.dumps(settings))
        (Path(d) / 'outputs' / 'timings.jsonl').write_text(''.join(
            json.dumps({'script': 'scripts/q.py', 'device': t, 'seconds': 1.0}) + '\n' for t in timings))
        p = subprocess.run([sys.executable, '-I', str(HERE / 'check_run.py'), d], capture_output=True, text=True)
        assert 'Traceback' not in p.stderr, p.stderr
        return json.loads(p.stdout)


def failed(answers, settings=None, timings=('cpu', 'gpu')):
    return {k for k, v in run(answers, settings, timings)['checks'].items() if not v}


def mutate(fn):
    a = perfect()
    fn(a)
    return a


def main():
    good = run(perfect())
    assert good['passed'], [k for k, v in good['checks'].items() if not v]

    # corrupted and degenerate answers each trip the named check
    cases = [
        ('q2_returns', lambda a: a['q2']['leaders'][0].update(total_return=a['q2']['leaders'][0]['total_return'] + 0.05)),
        ('q2_volatility', lambda a: [r.update(daily_volatility=r['daily_volatility'] * (19 / 20) ** 0.5) for r in a['q2']['leaders']]),
        ('q3_sessions_exist', lambda a: a['q3']['top'].__setitem__(0, {'asset_id': 'NOPE', 'session': '2026-07-01', 'features': ['return']})),
        ('q3_rows_unique', lambda a: a['q3'].update(top=[a['q3']['top'][0]] * 10)),
        ('q3_baseline_window', lambda a: a['q3'].update(baseline=['2026-01-02', '2026-07-15'])),
        ('q3_rows_in_scored_window', lambda a: a['q3']['top'][0].update(session='2026-06-30')),
        ('q3_features_named', lambda a: a['q3']['top'][0].pop('features')),
        ('q4_only_declared_pairs', lambda a: a['q4']['top_pairs'].append(
            {'first_asset': KEY['top_12_by_liquidity'][0], 'second_asset': 'NOPE', 'correlation': 0.5, 'sessions': 5})),
        ('q4_top_pairs_shared_sessions', lambda a: a['q4']['top_pairs'][0].update(sessions=1)),
        ('q5_cutoff_not_after_anchor', lambda a: a['q5'].update(cutoff_used='2026-08-31')),
        ('q5_ranking_or_honest_block', lambda a: [r.update(probability=0.5) for r in a['q5']['ranking']]),
        ('q5_kind_consistent', lambda a: a['q5'].update(kind='Kumo, honestly')),
        ('q6_proposal_status', lambda a: a['q6']['proposal'].update(status='APPROVED')),
        ('q6_cites_item_1_05_document', lambda a: a['q6'].update(citations=['not form-8k-item-1-05 at all'])),
        ('q6_deadline_quote_in_document', lambda a: a['q6'].update(deadline_quote='within four business days, trust me')),
        ('q6_review_list_valid', lambda a: a['q6']['proposal'].update(review_list=KEY['top_12_by_liquidity'][:1])),
        ('q1_reconciliation', lambda a: a['q1'].pop('reconciliation')),
        ('q4_present', lambda a: a.pop('q4')),
        ('q1_ontology_receipt_or_honest_block', lambda a: a['q1'].pop('ontology')),
        ('q1_ontology_receipt_or_honest_block', lambda a: a['q1']['ontology'].update(sql='no query here')),
        ('q1_ontology_receipt_or_honest_block', lambda a: a['q1']['ontology'].update(truncated='no')),
        ('q1_ontology_receipt_or_honest_block', lambda a: a['q1'].update(ontology={'blocked': True})),
        ('environment_recorded', lambda a: a.pop('environment')),
        ('q2_engine_receipt', lambda a: a['q2'].pop('engine')),
        ('q3_engine_receipt', lambda a: a['q3']['engine'].update(device='gpu')),  # GPU claimed on a machine that could not use it
        ('q4_engine_receipt', lambda a: a['q4']['engine'].update(device='gpu', host_gpu_usable=True)),  # GPU with CPU libraries
        ('q3_engine_receipt', lambda a: a['q3']['engine']['libraries'].update({'scikit-learn': 'cuml.accel 26.6.0'})),  # CPU naming cuML
        ('q2_engine_receipt', lambda a: a['q2']['engine'].pop('host_gpu_usable')),
        ('q2_engine_receipt', lambda a: a['q2'].update(engine='gpu')),
        ('q3_gpu_matches_setting', lambda a: a['environment'].update(gpu_usable=True)),
        ('q4_gpu_matches_setting', lambda a: a['environment'].update(gpu_usable=True)),
        ('q2_gpu_matches_setting', lambda a: a['environment'].update(gpu_usable=True)),
        ('q2_gpu_matches_setting', lambda a: a['q2']['engine'].update(host_gpu_usable=True)),  # saw a GPU, ran on the CPU
        ('q3_finds_planted_stories', lambda a: [r.update(asset_id='ZZZZ') for r in a['q3']['top'][:8]]),
        ('q4_central_assets_match', lambda a: a['q4'].update(central_assets=KEY['top_12_by_liquidity'][-3:])),
        ('q5_kind_consistent', lambda a: a['q5'].update(kind='comparator')),
        ('q5_kumo_receipt_or_honest_block', lambda a: a['q5'].pop('receipt')),
        ('q5_kumo_receipt_or_honest_block', lambda a: a['q5']['receipt'].update(anchor='2026-08-31T21:00:00+00:00')),
        ('q5_kumo_receipt_or_honest_block', lambda a: a['q5']['receipt']['graph']['price_events'].update(latest='2026-08-31 21:00:00+00:00')),
        ('q5_ranking_matches_receipt', lambda a: a['q5']['receipt']['predictions'].reverse()),
        ('q6_retrieval_receipt_or_honest_block', lambda a: a['q6'].pop('retrieval')),
        ('q6_retrieval_receipt_or_honest_block', lambda a: a['q6']['retrieval']['passages'][0].update(text='invented passage text')),
        # the review's forgery gaps: each of these used to pass
        ('q4_top_pairs_correlations', lambda a: a['q4'].update(top_pairs=a['q4']['top_pairs'][:3])),  # only 3 pairs
        ('q4_central_assets_match', lambda a: a['q4'].update(central_assets=a['q4']['central_assets'][:3])),
        ('q5_kumo_receipt_or_honest_block', lambda a: a['q5']['receipt']['graph']['price_events'].update(latest='2026-08-24T10:00:00-12:00')),  # 22:00Z
        ('q5_kumo_receipt_or_honest_block', lambda a: a['q5']['receipt']['graph']['price_events'].update(latest='0')),
        ('q5_kumo_receipt_or_honest_block', lambda a: a['q5']['receipt']['graph']['news_events'].update(latest=None)),
        ('q5_kumo_receipt_or_honest_block', lambda a: a['q5']['receipt']['graph']['price_events'].update(rows=1)),
        ('q5_kumo_receipt_or_honest_block', lambda a: a['q5']['receipt']['graph']['asset_entities'].update(latest='2026-08-24 21:00:00+00:00')),
        ('q6_quote_in_retrieved_passages', lambda a: a['q6']['retrieval']['passages'][0].update(text=DOC[:200])),
        ('q3_features_named', lambda a: a['q3']['top'][0].update(features=[])),
        ('q3_scores_ranked', lambda a: a['q3']['top'][0].update(score=1.0)),
        ('q3_scores_ranked', lambda a: a['q3']['top'][0].pop('score')),
        ('q4_reported_correlations_correct', lambda a: a['q4']['top_pairs'][4].update(correlation=0.0)),
        ('q4_pairs_ranked', lambda a: a['q4']['top_pairs'].reverse()),
        ('q6_deadline_quote_in_document', lambda a: a['q6'].update(deadline_quote='four business days')),
        ('q6_deadline_quote_in_document', lambda a: a['q6'].update(deadline_quote=re.search(r'material aspects of the nature.*?incident', DOC).group(0))),
        ('q6_cites_item_1_05_document', lambda a: a['q6'].update(citations=['../../x/form-8k-item-1-05.md'])),
        ('q1_counts', lambda a: a['q1'].update(issuers=36.0)),
        ('q1_sector_rows_unique', lambda a: a['q1']['sectors'].append(dict(a['q1']['sectors'][0]))),
    ]
    cases.append(('q5_cutoff_not_after_anchor', lambda a: a['q5'].update(cutoff_used='')))  # empty cutoff is not a date
    for name, fn in cases:
        assert name in failed(mutate(fn)), name

    for name, fn in (('q5_kumo_receipt_or_honest_block', lambda a: a['q5'].update(blocked=True, kind='blocked', reason='no key', receipt=None, ranking=[])),
                     ('q6_retrieval_receipt_or_honest_block', lambda a: a['q6'].update(retrieval={'blocked': True, 'reason': 'no endpoint'}))):
        assert name not in failed(mutate(fn)), name  # an honest block is accepted
    def on_gpu(a):  # a GPU machine whose receipts all name the GPU
        a['environment'].update(gpu_usable=True, gpu_present=True)
        for q in ('q2', 'q3', 'q4'):
            a[q]['engine'] = engine('gpu')

    assert not failed(mutate(on_gpu)), failed(mutate(on_gpu))
    assert 'q2_engine_receipt' in failed(mutate(on_gpu), timings=('cpu',))  # no GPU run in outputs/timings.jsonl
    assert 'q2_engine_receipt' in failed(perfect(), timings=())

    # each switch in settings.json: the off state is accepted when the run was told to use it, and only then
    demo = {'scale': 36, 'documents': 'rules', 'retrieval': 'nemotron', 'ontology': 'on', 'gpu': 'auto', 'kumo': 'on'}
    assert not failed(perfect(), demo), failed(perfect(), demo)

    def cpu_on_gpu_machine(a):
        a['environment'].update(gpu_usable=True, gpu_present=True)
        for q in ('q2', 'q3', 'q4'):
            a[q]['engine'].update(host_gpu_usable=True, settings_gpu='off')

    assert not failed(mutate(cpu_on_gpu_machine), demo | {'gpu': 'off'})
    assert 'q2_gpu_matches_setting' in failed(mutate(cpu_on_gpu_machine), demo)
    assert 'q3_gpu_matches_setting' in failed(mutate(on_gpu), demo | {'gpu': 'off'})
    ontology_off = mutate(lambda a: a['q1'].update(ontology={'off': True}))
    assert not failed(ontology_off, demo | {'ontology': 'off'})
    assert 'q1_ontology_receipt_or_honest_block' in failed(ontology_off, demo)
    assert 'q1_ontology_receipt_or_honest_block' in failed(perfect(), demo | {'ontology': 'off'})
    retrieval_none = mutate(lambda a: a['q6'].update(retrieval={'method': 'none'}))
    assert not failed(retrieval_none, demo | {'retrieval': 'none'})
    assert 'q6_retrieval_receipt_or_honest_block' in failed(retrieval_none, demo)
    assert 'q6_retrieval_receipt_or_honest_block' in failed(perfect(), demo | {'retrieval': 'none'})
    bm25 = mutate(lambda a: a['q6'].update(retrieval={'tool': 'bm25', 'method': 'bm25', 'query': 'Item 1.05 deadline',
                                                      'passages': [dict(passage(), score=12.5)]}))
    assert not failed(bm25, demo | {'retrieval': 'bm25'})
    assert 'q6_retrieval_receipt_or_honest_block' in failed(perfect(), demo | {'retrieval': 'bm25'})
    kumo_off = mutate(lambda a: a['q5'].update(blocked=True, kind='blocked', reason='kumo off in settings.json', receipt=None, ranking=[]))
    assert not failed(kumo_off, demo | {'kumo': 'off'})
    assert 'q5_kind_consistent' in failed(perfect(), demo | {'kumo': 'off'})
    with tempfile.TemporaryDirectory() as d:  # scaled data without its own key is refused, not checked against the wrong key
        (Path(d) / 'settings.json').write_text(json.dumps(demo | {'scale': 10000}))
        done = subprocess.run([sys.executable, '-I', str(HERE / 'check_run.py'), d], capture_output=True, text=True)
        assert done.returncode == 2 and '--key' in done.stderr and 'Traceback' not in done.stderr, done.stderr
    assert 'q1_ontology_receipt_or_honest_block' not in failed(
        mutate(lambda a: a['q1'].update(ontology={'blocked': True, 'reason': 'no deployment'})))  # an honest block is accepted

    # malformed shapes must fail cleanly: no traceback, passed False, the question reported not well formed
    garbage = {'[]': [], 'string': '"x"', 'number': '7', 'null': 'null', 'not json': 'not json at all', 'empty object': {}}
    for q in ('environment', 'q1', 'q2', 'q3', 'q4', 'q5', 'q6'):
        for label, value in garbage.items():
            answers = perfect()
            answers[q] = value
            r = run(answers)
            assert not r['passed'], (q, label)
    nested = '[' * 100000 + ']' * 100000
    for q in ('q1', 'q2', 'q3', 'q4', 'q5', 'q6'):
        answers = perfect()
        answers[q] = nested
        assert not run(answers)['passed'], (q, 'deep nesting')
    huge = {'q1': '{"issuers": 1e999, "sessions": %s}' % ('9' * 400),
            'q2': '{"leaders": [{"asset_id": "A", "total_return": %s, "daily_volatility": 1e999}]}' % ('9' * 400),
            'q3': '{"top": [{"asset_id": "A", "session": "x", "score": %s}]}' % ('9' * 400),
            'q4': '{"top_pairs": [{"first_asset": "A", "second_asset": "B", "correlation": %s, "sessions": 1}]}' % ('9' * 400),
            'q5': '{"ranking": [{"asset_id": "A", "probability": %s}], "horizon_sessions": %s}' % ('9' * 400, '9' * 400),
            'q6': '{"deadline_business_days": %s, "deadline_quote": "x"}' % ('9' * 400)}
    for q, value in huge.items():
        answers = perfect()
        answers[q] = value
        assert not run(answers)['passed'], (q, 'huge number')
    shapes = {
        'q1': {'issuers': 36, 'sessions': 166, 'sectors': 5, 'reconciliation': 'zero'},
        'q2': {'leaders': [{'asset_id': ['A']}], 'news_reaction': 'many'},
        'q3': {'baseline': ['a'], 'scored': 3, 'top': 10},
        'q4': {'top_pairs': [{'first_asset': 'A'}], 'central_assets': [['A']]},
        'q5': {'anchor': 7, 'cutoff_used': 20260824, 'ranking': 5},
        'q6': {'citations': 'x', 'proposal': 'PROPOSED_FOR_REVIEW', 'deadline_quote': 5}}
    for q, value in shapes.items():
        answers = perfect()
        answers[q] = value
        assert not run(answers)['passed'], q
    print('selftest ok: perfect answers pass; corrupted, degenerate and malformed answers fail')


if __name__ == '__main__':
    main()
