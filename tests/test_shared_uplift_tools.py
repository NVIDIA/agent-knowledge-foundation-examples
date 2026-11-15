"""The shared study tools: verdicts from uplift_stats.py, efficiency from traces, benchmark rows, and the study specs."""
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT / 'evals/shared'
sys.path.insert(0, str(SHARED))
import uplift_stats as us  # noqa: E402
import trace_metrics as tm  # noqa: E402


def accuracy_rows(p_base, p_treat, seeds=5, units=16, runs=3, kind='retrieval', seed=1):
    rng, rows = random.Random(seed), []
    for s in range(seeds):
        for u in range(units):
            for arm, p in (('off', p_base), ('on', p_treat)):
                for r in range(runs):
                    rows.append({'arm': arm, 'seed': s, 'unit': f'q{u}', 'run': f'{arm}-{r}', 'kind': kind,
                                 'correct': int(rng.random() < p)})
    return rows


SPEC = {'id': 't', 'measure': 'accuracy', 'baseline_arm': 'off', 'treatment_arm': 'on', 'kind': 'retrieval',
        'planned': {'baseline': 0.7, 'treatment': 0.9}}


def test_sample_sizes_match_the_plan():
    assert [us.sample_size(a, b) for a, b in [(0, .9), (.6, .9), (.7, .9), (.8, .95), (.85, .95)]] == [6, 35, 65, 78, 143]
    assert us.mcnemar_exact(10, 0) == pytest.approx(2 / 1024)
    assert us.mcnemar_exact(0, 0) == 1.0


def test_accuracy_verdicts():
    shown = us.analyze(SPEC, accuracy_rows(0.5, 0.95))
    assert shown['verdict'] == 'shown' and shown['units'] == 80 and shown['interval'][0] > 0
    null = us.analyze(SPEC, accuracy_rows(0.8, 0.8))
    assert null['verdict'] == 'not shown' and null['units'] >= null['planned_units']
    assert us.analyze(SPEC, accuracy_rows(0.95, 0.5))['verdict'] == 'worse'
    few = us.analyze(SPEC, accuracy_rows(0.8, 0.8, seeds=1, units=10))
    assert few['verdict'] == 'underpowered'
    other_kind = us.analyze(SPEC, accuracy_rows(0.5, 0.95, kind='ontology'))
    assert other_kind['units'] == 0  # the spec's kind filters rows


def test_majority_over_repeats_counts_a_tie_as_wrong():
    rows = [{'arm': a, 'seed': 0, 'unit': 'q', 'run': r, 'kind': 'retrieval', 'correct': c}
            for a, r, c in [('off', 1, 1), ('off', 2, 0), ('on', 1, 1), ('on', 2, 1)]]
    r = us.analyze(SPEC, rows)
    assert (r['baseline'], r['treatment']) == (0.0, 1.0)


def test_continuous_ratio_needs_repeats_and_respects_direction():
    rng = random.Random(3)
    rows = [{'arm': arm, 'seed': s, 'run': i, 'metric': 'pipeline_s', 'value': base * (1 + rng.uniform(-.05, .05))}
            for s in range(3) for arm, base in (('cpu', 10.0), ('gpu', 2.5)) for i in range(5)]
    spec = {'id': 'g', 'measure': 'continuous', 'metric': 'pipeline_s', 'baseline_arm': 'cpu', 'treatment_arm': 'gpu',
            'direction': 'lower', 'planned': {'seeds': 3}}
    r = us.analyze(spec, rows)
    assert r['verdict'] == 'shown' and 3.5 < r['speedup'] < 4.5 and r['interval'][1] < 1
    one_run = [x for x in rows if x['run'] == 0]
    assert us.analyze(spec, one_run)['verdict'] == 'underpowered'
    assert us.analyze({**spec, 'direction': 'higher'}, rows)['verdict'] == 'worse'  # the same data read the other way


def test_trace_metrics_reads_pi_events(tmp_path):
    events = [{'type': 'session', 'id': 'x'},
              {'type': 'message_end', 'message': {'role': 'user', 'timestamp': 1_000}},
              {'type': 'message_end', 'message': {'role': 'assistant', 'timestamp': 2_000, 'usage': {
                  'input': 10, 'output': 20, 'cacheRead': 300, 'cacheWrite': 40, 'cost': {'total': 0.5}}}},
              {'type': 'tool_execution_end', 'durationMs': 1500, 'isError': False},
              {'type': 'tool_execution_end', 'durationMs': 500, 'isError': True},
              {'type': 'auto_retry_start', 'errorMessage': '429 {"type":"error"}'},
              {'type': 'message_end', 'message': {'role': 'assistant', 'timestamp': 61_000, 'usage': {'output': 5}}}]
    trace = tmp_path / 'run-turn1.jsonl'
    trace.write_text('\n'.join(json.dumps(e) for e in events) + '\nnot json\n')
    m = tm.metrics([trace])
    assert m['wall_clock_s'] == 60.0 and m['assistant_messages'] == 2 and m['tool_calls'] == 2 and m['tool_errors'] == 1
    assert m['tool_s'] == 2.0 and m['tokens']['total'] == 375 and m['cost_usd'] == 0.5 and m['rate_limited'] == 1


def test_benchmark_rows_for_market_and_provider(tmp_path):
    market = {'engine': 'gpu', 'issuers': 10000, 'tools': {'a': {'status': 'succeeded', 'warm_ms': [1.0, 2.0]},
                                                            'b': {'status': 'succeeded', 'warm_ms': [3.0, 4.0]}}}
    provider = {'runs': [{'providers': 1000, 'scan': {'cpu_seconds': 1.0, 'gpu_seconds': 0.5},
                          'related': {'cpu_seconds': 2.0, 'gpu_seconds': 1.0}}]}
    (tmp_path / 'm.json').write_text(json.dumps(market))
    (tmp_path / 'p.json').write_text(json.dumps(provider))
    run = lambda *a: [json.loads(l) for l in subprocess.run([sys.executable, str(SHARED / 'benchmark_rows.py'), *a],
                                                           capture_output=True, text=True, check=True).stdout.splitlines()]
    m = run('market', str(tmp_path / 'm.json'), '--seed', '7')
    assert {r['metric'] for r in m} == {'a_ms@10000', 'b_ms@10000', 'pipeline_ms@10000'} and len(m) == 6
    assert [r['value'] for r in m if r['metric'] == 'pipeline_ms@10000'] == [4.0, 6.0]
    p = run('provider', str(tmp_path / 'p.json'), '--seed', 'fixed')
    assert len(p) == 4 and {r['arm'] for r in p} == {'cpu', 'gpu'}


@pytest.mark.parametrize('spec_path', sorted((ROOT / 'evals/studies').glob('*.json')), ids=lambda p: p.stem)
def test_study_specs_are_complete_and_powered(spec_path):
    spec = json.loads(spec_path.read_text())
    assert spec['id'] == spec_path.stem and spec['written'] and spec['status'] and spec['question']
    assert {spec['baseline_arm'], spec['treatment_arm']} <= set(spec['arms'])
    if not (ROOT / 'examples' / spec['example']).is_dir():
        pytest.skip(f"{spec['example']} is not in this repository")  # e.g. the experiments repo before PR #17
    assert any(x.get('primary') for x in spec['analyses'])
    for x in spec['analyses']:
        assert x['measure'] in ('accuracy', 'continuous')
        if x['measure'] == 'accuracy':  # 16 checkpoints of each kind per seed with --checkpoints study
            assert '--checkpoints study' in spec['data']
            assert 16 * len(spec['seeds']) >= us.sample_size(x['planned']['baseline'], x['planned']['treatment'])
        else:
            assert x['direction'] in ('lower', 'higher')  # few repeats read 'underpowered', not wrong
