# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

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


def test_trace_metrics_reads_claude_events(tmp_path):
    at = lambda s: f'2026-11-13T18:00:{s:06.3f}Z'
    assistant = lambda s, mid, blocks, **usage: {'type': 'assistant', 'timestamp': at(s), 'message': {
        'id': mid, 'role': 'assistant', 'content': blocks, 'usage': usage}}
    tool_use = lambda tid, name: {'type': 'tool_use', 'id': tid, 'name': name, 'input': {}}
    user = lambda s, tid, error: {'type': 'user', 'timestamp': at(s), 'message': {'role': 'user', 'content': [
        {'type': 'tool_result', 'tool_use_id': tid, 'content': 'x', 'is_error': error}]}}
    events = [{'type': 'system', 'subtype': 'init', 'model': 'test-model-1'},
              assistant(0, 'msg_1', [tool_use('t1', 'Read')],
                        input_tokens=10, output_tokens=20, cache_read_input_tokens=300, cache_creation_input_tokens=40),
              user(2, 't1', False),
              assistant(3, 'msg_2', [tool_use('t2', 'Bash')], output_tokens=5),  # two calls in parallel, one block per event
              assistant(3.1, 'msg_2', [tool_use('t3', 'Bash')], output_tokens=5),
              user(3.5, 't2', True),
              user(4.1, 't3', False),  # 1.0 s after its own call, not the last one's
              {'type': 'rate_limit_event', 'rate_limit_info': {'status': 'allowed'}},
              {'type': 'rate_limit_event', 'rate_limit_info': {'status': 'allowed_warning'}},  # served, near the limit
              {'type': 'rate_limit_event', 'rate_limit_info': {'status': 'rejected'}},
              assistant(5, 'msg_3', [{'type': 'text', 'text': 'done'}], output_tokens=7),
              {'type': 'result', 'subtype': 'success', 'total_cost_usd': 0.25, 'duration_ms': 6000, 'num_turns': 3,
               'usage': {'input_tokens': 10, 'output_tokens': 500, 'cache_read_input_tokens': 300, 'cache_creation_input_tokens': 40}}]
    trace = tmp_path / 'run-turn1.jsonl'
    trace.write_text('\n'.join(json.dumps(e) for e in events) + '\n')
    m = tm.metrics([trace])
    assert m['wall_clock_s'] == 6.0 and m['assistant_messages'] == 3 and m['tool_calls'] == 3 and m['tool_errors'] == 1
    assert m['tool_s'] == 3.5 and m['cost_usd'] == 0.25 and m['rate_limited'] == 1 and m['retries'] == 0  # 2.0 + 0.5 + 1.0
    assert m['tokens'] == {'input': 10, 'output': 500, 'cacheRead': 300, 'cacheWrite': 40, 'total': 850}  # the result's usage
    both = tm.metrics([trace, trace])
    assert both['turns'] == 2 and both['cost_usd'] == 0.5 and [t['tool_calls'] for t in both['per_turn']] == [3, 3]
    died = tmp_path / 'run-turn2.jsonl'  # no result event: wall clock from the messages, tokens once per message id
    died.write_text('\n'.join(json.dumps(e) for e in events[:-1] + [events[1]]) + '\n')
    d = tm.metrics([died])
    assert d['wall_clock_s'] == 5.0 and d['assistant_messages'] == 3 and d['tokens']['total'] == 382 and d['cost_usd'] == 0


def test_trace_metrics_reads_codex_events(tmp_path):
    events = [{'type': 'thread.started', 'thread_id': 't'}, {'type': 'turn.started'},
              {'type': 'item.completed', 'item': {'id': 'i1', 'type': 'command_execution', 'command': 'python3 scripts/q1.py',
                                                  'exit_code': 0, 'status': 'completed'}},
              {'type': 'item.completed', 'item': {'id': 'i2', 'type': 'command_execution', 'command': 'cat missing',
                                                  'exit_code': 1, 'status': 'failed'}},
              {'type': 'item.completed', 'item': {'id': 'i3', 'type': 'agent_message', 'text': 'done'}},
              {'type': 'turn.completed', 'usage': {'input_tokens': 1000, 'cached_input_tokens': 600, 'output_tokens': 50}},
              {'type': 'harness_run', 'harness': 'codex', 'wall_clock_s': 42.5, 'exit_code': 0}]  # run_agent.py's closing record
    trace = tmp_path / 'run-turn1.jsonl'
    trace.write_text('\n'.join(json.dumps(e) for e in events) + '\n')
    m = tm.metrics([trace])
    assert m['tool_calls'] == 2 and m['tool_errors'] == 1 and m['assistant_messages'] == 1
    assert m['tokens'] == {'input': 400, 'output': 50, 'cacheRead': 600, 'cacheWrite': 0, 'total': 1050}
    assert m['wall_clock_s'] == 42.5 and m['cost_usd'] == 0 and m['rate_limited'] == 0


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
    units_per_seed = spec.get('units_per_seed')  # a spec may declare its own unit count (e.g. cyber tasks per seed)
    for x in spec['analyses']:
        assert x['measure'] in ('accuracy', 'continuous')
        if x['measure'] == 'accuracy':
            if isinstance(units_per_seed, int):
                assert units_per_seed * len(spec['seeds']) >= us.sample_size(x['planned']['baseline'], x['planned']['treatment'])
            else:  # 16 checkpoints of each kind per seed with --checkpoints study
                assert '--checkpoints study' in spec['data']
                assert 16 * len(spec['seeds']) >= us.sample_size(x['planned']['baseline'], x['planned']['treatment'])
        else:
            assert x['direction'] in ('lower', 'higher')  # few repeats read 'underpowered', not wrong


CYBER_FIXTURES = ROOT / 'evals/cyber-exposure-triage/fixtures'
ATOF_SAMPLE, PI_SAMPLE = CYBER_FIXTURES / 'atof-sample.jsonl', CYBER_FIXTURES / 'pi-sample.jsonl'


def test_atof_fixture_parses_and_matches_the_pi_fixture():
    first = json.loads(ATOF_SAMPLE.read_text().splitlines()[0])
    assert first['kind'] == 'mark' and 'SYNTHETIC' in first['data']['note']  # the sample says it is synthetic, pending SP-02
    a = tm.atof_turn(ATOF_SAMPLE)
    assert a['wall_clock_s'] == pytest.approx(12.0) and a['tool_calls'] == 3 and a['tool_errors'] == 1 and a['tool_s'] == pytest.approx(2.4)
    assert a['llm_calls'] == 3 and a['assistant_messages'] == 3 and a['retries'] == 0 and a['rate_limited'] == 0
    assert a['tokens'] == {'input': 6200, 'output': 290, 'cacheRead': 0, 'cacheWrite': 0} and a['cost_usd'] == 0.0
    p = tm.turn(PI_SAMPLE)
    assert p['tool_calls'] == a['tool_calls'] and p['tool_errors'] == a['tool_errors'] and p['tool_s'] == pytest.approx(a['tool_s'])
    assert p['assistant_messages'] == a['llm_calls'] and p['tokens'] == a['tokens']
    m = tm.metrics([ATOF_SAMPLE])
    assert m['turns'] == 1 and m['tool_calls'] == 3 and m['llm_calls'] == 3 and m['tokens']['total'] == 6490 and m['tokens_source'] == 'atof'
    assert m['per_turn'][0]['format'] == 'atof' and set(m) >= {'wall_clock_s', 'tool_calls', 'tokens', 'cost_usd', 'rate_limited'}


def test_detect_format_and_the_format_flag(tmp_path):
    assert tm.detect_format(ATOF_SAMPLE) == 'atof' and tm.detect_format(PI_SAMPLE) == 'pi'
    with pytest.raises(ValueError):
        tm.detect_format(_write(tmp_path, 'other.jsonl', ['{"hello": 1}', 'not json']))
    pi_only = tm.metrics([PI_SAMPLE])
    assert pi_only['tokens_source'] == 'pi' and pi_only['tool_calls'] == 3 and pi_only['wall_clock_s'] == 11.0
    run = lambda *a: json.loads(subprocess.run([sys.executable, str(SHARED / 'trace_metrics.py'), *a], capture_output=True, text=True, check=True).stdout)
    assert run(str(ATOF_SAMPLE))['tokens_source'] == 'atof' and run('--format', 'pi', str(PI_SAMPLE))['tool_calls'] == 3
    assert run('--format', 'atof', str(ATOF_SAMPLE), str(PI_SAMPLE), '--format', 'auto')['turns'] == 1


def test_tokens_fall_back_to_pi_when_atof_has_no_usage(tmp_path):
    bare = [json.loads(l) for l in ATOF_SAMPLE.read_text().splitlines()]
    for e in bare:  # strip usage: a Relay gateway that saw no model traffic
        if e.get('category') == 'llm' and e.get('category_profile'):
            e['category_profile'].pop('annotated_response', None)
    atof = _write(tmp_path, 'run-atof.jsonl', [json.dumps(e) for e in bare])
    alone = tm.metrics([atof])
    assert alone['tokens_source'] == 'none' and alone['tokens']['total'] == 0 and alone['tool_calls'] == 3
    both = tm.metrics([atof, PI_SAMPLE])
    assert both['tokens_source'] == 'pi' and both['tokens']['total'] == 6490 and both['tokens'] == tm.metrics([PI_SAMPLE])['tokens']
    assert both['turns'] == 1 and both['tool_calls'] == 3 and both['llm_calls'] == 3 and both['wall_clock_s'] == 12.0  # counts from ATOF, not doubled
    assert [t['format'] for t in both['per_turn']] == ['atof', 'pi']
    with_usage = tm.metrics([ATOF_SAMPLE, PI_SAMPLE])
    assert with_usage['tokens_source'] == 'atof' and with_usage['tokens']['total'] == 6490


def test_atof_counts_cached_input_once(tmp_path):
    """Relay's prompt_tokens includes the cached part (a real run read 4.43M cached of 4.59M prompt tokens); the cached
    part is cacheRead only, so the total matches the same run's Pi trace instead of doubling."""
    end = lambda uid, usage: json.dumps({'kind': 'scope', 'scope_category': 'end', 'atof_version': '0.1', 'uuid': uid,
                                         'category': 'llm', 'category_profile': {'annotated_response': {'usage': usage}}})
    usage = {'prompt_tokens': 1000, 'completion_tokens': 10, 'cache_read_tokens': 900, 'cache_write_tokens': 0}
    trace = _write(tmp_path, 'run-atof.jsonl', [end('a', usage), end('b', {**usage, 'uncached_input_tokens': 40})])
    assert tm.atof_turn(trace)['tokens'] == {'input': 100 + 40, 'output': 20, 'cacheRead': 1800, 'cacheWrite': 0}


def _write(tmp_path, name, lines):
    p = tmp_path / name
    p.write_text('\n'.join(lines) + '\n')
    return p
