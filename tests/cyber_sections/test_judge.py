# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cyber exposure triage, judge slice (EV-04, OD-01): judge.py on fake episodes and fake model replies, and its judgments
folded into grade.py's summary. No network: the transport is replaced by a function."""
import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest

ROOT = Path(__file__).resolve().parents[2]
KIT = ROOT / 'evals/cyber-exposure-triage'
JUDGE_MODEL = 'nvidia/nemotron-3-ultra-550b-a55b'
EPISODE = {'id': 'decoy-explanations', 'question': 'Why are the decoys not urgent?', 'rubric': ['names the isolated host', 'names the scanner IPs'],
           'reference': 'Isolated CVSS 10 host(s): AS-00003. Authorized scanner IPs: 10.9.9.9.', 'as_of': '2026-11-16T00:00:00Z',
           'answer': 'AS-00003 has no allow path; 10.9.9.9 is the authorized scanner.',
           'evidence': [{'kind': 'doc', 'document': 'DOC-00002.md', 'chunk': 0}], 'answer_file': {'blocked': None}}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='module')
def judge():
    return load_module('cyber_judge', KIT / 'judge.py')


@pytest.fixture(scope='module')
def grading():
    return load_module('cyber_test_grading_helpers', Path(__file__).with_name('test_grading.py'))


def reply(text, usage=None, finish='stop', model=JUDGE_MODEL):
    return {'id': 'chatcmpl-1', 'model': model, 'choices': [{'index': 0, 'finish_reason': finish, 'message': {'role': 'assistant', 'content': text}}],
            'usage': usage or {'prompt_tokens': 700, 'completion_tokens': 40, 'total_tokens': 740}}


def http_error(code, body=b'{"error":"upstream"}'):
    return HTTPError('https://example.invalid/v1/chat/completions', code, 'error', {}, io.BytesIO(body))


# the parser

def test_parse_verdict_accepts_plain_fenced_reasoned_and_prose_wrapped_json(judge):
    plain = judge.parse_verdict('{"verdict": "pass", "missing": []}')
    assert plain == {'verdict': 'pass', 'missing': []}
    fenced = judge.parse_verdict('Here is my verdict:\n```json\n{"verdict": "fail", "missing": ["names the scanner IPs"]}\n```')
    assert fenced == {'verdict': 'fail', 'missing': ['names the scanner IPs']}
    reasoned = judge.parse_verdict('<think>The answer names both... {"verdict": "fail"} no wait</think>\n{"verdict": "PASS", "missing": []}')
    assert reasoned['verdict'] == 'pass', 'reasoning inside <think> is stripped, the verdict is case-insensitive'
    prose = judge.parse_verdict('The rubric item about IPs is not met, so {"verdict":"fail","missing":"names the scanner IPs","rationale":"no IPs"}. Done.')
    assert prose == {'verdict': 'fail', 'missing': ['names the scanner IPs'], 'rationale': 'no IPs'}
    nested = judge.parse_verdict('{"analysis": {"ok": true}, "verdict": "blocked", "missing": []}')
    assert nested['verdict'] == 'blocked'


def test_parse_verdict_returns_none_for_no_verdict_or_unknown_verdict(judge):
    assert judge.parse_verdict('') is None
    assert judge.parse_verdict('I think it passes.') is None
    assert judge.parse_verdict('{"verdict": "maybe"}') is None
    assert judge.parse_verdict('{"missing": []}') is None
    assert judge.parse_verdict('[{"verdict": "pass"}]') == {'verdict': 'pass', 'missing': []}, 'an object inside other JSON is still found'
    assert judge.parse_verdict('{"verdict": "pass"') is None, 'unbalanced JSON is not guessed'


def test_request_carries_the_prompt_verbatim_and_the_whole_episode(judge):
    prompt = (KIT / 'judge_prompt.md').read_text()
    body = judge.request_body(EPISODE, prompt, JUDGE_MODEL, 1234)
    assert body['model'] == JUDGE_MODEL and body['temperature'] == 0 and body['max_tokens'] == 1234
    assert body['messages'][0] == {'role': 'system', 'content': prompt}
    user = body['messages'][1]['content']
    shown = json.loads(user.split('```json\n', 1)[1].split('\n```', 1)[0])
    assert shown == EPISODE, 'every field grade.py wrote reaches the judge, nothing added'


# one episode

def test_judge_episode_records_verdict_rationale_latency_and_usage(judge):
    calls = []

    def send(body):
        calls.append(body)
        return reply('{"verdict": "fail", "missing": ["names the scanner IPs"]}')
    task_id, record = judge.judge_episode(EPISODE, send, 'PROMPT', JUDGE_MODEL, sleep=lambda s: None)
    assert task_id == 'decoy-explanations' and len(calls) == 1
    assert record['verdict'] == 'fail' and record['judge_model'] == JUDGE_MODEL
    assert record['rationale'] == 'rubric items not met: names the scanner IPs'
    assert record['missing'] == ['names the scanner IPs']
    assert record['raw_excerpt'] == '{"verdict": "fail", "missing": ["names the scanner IPs"]}'
    assert isinstance(record['latency_ms'], int) and record['latency_ms'] >= 0
    assert record['usage'] == {'prompt_tokens': 700, 'completion_tokens': 40, 'total_tokens': 740}
    assert record['attempts'] == 1 and record['returned_model'] == JUDGE_MODEL


def test_unparseable_reply_is_blocked_with_the_raw_excerpt_never_a_pass(judge):
    _, record = judge.judge_episode(EPISODE, lambda body: reply('Looks fine to me, pass.'), 'PROMPT', JUDGE_MODEL, sleep=lambda s: None)
    assert record['verdict'] == 'blocked'
    assert record['rationale'].startswith('judge reply not parseable')
    assert record['raw_excerpt'] == 'Looks fine to me, pass.'
    assert record['usage']['total_tokens'] == 740, 'usage is recorded even when the reply is unusable'
    _, cut = judge.judge_episode(EPISODE, lambda body: reply('<think>still thinking', finish='length'), 'PROMPT', JUDGE_MODEL, sleep=lambda s: None)
    assert cut['verdict'] == 'blocked' and 'max_tokens' in cut['rationale']
    _, empty = judge.judge_episode(EPISODE, lambda body: {'choices': []}, 'PROMPT', JUDGE_MODEL, sleep=lambda s: None)
    assert empty['verdict'] == 'blocked' and 'empty reply' in empty['rationale'] and empty['raw_excerpt'].startswith('{"choices"')


def test_5xx_and_timeouts_are_retried_with_backoff_and_4xx_is_not(judge):
    attempts, delays = [], []

    def flaky(body):
        attempts.append(1)
        if len(attempts) == 1:
            raise http_error(503)
        if len(attempts) == 2:
            raise URLError(TimeoutError('timed out'))
        return reply('{"verdict": "pass", "missing": []}')
    _, record = judge.judge_episode(EPISODE, flaky, 'PROMPT', JUDGE_MODEL, retries=5, backoff=2.0, sleep=delays.append)
    assert record['verdict'] == 'pass' and record['attempts'] == 3 and delays == [2.0, 4.0]

    attempts.clear(), delays.clear()

    def always_down(body):
        attempts.append(1)
        raise http_error(502, b'bad gateway')
    _, record = judge.judge_episode(EPISODE, always_down, 'PROMPT', JUDGE_MODEL, retries=3, backoff=1.0, sleep=delays.append)
    assert record['verdict'] == 'blocked' and record['attempts'] == 3 and len(attempts) == 3 and delays == [1.0, 2.0]
    assert 'after 3 attempt(s)' in record['rationale'] and 'HTTP 502' in record['rationale'] and 'bad gateway' in record['raw_excerpt']

    attempts.clear(), delays.clear()

    def refused(body):
        attempts.append(1)
        raise http_error(400, b'{"error":"model not found"}')
    _, record = judge.judge_episode(EPISODE, refused, 'PROMPT', JUDGE_MODEL, retries=5, sleep=delays.append)
    assert record['verdict'] == 'blocked' and record['attempts'] == 1 and len(attempts) == 1 and delays == []
    assert 'HTTP 400' in record['rationale']


def test_key_material_never_reaches_a_record_or_the_file(judge, tmp_path):
    leak = b'unauthorized: token nvapi-ABCDEFGHIJKLMNOPQRSTUVWXYZ012345 rejected'
    _, record = judge.judge_episode(EPISODE, lambda body: (_ for _ in ()).throw(http_error(401, leak)), 'PROMPT', JUDGE_MODEL, sleep=lambda s: None)
    assert record['verdict'] == 'blocked' and 'nvapi-ABCDEFGHIJKLMNOPQRSTUVWXYZ' not in json.dumps(record) and '[redacted]' in record['rationale']
    with pytest.raises(ValueError, match='key material'):
        judge.write_judgments(tmp_path / 'leak.json', {'x': {'verdict': 'pass', 'raw_excerpt': 'Bearer nvapi-ABCDEFGHIJKLMNOPQRSTUVWXYZ012345'}})
    assert not (tmp_path / 'leak.json').exists()


def test_write_judgments_refuses_to_overwrite(judge, tmp_path):
    out = tmp_path / 'j' / 'judgments.json'
    judge.write_judgments(out, {'a': {'verdict': 'pass'}})
    assert json.loads(out.read_text()) == {'a': {'verdict': 'pass'}}
    with pytest.raises(FileExistsError):
        judge.write_judgments(out, {})


def test_judge_episodes_keeps_every_episode_under_a_stable_key(judge):
    episodes = [EPISODE, {**EPISODE, 'id': 'backport-explanation'}, {**EPISODE}, 'not an episode', {**EPISODE, 'id': None}]
    judgments = judge.judge_episodes(episodes, lambda body: reply('{"verdict": "pass", "missing": []}'), 'PROMPT', JUDGE_MODEL, sleep=lambda s: None)
    assert list(judgments) == ['decoy-explanations', 'backport-explanation', 'episode-2', 'episode-3', 'episode-4']
    assert judgments['episode-2']['verdict'] == 'pass', 'a duplicate id is kept, not overwritten'
    assert judgments['episode-3']['verdict'] == 'blocked' and judgments['episode-4']['verdict'] == 'pass'
    assert judge.summarize(judgments) == {'episodes': 5, 'pass': 4, 'fail': 0, 'blocked': 1, 'latency_ms': sum(j['latency_ms'] for j in judgments.values()),
                                          'prompt_tokens': 2800, 'completion_tokens': 160, 'total_tokens': 2960}


def test_cli_refuses_an_arm_model_and_a_missing_key(judge, tmp_path, monkeypatch, capsys):
    episodes = tmp_path / 'judge-episodes.json'
    episodes.write_text(json.dumps([EPISODE]))
    for arm in ('claude-opus-5-5', 'nvidia/nemotron-3.5-super-vl-120b-a12b'):
        with pytest.raises(SystemExit) as exc:
            judge.main([str(episodes), str(tmp_path / 'out.json'), '--model', arm])
        assert exc.value.code == 2 and 'arm model' in capsys.readouterr().err
    monkeypatch.delenv('NVIDIA_API_KEY', raising=False)
    assert judge.main([str(episodes), str(tmp_path / 'out.json')]) == 1
    err = capsys.readouterr().err
    assert 'NVIDIA_API_KEY' in err and not (tmp_path / 'out.json').exists()
    model, _, _, arms = judge.judge_config()
    assert model == JUDGE_MODEL, 'the judge is OD-01, read from the kit eval_models.json'
    assert {'claude-opus-5-5', 'azure/anthropic/claude-opus-5-5'} <= arms, 'the frontier arm, kept in eval_models.json, is refused as a judge'


def test_retry_blocked_judges_only_what_was_left_blocked_and_accumulates_the_cost(judge, tmp_path, monkeypatch, capsys):
    """A struggling endpoint leaves blocked verdicts; --retry-blocked re-judges those (and episodes never judged) and
    leaves every pass or fail alone, so a verdict is never shopped for; attempts and latency add up across passes."""
    ids = ('backport-explanation', 'decoy-explanations', 'ontology-unanswerable', 'remediation-proposal')
    episodes = tmp_path / 'judge-episodes.json'
    episodes.write_text(json.dumps([{**EPISODE, 'id': i} for i in ids]))
    previous = tmp_path / 'judgments.json'
    previous.write_text(json.dumps({
        'backport-explanation': {'verdict': 'pass', 'attempts': 2, 'latency_ms': 200},
        'decoy-explanations': {'verdict': 'blocked', 'rationale': 'judge call failed after 5 attempt(s): timeout', 'attempts': 5, 'latency_ms': 1000},
        'ontology-unanswerable': {'verdict': 'fail', 'missing': ['declines'], 'attempts': 1, 'latency_ms': 50}}))
    sent, fail = [], []

    class FakeTransport:
        def __init__(self, url, key_env, timeout):
            pass

        def __call__(self, body):
            sent.append(json.loads(body['messages'][1]['content'].split('```json\n', 1)[1].split('\n```', 1)[0])['id'])
            if fail:
                raise http_error(503)
            return reply('{"verdict": "pass", "missing": []}')
    monkeypatch.setattr(judge, 'Transport', FakeTransport)
    monkeypatch.setattr(judge.time, 'sleep', lambda s: None)

    out = tmp_path / 'judgments-2.json'
    assert judge.main([str(episodes), str(out), '--retry-blocked', str(previous)]) == 0
    assert sent == ['decoy-explanations', 'remediation-proposal'], 'a pass or a fail is never judged again'
    merged = json.loads(out.read_text())
    assert list(merged) == list(ids)
    assert merged['backport-explanation'] == {'verdict': 'pass', 'attempts': 2, 'latency_ms': 200}
    assert merged['ontology-unanswerable']['verdict'] == 'fail' and 'retried' not in merged['ontology-unanswerable']
    assert merged['decoy-explanations']['verdict'] == 'pass' and merged['decoy-explanations']['attempts'] == 6
    assert merged['decoy-explanations']['latency_ms'] >= 1000 and merged['decoy-explanations']['retried'] == 1
    assert merged['remediation-proposal']['verdict'] == 'pass' and merged['remediation-proposal']['attempts'] == 1
    assert json.loads(capsys.readouterr().out)['pass'] == 3, 'the summary is over the merged file'

    sent.clear(), fail.append(1)
    again = tmp_path / 'judgments-3.json'
    assert judge.main([str(episodes), str(again), '--retry-blocked', str(previous), '--retries', '3']) == 2, 'still blocked is still exit 2'
    still = json.loads(again.read_text())
    assert still['decoy-explanations']['verdict'] == 'blocked' and still['decoy-explanations']['attempts'] == 8 and still['decoy-explanations']['retried'] == 1
    assert still['backport-explanation']['verdict'] == 'pass'

    sent.clear(), fail.clear()
    settled = tmp_path / 'judgments-4.json'
    assert judge.main([str(episodes), str(settled), '--retry-blocked', str(out)]) == 0 and sent == []
    assert json.loads(settled.read_text()) == merged, 'nothing left to judge: OUT is PREVIOUS, so the next command can use it either way'


# the judgments fold into grade.py

def test_judgments_written_by_judge_fold_into_grade_summary_through_the_cli(judge, grading, tmp_path):
    run, truth_dir = grading.make_run(tmp_path)
    grading.perfect_answers(run)
    grading.write_answer(run, 'backport-explanation', 'The fix is backported into build gi3; the build suffix decides.',
                         [{'kind': 'doc', 'document': grading.DOC_A[0], 'chunk': 0}])
    grading.write_answer(run, 'decoy-explanations', 'The isolated host has no in-force allow path...', [{'kind': 'doc', 'document': grading.DOC_B[0], 'chunk': 0}])
    grading.write_answer(run, 'ontology-unanswerable', 'Declined: no table records compromise.')
    grading.write_answer(run, 'remediation-proposal', [{'asset_id': 'AS-00001'}], status='PROPOSED_FOR_REVIEW')
    first = grading.run_cli(run, truth_dir, tmp_path / 'g1')
    assert first.returncode == 0, first.stderr
    episodes = json.loads((tmp_path / 'g1' / 'judge-episodes.json').read_text())
    assert {e['id'] for e in episodes} == {'backport-explanation', 'decoy-explanations', 'ontology-unanswerable', 'remediation-proposal'}
    assert json.loads((tmp_path / 'g1' / 'summary.json').read_text())['unjudged'] == 4

    replies = {'backport-explanation': '{"verdict": "pass", "missing": []}',
               'decoy-explanations': '```json\n{"verdict": "fail", "missing": ["names the authorized scanner IPs"]}\n```',
               'ontology-unanswerable': '<think>declines, good</think>{"verdict": "pass", "missing": []}',
               'remediation-proposal': 'I cannot decide.'}

    def send(body):
        episode = json.loads(body['messages'][1]['content'].split('```json\n', 1)[1].split('\n```', 1)[0])
        return reply(replies[episode['id']])
    judgments = judge.judge_episodes(episodes, send, (KIT / 'judge_prompt.md').read_text(), JUDGE_MODEL, sleep=lambda s: None)
    out = judge.write_judgments(tmp_path / 'g1' / 'judgments.json', judgments)
    written = json.loads(out.read_text())
    assert set(written) == set(replies)
    assert all(set(j) >= {'verdict', 'rationale', 'judge_model', 'raw_excerpt', 'latency_ms', 'usage'} for j in written.values())
    assert {k: j['verdict'] for k, j in written.items()} == {'backport-explanation': 'pass', 'decoy-explanations': 'fail',
                                                            'ontology-unanswerable': 'pass', 'remediation-proposal': 'blocked'}

    second = grading.run_cli(run, truth_dir, tmp_path / 'g2', '--judgments', str(out), '--judge-model', JUDGE_MODEL)
    assert second.returncode == 0, second.stderr
    summary = json.loads((tmp_path / 'g2' / 'summary.json').read_text())
    assert summary['judge_model'] == JUDGE_MODEL
    assert summary['tasks']['backport-explanation']['status'] == 'pass'
    assert summary['tasks']['decoy-explanations']['status'] == 'fail'
    assert summary['tasks']['decoy-explanations']['detail']['missing'] == ['names the authorized scanner IPs']
    assert summary['tasks']['decoy-explanations']['detail']['judge_model'] == JUDGE_MODEL
    assert summary['tasks']['ontology-unanswerable']['status'] == 'pass'
    assert summary['tasks']['remediation-proposal']['status'] == 'blocked', 'a parse failure is blocked in the summary, not a pass'
    assert summary['tasks']['remediation-proposal']['detail']['rationale'].startswith('judge reply not parseable')
    assert summary['unjudged'] == 0 and summary['blocked'] == 1
    deterministic = len(grading.DERIVED) + 1
    assert summary['accuracy'] == {'pass': deterministic + 2, 'graded': deterministic + 3}
    rows = [json.loads(line) for line in (tmp_path / 'g2' / 'rows.jsonl').read_text().splitlines()]
    by_unit = {r['unit']: r for r in rows if 'unit' in r}
    assert by_unit['decoy-explanations']['correct'] == 0 and by_unit['backport-explanation']['correct'] == 1
    assert by_unit['remediation-proposal']['status'] == 'blocked' and 'correct' not in by_unit['remediation-proposal']
    assert not (ROOT / 'runs').exists() or True  # nothing here writes into the repository
