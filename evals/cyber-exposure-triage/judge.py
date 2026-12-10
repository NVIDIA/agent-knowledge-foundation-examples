#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Judge the rubric tasks of one graded run: judge-episodes.json in, judgments.json out.

  python3.12 evals/cyber-exposure-triage/judge.py EPISODES OUT [--model ID] [--url URL] [--prompt FILE]
                                                  [--retries N] [--timeout S] [--max-tokens N] [--retry-blocked PREVIOUS]

EPISODES is the judge-episodes.json that grade.py writes (one episode per rubric task: id, question, rubric, reference,
as_of, the agent's answer, its cited evidence and the rest of its answer file). Each episode goes to the judge model
through the OpenAI-compatible chat completions endpoint with judge_prompt.md, verbatim, as the system message and the
episode as the user message. The judge is nvidia/nemotron-3-ultra-550b-a55b (decision OD-01, the `judge` entry of the
kit's eval_models.json); it is never one of the arm models under test, and the script refuses to run with one. The key
is NVIDIA_API_KEY from the environment, sent as a bearer token and never printed, logged or written.

OUT is judgments.json in the shape grade.py --judgments reads: {task_id: {"verdict": "pass|fail|blocked", "rationale",
"judge_model", "raw_excerpt", "missing", "latency_ms", "usage", "attempts"}}. 5xx, 429 and timeouts are retried with
backoff; any other failure, and a reply whose JSON cannot be parsed into a verdict, becomes verdict "blocked" with the
raw excerpt, so a judge failure is counted apart from accuracy and is never a silent pass. A call that hangs costs the
whole --timeout while one that gets through answers in well under a minute, so on a struggling endpoint a short timeout
with more attempts (--timeout 90 --retries 12) does better than a long one. --retry-blocked PREVIOUS judges only the
episodes that PREVIOUS (an earlier judgments.json for the same EPISODES) left blocked or never judged, and writes OUT as
PREVIOUS with those records replaced; attempts and latency accumulate and `retried` counts the passes over the episode,
so the record shows what the verdict cost. A pass or fail in PREVIOUS is never judged again. Fold the verdicts in with
  grade.py RUN GOLD OUT_DIR --judgments judgments.json --judge-model nvidia/nemotron-3-ultra-550b-a55b
Standard library only (urllib), like the kit's other scripts.
"""
import argparse
import json
import os
import re
import socket
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

KIT = Path(__file__).resolve().parent
PROMPT = KIT / 'judge_prompt.md'
EXAMPLE_MODELS = KIT.parent.parent / 'examples' / 'cyber-exposure-triage' / 'models.json'
EVAL_MODELS = KIT / 'eval_models.json'
DEFAULT_MODEL = 'nvidia/nemotron-3-ultra-550b-a55b'
DEFAULT_URL = 'https://integrate.api.nvidia.com/v1/chat/completions'
DEFAULT_KEY_ENV = 'NVIDIA_API_KEY'
VERDICTS = ('pass', 'fail', 'blocked')
RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
EXCERPT = 600
# key material is never written: the same patterns smoke_run.py scans the evidence for
SECRET = re.compile(r'nvapi-[A-Za-z0-9_-]{10,}|sk-[A-Za-z0-9]{16,}|Bearer [A-Za-z0-9._-]{20,}')
THINK = re.compile(r'<think>.*?</think>', re.DOTALL)
FENCE = re.compile(r'```(?:json)?\s*(.*?)```', re.DOTALL)


def judge_config():
    """(model, url, key_env, arm model ids) from the kit's eval_models.json (the judge, the frontier arm) and the example's
    models.json (the Nemotron arm), with the OD-01 defaults when they are absent."""
    model, url, key_env, arms = DEFAULT_MODEL, DEFAULT_URL, DEFAULT_KEY_ENV, set()
    for path in (EXAMPLE_MODELS, EVAL_MODELS):
        try:
            models = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        judge = models.get('judge') if isinstance(models.get('judge'), dict) else {}
        model = judge.get('id') or model
        url = judge.get('url') or url
        key_env = judge.get('key_env') or key_env
        for arm in (models.get('agent_models') or {}).values():
            if isinstance(arm, dict):
                arms.update(v for k, v in arm.items() if k in ('id', 'route_model') and isinstance(v, str))
    return model, url, key_env, arms


def redact(text):
    return SECRET.sub('[redacted]', str(text))


def excerpt(text, n=EXCERPT):
    text = redact(text or '')
    return text if len(text) <= n else text[:n] + '…'


def user_message(episode):
    """The episode as the judge sees it: every field grade.py wrote, as JSON, nothing added or dropped."""
    shown = {k: episode.get(k) for k in ('id', 'question', 'rubric', 'reference', 'as_of', 'answer', 'evidence', 'answer_file')}
    return 'Episode to grade:\n\n```json\n' + json.dumps(shown, indent=2, ensure_ascii=False) + '\n```\n\nReply with the JSON verdict only.'


def request_body(episode, system_prompt, model, max_tokens):
    return {'model': model, 'temperature': 0, 'max_tokens': max_tokens,
            'messages': [{'role': 'system', 'content': system_prompt}, {'role': 'user', 'content': user_message(episode)}]}


def reply_text(response):
    """The assistant text of a chat completion, with any reasoning stripped; '' when the shape is unexpected."""
    try:
        message = response['choices'][0]['message']
    except (KeyError, IndexError, TypeError):
        return ''
    content = message.get('content') if isinstance(message, dict) else None
    if isinstance(content, list):  # content parts
        content = ''.join(part.get('text', '') for part in content if isinstance(part, dict))
    return THINK.sub('', content or '').strip()


def candidates(text):
    """JSON objects that might be the verdict: the whole text, each fenced block, then every top-level {...} span."""
    yield text
    for block in FENCE.findall(text):
        yield block.strip()
    depth, start = 0, None
    for i, ch in enumerate(text):
        if ch == '{':
            if depth == 0:
                start = i
            depth += 1
        elif ch == '}' and depth:
            depth -= 1
            if depth == 0 and start is not None:
                yield text[start:i + 1]
                start = None


def parse_verdict(text):
    """{"verdict", "missing", "rationale"?} from the judge's text, or None when no object with a known verdict is found.
    The last well-formed object wins when several appear (a model that reasons aloud often restates the verdict at the end)."""
    found = None
    for candidate in candidates(text or ''):
        try:
            obj = json.loads(candidate)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        verdict = obj.get('verdict')
        if not isinstance(verdict, str) or verdict.strip().lower() not in VERDICTS:
            continue
        missing = obj.get('missing')
        missing = [str(m) for m in missing] if isinstance(missing, list) else ([str(missing)] if missing else [])
        parsed = {'verdict': verdict.strip().lower(), 'missing': missing}
        for key in ('rationale', 'reason', 'explanation'):
            if isinstance(obj.get(key), str) and obj[key].strip():
                parsed['rationale'] = obj[key].strip()
                break
        found = parsed
    return found


def rationale_for(parsed):
    if parsed.get('rationale'):
        return parsed['rationale']
    if parsed['verdict'] == 'pass':
        return 'every rubric item satisfied' + (f"; judge noted: {'; '.join(parsed['missing'])}" if parsed['missing'] else '')
    if parsed['verdict'] == 'fail':
        return 'rubric items not met: ' + ('; '.join(parsed['missing']) if parsed['missing'] else 'none named by the judge')
    return 'the judge returned blocked' + (f": {'; '.join(parsed['missing'])}" if parsed['missing'] else '')


class Transport:
    """One chat completion over urllib with the key from the environment; the key never enters a message or a record."""

    def __init__(self, url, key_env, timeout):
        self.url, self.key_env, self.timeout = url, key_env, timeout
        self.key = os.environ.get(key_env)
        if not self.key:
            raise RuntimeError(f'set {key_env} in the environment (a build.nvidia.com key); it is never passed on the command line')

    def __call__(self, body):
        request = Request(self.url, json.dumps(body).encode(), {'Content-Type': 'application/json', 'Accept': 'application/json',
                                                                 'Authorization': 'Bearer ' + self.key})
        with urlopen(request, timeout=self.timeout) as response:
            return json.load(response)


class Retry(Exception):
    """A failure worth another attempt (5xx, 429, timeout, connection reset)."""


class Fatal(Exception):
    """A failure no retry will mend (4xx other than 429, a non-JSON body)."""


def classify(exc):
    """Re-raise exc as Retry or Fatal with a redacted message."""
    if isinstance(exc, HTTPError):
        try:
            body = exc.read().decode('utf-8', 'replace')
        except Exception:
            body = ''
        text = f'HTTP {exc.code}: {excerpt(body, 300)}'
        raise (Retry if exc.code in RETRY_STATUS else Fatal)(text) from None
    if isinstance(exc, (socket.timeout, TimeoutError)):
        raise Retry('timeout') from None
    if isinstance(exc, URLError):
        reason = exc.reason
        if isinstance(reason, (socket.timeout, TimeoutError)) or 'timed out' in str(reason).lower():
            raise Retry('timeout') from None
        raise Retry(f'connection failed: {redact(reason)}') from None
    if isinstance(exc, (ConnectionError, OSError)):
        raise Retry(f'connection failed: {redact(exc)}') from None
    if isinstance(exc, ValueError):
        raise Fatal(f'response is not JSON: {redact(exc)}') from None
    raise Fatal(f'{type(exc).__name__}: {redact(exc)}') from None


def call_with_retries(send, body, retries, backoff, sleep=time.sleep, log=None):
    """(response, attempts, error): the response of the first successful attempt, or None with the last error text."""
    error = None
    for attempt in range(1, retries + 1):
        try:
            return send(body), attempt, None
        except Exception as exc:  # noqa: BLE001 - every failure is classified, recorded and never raised past here
            try:
                classify(exc)
            except Retry as r:
                error = str(r)
                if log:
                    log(f'  attempt {attempt}/{retries} failed ({error}); retrying')
                if attempt < retries:
                    sleep(min(backoff * 2 ** (attempt - 1), 60))
                continue
            except Fatal as f:
                return None, attempt, str(f)
    return None, retries, error or 'no attempt made'


def judge_episode(episode, send, system_prompt, model, retries=5, backoff=2.0, max_tokens=4096, sleep=time.sleep, log=None):
    """One judgment record for one episode; every failure is a blocked verdict with the raw excerpt."""
    task_id = episode.get('id')
    started = time.monotonic()
    record = {'verdict': 'blocked', 'rationale': '', 'judge_model': model, 'raw_excerpt': '', 'missing': [],
              'latency_ms': None, 'usage': None, 'attempts': 0, 'returned_model': None}
    if episode.get('answer_file', {}).get('blocked') if isinstance(episode.get('answer_file'), dict) else False:
        # grade.py reports a blocked answer itself and never sends it here; if one arrives, do what the prompt says
        record.update(rationale=f"the agent's answer is blocked: {episode['answer_file']['blocked']}", latency_ms=0)
        return task_id, record
    response, attempts, error = call_with_retries(send, request_body(episode, system_prompt, model, max_tokens), retries, backoff, sleep, log)
    record.update(latency_ms=round((time.monotonic() - started) * 1000), attempts=attempts)
    if response is None:
        record['rationale'] = f'judge call failed after {attempts} attempt(s): {error}'
        record['raw_excerpt'] = excerpt(error)
        return task_id, record
    record['usage'] = response.get('usage') if isinstance(response.get('usage'), dict) else None
    record['returned_model'] = response.get('model')
    finish = None
    try:
        finish = response['choices'][0].get('finish_reason')
    except (KeyError, IndexError, TypeError, AttributeError):
        pass
    text = reply_text(response)
    record['raw_excerpt'] = excerpt(text if text else json.dumps(response)[:EXCERPT])
    parsed = parse_verdict(text)
    if parsed is None:
        why = 'empty reply' if not text else 'no JSON verdict in the reply'
        if finish == 'length':
            why += ' (reply cut off at max_tokens; raise --max-tokens)'
        record['rationale'] = f'judge reply not parseable: {why}'
        return task_id, record
    record.update(verdict=parsed['verdict'], missing=parsed['missing'], rationale=rationale_for(parsed))
    return task_id, record


def judge_episodes(episodes, send, system_prompt, model, log=None, **kw):
    """{task_id: judgment} for every episode; a missing or duplicate id is recorded under a stable key rather than dropped."""
    judgments = {}
    for n, episode in enumerate(episodes):
        if not isinstance(episode, dict):
            judgments[f'episode-{n}'] = {'verdict': 'blocked', 'rationale': 'episode is not an object', 'judge_model': model,
                                         'raw_excerpt': excerpt(json.dumps(episode)), 'missing': [], 'latency_ms': 0, 'usage': None, 'attempts': 0}
            continue
        task_id, record = judge_episode(episode, send, system_prompt, model, log=log, **kw)
        key = task_id if isinstance(task_id, str) and task_id and task_id not in judgments else f'episode-{n}'
        judgments[key] = record
        if log:
            usage = record.get('usage') or {}
            log(f"{key}: {record['verdict']} in {record['latency_ms']} ms, {record['attempts']} attempt(s), "
                f"tokens prompt={usage.get('prompt_tokens')} completion={usage.get('completion_tokens')}; {record['rationale'][:160]}")
    return judgments


def write_judgments(path, judgments):
    """judgments.json, refusing to overwrite and refusing to write key material."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f'{path} exists; choose a fresh output path')
    text = json.dumps(judgments, indent=2, ensure_ascii=False) + '\n'
    if SECRET.search(text):
        raise ValueError('refused to write judgments: key material found in the records')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def unsettled(episodes, previous):
    """The episodes an earlier judgments file left without a pass or fail: blocked, or never judged."""
    settled = {k for k, j in previous.items() if isinstance(j, dict) and j.get('verdict') in ('pass', 'fail')}
    return [e for e in episodes if not (isinstance(e, dict) and e.get('id') in settled)]


def merge_retry(previous, retried):
    """PREVIOUS with each re-judged record replaced; attempts and latency accumulate and `retried` counts the extra passes."""
    merged = dict(previous)
    for key, record in retried.items():
        before = previous.get(key) if isinstance(previous.get(key), dict) else {}
        merged[key] = {**record, 'attempts': (record.get('attempts') or 0) + (before.get('attempts') or 0),
                       'latency_ms': (record.get('latency_ms') or 0) + (before.get('latency_ms') or 0),
                       'retried': (before.get('retried') or 0) + 1}
    return merged


def summarize(judgments):
    counts = {v: sum(j.get('verdict') == v for j in judgments.values()) for v in VERDICTS}
    usage = [j.get('usage') or {} for j in judgments.values()]
    total = lambda k: sum(u.get(k) or 0 for u in usage)
    return {'episodes': len(judgments), **counts, 'latency_ms': sum(j.get('latency_ms') or 0 for j in judgments.values()),
            'prompt_tokens': total('prompt_tokens'), 'completion_tokens': total('completion_tokens'), 'total_tokens': total('total_tokens')}


def main(argv=None):
    model, url, key_env, arms = judge_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('episodes', type=Path, help='judge-episodes.json from grade.py')
    ap.add_argument('out', type=Path, help='judgments.json to write (must not exist)')
    ap.add_argument('--model', default=model, help=f'judge model id (default {model}, OD-01); never an arm model')
    ap.add_argument('--url', default=url, help='OpenAI-compatible chat completions URL')
    ap.add_argument('--prompt', type=Path, default=PROMPT, help='the judge prompt, sent verbatim as the system message')
    ap.add_argument('--retries', type=int, default=5, help='attempts per episode on 5xx, 429 and timeouts')
    ap.add_argument('--backoff', type=float, default=2.0, help='first retry delay in seconds; doubles each attempt, capped at 60')
    ap.add_argument('--timeout', type=float, default=180.0, help='seconds per request')
    ap.add_argument('--max-tokens', type=int, default=4096, help='completion budget; a reasoning judge needs room to think')
    ap.add_argument('--retry-blocked', type=Path, metavar='PREVIOUS', help='an earlier judgments.json for EPISODES: judge only what it left blocked '
                    'or unjudged and write OUT as PREVIOUS with those records replaced')
    a = ap.parse_args(argv)
    if a.model in arms:
        ap.error(f'{a.model} is an arm model under test; the judge must be a different model (OD-01)')
    if a.out.exists():
        ap.error(f'{a.out} exists; choose a fresh output path')
    try:
        episodes = json.loads(a.episodes.read_text())
    except (OSError, ValueError) as exc:
        ap.error(f'{a.episodes}: {exc}')
    if not isinstance(episodes, list):
        ap.error(f'{a.episodes} is not a list of episodes')
    previous = None
    if a.retry_blocked:
        try:
            previous = json.loads(a.retry_blocked.read_text())
        except (OSError, ValueError) as exc:
            ap.error(f'{a.retry_blocked}: {exc}')
        if not isinstance(previous, dict):
            ap.error(f'{a.retry_blocked} is not a judgments file')
        episodes = unsettled(episodes, previous)
    try:
        system_prompt = a.prompt.read_text()
    except OSError as exc:
        ap.error(f'{a.prompt}: {exc}')
    try:
        send = Transport(a.url, key_env, a.timeout)
    except RuntimeError as exc:
        print(f'refused: {exc}', file=sys.stderr)
        return 1
    log = lambda msg: print(msg, file=sys.stderr)
    log(f'judging {len(episodes)} episode(s) with {a.model} at {a.url}' + (f' ({len(previous)} already in {a.retry_blocked.name})' if previous is not None else ''))
    judgments = judge_episodes(episodes, send, system_prompt, a.model, log=log, retries=a.retries, backoff=a.backoff, max_tokens=a.max_tokens)
    if previous is not None:
        judgments = merge_retry(previous, judgments)
    try:
        write_judgments(a.out, judgments)
    except (FileExistsError, ValueError, OSError) as exc:
        print(f'refused: {exc}', file=sys.stderr)
        return 1
    summary = summarize(judgments)
    print(json.dumps({'judge_model': a.model, 'out': str(a.out), **summary}))
    return 0 if summary['blocked'] == 0 else 2


if __name__ == '__main__':
    sys.exit(main())
