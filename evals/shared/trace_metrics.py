#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Efficiency of an agent run from its harness trace: wall clock, turns, tool calls, LLM calls, tokens and cost.

  python3 evals/shared/trace_metrics.py TRACE [TRACE ...]                  # one run's turns, e.g. run-turn1.jsonl run-turn2.jsonl
  python3 evals/shared/trace_metrics.py RUN-atof.jsonl RUN-pi.jsonl        # NeMo Relay ATOF counts, tokens from Pi if ATOF has none
  python3 evals/shared/trace_metrics.py --format auto|pi|claude|codex|atof TRACE ...   # force a format (default: detect per file)

Reads the JSON event streams of the harnesses the examples run with, one file per turn: `pi --mode json`,
`claude -p --output-format stream-json --verbose` or `codex exec --json`, written by the harness itself or saved by
evals/shared/run_agent.py. The streams are told apart by their event types (READERS):
- pi: assistant messages carry usage (tokens, cost) and a timestamp, tool executions carry durationMs and isError, and
  auto-retries carry the provider error (429 rate limits are counted apart, with the back-off they waited, since they
  measure the provider, not the component). Wall clock runs from the turn's first to its last message.
- claude: tool_use blocks in assistant events are the tool calls, tool_result blocks in user events carry is_error, and
  the result event carries the invocation's cost, duration (the wall clock) and token usage. Without a result event
  (the run died), tokens come from the messages instead, once per message id since every content block repeats its
  message. Tool time pairs each tool_result with its tool_use by id. rate_limited counts rate_limit_event entries whose
  status is "rejected" (a window at its limit; "allowed_warning" is a served request near one).
- codex: item.completed events of type command_execution are the tool calls (a non-zero exit_code or status "failed"
  is an error) and of type agent_message the assistant messages; turn.completed carries the token usage. No cost and no
  timestamps.
- run_agent.py ends each trace with a harness_run event (harness, wall clock, exit code); its wall clock is used when the
  harness's own events give none.
Each file is one turn; the totals add the turns. A trace may be gzipped (.gz, how a smoke run stores a large one).

ATOF (NeMo Relay observability plugin, `logs/events.jsonl`, ATOF 0.1 per docs v0.11.1): one JSON object per line with
`kind` scope|mark, `uuid`, `parent_uuid`, `timestamp` (RFC 3339 or epoch microseconds), `name`; scope events add
`scope_category` start|end and `category` (agent, llm, tool, ...), start and end sharing the uuid. Wall clock runs from
the first agent scope start to the last agent scope end (all events if there is no agent scope); tool_calls and tool_s
come from tool scopes paired by uuid; llm_calls (= assistant_messages) from llm scopes; tokens and cost from the end
event's `category_profile.annotated_response.usage` when present, else 0: input is uncached_input_tokens, or
prompt_tokens less cache_read_tokens when that field is absent (prompt_tokens includes the cached part, which is counted
once, as cacheRead), plus completion_tokens, cache_write_tokens and cost.total. ATOF 0.1 has no status or error field and no retry event, so
tool_errors counts only end events whose data or metadata say so (is_error, isError, error, status error, an "error"
attribute) and retries, rate_limited and retry_wait_s are 0 unless a mark named retry/rate_limit appears.

metrics() sums the turns and reports tokens_source: 'atof' when an ATOF scope carried usage, the harness format ('pi',
'claude', 'codex') when tokens came from harness files, else 'none'. When ATOF and harness files are given for one run,
the counts (wall clock, tool calls, LLM calls) come from the ATOF files and the harness files supply only what ATOF
lacks: tokens and cost when no ATOF scope carries usage, and retries, rate limits and retry waits always. Prints one
JSON object. Standard library only.
"""
import argparse
import gzip
import json
from datetime import datetime
from pathlib import Path

TOKENS = ('input', 'output', 'cacheRead', 'cacheWrite')
STREAM_JSON_TOKENS = {'input': 'input_tokens', 'output': 'output_tokens', 'cacheRead': 'cache_read_input_tokens',
                      'cacheWrite': 'cache_creation_input_tokens'}  # usage fields of `claude -p`
ATOF_USAGE = {'output': 'completion_tokens', 'cacheRead': 'cache_read_tokens', 'cacheWrite': 'cache_write_tokens'}
COUNTS = ('wall_clock_s', 'assistant_messages', 'tool_calls', 'tool_errors', 'tool_s', 'cost_usd', 'retries', 'rate_limited',
          'retry_wait_s')
HARNESS_TYPES = {  # event types that identify each harness's stream (detect_format)
    'pi': {'session', 'agent_start', 'agent_end', 'turn_start', 'turn_end', 'message_start', 'message_update', 'message_end',
           'tool_execution_start', 'tool_execution_update', 'tool_execution_end', 'auto_retry_start', 'auto_retry_end'},
    'claude': {'system', 'assistant', 'user', 'result', 'rate_limit_event'},
    'codex': {'thread.started', 'turn.started', 'turn.completed', 'item.started', 'item.completed'},
}
FORMATS = ('auto', *HARNESS_TYPES, 'atof')


def stamp(value):
    """A timestamp in milliseconds: pi's epoch ms, or an ISO 8601 string. None when absent."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp() * 1000
        except ValueError:
            return None
    return None


def read_text(path):
    """The text of a trace, gzipped (.gz) or plain."""
    path = Path(path)
    if path.suffix == '.gz':
        with gzip.open(path, 'rt', errors='replace') as f:
            return f.read()
    return path.read_text(errors='replace')


def events(path):
    """The JSON objects in a trace, one per line; other lines are skipped."""
    for line in read_text(path).splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if isinstance(e, dict):
            yield e


# Each reader takes one event, the turn's metrics m and its scratch state s (stamps, usage per message id, pending tool
# calls, the result's duration and usage, the runner's wall clock).
def pi_message(e, m, s):
    msg = e.get('message') or {}
    t = stamp(msg.get('timestamp'))
    if t is not None:
        s['stamps'].append(t)
    if msg.get('role') == 'assistant':
        m['assistant_messages'] += 1
        usage = msg.get('usage') or {}
        for k in TOKENS:
            m['tokens'][k] += int(usage.get(k) or 0)
        m['cost_usd'] += float((usage.get('cost') or {}).get('total') or 0)


def pi_tool(e, m, s):
    m['tool_calls'] += 1
    m['tool_errors'] += bool(e.get('isError'))
    m['tool_s'] += float(e.get('durationMs') or 0) / 1000


def pi_retry(e, m, s):
    m['retries'] += 1
    m['rate_limited'] += '429' in str(e.get('errorMessage', ''))[:40]
    m['retry_wait_s'] += float(e.get('delayMs') or 0) / 1000


def claude_message(e, m, s):
    t = stamp(e.get('timestamp'))
    if t is not None:
        s['stamps'].append(t)
    msg = e.get('message') or {}
    blocks = [b for b in msg.get('content') or [] if isinstance(b, dict)]
    if e.get('type') == 'assistant':
        s['usage'][msg.get('id') or len(s['usage'])] = msg.get('usage') or {}
        for b in blocks:
            if b.get('type') == 'tool_use':
                m['tool_calls'] += 1
                s['pending'][b.get('id')] = t
        return
    for b in blocks:
        if b.get('type') == 'tool_result':
            m['tool_errors'] += bool(b.get('is_error'))
            called = s['pending'].pop(b.get('tool_use_id'), None)
            if called is not None and t is not None:
                m['tool_s'] += (t - called) / 1000


def claude_result(e, m, s):
    m['cost_usd'] += float(e.get('total_cost_usd') or 0)
    if isinstance(e.get('duration_ms'), (int, float)):
        s['duration_ms'] = e['duration_ms']
    if isinstance(e.get('usage'), dict):
        s['result_usage'] = e['usage']


def claude_rate_limit(e, m, s):
    m['rate_limited'] += (e.get('rate_limit_info') or {}).get('status') == 'rejected'


def codex_item(e, m, s):
    item = e.get('item') or {}
    if item.get('type') == 'command_execution':
        m['tool_calls'] += 1
        m['tool_errors'] += item.get('exit_code') not in (0, None) or item.get('status') == 'failed'
    elif item.get('type') == 'agent_message':
        m['assistant_messages'] += 1


def codex_usage(e, m, s):  # input_tokens includes the cached part
    usage = e.get('usage') or {}
    cached = int(usage.get('cached_input_tokens') or 0)
    m['tokens']['input'] += max(0, int(usage.get('input_tokens') or 0) - cached)
    m['tokens']['cacheRead'] += cached
    m['tokens']['output'] += int(usage.get('output_tokens') or 0)


def harness_run(e, m, s):
    s['run_wall_clock'] = e.get('wall_clock_s')


READERS = {'message_end': pi_message, 'tool_execution_end': pi_tool, 'auto_retry_start': pi_retry,
           'assistant': claude_message, 'user': claude_message, 'result': claude_result, 'rate_limit_event': claude_rate_limit,
           'item.completed': codex_item, 'turn.completed': codex_usage, 'harness_run': harness_run}


def _empty():
    return {'wall_clock_s': 0.0, 'assistant_messages': 0, 'tool_calls': 0, 'tool_errors': 0, 'tool_s': 0.0,
            'tokens': {k: 0 for k in TOKENS}, 'cost_usd': 0.0, 'retries': 0, 'rate_limited': 0, 'retry_wait_s': 0.0}


def turn(path):
    """Metrics of one harness turn file: pi, claude or codex (see the module docstring)."""
    m = _empty()
    s = {'stamps': [], 'usage': {}, 'pending': {}, 'duration_ms': None, 'result_usage': None, 'run_wall_clock': None}
    for e in events(path):
        reader = READERS.get(e.get('type'))
        if reader:
            reader(e, m, s)
    m['assistant_messages'] += len(s['usage'])
    # claude: the result's usage is the invocation's total; a message's usage is a snapshot at its block (output tokens
    # far below the final count), so it only serves a run that ended without a result event.
    for usage in [s['result_usage']] if s['result_usage'] is not None else s['usage'].values():
        for k, name in STREAM_JSON_TOKENS.items():
            m['tokens'][k] += int(usage.get(name) or 0)
    if s['duration_ms'] is not None:
        m['wall_clock_s'] = s['duration_ms'] / 1000
    elif len(s['stamps']) > 1:
        m['wall_clock_s'] = (max(s['stamps']) - min(s['stamps'])) / 1000
    elif isinstance(s['run_wall_clock'], (int, float)):
        m['wall_clock_s'] = float(s['run_wall_clock'])
    return m


def _seconds(value):
    """An ATOF timestamp (RFC 3339 string or integer epoch microseconds) as float epoch seconds, or None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) / 1e6
    try:
        return datetime.fromisoformat(str(value).replace('Z', '+00:00')).timestamp()
    except ValueError:
        return None


def _is_error(e):
    """Whether a tool end event says the call failed. ATOF 0.1 defines no error field; these are the shapes we accept."""
    data = e.get('data') if isinstance(e.get('data'), dict) else {}
    meta = e.get('metadata') if isinstance(e.get('metadata'), dict) else {}
    if data.get('is_error') or data.get('isError') or data.get('error') or meta.get('error'):
        return True
    if str(data.get('status', '')).lower() == 'error' or str(meta.get('status', '')).lower() == 'error':
        return True
    return 'error' in (e.get('attributes') or [])


def atof_turn(path):
    """Metrics of one ATOF events file (the keys of turn() plus llm_calls)."""
    m = _empty()
    m['llm_calls'] = 0
    starts, all_stamps, agent_starts, agent_ends = {}, [], [], []
    for e in events(path):
        t = _seconds(e.get('timestamp'))
        if t is not None:
            all_stamps.append(t)
        if e.get('kind') == 'mark':
            name = str(e.get('name', '')).lower()
            if 'retry' in name:
                m['retries'] += 1
                blob = json.dumps(e.get('data') or {}) + name
                m['rate_limited'] += ('429' in blob) or ('rate_limit' in blob) or ('rate limit' in blob)
                m['retry_wait_s'] += float(((e.get('data') or {}).get('delay_ms') if isinstance(e.get('data'), dict) else 0) or 0) / 1000
            continue
        if e.get('kind') != 'scope':
            continue
        category, phase, uid = e.get('category'), e.get('scope_category'), e.get('uuid')
        if phase == 'start':
            starts[uid] = t
            if category == 'agent' and t is not None:
                agent_starts.append(t)
            continue
        if phase != 'end':
            continue
        started = starts.pop(uid, None)
        if category == 'agent' and t is not None:
            agent_ends.append(t)
        elif category == 'tool':
            m['tool_calls'] += 1
            m['tool_errors'] += _is_error(e)
            if started is not None and t is not None:
                m['tool_s'] += max(t - started, 0.0)
        elif category == 'llm':
            m['llm_calls'] += 1
            profile = e.get('category_profile') if isinstance(e.get('category_profile'), dict) else {}
            annotated = profile.get('annotated_response') if isinstance(profile.get('annotated_response'), dict) else {}
            data = e.get('data') if isinstance(e.get('data'), dict) else {}
            usage = annotated.get('usage') or data.get('usage') or {}
            if isinstance(usage, dict):
                for k, field in ATOF_USAGE.items():
                    m['tokens'][k] += int(usage.get(field) or 0)
                uncached = usage.get('uncached_input_tokens')
                m['tokens']['input'] += int(uncached if uncached is not None else
                                            max(0, int(usage.get('prompt_tokens') or 0) - int(usage.get('cache_read_tokens') or 0)))
                cost = usage.get('cost') or {}
                if isinstance(cost, dict) and str(cost.get('currency', 'USD')).upper() == 'USD':
                    m['cost_usd'] += float(cost.get('total') or 0)
    m['assistant_messages'] = m['llm_calls']
    if agent_starts and agent_ends:
        m['wall_clock_s'] = max(0.0, max(agent_ends) - min(agent_starts))
    elif len(all_stamps) > 1:
        m['wall_clock_s'] = max(all_stamps) - min(all_stamps)
    return m


def detect_format(path):
    """'atof' when a line carries the ATOF envelope (atof_version, or kind scope|mark with a uuid); 'pi', 'claude' or
    'codex' when a line's type is one of that harness's event types. Raises ValueError when none appears in the first 50
    JSON lines."""
    for n, e in enumerate(events(path)):
        if 'atof_version' in e or (e.get('kind') in ('scope', 'mark') and 'uuid' in e):
            return 'atof'
        for harness, types in HARNESS_TYPES.items():
            if e.get('type') in types:
                return harness
        if n >= 50:
            break
    raise ValueError(f'{path}: not a pi, claude or codex trace, nor an ATOF events file')


def _format(path, fmt):
    if fmt != 'auto':
        return fmt
    try:
        return detect_format(path)
    except ValueError:  # empty or unrecognized (a run that died first): the harness readers find nothing and count zeros
        return 'unknown'


def metrics(paths, fmt='auto'):
    formats = [_format(p, fmt) for p in paths]
    turns = [atof_turn(p) if f == 'atof' else turn(p) for p, f in zip(paths, formats)]
    atof = [t for t, f in zip(turns, formats) if f == 'atof']
    harness = [t for t, f in zip(turns, formats) if f != 'atof']
    counted = atof or harness  # with both present, counts come from ATOF (the harness file is the same run, not another turn)
    total = {'turns': len(counted)}
    for k in COUNTS:
        total[k] = round(sum(t[k] for t in counted), 3)
    total['llm_calls'] = sum(t.get('llm_calls', t['assistant_messages']) for t in counted)
    atof_tokens = {k: sum(t['tokens'][k] for t in atof) for k in TOKENS}
    harness_tokens = {k: sum(t['tokens'][k] for t in harness) for k in TOKENS}
    if atof and sum(atof_tokens.values()):
        total['tokens'], total['tokens_source'] = atof_tokens, 'atof'
    elif harness and sum(harness_tokens.values()):
        total['tokens'] = harness_tokens
        total['tokens_source'] = '+'.join(sorted({f for f in formats if f != 'atof'}))
        if atof:
            total['cost_usd'] = round(sum(t['cost_usd'] for t in harness), 3)
    else:
        total['tokens'], total['tokens_source'] = {k: 0 for k in TOKENS}, 'none'
    if atof and harness:  # Relay has no retry event; those come from the harness
        for k in ('retries', 'rate_limited', 'retry_wait_s'):
            total[k] = round(sum(t[k] for t in harness), 3)
    total['tokens']['total'] = sum(total['tokens'].values())
    total['per_turn'] = [{'file': Path(p).name, 'format': f, 'wall_clock_s': round(t['wall_clock_s'], 3),
                          'tool_calls': t['tool_calls'], 'tokens': sum(t['tokens'].values())}
                         for p, f, t in zip(paths, formats, turns)]
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('traces', nargs='+', type=Path)
    ap.add_argument('--format', choices=FORMATS, default='auto', help='trace format (default: detect per file)')
    args = ap.parse_args()
    print(json.dumps(metrics(args.traces, args.format), indent=1))


if __name__ == '__main__':
    main()
