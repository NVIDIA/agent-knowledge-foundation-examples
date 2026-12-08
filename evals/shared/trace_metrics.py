#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Efficiency of an agent run from its harness trace: wall clock, turns, tool calls, tokens and cost.

  python3 evals/shared/trace_metrics.py TRACE [TRACE ...]      # one run's turns, e.g. run-turn1.jsonl run-turn2.jsonl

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
Each file is one turn; the totals add the turns. Prints one JSON object. Standard library only.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

TOKENS = ('input', 'output', 'cacheRead', 'cacheWrite')
STREAM_JSON_TOKENS = {'input': 'input_tokens', 'output': 'output_tokens', 'cacheRead': 'cache_read_input_tokens',
                      'cacheWrite': 'cache_creation_input_tokens'}  # usage fields of `claude -p`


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


def events(path):
    """The JSON objects in a trace, one per line; other lines are skipped."""
    for line in Path(path).read_text(errors='replace').splitlines():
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


def turn(path):
    m = {'wall_clock_s': 0.0, 'assistant_messages': 0, 'tool_calls': 0, 'tool_errors': 0, 'tool_s': 0.0,
         'tokens': {k: 0 for k in TOKENS}, 'cost_usd': 0.0, 'retries': 0, 'rate_limited': 0, 'retry_wait_s': 0.0}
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


def metrics(paths):
    turns = [turn(p) for p in paths]
    total = {'turns': len(turns)}
    for k in ('wall_clock_s', 'assistant_messages', 'tool_calls', 'tool_errors', 'tool_s', 'cost_usd', 'retries', 'rate_limited',
              'retry_wait_s'):
        total[k] = round(sum(t[k] for t in turns), 3)
    total['tokens'] = {k: sum(t['tokens'][k] for t in turns) for k in TOKENS}
    total['tokens']['total'] = sum(total['tokens'].values())
    total['per_turn'] = [{'file': Path(p).name, 'wall_clock_s': round(t['wall_clock_s'], 3), 'tool_calls': t['tool_calls'],
                          'tokens': sum(t['tokens'].values())} for p, t in zip(paths, turns)]
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('traces', nargs='+', type=Path)
    print(json.dumps(metrics(ap.parse_args().traces), indent=1))


if __name__ == '__main__':
    main()
