#!/usr/bin/env python3
"""Efficiency of an agent run from its harness trace: wall clock, turns, tool calls, tokens and cost.

  python3 evals/shared/trace_metrics.py TRACE [TRACE ...]      # one run's turns, e.g. run-turn1.jsonl run-turn2.jsonl

Reads Pi's JSON event stream (`pi --mode json > TRACE`): assistant messages carry usage (tokens, cost) and a timestamp,
tool executions carry durationMs and isError, and auto-retries carry the provider error (429 rate limits are counted
apart, with the back-off they waited, since they measure the provider, not the component). Each file is one turn; the totals add the turns, and wall
clock runs from each turn's first to its last message. Prints one JSON object. Standard library only.
"""
import argparse
import json
from pathlib import Path

TOKENS = ('input', 'output', 'cacheRead', 'cacheWrite')


def turn(path):
    m = {'wall_clock_s': 0.0, 'assistant_messages': 0, 'tool_calls': 0, 'tool_errors': 0, 'tool_s': 0.0,
         'tokens': {k: 0 for k in TOKENS}, 'cost_usd': 0.0, 'retries': 0, 'rate_limited': 0, 'retry_wait_s': 0.0}
    stamps = []
    for line in Path(path).read_text(errors='replace').splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        kind = e.get('type')
        if kind == 'message_end':
            msg = e.get('message') or {}
            if isinstance(msg.get('timestamp'), (int, float)):
                stamps.append(msg['timestamp'])
            if msg.get('role') == 'assistant':
                m['assistant_messages'] += 1
                usage = msg.get('usage') or {}
                for k in TOKENS:
                    m['tokens'][k] += int(usage.get(k) or 0)
                m['cost_usd'] += float((usage.get('cost') or {}).get('total') or 0)
        elif kind == 'tool_execution_end':
            m['tool_calls'] += 1
            m['tool_errors'] += bool(e.get('isError'))
            m['tool_s'] += float(e.get('durationMs') or 0) / 1000
        elif kind == 'auto_retry_start':
            m['retries'] += 1
            m['rate_limited'] += '429' in str(e.get('errorMessage', ''))[:40]
            m['retry_wait_s'] += float(e.get('delayMs') or 0) / 1000
    if len(stamps) > 1:
        m['wall_clock_s'] = (max(stamps) - min(stamps)) / 1000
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
