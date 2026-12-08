#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run an example's agent headless in a run directory with live progress, and keep its event trace for the evals. Any
harness that runs headless and streams JSON events works; pi, claude and codex are built in (--harness, default pi).
From an example folder, e.g. examples/supply-chain-analytics-stack:

  python3.12 ../../evals/shared/run_agent.py ~/sc-runs/demo "Read PROMPT.md and RUNTIMES.md in this directory, then complete the task. Work only in this directory."
  python3.12 ../../evals/shared/run_agent.py ~/sc-runs/ent-a "Read PROMPT-checkpoints.md and complete the task." --continue
  python3.12 ../../evals/shared/run_agent.py ~/sc-runs/demo "..." --harness codex

Prints one timestamped line per agent action (files read and written, commands run, failed tool calls, notes), a status
line redrawn in place (--no-spinner: a heartbeat every 30 s instead), each file as it appears in RUN/answers/, and a
final line with time, turns, status and cost where the harness reports them. The trace goes next to the run directory as
RUN_DIR-turn1.jsonl, or RUN_DIR-turn2.jsonl with --continue (--turn N overrides), the names the evals read for
efficiency (trace_metrics.py) and skill reads (evaluate_run.py --trace). Its last line is a harness_run record (harness,
wall clock, exit code). --tools narrows the tools where the harness has an allowlist; --model picks the model (else the
harness's default). Arguments after `--` go to the harness unchanged. The runner only needs the harness's name on PATH,
so a wrapper of that name works too (e.g. one that starts the harness in a container from the same directory). Another
harness is one more HARNESSES entry: its command line and how its events map to actions.
"""
import argparse
import itertools
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path


def command_pi(a, prompt, extra):
    return (['pi', '--mode', 'json', '--tools', a.tools] + (['--continue'] if a.cont else [])
            + (['--model', a.model] if a.model else []) + extra + [prompt])


def command_claude(a, prompt, extra):
    return (['claude', '-p', prompt, '--output-format', 'stream-json', '--verbose', '--allowedTools', a.tools,
             '--permission-mode', 'acceptEdits'] + (['--continue'] if a.cont else []) + (['--model', a.model] if a.model else []) + extra)


def command_codex(a, prompt, extra):
    # `resume --last` is the newest session of this directory. The sandbox goes as a config override: `exec resume` takes
    # no --sandbox, and --full-auto no longer exists (codex-cli 0.162).
    return (['codex', 'exec'] + (['resume', '--last'] if a.cont else [])
            + ['--json', '-c', 'sandbox_mode="workspace-write"', '--skip-git-repo-check']
            + (['--model', a.model] if a.model else []) + extra + [prompt])


def events_pi(e, state):
    """pi --mode json: the session header, tool_execution_start/end, message_end with the assistant's text and usage."""
    kind = e.get('type')
    if kind == 'session':
        return [('session', f"session {str(e.get('id') or e.get('sessionId') or '')[:8]}")]
    if kind == 'tool_execution_start':
        return [('tool', describe(e.get('toolName', ''), e.get('args') or {}))]
    if kind == 'tool_execution_end' and e.get('isError'):
        return [('failed', e.get('result') if isinstance(e.get('result'), str) else str(e.get('toolName', 'tool')))]
    if kind == 'message_end' and (e.get('message') or {}).get('role') == 'assistant':
        msg = e['message']
        state['turns'] += 1
        state['cost'] = (state['cost'] or 0) + float(((msg.get('usage') or {}).get('cost') or {}).get('total') or 0)
        texts = [b.get('text', '') for b in (msg.get('content') or []) if isinstance(b, dict) and b.get('type') == 'text']
        text = '\n'.join(t for t in texts if t.strip())
        if text:
            state['text'] = text
            return [('note', text)]
    return []


def events_claude(e, state):
    """claude -p --output-format stream-json: system/init, assistant and user messages with content blocks, result."""
    kind = e.get('type')
    out = []
    if kind == 'system' and e.get('subtype') == 'init':
        return [('session', f"session {str(e.get('session_id', ''))[:8]} on {e.get('model', '?')}")]
    if kind in ('assistant', 'user'):
        for block in (e.get('message') or {}).get('content') or []:
            if not isinstance(block, dict):
                continue
            if block.get('type') == 'tool_use':
                out.append(('tool', describe(block.get('name', ''), block.get('input') or {})))
            elif block.get('type') == 'text' and block.get('text', '').strip() and kind == 'assistant':
                out.append(('note', block['text']))
            elif block.get('type') == 'tool_result' and block.get('is_error'):
                body = block.get('content')
                out.append(('failed', body if isinstance(body, str) else json.dumps(body)))
    elif kind == 'result':
        state.update(turns=e.get('num_turns'), cost=e.get('total_cost_usd'), is_error=bool(e.get('is_error')),
                     text=e.get('result') or '', result=True)
    return out


def events_codex(e, state):
    """codex exec --json: thread.started, item.started/completed (command_execution, file_change, agent_message), turn.*."""
    kind = e.get('type')
    if kind == 'thread.started':
        return [('session', f"session {str(e.get('thread_id', ''))[:8]}")]
    if kind in ('item.started', 'item.completed'):
        item = e.get('item') or {}
        item_type, item_id = item.get('type'), item.get('id')
        if item_type == 'command_execution':
            out = []
            if item_id not in state['announced']:
                state['announced'].add(item_id)
                out.append(('tool', describe('bash', {'command': item.get('command', '')})))
            if kind == 'item.completed' and (item.get('exit_code') not in (0, None) or item.get('status') == 'failed'):
                out.append(('failed', (item.get('aggregated_output') or '').strip()[-140:] or f"exit {item.get('exit_code')}"))
            return out
        if item_type == 'file_change' and kind == 'item.completed':
            paths = ', '.join(rel(c.get('path', '')) for c in item.get('changes') or [] if isinstance(c, dict))
            return [('tool', f'edit  {paths}')]
        if item_type == 'agent_message' and kind == 'item.completed' and item.get('text', '').strip():
            state['turns'] += 1
            state['text'] = item['text']
            return [('note', item['text'])]
        if item_type == 'error':
            state['is_error'] = True
            return [('failed', str(item.get('message', 'error')))]
    elif kind == 'turn.failed':
        state['is_error'] = True
        return [('failed', str((e.get('error') or {}).get('message') or 'turn failed'))]
    elif kind == 'error':  # a stream error, outside any item
        state['is_error'] = True
        return [('failed', str(e.get('message') or 'error'))]
    elif kind == 'turn.completed':
        state['result'] = True
    return []


# harness -> (default --tools, command line, event mapping)
HARNESSES = {'pi': ('read,bash,write,edit', command_pi, events_pi),
             'claude': ('Read,Write,Edit,Bash', command_claude, events_claude),
             'codex': (None, command_codex, events_codex)}

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument('run', type=Path, help='run directory the agent works in')
p.add_argument('prompt', help='the instruction for the agent')
p.add_argument('--harness', choices=sorted(HARNESSES), default='pi', help='the agent harness (default: %(default)s)')
p.add_argument('--continue', dest='cont', action='store_true', help="continue the harness's most recent session in RUN (second turn)")
p.add_argument('--model', help="model for the harness (default: the harness's own default)")
p.add_argument('--turn', type=int, help='turn number for the trace name (default: 2 with --continue, else 1)')
p.add_argument('--trace', type=Path, help='event trace file (default: RUN-turnN.jsonl beside RUN)')
p.add_argument('--tools', help="tools the agent may use (default: the harness's read, write, edit and shell tools)")
p.add_argument('--no-spinner', action='store_true', help='no live status line; print a heartbeat every 30 s instead')
p.epilog = 'Arguments after -- go to the harness unchanged.'
argv, extra = sys.argv[1:], []
if '--' in argv:  # split here, not with nargs=REMAINDER, which would also swallow our own options placed after the prompt
    argv, extra = argv[:argv.index('--')], argv[argv.index('--') + 1:]
a = p.parse_args(argv)

run = a.run.resolve()
if not run.is_dir():
    p.error(f'{run} is not a directory')
default_tools, command, events = HARNESSES[a.harness]
if a.tools and default_tools is None:
    p.error(f'{a.harness} has no tool allowlist; it runs with its own sandbox')
a.tools = a.tools or default_tools
turn_no = a.turn or (2 if a.cont else 1)
trace_path = (a.trace or run.parent / f'{run.name}-turn{turn_no}.jsonl').resolve()
cmd = command(a, a.prompt, extra)

tty = sys.stdout.isatty()
spin = tty and not a.no_spinner
started = time.monotonic()
started_at = time.strftime('%Y-%m-%dT%H:%M:%S%z')
status = f'starting {a.harness}'
answers = set()
state = {'turns': 0, 'cost': None, 'is_error': False, 'text': '', 'result': False, 'announced': set()}
elapsed = lambda: time.strftime('%M:%S', time.gmtime(time.monotonic() - started))


def rel(path):
    try:
        return Path(path).resolve().relative_to(run).as_posix()
    except (ValueError, OSError, TypeError):
        return str(path)


def shown(path):
    """A path as the user would type it: relative inside the current directory, as given outside it."""
    r = os.path.relpath(path)
    return str(path) if r.startswith('..') else r


def width():
    return max(20, shutil.get_terminal_size((100, 24)).columns - 1)


def clip(text):
    text = re.sub(r'[\x00-\x1f\x7f]', ' ', text)  # tabs and other control characters would move the cursor
    return text if len(text) <= width() else text[:width() - 3] + '...'


def say(line):
    line = f'[{elapsed()}] {line}'
    if spin:
        sys.stdout.write('\r\033[K')
    print(clip(line) if tty else line, flush=True)


def describe(name, args):
    """One line for a tool call, from the tool and argument names the harnesses use."""
    tool = name.lower()
    path = args.get('file_path') or args.get('path') or args.get('notebook_path') or ''
    if tool in ('read', 'write', 'edit', 'multiedit', 'notebookedit'):
        verb = {'read': 'read ', 'write': 'write'}.get(tool, 'edit ')
        return f'{verb} {rel(path)}'
    if tool in ('bash', 'shell', 'command_execution'):
        command_ = re.sub(r'^cd\s+\S*' + re.escape(run.name) + r'\S*\s*&&\s*', '', (args.get('command') or '').strip()).splitlines()
        return 'run   ' + (command_[0][:100] if command_ else '') + (' ...' if len(command_) > 1 else '')
    if tool in ('glob', 'grep'):
        return f"search {args.get('pattern', '')}"
    return name


seen = {p.name: p.stat().st_mtime for p in (run / 'answers').glob('*') if p.is_file()} if (run / 'answers').is_dir() else {}
last_scan = 0.0


def scan_answers():
    global last_scan
    last_scan = time.monotonic()
    for f in sorted((run / 'answers').glob('*')) if (run / 'answers').is_dir() else []:
        if f.is_file() and seen.get(f.name) != f.stat().st_mtime:
            seen[f.name] = f.stat().st_mtime
            m = re.match(r'(q\d|checkpoints)\b', f.name)
            if m:
                answers.add(m.group(1))
            say(f'== answers/{f.name} written ({len(answers)} answers so far) ==')


def read_lines(stream, out):
    """Queue the harness's lines, then None: also when the stream fails, so the main loop always ends."""
    try:
        for line in stream:
            out.put(line)
    finally:
        out.put(None)


def show(e):
    """Print the progress lines for one event. A mapper tripping on an unexpected field is reported, not fatal."""
    global status
    try:
        mapped = events(e, state) if isinstance(e, dict) else []
    except Exception as exc:  # the harness keeps running; the event stays in the trace for the readers
        say(f"  (event {e.get('type', '?') if isinstance(e, dict) else '?'} not understood: {exc})")
        return
    for kind, text in mapped:
        if kind == 'tool':
            scan_answers()  # report files finished by the previous action before announcing the next one
            status = text
            say(status)
        elif kind == 'note':
            first = text.strip().splitlines()[0]
            say('note  ' + first[:120] + (' ...' if len(first) > 120 else ''))
        elif kind == 'failed':
            say('  failed: ' + text.strip().replace('\n', ' ')[:140])
        else:
            say(text)


def stop(signum, frame):
    raise KeyboardInterrupt


lines = queue.Queue()
interrupted = False
signal.signal(signal.SIGTERM, stop)  # a termination ends the harness and closes the trace like Ctrl-C does
with open(trace_path, 'w') as trace:  # one file per turn; a retried turn replaces its trace instead of doubling it
    try:
        proc = subprocess.Popen(cmd, cwd=run, stdout=subprocess.PIPE, text=True, errors='replace', bufsize=1)
    except FileNotFoundError:
        p.error(f'{cmd[0]} is not on PATH; install it or pick another --harness')
    threading.Thread(target=read_lines, args=(proc.stdout, lines), daemon=True).start()
    say(f'{a.harness} started in {shown(run)}; trace -> {shown(trace_path)}')
    spinner = itertools.cycle('⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏')
    last_beat = time.monotonic()
    try:
        while True:
            try:
                raw = lines.get(timeout=0.1)
            except queue.Empty:
                if time.monotonic() - last_scan > 1:
                    scan_answers()
                if spin:
                    sys.stdout.write('\r\033[K' + clip(f'{next(spinner)} {elapsed()}  answers {len(answers)}  {status}'))
                    sys.stdout.flush()
                elif time.monotonic() - last_beat >= 30:
                    last_beat = time.monotonic()
                    say(f'... still working on: {status}')
                continue
            if raw is None:
                break
            trace.write(raw if raw.endswith('\n') else raw + '\n')  # one record per line, whatever the harness's last line did
            trace.flush()
            try:
                show(json.loads(raw))
            except ValueError:
                continue
    except KeyboardInterrupt:
        interrupted = True
        say('interrupted; stopping the harness')
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        scan_answers()
        finished = state['result'] or state['turns'] > 0
        if interrupted:
            exit_code = 130
        elif proc.returncode:
            exit_code = proc.returncode if proc.returncode > 0 else 1
        else:
            exit_code = 1 if state['is_error'] or not finished else 0
        trace.write(json.dumps({'type': 'harness_run', 'harness': a.harness, 'turn': turn_no, 'started': started_at,
                                'wall_clock_s': round(time.monotonic() - started, 3), 'exit_code': exit_code}) + '\n')

if spin:
    sys.stdout.write('\r\033[K')
if finished:
    cost = state['cost']
    print(f"\nfinished in {elapsed()} | turns {state['turns'] or '?'} | {'error' if exit_code else 'ok'}"
          + (f' | cost USD {cost:.2f}' if isinstance(cost, (int, float)) else ''))
    print(f'answers written: {", ".join(sorted(answers)) or "none"}')
    print(f'trace: {shown(trace_path)}\n')
    print(state['text'])
else:
    print(f'\n{a.harness} exited with code {proc.returncode} and no result; see {trace_path}', file=sys.stderr)
sys.exit(exit_code)
