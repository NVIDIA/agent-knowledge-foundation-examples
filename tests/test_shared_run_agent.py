# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""evals/shared/run_agent.py: the headless runner, against a fake harness on PATH that replays each harness's events."""
import json
import os
from pathlib import Path
import pty
import re
import signal
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / 'evals/shared/run_agent.py'


FAKE_HARNESS = f"""#!{sys.executable}
import json, os, sys, time
from pathlib import Path
Path(os.environ['FAKE_HARNESS_ARGS']).write_text(json.dumps(sys.argv[1:]))
for e in json.loads(Path(os.environ['FAKE_HARNESS_EVENTS']).read_text()):
    if 'write_file' in e:  # the agent writing an answer through a tool: seen on disk only
        Path(e['write_file']).write_text('answer')
    elif 'raw' in e:  # bytes exactly as given (latin-1), newline or not
        sys.stdout.buffer.write(e['raw'].encode('latin-1'))
        sys.stdout.flush()
    elif 'sleep' in e:  # a long tool call; the file marks that the harness was still alive at the end of it
        time.sleep(e['sleep'])
        Path(e['then_write']).write_text('late')
    else:
        print(json.dumps(e), flush=True)
sys.exit(int(os.environ.get('FAKE_HARNESS_EXIT', '0')))
"""
LONG_COMMAND = 'python3 scripts/q1_current_plan_and_exposure_by_site_with_very_long_name.py --flag-one --flag-two'
SESSION = '832bae2d-4484-4656-b800-9f59a61cc9ab'


def demo_events(harness, run, long=False):
    """The same agent run as each harness streams it: a read, a failing command, a note, an answer written, a last command."""
    script = LONG_COMMAND if long else 'python3 scripts/q1.py'
    command = f'cd {run} && {script}'
    note, final, write = 'Writing the first answer.\nMore.', 'All six answers written.', {'write_file': str(run / 'answers/q1.md')}
    if harness == 'pi':
        msg = lambda text, **usage: {'type': 'message_end', 'message': {'role': 'assistant', 'timestamp': 1000, 'usage': usage,
                                                                         'content': [{'type': 'text', 'text': text}]}}
        return [{'type': 'session', 'id': SESSION},
                {'type': 'tool_execution_start', 'toolName': 'read', 'args': {'path': str(run / 'PROMPT.md')}},
                {'type': 'tool_execution_end', 'toolName': 'read', 'isError': False, 'durationMs': 5},
                {'type': 'tool_execution_start', 'toolName': 'bash', 'args': {'command': command}},
                {'type': 'tool_execution_end', 'toolName': 'bash', 'isError': True, 'durationMs': 5, 'result': 'Traceback: boom'},
                msg(note, output=5, cost={'total': 0.1}), write,
                {'type': 'tool_execution_start', 'toolName': 'bash', 'args': {'command': 'ls answers'}},
                {'type': 'tool_execution_end', 'toolName': 'bash', 'isError': False, 'durationMs': 5},
                msg(final, output=5, cost={'total': 0.0234})]
    if harness == 'claude':
        tool = lambda name, **inp: {'type': 'assistant', 'message': {'id': 'm', 'role': 'assistant', 'content': [{'type': 'tool_use', 'name': name, 'input': inp}]}}
        return [{'type': 'system', 'subtype': 'init', 'session_id': SESSION, 'model': 'test-model-1'},
                tool('Read', file_path=str(run / 'PROMPT.md')),
                {'type': 'user', 'message': {'role': 'user', 'content': [{'type': 'tool_result', 'content': 'ok'}]}},
                tool('Bash', command=command),
                {'type': 'user', 'message': {'role': 'user', 'content': [{'type': 'tool_result', 'content': 'Traceback: boom', 'is_error': True}]}},
                {'type': 'assistant', 'message': {'role': 'assistant', 'content': [{'type': 'text', 'text': note}]}}, write,
                tool('Bash', command='ls answers'),
                {'type': 'result', 'subtype': 'success', 'is_error': False, 'num_turns': 3, 'total_cost_usd': 0.1234, 'result': final}]
    if harness == 'codex':
        item = lambda kind, **fields: {'type': kind, 'item': fields}
        return [{'type': 'thread.started', 'thread_id': SESSION}, {'type': 'turn.started'},
                item('item.started', id='c1', type='command_execution', command=f'cat {run}/PROMPT.md', status='in_progress'),
                item('item.completed', id='c1', type='command_execution', command=f'cat {run}/PROMPT.md', exit_code=0, status='completed'),
                item('item.started', id='c2', type='command_execution', command=command, status='in_progress'),
                item('item.completed', id='c2', type='command_execution', command=command, exit_code=1, status='failed', aggregated_output='Traceback: boom\n'),
                item('item.completed', id='m1', type='agent_message', text=note), write,
                item('item.completed', id='c3', type='command_execution', command='ls answers', exit_code=0, status='completed'),
                item('item.completed', id='m2', type='agent_message', text=final),
                {'type': 'turn.completed', 'usage': {'input_tokens': 10, 'cached_input_tokens': 0, 'output_tokens': 5}}]
    raise ValueError(harness)


def agent_cmd(tmp_path, harness, events, *args, exit_code=0, columns=None):
    """The run_agent.py command and environment with a fake HARNESS on PATH that replays EVENTS."""
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir(exist_ok=True)
    (bin_dir / harness).write_text(FAKE_HARNESS)
    (bin_dir / harness).chmod(0o755)
    (tmp_path / 'events.json').write_text(json.dumps(events))
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", FAKE_HARNESS_EVENTS=str(tmp_path / 'events.json'),
               FAKE_HARNESS_ARGS=str(tmp_path / 'argv.json'), FAKE_HARNESS_EXIT=str(exit_code), PYTHONDONTWRITEBYTECODE='1')
    if columns:
        env['COLUMNS'] = str(columns)
    cmd = [sys.executable, str(RUNNER), str(tmp_path / 'demo'), 'Read PROMPT.md and complete the task.',
           '--harness', harness, *args]
    return cmd, env


def agent_run(tmp_path, harness, events, *args, exit_code=0, tty=False, columns=None):
    """run_agent.py against the fake harness: (exit code, output, the argv the harness received)."""
    cmd, env = agent_cmd(tmp_path, harness, events, *args, exit_code=exit_code, columns=columns)
    if not tty:
        done = subprocess.run(cmd, capture_output=True, text=True, env=env)
        argv = json.loads((tmp_path / 'argv.json').read_text()) if (tmp_path / 'argv.json').exists() else []
        return done.returncode, done.stdout + done.stderr, argv
    master, slave = pty.openpty()  # a terminal: the spinner is on and lines are clipped to COLUMNS
    proc = subprocess.Popen(cmd, stdout=slave, stderr=slave, env=env)
    os.close(slave)
    chunks = []
    while True:
        try:
            chunk = os.read(master, 4096)
        except OSError:
            break
        if not chunk:
            break
        chunks.append(chunk)
    os.close(master)
    return proc.wait(), b''.join(chunks).decode(errors='replace'), json.loads((tmp_path / 'argv.json').read_text())


EXPECTED_LINES = {  # per harness: how it names the session; a read shows only where the harness has a read tool
    'pi': ('session 832bae2d', 'read  PROMPT.md', '| turns 2 | ok | cost USD 0.12'),
    'claude': ('session 832bae2d on test-model-1', 'read  PROMPT.md', '| turns 3 | ok | cost USD 0.12'),
    'codex': ('session 832bae2d', 'run   cat', '| turns 2 | ok')}
EXPECTED_ARGV = {'pi': ['--mode', 'json', '--tools', 'read,bash,write,edit'], 'claude': ['-p', '--output-format', 'stream-json'],
                 'codex': ['exec', '--json', '-c', 'sandbox_mode="workspace-write"', '--skip-git-repo-check']}  # codex-cli 0.162: no --full-auto, no --sandbox on resume
CONTINUE_ARGV = {'pi': ['--continue'], 'claude': ['--continue'], 'codex': ['resume', '--last']}


@pytest.mark.parametrize('harness', ['pi', 'claude', 'codex'])
def test_run_agent_shows_actions_answers_and_summary_and_names_traces_by_turn(tmp_path, harness):
    run = tmp_path / 'demo'
    (run / 'answers').mkdir(parents=True)
    code, out, argv = agent_run(tmp_path, harness, demo_events(harness, run))
    assert code == 0, out
    assert 'Read PROMPT.md and complete the task.' in argv and all(x in argv for x in EXPECTED_ARGV[harness])
    assert not any(x in argv for x in CONTINUE_ARGV[harness]) and '--full-auto' not in argv
    for line in EXPECTED_LINES[harness] + ('run   python3 scripts/q1.py', '  failed: Traceback: boom', 'note  Writing the first answer.',
                                           '== answers/q1.md written (1 answers so far) ==', 'answers written: q1', 'All six answers written.'):
        assert line in out, (line, out)
    trace1 = tmp_path / 'demo-turn1.jsonl'
    assert f'{harness} started in {run}; trace -> {trace1}' in out  # outside the current directory: as given, no ../../..
    events = [json.loads(l) for l in trace1.read_text().splitlines()]
    assert len(events) == len(demo_events(harness, run)) and events[-1]['type'] == 'harness_run'  # replayed events + 1 record, no write_file
    assert events[-1]['harness'] == harness and events[-1]['exit_code'] == 0 and events[-1]['turn'] == 1
    code, out, argv = agent_run(tmp_path, harness, demo_events(harness, run), '--continue', '--', '--extra-flag')
    assert code == 0 and all(x in argv for x in CONTINUE_ARGV[harness]) and '--extra-flag' in argv and '--' not in argv
    assert (tmp_path / 'demo-turn2.jsonl').exists() and trace1.read_text().count('\n') == len(events)  # turn 1 untouched
    code, out, argv = agent_run(tmp_path, harness, demo_events(harness, run), '--turn', '5')
    assert code == 0 and (tmp_path / 'demo-turn5.jsonl').exists()


def test_run_agent_exit_codes_follow_the_harness_and_its_result(tmp_path):
    run = tmp_path / 'demo'
    (run / 'answers').mkdir(parents=True)
    code, out, _ = agent_run(tmp_path, 'pi', demo_events('pi', run), exit_code=3)
    assert code == 3 and '| error' in out
    events = demo_events('claude', run)
    events[-1]['is_error'] = True
    code, out, _ = agent_run(tmp_path, 'claude', events)
    assert code == 1 and '| error' in out
    code, out, _ = agent_run(tmp_path, 'pi', [demo_events('pi', run)[0]])  # a session header and nothing else, exit 0
    assert code == 1 and 'no result' in out
    events = demo_events('codex', run)
    events.insert(-1, {'type': 'error', 'message': 'stream disconnected'})  # codex's top-level error event
    code, out, _ = agent_run(tmp_path, 'codex', events)
    assert code == 1 and 'failed: stream disconnected' in out and '| error' in out
    code, out, _ = agent_run(tmp_path, 'codex', demo_events('codex', run), '--tools', 'bash')
    assert code != 0 and 'no tool allowlist' in out
    cmd, env = agent_cmd(tmp_path, 'claude', demo_events('claude', run))
    (tmp_path / 'bin/claude').unlink()
    env['PATH'] = str(tmp_path / 'bin')  # the harness is not installed anywhere on PATH (never fall through to a real one)
    done = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert done.returncode == 2 and 'claude is not on PATH' in done.stderr and 'Traceback' not in done.stderr


def test_run_agent_survives_bad_bytes_odd_events_and_an_unterminated_last_line(tmp_path):
    run = tmp_path / 'demo'
    (run / 'answers').mkdir(parents=True)
    events = demo_events('pi', run)
    events.insert(1, {'raw': '{"type": "tool_execution_start", "toolName": "read", "args": {"path": "caf\xe9.md"}}\n'})  # not UTF-8
    events.insert(2, {'type': 'message_end', 'message': {'role': 'assistant', 'usage': {'cost': {'total': {'x': 1}}}}})  # odd field
    events[-1] = {'raw': json.dumps(events[-1])}  # the last line without its newline
    code, out, _ = agent_run(tmp_path, 'pi', events)
    assert code == 0, out
    assert 'read  caf�.md' in out and 'not understood' in out and 'All six answers written.' in out
    records = [json.loads(l) for l in (tmp_path / 'demo-turn1.jsonl').read_text().splitlines()]  # every line parses
    assert len(records) == len(events) and records[-1]['type'] == 'harness_run' and records[-1]['exit_code'] == 0


def test_run_agent_stops_the_harness_and_closes_the_trace_when_terminated(tmp_path):
    run = tmp_path / 'demo'
    (run / 'answers').mkdir(parents=True)
    events = [demo_events('pi', run)[0], {'sleep': 20, 'then_write': str(tmp_path / 'late')}]
    cmd, env = agent_cmd(tmp_path, 'pi', events)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    for _ in range(100):  # until the harness has started
        if (tmp_path / 'argv.json').exists():
            break
        time.sleep(0.05)
    time.sleep(0.3)
    proc.send_signal(signal.SIGTERM)
    out, _ = proc.communicate(timeout=15)
    assert proc.returncode == 130 and 'interrupted; stopping the harness' in out and 'no result' in out
    records = [json.loads(l) for l in (tmp_path / 'demo-turn1.jsonl').read_text().splitlines()]
    assert records[-1]['type'] == 'harness_run' and records[-1]['exit_code'] == 130
    assert not (tmp_path / 'late').exists()  # the harness was stopped, not left running


def test_run_agent_clips_lines_to_the_terminal_width(tmp_path):
    run = tmp_path / 'demo'
    (run / 'answers').mkdir(parents=True)
    code, out, _ = agent_run(tmp_path, 'pi', demo_events('pi', run, long=True))
    assert code == 0 and LONG_COMMAND in out  # a pipe gets the whole line
    code, out, _ = agent_run(tmp_path, 'pi', demo_events('pi', run, long=True), tty=True, columns=40)
    assert code == 0, out
    lines = [re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', l) for l in re.split(r'[\r\n]', out)]
    status = [l for l in lines if l.startswith('[')]
    assert status and all(len(l) <= 39 for l in status), status
    assert any(l.endswith('...') for l in status) and LONG_COMMAND not in out
