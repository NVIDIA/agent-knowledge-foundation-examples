# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The two Auto-Ontology evaluators bound each in-process agent call. Their imports only resolve inside an Auto-Ontology
environment and they run at import, so the helper is lifted out of each file's source and exercised on its own."""
import ast
import signal
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / 'evals/supply-chain-analytics-stack'
SCRIPTS = [KIT / 'ontology/compare.py', KIT / 'enterprise/ontology_uplift.py']


def helper(path):
    """with_time_limit from one script, compiled alone with its sentinel and the signal module it uses."""
    tree = ast.parse(path.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'with_time_limit')
    ns = {'signal': signal, 'TIMED_OUT': object()}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), 'exec'), ns)
    return ns['with_time_limit'], ns['TIMED_OUT']


@pytest.mark.parametrize('path', SCRIPTS, ids=lambda p: p.parent.name)
def test_fast_call_returns_its_value_and_errors_propagate(path):
    with_time_limit, timed_out = helper(path)
    assert with_time_limit(lambda: ('select 1', []), 5) == ('select 1', [])
    with pytest.raises(ValueError):  # the caller's existing except clause must still see the agent's failure
        with_time_limit(lambda: (_ for _ in ()).throw(ValueError('boom')), 5)
    with pytest.raises(TimeoutError):  # a provider timeout inside the call is the agent's error, not our alarm
        with_time_limit(lambda: (_ for _ in ()).throw(TimeoutError('read')), 5)
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)  # the alarm is cleared afterwards


@pytest.mark.parametrize('path', SCRIPTS, ids=lambda p: p.parent.name)
def test_slow_call_is_interrupted_at_the_limit(path):
    with_time_limit, timed_out = helper(path)
    progress = []

    def slow():
        for i in range(20):
            time.sleep(0.1)
            progress.append(i)
    t0 = time.monotonic()
    assert with_time_limit(slow, 0.25) is timed_out
    assert time.monotonic() - t0 < 1.0
    seen = len(progress)
    time.sleep(0.3)
    assert len(progress) == seen < 20  # interrupted on this thread: nothing keeps running in the background
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)


def test_limit_is_configured_from_the_environment_in_both_scripts():
    for path in SCRIPTS:
        src = path.read_text()
        assert "int(os.environ.get('AUTO_ONTOLOGY_TIMEOUT_S', '600'))" in src
        assert 'AUTO_ONTOLOGY_TIMEOUT_S' in ast.get_docstring(ast.parse(src))
        assert 'TIMED_OUT = object()' in src and 'threading' not in src
    assert "f'timeout: >{TIMEOUT_S} s'" in SCRIPTS[0].read_text()  # compare.py: an error-style row
    assert "f'health: timeout >{TIMEOUT_S} s'" in SCRIPTS[1].read_text()  # ontology_uplift.py: a health row
    assert "note.startswith('health')" in SCRIPTS[1].read_text()  # which aggregate.py reports apart from accuracy


def test_runtimes_tells_the_agent_to_stop_waiting_after_ten_minutes():
    text = (ROOT / 'examples/supply-chain-analytics-stack/RUNTIMES.md').read_text()
    onto = next(b for b in text.split('\n- ') if b.startswith('**Auto Ontology (optional):**'))
    assert '10 minutes' in onto and 'unanswered' in onto
