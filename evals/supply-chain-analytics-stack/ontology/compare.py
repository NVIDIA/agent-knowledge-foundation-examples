# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-run comparison (local): schema-only control vs native Auto-Ontology agent on the example's questions.

Same questions, same database, same execution-match scoring. Gold SQL is evaluator-only.
Run inside ontology-sql-eval/.venv with /tmp/ontology-mvp/env.sh sourced.
AUTO_ONTOLOGY_TIMEOUT_S (default 600) bounds each Auto-Ontology call; a question past it scores as wrong, status 'timeout'.
"""
import json
import os
import sqlite3
import sys
import signal
from pathlib import Path

from openai import OpenAI
from auto_ontology.connectors import get_connectors
from auto_ontology.retrieval.text_to_sql.main import stream_agent_response
from auto_ontology.retrieval.text_to_sql.state import TextToSQLPayload
from auto_ontology.utils import get_data_objects_retriever, get_semantic_objects_retriever
from ontology_sql_eval.gym.exec_match import extract_sql, result_sets_match

DB = os.environ.get('SUPPLY_MVP_DB') or str(Path(os.environ['OSE'], 'datasets/supply_mvp/supply_mvp/supply_mvp.sqlite'))
QS = json.loads(Path(os.environ['OSE'], 'datasets/supply_mvp/evaluation.json').read_text())
REPEATS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
QIDS = {int(x) for x in os.environ.get('QIDS', '').split(',') if x}
QS = [q for q in QS if not QIDS or q['question_id'] in QIDS]
OUT = os.environ.get('OUT', 'compare-latest.json')
TIMEOUT_S = int(os.environ.get('AUTO_ONTOLOGY_TIMEOUT_S', '600'))  # per-question limit on the auto_ontology arm
TIMED_OUT = object()


def with_time_limit(fn, seconds):
    """fn() on this thread with an alarm: its value, or TIMED_OUT when `seconds` pass first. The alarm raises inside the
    agent's stream (which has no cancel of its own), so the call ends instead of running on in the background. Main
    thread only, which is where these scripts run."""
    class Alarm(BaseException):  # not Exception: the agent's own handlers must not swallow it
        pass

    def ring(signum, frame):
        raise Alarm

    previous = signal.signal(signal.SIGALRM, ring)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return fn()
    except Alarm:
        return TIMED_OUT
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def run(sql):
    try:
        with sqlite3.connect(f'file:{DB}?mode=ro', uri=True) as c:
            return c.execute(sql).fetchall(), ''
    except Exception as e:  # scored as wrong, labelled as error
        return None, f'{type(e).__name__}: {e}'


schema = '\n'.join(r[0] for r in sqlite3.connect(DB).execute("select sql from sqlite_master where type='table'"))
client = OpenAI(base_url=os.environ['DEFAULT_MODELS_ENDPOINT'], api_key=os.environ['DEFAULT_MODELS_API_KEY'])
model = os.environ['REASONING_MODEL']


def control(q):
    msg = (f'SQLite schema:\n{schema}\n\nQuestion: {q}\nReturn exactly the requested output fields and no others, '
           'as one SQLite query in a ```sql code block.')
    out = client.chat.completions.create(model=model, messages=[{'role': 'user', 'content': msg}])
    return extract_sql(out.choices[0].message.content), []


dr, sr = get_data_objects_retriever(), get_semantic_objects_retriever()
conn = {c.database_name: c for c in get_connectors()}['supply_mvp']


def ontology(q):
    payload = {'question': q, 'calculation_only': True, 'data_retriever': dr, 'semantic_retriever': sr,
               'connectors': [conn], 'path_state': {}, 'custom_prompts': '', 'acronyms': [],
               'shorten_answer': True, 'validate_sql_values': True}
    answer, nodes = {}, []
    for ev in stream_agent_response(TextToSQLPayload(**payload)):
        if ev.get('type') == 'step' and ev.get('phase') == 'end':
            nodes.append(ev.get('node') or '')
        elif ev.get('type') == 'sql' and ev.get('sql'):
            answer.setdefault('sql_code', ev['sql'])
        elif ev.get('type') == 'result':
            answer = ev.get('answer') or answer
    return str(answer.get('sql_code') or '').strip(), nodes


rows = []
for arm, fn in (('schema_only', control), ('auto_ontology', ontology)):
    for q in QS:
        gold, _ = run(q['SQL'])
        for rep in range(REPEATS):
            try:
                out = with_time_limit(lambda: fn(q['question']), TIMEOUT_S) if arm == 'auto_ontology' else fn(q['question'])
                if out is TIMED_OUT:  # scored as wrong, labelled as timeout
                    sql, nodes, pred, err = '', [], None, f'timeout: >{TIMEOUT_S} s'
                else:
                    sql, nodes = out
                    pred, err = run(sql) if sql else (None, 'no_sql')
            except Exception as e:  # provider outage etc.: health, not a wrong answer
                sql, nodes, pred, err = '', [], None, f'model_error: {type(e).__name__}'
            ok = pred is not None and result_sets_match(gold, pred)
            rows.append({'arm': arm, 'question_id': q['question_id'], 'repeat': rep, 'reward': int(ok),
                         'status': 'scored' if pred is not None else err, 'sql': sql, 'nodes': nodes})
            print(arm, q['question_id'], rep, int(ok), (err or '')[:80], flush=True)
summary = {arm: f"{sum(r['reward'] for r in rows if r['arm'] == arm)}/{sum(r['arm'] == arm for r in rows)}"
           f" (model_error {sum(r['arm'] == arm and r['status'].startswith('model_error') for r in rows)})"
           for arm in ('schema_only', 'auto_ontology')}
Path(OUT).write_text(json.dumps({'model': model, 'summary': summary, 'rows': rows}, indent=2))
print(summary)
