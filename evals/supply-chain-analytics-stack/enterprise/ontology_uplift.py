# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ontology uplift on the enterprise dataset's O-* questions. Every arm sees the data (schema + value profile).

Arms (same model, same single-query prompt for the first two; only the knowledge differs):
  schema_profile      DDL + distinct values of low-cardinality text columns (codes visible, meanings not)
  schema_definitions  the same + the governed definitions as plain text (OUT/ontology/metadata.json)
  auto_ontology       native Auto-Ontology over a catalog built from the database + definitions only
                      (no pre-written analyses: those would be the gold queries)
An answer must be exactly one scalar; anything else is 'malformed'. Provider failures are 'health'.
Run inside the Auto-Ontology environment (for the auto_ontology arm, catalog name 'warehouse').
AUTO_ONTOLOGY_TIMEOUT_S (default 600) bounds each auto_ontology call; a question past it is a 'health: timeout' row.
"""
import json, os, re, signal, sqlite3, sys, time
from pathlib import Path
from urllib.request import Request, urlopen

BASE, OUT, REPEATS = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
ARMS = sys.argv[4].split(',') if len(sys.argv) > 4 else ['schema_profile', 'schema_definitions', 'auto_ontology']
MODEL = os.environ['REASONING_MODEL']  # the model Auto-Ontology uses internally
TIMEOUT_S = int(os.environ.get('AUTO_ONTOLOGY_TIMEOUT_S', '600'))  # per-question limit on the auto_ontology arm
TIMED_OUT = object()
DB = BASE / 'data/warehouse.sqlite'
qs = [q for q in json.loads((BASE / 'truth/truth.json').read_text())['questions'] if q['kind'] == 'ontology']
con0 = sqlite3.connect(DB)
SCHEMA = '\n'.join(r[0] for r in con0.execute("select sql from sqlite_master where type='table'"))
PROFILE = '\n'.join(
    f'{t}.{c}: {", ".join(map(repr, vals))}' for (t,) in con0.execute("select name from sqlite_master where type='table'")
    for c in [r[1] for r in con0.execute(f'pragma table_info({t})')]
    for vals in [[v for (v,) in con0.execute(f'select distinct {c} from {t} limit 13') if isinstance(v, str)]] if vals and len(vals) <= 12)
meta = json.loads((BASE / 'ontology/metadata.json').read_text())
DEFINITIONS = '\n'.join([f'{t}: {m["description"]}' for t, m in meta.items()] +
                        [f'{t}.{c["name"]}: {c["description"]}' for t, m in meta.items() for c in m['columns']])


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
            rows = c.execute(sql).fetchall()
    except Exception as e:
        return None, f'malformed: sql error {str(e)[:80]}'
    if len(rows) != 1 or len(rows[0]) != 1 or not isinstance(rows[0][0], (int, float)):
        return None, f'malformed: {len(rows)} rows'
    return round(rows[0][0]), 'ok'


def llm_sql(q, definitions):
    ctx = f'SQLite schema:\n{SCHEMA}\n\nDistinct values of low-cardinality text columns:\n{PROFILE}'
    if definitions:
        ctx += f'\n\nGoverned definitions:\n{DEFINITIONS}'
    body = {'model': MODEL, 'max_tokens': 3000, 'messages': [{'role': 'user', 'content':
            f'{ctx}\n\nQuestion: {q["question"]}\nAnswer with one SQLite query that returns exactly one number, in a ```sql code block.'}]}
    req = Request(os.environ['DEFAULT_MODELS_ENDPOINT'].rstrip('/') + '/chat/completions', json.dumps(body).encode(),
                  {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + os.environ['DEFAULT_MODELS_API_KEY']})
    for i in range(3):
        try:
            with urlopen(req, timeout=180) as r:
                ch = json.load(r)['choices'][0]
            m = re.findall(r'```sql\s*(.*?)```', ch['message'].get('content') or '', re.S)
            return (m[-1].strip(), 'ok') if m else ('', f'health: {ch.get("finish_reason")}')
        except Exception as e:
            if i == 2:
                return '', f'health: {type(e).__name__}'
            time.sleep(5)


if 'auto_ontology' in ARMS:
    from auto_ontology.connectors import get_connectors
    from auto_ontology.retrieval.text_to_sql.main import stream_agent_response
    from auto_ontology.retrieval.text_to_sql.state import TextToSQLPayload
    from auto_ontology.utils import get_data_objects_retriever, get_semantic_objects_retriever
    conn = {c.database_name: c for c in get_connectors()}['warehouse']
    dr, sr = get_data_objects_retriever(), get_semantic_objects_retriever()


def auto_ontology_sql(q):
    sql = ''
    for ev in stream_agent_response(TextToSQLPayload(question=q['question'], calculation_only=True, connectors=[conn], path_state={},
                                                     custom_prompts='', acronyms=[], data_retriever=dr, semantic_retriever=sr)):
        if ev.get('type') == 'sql' and ev.get('sql'):
            sql = sql or ev['sql']
        if ev.get('type') == 'result':
            sql = (ev.get('answer') or {}).get('sql_code') or sql
    return sql


def auto_ontology(q):
    try:
        sql = with_time_limit(lambda: auto_ontology_sql(q), TIMEOUT_S)
    except Exception as e:
        return '', f'health: {type(e).__name__}'
    if sql is TIMED_OUT:
        return '', f'health: timeout >{TIMEOUT_S} s'
    return sql, 'ok' if sql else 'health: no SQL returned'


ARM_FN = {'schema_profile': lambda q: llm_sql(q, False), 'schema_definitions': lambda q: llm_sql(q, True), 'auto_ontology': auto_ontology}
rows = []
for q in qs:
    for arm in ARMS:
        for rep in range(REPEATS):
            sql, status = ARM_FN[arm](q)
            val, note = run(sql) if sql else (None, status)
            rows.append({'q': q['id'], 'arm': arm, 'rep': rep, 'correct': val == q['gold'], 'value': val, 'gold': q['gold'],
                         'health': note.startswith('health'), 'note': note, 'sql': sql})
            print(q['id'], arm, rep, val == q['gold'], val, q['gold'], note, flush=True)
OUT.mkdir(parents=True, exist_ok=True)
(OUT / f'ontology-uplift-{"-".join(ARMS)}-{MODEL.rsplit("/", 1)[-1]}.json').write_text(
    json.dumps({'study': 'ontology', 'model': MODEL, 'seed_dir': str(BASE), 'rows': rows}, indent=1))
