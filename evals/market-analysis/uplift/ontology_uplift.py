#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ontology uplift on the qualified questions: the same model and data access, different knowledge.

  python3 evals/market-analysis/uplift/ontology_uplift.py DB.sqlite OUT_DIR --arms ARM,... [--repeats 3] [--token-file F]

Arms:
  schema_profile             SQLite DDL + distinct values of low-cardinality text columns; the model writes one query
  schema_definitions         the same + the governed definitions (ontology_definitions.json) as plain text
  auto_ontology              native Auto Ontology text-to-SQL (REST gateway) as compiled from the database alone
  auto_ontology_definitions  the same after push_definitions.py has added the definitions as descriptions
Every arm's SQL runs on the same database; the answer must be exactly one number. A question is scored against its gold
under its tolerance; whether the answer equals the shortcut is recorded too. An arm that returns no SQL is wrong; only
transport and provider errors (HTTP, timeouts) are 'health', reported apart from accuracy. Auto Ontology is reached at
AUTO_ONTOLOGY_API_URL (default http://localhost:3000). The model is the chat model in the example's models.json (Auto Ontology's reasoning model here), and
NVIDIA_API_KEY comes from the environment. DB is the example database from utilities/build_database.py.
"""
import argparse
import json
import os
import re
import sqlite3
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'examples' / 'market-analysis' / 'utilities'))
from models import MODELS, call  # noqa: E402

AO_URL = os.environ.get('AUTO_ONTOLOGY_API_URL', 'http://localhost:3000').rstrip('/')  # the web app, as for MCP
QUESTIONS = json.loads((HERE / 'ontology_questions.json').read_text())['questions']
DEFINITIONS = json.loads((HERE / 'ontology_definitions.json').read_text())['tables']
DEFINITION_TEXT = '\n'.join([f"{t['table']}: {t['description']}" for t in DEFINITIONS] +
                            [f"{t['table']}.{c}: {d}" for t in DEFINITIONS for c, d in t['columns'].items()])


def extract_sql(text):
    """The last fenced code block (```sql or any language), else the text itself when it is a bare SELECT/WITH statement."""
    blocks = re.findall(r'```[a-zA-Z]*\s*(.*?)```', text, re.S)
    if blocks:
        return blocks[-1].strip()
    text = text.strip()
    return text if re.match(r'(?is)^(with|select)\b', text) else ''


def matches(value, gold, tolerance):
    mode, tol = tolerance
    return abs(value - gold) <= (tol if mode == 'abs' else tol * abs(gold))


class Study:
    def __init__(self, db, model, token_file):
        self.db, self.model = db, model
        self.token = Path(token_file).expanduser().read_text().strip() if token_file else None
        con = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
        tables = [t for (t,) in con.execute("select name from sqlite_master where type='table'")]
        self.schema = '\n'.join(sql for (sql,) in con.execute("select sql from sqlite_master where type='table'"))
        profile = []
        for t in tables:
            for col in [r[1] for r in con.execute(f'pragma table_info("{t}")')]:
                vals = [v for (v,) in con.execute(f'select distinct "{col}" from "{t}" limit 13') if isinstance(v, str)]
                if vals and len(vals) <= 12:
                    profile.append(f"{t}.{col}: {', '.join(map(repr, vals))}")
        self.profile = '\n'.join(profile)

    def execute(self, sql):
        try:
            with sqlite3.connect(f'file:{self.db}?mode=ro', uri=True) as con:
                out = con.execute(sql).fetchall()
        except Exception as e:
            return None, f'malformed: sql error {str(e)[:80]}'
        if len(out) != 1 or len(out[0]) != 1 or not isinstance(out[0][0], (int, float)):
            return None, f'malformed: {len(out)} rows'
        return float(out[0][0]), 'ok'

    def llm_sql(self, question, definitions):
        context = f'SQLite schema:\n{self.schema}\n\nDistinct values of low-cardinality text columns:\n{self.profile}'
        if definitions:
            context += f'\n\nGoverned definitions:\n{DEFINITION_TEXT}'
        body = {'model': self.model, 'max_tokens': 8000, 'messages': [{'role': 'user', 'content':
                f'{context}\n\nQuestion: {question}\nAnswer with one SQLite query that returns exactly one number, in a ```sql code block.'}]}
        for attempt in range(3):
            try:
                choice = call(body, 'chat')['response']['choices'][0]
                sql = extract_sql(choice['message'].get('content') or '')
                return (sql, 'ok') if sql else ('', f"no SQL ({choice.get('finish_reason')})")  # the model's failure: scored wrong
            except Exception as e:
                if attempt == 2:
                    return '', f'health: {type(e).__name__}'
                time.sleep(5)

    def auto_ontology(self, question):
        req = urllib.request.Request(AO_URL + '/api/chat/completions',
                                     json.dumps({'question': question + ' Return a single number.', 'target_db': 'market'}).encode(),
                                     {'x-api-key': self.token, 'Content-Type': 'application/json', 'Accept': 'text/event-stream'})
        try:
            sql = ''
            with urllib.request.urlopen(req, timeout=1200) as r:
                for raw in r:
                    line = raw.decode('utf-8', 'replace').strip()
                    if not line.startswith('data:') or line[5:].strip() == '[DONE]':
                        continue
                    try:
                        event = json.loads(line[5:].strip())
                    except ValueError:
                        continue
                    if isinstance(event, dict) and event.get('type') == 'result':
                        sql = (event.get('answer') or {}).get('sql_code') or sql
            return sql, 'ok' if sql else 'no SQL returned'  # Auto Ontology's own failure: scored wrong
        except Exception as e:
            return '', f'health: {type(e).__name__}'

    def ao_has_definitions(self):
        req = urllib.request.Request(AO_URL + '/api/terms', headers={'x-api-key': self.token, 'Accept': 'application/json'})
        terms = json.load(urllib.request.urlopen(req, timeout=60))['terms']
        return any('Definition:' in (t.get('description') or '') for t in terms)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('db', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--arms', required=True)
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--token-file', help='Auto Ontology API token file, for the auto_ontology arms')
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    arms = a.arms.split(',')
    study = Study(a.db, MODELS['chat']['model'], a.token_file)
    if any(arm.startswith('auto_ontology') for arm in arms):
        has = study.ao_has_definitions()
        for arm in arms:
            if arm == 'auto_ontology' and has or arm == 'auto_ontology_definitions' and not has:
                sys.exit(f'{arm}: Auto Ontology descriptions {"already include" if has else "lack"} the definitions; run push_definitions.py first')
    run = {'schema_profile': lambda q: study.llm_sql(q, False), 'schema_definitions': lambda q: study.llm_sql(q, True),
           'auto_ontology': study.auto_ontology, 'auto_ontology_definitions': study.auto_ontology}

    def one(job):
        q, arm, rep = job
        started = time.monotonic()
        sql, status = run[arm](q['question'])
        value, note = study.execute(sql) if sql else (None, status)
        row = {'q': q['id'], 'arm': arm, 'rep': rep, 'gold': q['gold'], 'value': value,
               'correct': value is not None and matches(value, q['gold'], q['tolerance']),
               'shortcut_answer': value is not None and matches(value, q['shortcut'], q['tolerance']),
               'health': note.startswith('health'), 'note': note, 'seconds': round(time.monotonic() - started, 1), 'sql': sql}
        print(q['id'], arm, rep, row['correct'], value, note, flush=True)
        return row

    jobs = [(q, arm, rep) for arm in arms for q in QUESTIONS for rep in range(a.repeats)]
    with ThreadPoolExecutor(a.workers) as pool:
        rows = list(pool.map(one, jobs))
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out / f"ontology-uplift-{'-'.join(arms)}.json"
    out.write_text(json.dumps({'study': 'ontology', 'model': study.model, 'dataset': 'market-analysis', 'questions': len(QUESTIONS),
                               'repeats': a.repeats, 'rows': rows}, indent=1) + '\n')
    print('wrote', out)


if __name__ == '__main__':
    main()
