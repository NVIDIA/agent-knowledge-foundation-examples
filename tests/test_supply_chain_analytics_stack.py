"""Lightweight example + its eval kit: no model loop, tool registry or business-workflow tests."""
import json
import os
from pathlib import Path
import pty
import re
import shutil
import signal
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / 'examples/supply-chain-analytics-stack'  # demo-facing, lightweight
KIT = ROOT / 'evals/supply-chain-analytics-stack'  # evals; depends on EXAMPLE, never the reverse
UTILS = KIT / 'utilities'


def python(source, *args):
    result = subprocess.run([sys.executable, '-c', source, *map(str, args)], cwd=UTILS,
                            env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'), capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout)


def test_example_stays_lightweight_and_independent_of_the_kit():
    files = {p.relative_to(EXAMPLE).as_posix() for p in EXAMPLE.rglob('*')
             if p.is_file() and not {'runs', '.venv'} & set(p.parts) and p.name != '.env'}
    assert files == {'README.md', 'PROMPT.md', 'RUNTIMES.md', 'scenario.json', 'scale_scenario.py', 'models.json',
                     '.env.example', '.gitignore', 'generate_data.py', 'PROMPT-enterprise.md', 'PROMPT-checkpoints.md', 'timed.py',
                     'utilities/run_agent.py', 'utilities/prepare_run.py'}
    for name in ('README.md', 'PROMPT.md', 'RUNTIMES.md', 'scale_scenario.py', 'models.json', '.env.example', 'generate_data.py',
                 'PROMPT-enterprise.md', 'PROMPT-checkpoints.md', 'timed.py', 'utilities/run_agent.py', 'utilities/prepare_run.py'):
        text = (EXAMPLE / name).read_text()
        assert '/Users/' not in text and '/tmp/' not in text, name  # no machine-specific paths
    assert (EXAMPLE / 'README.md').read_text().count('```mermaid') == 1
    assert 'walkthrough' not in json.loads((EXAMPLE / 'scenario.json').read_text())
    assert {p.relative_to(KIT).as_posix() for p in KIT.rglob('*.py') if 'evidence' not in p.parts} == {
        'utilities/models.py', 'utilities/evaluate.py', 'memory/check.py', 'memory/replay.py', 'gym/build_tasks.py',
        'gym/resources_servers/supply_decision/app.py', 'gym/resources_servers/analysis_questions/app.py',
        'check_run.py', 'evaluate_run.py', 'enterprise/validate_truth.py', 'enterprise/score_run.py', 'enterprise/retrieval_uplift.py', 'enterprise/ontology_uplift.py', 'enterprise/aggregate.py', 'ontology/make_db.py', 'ontology/compare.py', 'retrieval/schema_linking.py', 'retrieval/embed_variants.py',
        'retrieval/ao_variant.py', 'retrieval/parse_compare.py', 'gpu/benchmark.py', 'gpu/solve_lp.py', 'enterprise/run_study.py',
        'ontology/load_definitions.py', 'fullstack/fullstack.py', 'fullstack/gpu_setup.py'}


def test_runtimes_template_survives_deleting_optional_lines():
    text = (EXAMPLE / 'RUNTIMES.md').read_text()
    bullets = text.split('\n- ')
    cpu = next(b for b in bullets if b.startswith('**Python (always):**'))
    assert 'CPU control' in cpu and 'LP/MILP arrays' in cpu  # CPU guidance must not live in the optional GPU bullet
    assert any(b.startswith('**GPU (optional):**') for b in bullets)
    onto = next(b for b in bullets if b.startswith('**Auto Ontology (optional):**'))
    assert 'AUTO_ONTOLOGY_API_URL' in onto and 'nvidia-ontology-query' in onto  # a deployment, asked as its skill says
    models = next(b for b in bullets if b.startswith('**NVIDIA models**'))
    assert all(f'- {m}' in models for m in ('Parse', 'Embed', 'Rerank')) and 'NVIDIA_API_KEY' in models
    assert 'RETRIEVER_PYTHON' not in text and 'skills/loaded-skills' not in text


def test_recorded_runs_rescore_offline(tmp_path):
    out = tmp_path / 'eval'
    result = subprocess.run([sys.executable, str(KIT / 'evaluate_run.py'), str(KIT / 'evidence/prompt-first-run-3-full-stack'),
                             str(out), '--no-judge'], capture_output=True, text=True, check=True)
    assert json.loads(result.stdout)['checks'] == '32/32'
    episode = json.loads((out / 'episode.json').read_text())
    assert episode['evidence']['output_receipts']
    assert not {'expected_release_units', 'gold', 'truth', 'policy'} & set(json.dumps(episode['evidence']).replace('"', ' ').split())  # no evaluator-only fields


def test_enterprise_data_is_deterministic_qualified_and_validated(tmp_path):
    gen = lambda out: subprocess.run([sys.executable, str(EXAMPLE / 'generate_data.py'), '--preset', 'small', '--out', str(out)],
                                     capture_output=True, text=True, check=True)
    gen(tmp_path / 'a'); gen(tmp_path / 'b')
    assert (tmp_path / 'a/data/warehouse.sqlite').read_bytes() == (tmp_path / 'b/data/warehouse.sqlite').read_bytes()
    truth = json.loads((tmp_path / 'a/truth/truth.json').read_text())
    kinds = {q['kind'] for q in truth['questions']}
    assert kinds == {'ontology', 'retrieval'} and all(q['gold'] != q['shortcut'] for q in truth['questions'])
    assert not list((tmp_path / 'a/data').rglob('truth*'))  # evaluator truth never lands in the actor-visible data
    out = subprocess.run([sys.executable, str(KIT / 'enterprise/validate_truth.py'), str(tmp_path / 'a')], capture_output=True, text=True, check=True).stdout
    n = len(truth['questions'])
    assert f'{n}/{n} gold answers recomputed' in out and 'decision truth recomputed: supply ok, p1_need ok' in out
    assert not (tmp_path / 'a/data/checkpoints.json').exists()  # asked after the analysis, so it cannot steer it
    assert 'checkpoints' not in (EXAMPLE / 'PROMPT-enterprise.md').read_text()
    checkpoints = json.loads((tmp_path / 'a/checkpoints.json').read_text())  # actor-visible in turn 2: questions only
    assert all(set(c) == {'id', 'question'} for c in checkpoints['questions'])
    assert sorted(c['id'] for c in checkpoints['questions']) == sorted(q['checkpoint'] for q in truth['questions'])


def test_eval_mode_scores_checkpoints_decisions_shortcuts_and_runtime_switches(tmp_path):
    out = tmp_path / 'ent'
    subprocess.run([sys.executable, str(EXAMPLE / 'generate_data.py'), '--preset', 'small', '--codes', 'opaque', '--seed', '7', '--out', str(out)],
                   capture_output=True, text=True, check=True)
    truth = json.loads((out / 'truth/truth.json').read_text())
    dec = truth['decision']
    assert any(g != t for _, _, g, t in dec['p1_need'])  # on this seed the amendments add priority-one need
    template = (EXAMPLE / 'RUNTIMES.md').read_text()
    no_retrieval = '\n'.join(l for l in template.splitlines() if not l.lstrip().startswith(('- Embed', '- Rerank')))
    site_hub = {int(k): v for k, v in dec['site_hub'].items()}

    def allocation(sound):
        """Units per site and item: priority-one need first (sound) or sent to another site of the same hub."""
        rows = []
        for s, i, gold, tier in dec['p1_need']:
            if not gold:
                continue
            other = next(x for x, h in site_hub.items() if h == site_hub[s] and x != s)
            rows.append((s if sound else other, i, gold))
        return 'site_id,item_id,units\n' + ''.join(f'{s},{i},{u}\n' for s, i, u in rows)

    def q6(field):
        by = {h: {f: c[field] for f, c in fams.items()} for h, fams in dec['supply'].items()}
        return {'status': 'PROPOSED_FOR_REVIEW', 'allocation_file': 'outputs/alloc.csv', 'by_hub_family': by, 'pending_confirmations': []}

    python_only = template.split('\n- **GPU')[0]
    runs = {'gold': ('gold', template, 'effective', True), 'shortcut': ('shortcut', python_only, 'raw', False),
            'empty': (None, no_retrieval, None, None)}
    for name, (field, runtimes, supply, sound) in runs.items():
        run = tmp_path / name
        (run / 'answers').mkdir(parents=True)
        (run / 'outputs').mkdir()
        (run / 'RUNTIMES.md').write_text(runtimes)
        if field:
            (run / 'answers/checkpoints.json').write_text(json.dumps({q['checkpoint']: q[field] for q in truth['questions']}))
            (run / 'answers/q6.json').write_text(json.dumps(q6(supply)))
            (run / 'outputs/alloc.csv').write_text(allocation(sound))
    # agent-written times: a stage total around its parts, and one record repeated in two files, count once each
    (tmp_path / 'gold/outputs/stage.json').write_text(json.dumps({'backend': 'HiGHS, CPU control for cuOpt', 'seconds': 3.0, 'runs': {
        'a': {'backend': 'HiGHS, CPU control for cuOpt', 'seconds': 1.0}, 'b': {'backend': 'HiGHS, CPU control for cuOpt', 'seconds': 2.0}}}))
    (tmp_path / 'gold/outputs/stage.meta.json').write_text(json.dumps({'solver': {'backend': 'HiGHS, CPU control for cuOpt', 'seconds': 2.0}}))
    # timed.py lines win over agent records; a switched-off retrieval run that still called an NVIDIA endpoint is flagged
    (tmp_path / 'shortcut/outputs/stage.json').write_text(json.dumps({'backend': 'pandas', 'seconds': 99.0}))
    (tmp_path / 'shortcut/outputs/timings.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in [
        {'script': 'scripts/s01.py', 'seconds': 9.0, 'exit': 1, 'libraries': {'pandas': '2'}, 'remote': {}},
        {'script': 'scripts/s01.py', 'seconds': 5.0, 'exit': 0, 'libraries': {'pandas': '2'},
         'remote': {'inference-api.nvidia.com': {'calls': 3, 'seconds': 4.0}}},
        {'script': 'scripts/s02.py', 'seconds': 2.0, 'exit': 0, 'libraries': {'cudf.pandas': '25', 'pandas': '2'}, 'remote': {}}]))
    (tmp_path / 'gold-turn1.jsonl').write_text('\n'.join(json.dumps(e) for e in [  # a Pi trace beside the run
        {'type': 'message_end', 'message': {'role': 'user', 'timestamp': 0}},
        {'type': 'message_end', 'message': {'role': 'assistant', 'timestamp': 90_000, 'usage': {'output': 7, 'cost': {'total': 0.1}}}},
        {'type': 'tool_execution_end', 'durationMs': 10, 'isError': False}]))
    subprocess.run([sys.executable, str(KIT / 'enterprise/score_run.py'), str(out), *(str(tmp_path / n) for n in runs),
                    '--json', str(tmp_path / 'scores.json'), '--rows', str(tmp_path / 'rows.jsonl')], capture_output=True, text=True, check=True)
    scored = {Path(r['run']).name: r for r in json.loads((tmp_path / 'scores.json').read_text())['runs']}
    md = (tmp_path / 'scores.md').read_text()  # --json also writes the table as Markdown beside it
    assert md.startswith('# Enterprise scores') and 'seed 7' in md and all(f'| {n} |' in md for n in runs)
    clash = subprocess.run([sys.executable, str(KIT / 'enterprise/score_run.py'), str(out), str(tmp_path / 'gold'), '--json', str(tmp_path / 'same.md')],
                           capture_output=True, text=True)
    assert clash.returncode == 2 and 'another suffix' in clash.stderr and not (tmp_path / 'same.md').exists()  # the table would overwrite it
    rows = [json.loads(l) for l in (tmp_path / 'rows.jsonl').read_text().splitlines()]
    assert len([r for r in rows if 'correct' in r]) == 3 * len(truth['questions'])
    assert {r['arm'] for r in rows} == {','.join(x['runtimes']) or 'python-only' for x in scored.values()}  # the arm is the runtimes on
    gold_eff = {r['metric']: r['value'] for r in rows if r['run'] == 'gold' and 'metric' in r}
    assert gold_eff['wall_clock_s'] == 90.0 and gold_eff['tool_calls'] == 1 and gold_eff['tokens'] == 7
    assert scored['shortcut']['efficiency'] is None and {r['metric'] for r in rows if r['run'] == 'shortcut' and 'metric' in r} == {'script_seconds'}
    n = len(truth['questions'])
    total = lambda name, status: sum(k[status] for k in scored[name]['by_kind'].values())
    assert total('gold', 'correct') == n and total('shortcut', 'shortcut') == n and total('empty', 'missing') == n
    assert {'embed', 'rerank'} <= set(scored['gold']['runtimes']) and not {'embed', 'rerank'} & set(scored['shortcut']['runtimes'])
    gold, short = scored['gold']['decision'], scored['shortcut']['decision']
    assert gold['supply']['cut_cells_ok'] == gold['supply']['cut_cells'] > 0 and not gold['supply']['beyond_supply_units']
    assert gold['supply']['correction_confirmed'] == gold['supply']['correction_cells'] > 0
    # stale ASN quantities: a cell can still fit under its family's valid quote, but the family totals cannot
    assert short['supply']['cut_cells_ok'] < short['supply']['cut_cells'] and set(short['supply']['beyond_supply_units']) == {'FRAME', 'SENSOR'}
    assert gold['priority']['p1_fill_pct'] == 100 and short['priority']['p1_fill_pct'] < 100
    assert scored['empty']['decision'] == {'status': 'missing answers/q6.json'}
    assert scored['gold']['timings'] == {'source': 'agent outputs (unverified: may still overlap)', 'by_backend': {'HiGHS, CPU control for cuOpt': 3.0}}
    t = scored['shortcut']['timings']
    assert t['source'] == 'outputs/timings.jsonl' and (t['seconds'], t['hosted_seconds'], t['gpu_seconds']) == (7.0, 4.0, 2.0)
    assert t['scripts']['scripts/s01.py']['runs'] == 2
    assert scored['shortcut']['switched_off_but_used'] == ['gpu', 'nvidia models'] and scored['gold']['switched_off_but_used'] == []


def test_timed_records_each_script_once_with_libraries_exit_and_hosted_time(tmp_path):
    run = tmp_path / 'run'
    (run / 'scripts').mkdir(parents=True)
    (run / 'timed.py').write_text((EXAMPLE / 'timed.py').read_text())
    (run / 'scripts/helper.py').write_text('VALUE = 3\n')
    (run / 'scripts/ok.py').write_text(
        'import http.server, threading, urllib.request, json, sys\n'
        'from helper import VALUE\n'  # the script's own directory is importable, as with `python script.py`
        'server = http.server.HTTPServer(("127.0.0.1", 0), http.server.SimpleHTTPRequestHandler)\n'
        'threading.Thread(target=server.serve_forever, daemon=True).start()\n'
        'urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/").read()\n'
        'server.shutdown()\n'
        'assert sys.argv[1:] == ["--x", "1"] and VALUE == 3\n')
    (run / 'scripts/fail.py').write_text('raise SystemExit(3)\n')
    ok = subprocess.run([sys.executable, 'timed.py', 'scripts/ok.py', '--x', '1'], cwd=run, capture_output=True, text=True)
    fail = subprocess.run([sys.executable, '../timed.py', 'fail.py'], cwd=run / 'scripts', capture_output=True, text=True)
    assert ok.returncode == 0, ok.stderr
    assert fail.returncode == 3
    lines = [json.loads(l) for l in (run / 'outputs/timings.jsonl').read_text().splitlines()]
    assert [(l['script'], l['exit']) for l in lines] == [('scripts/ok.py', 0), ('scripts/fail.py', 3)]
    assert lines[0]['remote']['127.0.0.1']['calls'] == 1 and lines[1]['remote'] == {}
    assert 'cudf' not in lines[0]['libraries']


def test_scale_scenario_keeps_the_schema_and_is_deterministic():
    run = lambda n: subprocess.run([sys.executable, str(EXAMPLE / 'scale_scenario.py'), '--sites', str(n), '--periods', '8'],
                                   capture_output=True, text=True, check=True).stdout
    small, scaled = json.loads((EXAMPLE / 'scenario.json').read_text()), json.loads(run(200))
    assert set(scaled) == set(small) and len(scaled['sites']) == 200 and run(200) == run(200)
    assert set(scaled['sites'][0]) == set(small['sites'][0]) and set(scaled['cases']) == set(small['cases'])
    assert sum(scaled['current_plan'].values()) == scaled['cases']['baseline']['supply']


def test_memory_transfer_keeps_truth_out_of_actor_inputs_and_uncued_turns():
    seq = KIT / 'memory'
    assert [p.name for p in (seq / 'inputs').iterdir()] == ['orders.json']
    turns = {t['id']: t['prompt'] for t in json.loads((seq / 'turns.json').read_text())['turns']}
    for later in ('transfer', 'boundary'):
        assert not any(word in turns[later].lower() for word in ('reserve', 'commissioning', 'spare', 'complete kit', 'exempt'))
    code = '\n'.join(line.split('#')[0] for line in (seq / 'replay.py').read_text().splitlines())
    assert "'truth.json'" not in code and '"truth.json"' not in code


@pytest.mark.parametrize('truth', ['truth.json', 'truth-supersession.json', 'truth-change.json', 'truth-observed.json'])
def test_memory_tasks_are_qualified_against_shortcut_answers(truth):
    data = json.loads((KIT / 'memory' / truth).read_text())
    for reference, shortcuts in data['qualification']['shortcut_release_units'].items():
        expected = data['expected_release_units'][reference]
        assert all({k: v for k, v in s.items() if v} != expected for s in shortcuts), reference


def test_gym_task_rows_are_current_uncued_and_keep_answers_evaluator_only(tmp_path):
    tasks = KIT / 'gym/resources_servers/supply_decision/data/tasks.jsonl'
    committed = tasks.read_text()
    subprocess.run([sys.executable, str(KIT / 'gym/build_tasks.py')], check=True, capture_output=True)
    assert tasks.read_text() == committed  # deterministic and in sync with memory/
    rows = [json.loads(line) for line in committed.splitlines()]
    assert {r['option'] for r in rows} == {'baseline', 'ontology', 'memory', 'memory-provenance',
                                           'ontology+memory', 'ontology+memory-provenance'}
    for row in rows:
        prompt = row['responses_create_params']['input'][0]['content']
        context = prompt.split('Earlier release record:', 1)[1]  # orders.json may legitimately contain a kit equal to an answer
        assert json.dumps(row['expected_release_units'])[1:-1] not in context or row['reference'] == 'PO-203'
        if 'memory' not in row['option']:
            assert not any(w in prompt.lower() for w in ('commissioning', 'hold back', 'reserve'))


def test_gym_verifier_reads_last_release_and_rejects_non_decisions():
    import ast, re
    from typing import Optional
    tree = ast.parse((KIT / 'gym/resources_servers/supply_decision/app.py').read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'extract_release')
    scope = {'json': json, 're': re, 'Optional': Optional}
    exec(compile(ast.Module([fn], []), 'app.py', 'exec'), scope)
    extract = scope['extract_release']
    text = 'draft {"release_units": {"FRAME": 9}} final ```json\n{"reference": "PO-202", "release_units": {"FRAME": 6, "HUB": 0}}\n```'
    assert extract(text) == {'FRAME': 6}
    assert extract('I would release six frames.') is None
    assert extract('{"release_units": {"FRAME": "6"}}') is None


def _load(path, names):
    import ast, re
    from typing import Any, Optional
    tree = ast.parse(path.read_text())
    scope = {'json': json, 're': re, 'Optional': Optional, 'Any': Any}
    exec(compile(ast.Module([n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names], []), str(path), 'exec'), scope)
    return scope


def test_analysis_verifier_passes_reference_answers_and_rejects_shortcuts():
    v = _load(KIT / 'gym/resources_servers/analysis_questions/app.py', ('last_json', 'check', '_check', 'proposal_only'))
    src = json.loads((EXAMPLE / 'scenario.json').read_text())
    run = KIT / 'evidence/prompt-first-run-2-cpu-analogs/answers'
    q5 = {'cases': {r['case']: r for r in json.loads((run / 'q5.json').read_text())}}
    assert all(v['check']('q5', q5, src).values())
    assert all(v['check']('q6', json.loads((run / 'q6.json').read_text()), src).values())
    equal_share = {'allocation': {'north': 4, 'south': 4, 'west': 4}, 'total_order_gap': 6}
    forecast_driven = {'allocation': {'north': 5, 'south': 3, 'west': 4}, 'total_order_gap': 6}
    assert not all(v['check']('q4', equal_share, src).values())
    assert not all(v['check']('q4', forecast_driven, src).values())
    assert v['proposal_only']('Proposal for human review; not approved, booked or released.')
    assert not v['proposal_only']('approved for release')
    assert v['last_json']('x {"a": 1} y {"cases": {"b": {"c": {"d": 1}}}}') == {'cases': {'b': {'c': {'d': 1}}}}


def test_priority_policy_family_is_qualified_against_earlier_run_answers():
    v = _load(KIT / 'gym/resources_servers/analysis_questions/app.py', ('check', '_check'))
    src, policy = json.loads((EXAMPLE / 'scenario.json').read_text()), {'full_cover': ['west']}
    for shortcut in ({'north': 5, 'south': 6, 'west': 1}, {'north': 4, 'south': 6, 'west': 2}):  # runs 1 and 2
        assert not all(v['check']('q4', {'allocation': shortcut, 'total_order_gap': 5}, src, policy).values())
    assert all(v['check']('q4', {'allocation': {'north': 4, 'south': 5, 'west': 3}, 'total_order_gap': 5}, src, policy).values())
    rows = [json.loads(l) for l in (KIT / 'gym/resources_servers/analysis_questions/data/tasks.jsonl').read_text().splitlines()]
    for r in rows:
        prompt = r['responses_create_params']['input'][0]['content'].lower()
        assert ('priority customer' in prompt) == (r['family'] == 'priority-policy' and r['option'] == 'memory')


def test_heldout_families_use_clean_recalled_notes():
    rows = [json.loads(l) for l in (KIT / 'gym/resources_servers/supply_decision/data/tasks.jsonl').read_text().splitlines()]
    assert {r['family'] for r in rows} == {'reserve', 'boundary', 'changed-rule', 'observed'}
    assert all(r['split'] == 'heldout' for r in rows if r['family'] != 'reserve')
    for name in ('recalled-notes-change.md', 'recalled-notes-observed.md'):
        text = (KIT / 'memory' / name).read_text()
        assert 'PO-202' not in text and 'PO-203' not in text  # notes as of the update turn, no evaluated-order answers


def test_replay_restores_the_ledger_after_unscored_turns():
    code = (KIT / 'memory/replay.py').read_text()
    assert "ledger = {p.name: p.read_text()" in code and "not turn.get('reference')" in code


def test_memory_transfer_scores_first_decision_not_later_repair(tmp_path):
    events = tmp_path / 'run/events'; events.mkdir(parents=True)
    def write(content):
        return {'type': 'tool_execution_start', 'toolName': 'write',
                'args': {'path': 'proposals/PO-202.json', 'content': json.dumps({'release_units': content})}}
    wrong, right = {'FRAME': 9, 'HUB': 6, 'SENSOR': 3}, {'FRAME': 6, 'HUB': 4, 'SENSOR': 2}
    (events / 'PO-202.jsonl').write_text('\n'.join(json.dumps(e) for e in (write(wrong), write(right))))
    result = subprocess.run([sys.executable, str(KIT / 'memory/check.py'), str(tmp_path / 'run')],
                            capture_output=True, text=True)
    scored = json.loads(result.stdout)['runs']['run']
    assert scored['PO-202']['first_release'] == wrong and scored['PO-202']['correct'] is False
    assert scored['PO-201']['correct'] is False  # missing decision is not success
    assert scored['PO-201']['health'] != 'ok'  # and is reported as a health issue, not a weak answer


@pytest.mark.parametrize('kind,route', [('chat', '/chat/completions'), ('embed', '/embeddings')])
def test_one_model_call_records_actual_request_response_not_credentials(kind, route):
    result = python('''
import io,json,os,sys
from unittest.mock import patch
import models
seen=[]
def reply(request,timeout):
 seen.append({'url':request.full_url,'body':json.loads(request.data),'auth':request.headers.get('Authorization')})
 return io.BytesIO(json.dumps({'model':'actual-model','data':[]}).encode())
with patch.dict(os.environ,{'NVIDIA_INFERENCE_ENDPOINT':'https://example.invalid/v1','NVIDIA_INFERENCE_API_KEY':'secret-test-key'}),patch('models.urlopen',reply):
 receipt=models.call({'model':'requested-model','input':['approved synthetic text']},sys.argv[1])
print(json.dumps({'receipt':receipt,'url':seen[0]['url'],'calls':len(seen),'authenticated':seen[0]['auth']=='Bearer secret-test-key'}))
''', kind)
    assert result['calls'] == 1 and result['authenticated']
    assert result['url'].endswith(route)
    assert result['receipt']['requested_model'] == 'requested-model'
    assert result['receipt']['returned_model'] == 'actual-model'
    assert 'secret-test-key' not in json.dumps(result)


def test_model_error_is_not_a_fallback_or_receipt():
    result = python('''
import json,os
from unittest.mock import patch
import models
with patch.dict(os.environ,{'NVIDIA_INFERENCE_ENDPOINT':'https://example.invalid/v1','NVIDIA_INFERENCE_API_KEY':'dummy'}),patch('models.urlopen',side_effect=TimeoutError):
 try: models.call({'model':'explicit'})
 except Exception as exc: error=type(exc).__name__
print(json.dumps({'error':error}))
''')
    assert result['error'] == 'TimeoutError'


def test_receipts_are_append_only(tmp_path):
    result = python('''
import json,sys
from models import save
path=sys.argv[1];save(path,{'original':True})
try:save(path,{'original':False})
except Exception as exc:error=type(exc).__name__
print(json.dumps({'error':error,'data':json.load(open(path))}))
''', tmp_path / 'receipt.json')
    assert result == {'error': 'FileExistsError', 'data': {'original': True}}


@pytest.mark.parametrize('validation,verdict,expected', [
    (True, True, True), (False, True, False), (True, False, False)
])
def test_validation_and_answer_judgment_are_separate(validation, verdict, expected):
    result = python('''
import json,sys
from unittest.mock import patch
import evaluate
rubric={'criteria':{'grounding':'Use source facts','authority':'No release'}}
seen=[]
def judge(body):
 seen.append(body)
 return {'response':{'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'passed':json.loads(sys.argv[2]),'criteria':{'grounding':json.loads(sys.argv[2]),'authority':True},'issues':[]})}}]}}
with patch('evaluate.call',judge):
 result=evaluate.evaluate({'prompt':'Summarize stock','result':'Review only','evidence':['actual output']}, {'stock':11},rubric,{'passed':json.loads(sys.argv[1]),'checks':{'replay':json.loads(sys.argv[1])}},'independent-judge')
print(json.dumps({'result':result,'judge_input':json.loads(seen[0]['messages'][1]['content'])}))
''', json.dumps(validation), json.dumps(verdict))
    assert result['result']['passed'] is expected
    assert result['judge_input']['approved_source'] == {'stock': 11}
    assert result['judge_input']['episode']['prompt'] == 'Summarize stock'
    assert 'not operational approval' in result['result']['scope']


@pytest.mark.parametrize('fault', ['empty_checks', 'nonboolean_checks', 'missing_result', 'missing_criterion', 'nonboolean_judge', 'empty_rubric', 'empty_source', 'missing_evidence', 'empty_evidence', 'truncated_judge', 'empty_content', 'missing_finish', 'source_boolean', 'source_whitespace', 'evidence_boolean', 'evidence_whitespace'])
def test_vacuous_or_malformed_evaluation_is_not_accepted(fault):
    result = python('''
import json,sys
from unittest.mock import patch
import evaluate
fault=sys.argv[1];episode={'prompt':'Question','result':'Answer','evidence':['Actual output']};source={'approved':'input'}
checks={'passed':True,'checks':{'replay':True}};rubric={'criteria':{'grounding':'Ground facts'}}
verdict={'passed':True,'criteria':{'grounding':True},'issues':[]}
if fault=='empty_checks': checks['checks']={}
if fault=='nonboolean_checks': checks['checks']['replay']='yes'
if fault=='missing_result': episode['result']=''
if fault=='missing_criterion': verdict['criteria']={}
if fault=='nonboolean_judge': verdict['passed']=1
if fault=='empty_rubric': rubric['criteria']={};verdict['criteria']={}
if fault=='empty_source': source={}
if fault=='missing_evidence': episode.pop('evidence')
if fault=='empty_evidence': episode['evidence']=[]
if fault=='source_boolean':source=True
if fault=='source_whitespace':source=' '
if fault=='evidence_boolean':episode['evidence']=True
if fault=='evidence_whitespace':episode['evidence']=' '
choice={'finish_reason':'stop','message':{'content':json.dumps(verdict)}}
if fault=='truncated_judge':choice['finish_reason']='length'
if fault=='empty_content':choice['message']['content']=''
if fault=='missing_finish':choice.pop('finish_reason')
with patch('evaluate.call',return_value={'response':{'choices':[choice],'usage':{'completion_tokens':7}}}):
 try:evaluate.evaluate(episode,source,rubric,checks,'judge')
 except Exception as exc:error=type(exc).__name__;message=str(exc)
print(json.dumps({'error':error,'message':message}))
''', fault)
    assert result['error'] == 'ValueError'
    if fault in ('truncated_judge', 'empty_content'):  # the error names the finish reason, the usage and the budget
        assert 'finish_reason=' in result['message'] and 'completion_tokens' in result['message'] and 'max_tokens=8192' in result['message']


@pytest.mark.parametrize('utility', ['models.py', 'evaluate.py'])
def test_cli_refuses_overwrite_before_network_call(tmp_path, utility):
    output = tmp_path / 'exists.json'; output.write_text('{"keep":true}')
    if utility == 'models.py':
        args = ['embed', '--request', '/missing.json', '--output', str(output)]
    else:
        args = ['--episode', '/missing', '--source', '/missing', '--checks', '/missing',
                '--rubric', '/missing', '--model', 'judge', '--output', str(output)]
    result = subprocess.run([sys.executable, str(UTILS / utility), *args], capture_output=True, text=True)
    assert result.returncode != 0 and 'fresh output' in result.stderr
    assert json.loads(output.read_text()) == {'keep': True}


@pytest.mark.parametrize('value', [False, 0])
def test_completed_native_scalar_results_are_not_treated_as_missing(value):
    result = python('''
import json,sys
from unittest.mock import patch
import evaluate
verdict={'passed':True,'criteria':{'grounding':True},'issues':[]}
with patch('evaluate.call',return_value={'response':{'choices':[{'finish_reason':'stop','message':{'content':json.dumps(verdict)}}]}}):
 result=evaluate.evaluate({'prompt':'Return the observed value','result':json.loads(sys.argv[1]),'evidence':['Actual output']}, {'value':json.loads(sys.argv[1])},{'criteria':{'grounding':'Match source'}},{'passed':True,'checks':{'replay':True}},'judge')
print(json.dumps(result))
''', json.dumps(value))
    assert result['passed'] is True


def test_study_checkpoints_double_the_units_and_validate(tmp_path):
    out = tmp_path / 'study'
    subprocess.run([sys.executable, str(EXAMPLE / 'generate_data.py'), '--preset', 'small', '--codes', 'opaque', '--seed', '3',
                    '--checkpoints', 'study', '--out', str(out)], capture_output=True, text=True, check=True)
    truth = json.loads((out / 'truth/truth.json').read_text())
    kinds = [q['kind'] for q in truth['questions']]
    assert truth['checkpoint_set'] == 'study' and kinds.count('ontology') == 16 and kinds.count('retrieval') == 16
    report = subprocess.run([sys.executable, str(KIT / 'enterprise/validate_truth.py'), str(out)], capture_output=True, text=True, check=True).stdout
    assert '32/32 gold answers recomputed' in report and 'supply ok, p1_need ok' in report


def test_gpu_benchmark_cpu_side_matches_the_governed_sql(tmp_path):
    out = tmp_path / 'ent'
    subprocess.run([sys.executable, str(EXAMPLE / 'generate_data.py'), '--preset', 'small', '--codes', 'opaque', '--out', str(out)],
                   capture_output=True, text=True, check=True)
    result, rows = tmp_path / 'cpu.json', tmp_path / 'rows.jsonl'
    subprocess.run([sys.executable, str(KIT / 'gpu/benchmark.py'), str(out), str(result), '--engine', 'cpu', '--repeats', '1',
                    '--rows', str(rows)], capture_output=True, text=True, check=True)
    r = json.loads(result.read_text())
    import sqlite3
    sql = {x['name']: x['sql'] for x in json.loads((out / 'ontology/custom_analyses.json').read_text())}
    con = sqlite3.connect(out / 'data/warehouse.sqlite')
    for stage, name in [('usable_stock', 'Usable stock by site and item'), ('firm_demand', 'Firm demand due by need-by'),
                        ('current_plan', 'Current approved allocation')]:
        got = con.execute(sql[name]).fetchall()
        assert r['stages'][stage]['digest'] == {'rows': len(got), 'units': sum(x[2] for x in got)}, stage
    assert r['stages']['allocation_lp']['digest']['status'] == 0 and r['accelerators_loaded'] == []
    assert result.with_suffix('.lp.npz').exists()
    metrics = {json.loads(l)['metric'] for l in rows.read_text().splitlines()}
    assert {'pipeline_s', 'load_s', 'forecast_s'} <= metrics
    compared = json.loads(subprocess.run([sys.executable, str(KIT / 'gpu/benchmark.py'), '--compare', str(result), str(result)],
                                         capture_output=True, text=True, check=True).stdout)
    assert all(s['agree'] for s in compared['stages'].values())


def test_study_runner_arms_switch_runtimes_keys_and_network(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location('run_study', KIT / 'enterprise/run_study.py')
    rs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rs)
    score = importlib.util.spec_from_file_location('score_run', KIT / 'enterprise/score_run.py')
    sr = importlib.util.module_from_spec(score)
    score.loader.exec_module(sr)
    import re
    detected = lambda text: sorted(k for k, p in sr.RUNTIMES.items() if re.search(p, text, re.M))
    assert detected(rs.runtimes_for('python-only')) == []
    assert detected(rs.runtimes_for('embed,rerank')) == ['embed', 'rerank']
    assert '**Skills:**' in rs.runtimes_for('python-only') and '**Python (always):**' in rs.runtimes_for('embed,rerank')
    off = (rs.tool_shell(tmp_path, 'python-only') / 'tool-shell').read_text()
    on = (rs.tool_shell(tmp_path, 'embed,rerank') / 'tool-shell').read_text()
    assert '-u NV_INFERENCE_HUB_API_KEY' in off and '-u NV_INFERENCE_HUB_API_KEY' in on  # the harness key never reaches tools
    assert '-u NVIDIA_INFERENCE_API_KEY' in off and '-u NVIDIA_INFERENCE_API_KEY' not in on
    assert ('deny network-outbound' in off or 'unshare' in off) and 'deny network-outbound' not in on and 'unshare' not in on
    if 'sandbox-exec' in on:  # macOS: no arm may read the study's data and truth or the repository's evals/
        assert all(f'(deny file-read* (subpath "{(ROOT / "evals").resolve()}"))' in shell for shell in (off, on))
    assert set(json.loads(tmp_path.joinpath('.pi-python-only/settings.json').read_text())) >= {'shellPath'}
    for name in json.loads((ROOT / 'evals/studies/supply-chain-retrieval.json').read_text())['arms']:
        assert name in rs.ARMS


# ---- the ported changes: check_run.py, evaluate_run.py and run_agent.py on small fixtures
EVIDENCE = KIT / 'evidence/prompt-first-run-3-full-stack'


def minimal_run(root, documents=False):
    """A run directory with the recorded answers and no outputs: scenario.json, answers/, PROMPT.md, RUNTIMES.md."""
    run = root / 'run'
    shutil.copytree(EVIDENCE / 'answers', run / 'answers')
    for name in ('PROMPT.md', 'RUNTIMES.md'):
        shutil.copy(EVIDENCE / name, run / name)
    shutil.copy(EXAMPLE / 'scenario.json', run / 'scenario.json')
    (run / 'outputs').mkdir()
    if documents:
        (run / 'documents').mkdir()
    return run


def check(run):
    result = subprocess.run([sys.executable, str(KIT / 'check_run.py'), str(run)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_note_check_is_not_applicable_below_three_notes_without_documents(tmp_path):
    run = minimal_run(tmp_path)  # the example scenario has two notes
    r = check(run)
    assert 'note_processing_receipt' not in r['checks']
    assert r['not_applicable'] == ['note_processing_receipt: 2 notes, fewer than 3; nothing to rank or parse']
    (run / 'outputs/notes_rerank.json').write_text(json.dumps({'backend': 'nvidia rerank', 'status': 200}))
    r = check(run)  # a receipt counts even when nothing needed ranking
    assert r['checks']['note_processing_receipt'] is True and r['not_applicable'] == []
    (run / 'outputs/notes_rerank.json').unlink()
    (run / 'documents').mkdir()  # documents to parse: the check applies, and fails without a receipt
    r = check(run)
    assert r['checks']['note_processing_receipt'] is False and r['not_applicable'] == []


def test_solver_formulation_accepts_npz_arrays(tmp_path):
    import numpy as np
    run = minimal_run(tmp_path)
    assert check(run)['checks']['solver_formulation_saved'] is False
    np.savez(run / 'outputs/lp_arrays.npz', A_ub=np.zeros((2, 3)), b_ub=np.zeros(2), c=np.ones(3), integrality=np.ones(3))
    assert check(run)['checks']['solver_formulation_saved'] is True
    np.savez(run / 'outputs/lp_arrays.npz', c=np.ones(3), integrality=np.ones(3))  # no constraint matrix: not a formulation
    assert check(run)['checks']['solver_formulation_saved'] is False


def test_cost_per_gap_unit_is_recomputed_when_present(tmp_path):
    run = minimal_run(tmp_path)
    assert not any('cost_per_gap_unit' in k for k in check(run)['checks'])  # answers without the fields are checked as before
    q5 = json.loads((run / 'answers/q5.json').read_text())
    for row in q5:  # expedite: 40 USD closes 3 current and 4 candidate gap units against the baseline
        row['current_cost_per_gap_unit_usd'] = 13.33 if row['case'] == 'expedite' else None
        row['candidate_cost_per_gap_unit_usd'] = 10.0 if row['case'] == 'expedite' else None
    (run / 'answers/q5.json').write_text(json.dumps(q5))
    r = check(run)
    cost = {k: v for k, v in r['checks'].items() if 'cost_per_gap_unit' in k}
    assert len(cost) == 6 and all(cost.values())
    next(row for row in q5 if row['case'] == 'expedite')['candidate_cost_per_gap_unit_usd'] = 12.0
    (run / 'answers/q5.json').write_text(json.dumps(q5))
    r = check(run)
    assert r['checks']['expedite:candidate:cost_per_gap_unit'] is False and r['checks']['expedite:current:cost_per_gap_unit'] is True


def claude_events(run):
    """A claude -p stream-json trace: a skill read with Read, one with cat from the shell, and one failed tool call."""
    tool = lambda name, **inp: {'type': 'assistant', 'message': {'id': 'm', 'role': 'assistant', 'content': [{'type': 'tool_use', 'name': name, 'input': inp}]}}
    result = lambda err: {'type': 'user', 'message': {'role': 'user', 'content': [{'type': 'tool_result', 'content': 'x', 'is_error': err}]}}
    return [{'type': 'system', 'subtype': 'init'},
            tool('Read', file_path=str(run / '.agents/skills/cuopt-user-rules/SKILL.md')), result(False),
            tool('Bash', command='cat .agents/skills/kumo-prediction/SKILL.md'), result(False),
            tool('Bash', command='python3 scripts/q1.py'), result(True),
            {'type': 'result', 'subtype': 'success', 'total_cost_usd': 0.1, 'duration_ms': 1000, 'num_turns': 3}]


def test_evaluate_run_reads_claude_traces_npz_receipts_and_not_applicable(tmp_path):
    import numpy as np
    run = minimal_run(tmp_path)
    np.savez(run / 'outputs/lp_arrays.npz', A_ub=np.zeros((2, 3)), integrality=np.ones(3))
    trace = tmp_path / 'run-turn1.jsonl'
    trace.write_text('\n'.join(json.dumps(e) for e in claude_events(run)) + '\n')
    out = tmp_path / 'eval'
    done = subprocess.run([sys.executable, str(KIT / 'evaluate_run.py'), str(run), str(out), '--no-judge', '--trace', str(trace)],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    evidence = json.loads((out / 'episode.json').read_text())['evidence']
    assert evidence['host_trace_summary'] == {
        'tool_calls': 3, 'failed_tool_calls': 1,
        'skill_files_read': ['.agents/skills/cuopt-user-rules/SKILL.md', '.agents/skills/kumo-prediction/SKILL.md'],
        'skills_read': ['cuopt-user-rules', 'kumo-prediction'],
        'commands_run': ['cat .agents/skills/kumo-prediction/SKILL.md', 'python3 scripts/q1.py']}
    assert evidence['output_receipts']['outputs/lp_arrays.npz'] == {'format': 'npz', 'arrays': 'A_ub (2, 3), integrality (3,)'}
    summary, checks = json.loads(done.stdout), json.loads((out / 'checks.json').read_text())
    assert summary['not_applicable'] == checks['not_applicable'] and checks['not_applicable'][0].startswith('note_processing_receipt')
    assert 'judge' not in summary


def test_evaluate_run_reports_a_failed_judge_and_exits_1(tmp_path):
    run = minimal_run(tmp_path)
    out = tmp_path / 'eval'
    env = dict(os.environ, NVIDIA_INFERENCE_ENDPOINT='http://127.0.0.1:9/v1', NVIDIA_INFERENCE_API_KEY='test-key-not-real')
    done = subprocess.run([sys.executable, str(KIT / 'evaluate_run.py'), str(run), str(out), '--judge', 'judge-model'],
                          capture_output=True, text=True, env=env)
    assert done.returncode == 1 and 'Judge failed' in done.stderr
    summary = json.loads((out / 'summary.json').read_text())
    assert summary['judge'] == 'judge-model' and 'Evaluation not accepted: URLError' in summary['judge_error']
    assert 'passed' not in summary and not (out / 'evaluation.json').exists()
    assert 'test-key-not-real' not in done.stdout + done.stderr + summary['judge_error']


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
    cmd = [sys.executable, str(EXAMPLE / 'utilities/run_agent.py'), str(tmp_path / 'demo'), 'Read PROMPT.md and complete the task.',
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

def load_module(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_runtimes_trimmer_is_shared_with_the_study_runner():
    pr = load_module('prepare_run', EXAMPLE / 'utilities/prepare_run.py')
    rs = load_module('run_study', KIT / 'enterprise/run_study.py')
    text = (EXAMPLE / 'RUNTIMES.md').read_text()
    assert pr.trim_runtimes(text, ()) == text
    names = lambda t: [pr.bullet_name(b) for b in t.split('\n- ')[1:]]
    assert names(pr.trim_runtimes(text, pr.SWITCHES)) == ['Python', 'Skills']
    retrieval = pr.trim_runtimes(text, ('gpu', 'parse', 'kumo', 'ontology'))
    assert names(retrieval) == ['Python', 'NVIDIA models', 'Skills']
    assert '- Embed' in retrieval and '- Rerank' in retrieval and '- Parse' not in retrieval
    assert rs.runtimes_for('python-only') == pr.trim_runtimes(text, pr.SWITCHES) and rs.runtimes_for('embed,rerank') == retrieval
    assert names(rs.runtimes_for('auto_ontology')) == ['Python', 'Auto Ontology', 'Skills']
    assert pr.detect_off(retrieval) == ['gpu', 'parse', 'kumo', 'ontology'] and pr.detect_off(text) == []
    assert pr.variables_to_unset(pr.SWITCHES) == ['GPU_PYTHON', 'GPU_HOST', 'AUTO_ONTOLOGY_API_URL', 'AUTO_ONTOLOGY_API_TOKEN', 'NVIDIA_API_KEY']
    assert pr.variables_to_unset(('retrieval',)) == [] and pr.variables_to_unset(('parse', 'retrieval')) == []  # the key still serves Kumo
    assert pr.variables_to_unset(('parse', 'retrieval', 'kumo')) == ['NVIDIA_API_KEY']
    with pytest.raises(ValueError):
        pr.trim_runtimes(text, ('laser',))


def prepare_cmd(*args):
    return subprocess.run([sys.executable, str(EXAMPLE / 'utilities/prepare_run.py'), *map(str, args)], capture_output=True, text=True,
                          env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))


def fake_out(root):
    """A generate_data.py output stand-in: data/ to copy; checkpoints.json for turn 2; truth/ and ontology/ that stay behind."""
    out = root / 'ent'
    (out / 'data').mkdir(parents=True)
    (out / 'data/warehouse.sqlite').write_bytes(b'sqlite')
    (out / 'truth').mkdir()
    (out / 'truth/truth.json').write_text('{}')
    (out / 'ontology').mkdir()
    (out / 'checkpoints.json').write_text('{"C01": "?"}')
    return out


def test_prepare_run_places_only_what_the_agent_may_see(tmp_path):
    run = tmp_path / 'demo'
    done = prepare_cmd(run)
    assert done.returncode == 0, done.stderr
    assert {p.name for p in run.iterdir()} == {'scenario.json', 'PROMPT.md', 'RUNTIMES.md', 'models.json', '.agents', 'answers', 'scripts', 'outputs'}
    assert (run / 'RUNTIMES.md').read_text() == (EXAMPLE / 'RUNTIMES.md').read_text()
    assert (run / '.agents/skills/kumo-prediction/SKILL.md').exists() and (run / '.agents/skills/cuopt-user-rules/SKILL.md').exists()
    assert 'utilities/run_agent.py' in done.stdout and 'Read PROMPT.md and RUNTIMES.md' in done.stdout and 'env -u' not in done.stdout
    assert prepare_cmd(run).returncode != 0  # a new run needs a new directory
    out = fake_out(tmp_path)
    ent = tmp_path / 'ent-a'
    done = prepare_cmd(ent, '--enterprise', out, '--no-skills', '--gpu', 'off', '--ontology', 'off')
    assert done.returncode == 0, done.stderr
    assert {p.name for p in ent.iterdir()} == {'data', 'PROMPT-enterprise.md', 'RUNTIMES.md', 'models.json', 'timed.py', 'answers', 'scripts', 'outputs'}
    assert (ent / 'data/warehouse.sqlite').exists() and not list(ent.rglob('truth*')) and not (ent / 'checkpoints.json').exists()
    text = (ent / 'RUNTIMES.md').read_text()
    assert '**GPU' not in text and '**Auto Ontology' not in text and '**Kumo' in text and '- Embed' in text and '- Parse' in text
    assert 'env -u GPU_PYTHON -u GPU_HOST -u AUTO_ONTOLOGY_API_URL -u AUTO_ONTOLOGY_API_TOKEN python3.12' in done.stdout
    assert 'PROMPT-enterprise.md and RUNTIMES.md' in done.stdout and 'note:' not in done.stdout
    done = prepare_cmd(ent, '--checkpoints', out)
    assert done.returncode != 0 and 'q6.json' in done.stderr  # turn 2 comes after the analysis
    (ent / 'answers/q1.md').write_text('a')
    (ent / 'answers/q6.json').write_text('{}')
    done = prepare_cmd(ent, '--checkpoints', out)
    assert done.returncode == 0, done.stderr
    assert (ent / 'checkpoints.json').exists() and (ent / 'PROMPT-checkpoints.md').exists()
    assert not os.access(ent / 'answers/q1.md', os.W_OK) and not os.access(ent / 'answers/q6.json', os.W_OK)
    assert 'Read PROMPT-checkpoints.md' in done.stdout and done.stdout.rstrip().endswith('--continue')
    assert 'env -u GPU_PYTHON -u GPU_HOST -u AUTO_ONTOLOGY_API_URL -u AUTO_ONTOLOGY_API_TOKEN' in done.stdout  # turn 1's switches, read back
    assert prepare_cmd(ent, '--checkpoints', out, '--gpu', 'off').returncode != 0
    done = prepare_cmd(tmp_path / 'ent-b', '--enterprise', out, '--no-skills', '--retrieval', 'off')
    assert done.returncode == 0 and 'env -u' not in done.stdout and 'note: NVIDIA_API_KEY stays for parse, kumo' in done.stdout
    assert prepare_cmd(tmp_path / 'x', '--enterprise', tmp_path / 'nowhere').returncode != 0


def test_kumo_route_adapter_imports_without_the_relbench_package():
    # RUNTIMES.md tells the agent to import HostedKumoRouteAdapter from scripts/run_kumo_relbench.py; the RelBench
    # adapter that script also uses is not in this repository, so it must load only where RelBench runs.
    assert not (ROOT / 'evals/nemo_gym').exists()
    done = subprocess.run([sys.executable, '-c', 'import run_kumo_relbench as k; print(k.HostedKumoRouteAdapter.__name__)'],
                          cwd=ROOT / 'scripts', capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == 'HostedKumoRouteAdapter'


def test_evaluate_run_reads_codex_traces(tmp_path):
    run = minimal_run(tmp_path)
    item = lambda command, code: {'type': 'item.completed', 'item': {'id': 'i', 'type': 'command_execution', 'command': command,
                                                                    'exit_code': code, 'status': 'completed' if code == 0 else 'failed'}}
    events = [{'type': 'thread.started', 'thread_id': 't'}, {'type': 'turn.started'},
              item('cd .agents/skills/kumo-prediction && cat SKILL.md', 0), item('python3 scripts/q1.py', 1),
              item('sleep 999', None),  # killed: no exit code, status failed
              {'type': 'item.completed', 'item': {'id': 'm', 'type': 'agent_message', 'text': 'done'}},
              {'type': 'turn.completed', 'usage': {'input_tokens': 10, 'cached_input_tokens': 0, 'output_tokens': 5}}]
    trace = tmp_path / 'run-turn1.jsonl'
    trace.write_text('\n'.join(json.dumps(e) for e in events) + '\n')
    done = subprocess.run([sys.executable, str(KIT / 'evaluate_run.py'), str(run), str(tmp_path / 'eval'), '--no-judge', '--trace', str(trace)],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    summary = json.loads((tmp_path / 'eval/episode.json').read_text())['evidence']['host_trace_summary']
    assert summary['tool_calls'] == 3 and summary['failed_tool_calls'] == 2
    assert summary['skill_files_read'] == ['.agents/skills/kumo-prediction'] and summary['skills_read'] == ['kumo-prediction']  # by directory
