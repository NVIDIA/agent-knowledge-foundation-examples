# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Market analysis example and its eval kit: offline checks only (no network, models, GPU or Auto Ontology)."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / 'examples/market-analysis'
KIT = ROOT / 'evals/market-analysis'


def run(*args):
    result = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_example_holds_no_answers():
    assert not (EXAMPLE / 'evaluator').exists() and not (EXAMPLE / 'evals.json').exists()
    visible = [p for p in EXAMPLE.rglob('*') if p.is_file() and p.name != 'README.md' and p.suffix in ('.md', '.json', '.csv', '.py', '.txt')]
    for path in visible:
        text = path.read_text(errors='ignore').lower()
        assert 'planted' not in text and 'answer-key' not in text and 'is_story' not in text, path


def test_checker_selftest_passes():
    assert 'selftest ok' in run(KIT / 'selftest.py')


def test_data_and_questions_rebuild_identically(tmp_path):  # rebuilt into tmp_path; the committed files are never touched
    run(KIT / 'generator/make_data.py', tmp_path)
    for path in sorted((EXAMPLE / 'data').glob('*.csv')):
        assert sha(tmp_path / path.name) == sha(path), path.name
    assert sha(tmp_path / 'planted_news_ids.json') == sha(KIT / 'planted_news_ids.json')
    run(KIT / 'uplift/ontology_questions.py', tmp_path / 'questions.json')
    assert (tmp_path / 'questions.json').read_text() == (KIT / 'uplift/ontology_questions.json').read_text()


def test_ontology_questions_are_qualified():
    data = json.loads((KIT / 'uplift/ontology_questions.json').read_text())
    assert len(data['questions']) >= 6 and 'O-peers-of' not in {q['id'] for q in data['questions']}
    for q in data['questions']:
        mode, tol = q['tolerance']
        assert abs(q['shortcut'] - q['gold']) > (tol if mode == 'abs' else tol * abs(q['gold'])), q['id']


def test_retrieval_questions_quote_their_gold():
    questions = json.loads((KIT / 'uplift/retrieval_questions.json').read_text())['questions']
    assert {q['id'] for q in questions} >= {'R-8k-deadline', 'R-13d-days'}
    form = ' '.join((EXAMPLE / 'data/documents/form-8k-item-1-05.md').read_text().split())
    assert next(q for q in questions if q['id'] == 'R-8k-deadline')['evidence'] in form


def test_aggregate_scores_missing_answers_wrong_and_health_apart(tmp_path):
    qids = [q['id'] for q in json.loads((KIT / 'uplift/ontology_questions.json').read_text())['questions']][:2]
    row = lambda q, arm, correct, health=False, note='ok': {'q': q, 'arm': arm, 'correct': correct, 'health': health, 'note': note,
                                                           'shortcut_answer': False}
    rows = [row(qids[0], 'schema_profile', True), row(qids[1], 'schema_profile', False),
            row(qids[0], 'auto_ontology', False, note='no SQL returned'),  # the component's failure: wrong
            row(qids[1], 'auto_ontology', False, health=True, note='health: HTTPError'),  # the provider's: apart
            row(qids[1], 'auto_ontology', True), row('O-peers-of', 'auto_ontology', True)]  # a dropped question: ignored
    (tmp_path / 'r.json').write_text(json.dumps({'study': 'ontology', 'model': 'm', 'rows': rows}))
    out = json.loads(run(KIT / 'uplift/aggregate.py', tmp_path / 'r.json'))['ontology | m']
    assert out['schema_profile']['units_correct'] == '1/2'
    assert out['auto_ontology']['units_correct'] == '1/2' and out['auto_ontology']['health_failures'] == '1/3 runs'


def test_sql_extraction_and_tolerance():
    sys.path.insert(0, str(EXAMPLE / 'utilities'))
    uplift = module(KIT / 'uplift/ontology_uplift.py', 'ontology_uplift')
    assert uplift.extract_sql('text\n```sql\nSELECT 1\n```') == 'SELECT 1'
    assert uplift.extract_sql('```\nSELECT 2;\n```') == 'SELECT 2;'
    assert uplift.extract_sql('  WITH a AS (SELECT 1) SELECT * FROM a') .startswith('WITH')
    assert uplift.extract_sql('I cannot answer that.') == ''
    assert uplift.matches(0.1204, 0.1205, ('abs', 5e-4)) and not uplift.matches(27, 54, ('abs', 0))


def test_gpu_comparison_requires_agreement():
    compare = module(KIT / 'gpu/compare.py', 'compare')
    scan = {'observations': [{'asset_id': 'A', 'values': {'return': 0.1}}, {'asset_id': 'B', 'values': {'return': 0.05}}]}
    assert compare.agree('market_scan', scan, json.loads(json.dumps(scan)))
    swapped = {'observations': list(reversed(scan['observations']))}
    assert not compare.agree('market_scan', scan, swapped)
    drift = json.loads(json.dumps(scan))
    drift['observations'][0]['values']['return'] = 0.11
    assert not compare.agree('market_scan', scan, drift)


def write_run(path, answers, settings=None, devices=('cpu',)):
    (path / 'answers').mkdir(parents=True)
    (path / 'outputs').mkdir()
    for name, value in answers.items():
        (path / 'answers' / f'{name}.json').write_text(json.dumps(value))
    if settings:
        (path / 'settings.json').write_text(json.dumps(settings))
    (path / 'outputs' / 'timings.jsonl').write_text(''.join(json.dumps({'script': 'scripts/q2.py', 'device': d, 'seconds': 2.0}) + '\n'
                                                            for d in devices))


def test_evaluate_run_passes_a_correct_run_and_reports_blocks(tmp_path):
    sys.path.insert(0, str(KIT))
    import selftest
    perfect = selftest.perfect()
    perfect['q5'] = {**{k: perfect['q5'][k] for k in ('anchor', 'horizon_sessions', 'cutoff_used', 'producer')},
                     'blocked': True, 'kind': 'blocked', 'reason': 'no key'}
    write_run(tmp_path / 'run', perfect)
    summary = json.loads(run(KIT / 'evaluate_run.py', tmp_path / 'run', tmp_path / 'eval', '--no-judge'))
    assert summary['checks_passed'] and summary['passed']
    assert 'kumo (Q5)' in summary['components_blocked'] and 'gpu (Q2-Q4)' in summary['components_blocked']
    episode = json.loads((tmp_path / 'eval' / 'episode.json').read_text())
    assert episode['prompt'].count('\n\n') == 5 and 'q5_kumo' in episode['evidence'][0]


def test_evaluate_run_reports_the_difference_from_a_baseline(tmp_path):
    sys.path.insert(0, str(KIT))
    import selftest
    demo = {'scale': 36, 'documents': 'rules', 'retrieval': 'nemotron', 'ontology': 'on', 'gpu': 'auto', 'kumo': 'on'}
    write_run(tmp_path / 'on', selftest.perfect(), demo)
    off = selftest.perfect()
    off['q6']['retrieval'] = {'method': 'none'}
    off['q6']['deadline_business_days'] = 5  # the answer from memory is wrong
    write_run(tmp_path / 'off', off, demo | {'retrieval': 'none'}, devices=('cpu', 'cpu'))
    summary = json.loads(subprocess.run([sys.executable, KIT / 'evaluate_run.py', tmp_path / 'on', tmp_path / 'eval', '--no-judge',
                                         '--baseline', tmp_path / 'off'], capture_output=True, text=True).stdout)
    comparison = summary['comparison']
    assert comparison['settings_differ'] == {'retrieval': {'run': 'nemotron', 'baseline': 'none'}} and comparison['note'] is None
    assert comparison['gained'] == ['q6_deadline_four_business_days'] and comparison['lost'] == []
    assert comparison['analysis_time']['speedup'] == 2.0
    baseline = json.loads((tmp_path / 'eval' / 'baseline' / 'summary.json').read_text())
    assert baseline['components_off'] == ['retrieval (Q6)']


def test_prepare_run_copies_only_what_the_agent_may_see(tmp_path):
    out = json.loads(run(EXAMPLE / 'utilities/prepare_run.py', tmp_path / 'run', '--retrieval', 'bm25', '--ontology', 'off',
                         '--kumo', 'off', '--gpu', 'off'))
    assert {k: out[k] for k in ('scale', 'retrieval', 'ontology', 'gpu', 'kumo')} == {
        'scale': 36, 'retrieval': 'bm25', 'ontology': 'off', 'gpu': 'off', 'kumo': 'off'}
    r = tmp_path / 'run'
    assert json.loads((r / 'settings.json').read_text())['retrieval'] == 'bm25'
    assert (r / 'RUNBOOK.md').exists() and (r / 'data/daily_prices.csv').exists() and (r / '.agents/skills/cuml/SKILL.md').exists()
    assert not (r / 'utilities/prepare_run.py').exists() and not list(r.rglob('answer-key.json')) and not list(r.rglob('check_run.py'))
    for sub in ('answers', 'scripts', 'outputs', 'receipts'):
        assert (r / sub).is_dir()


def test_utilities_run_offline_in_a_prepared_run(tmp_path):
    r = tmp_path / 'run'
    run(EXAMPLE / 'utilities/prepare_run.py', r, '--retrieval', 'bm25', '--no-skills')
    # BM25 retrieval over the rule texts finds the Item 1.05 deadline
    run(r / 'utilities/retrieve.py', '--query', 'Form 8-K Item 1.05 material cybersecurity incident four business days',
        '--output', r / 'receipts/q6.json')
    receipt = json.loads((r / 'receipts/q6.json').read_text())
    assert receipt['tool'] == 'bm25' and receipt['documents'] == 'data/documents'
    assert any(p['document'] == 'form-8k-item-1-05.md' and 'four business days' in p['text'] for p in receipt['passages'])
    # accelerate.py runs a plain script with the engine receipt in its environment and records the time
    (r / 'scripts/probe.py').write_text('import json, os\nprint(json.loads(os.environ["ACCELERATE_ENGINE"])["device"])\n')
    done = subprocess.run([sys.executable, r / 'utilities/accelerate.py', 'run', r / 'scripts/probe.py', '--engine', 'cpu'],
                          capture_output=True, text=True)
    assert done.returncode == 0 and done.stdout.strip() == 'cpu', done.stderr
    assert json.loads((r / 'outputs/timings.jsonl').read_text().splitlines()[-1])['device'] == 'cpu'
    # Auto Ontology without a token is an honest block, exit 2
    env = {k: v for k, v in __import__('os').environ.items() if not k.startswith('AUTO_ONTOLOGY')}
    done = subprocess.run([sys.executable, r / 'utilities/ontology_ask.py', 'issuers by sector', '--output', r / 'receipts/q1.json'],
                          capture_output=True, text=True, env=env)
    assert done.returncode == 2 and json.loads((r / 'receipts/q1.json').read_text())['blocked'] is True
