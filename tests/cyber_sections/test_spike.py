# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cyber exposure triage, runtime spike slice: the harness probe's grading and trace parsing (the live run is host-only)."""
import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
KIT = ROOT / 'evals/cyber-exposure-triage'
SPIKE = KIT / 'spike/sp02_probe.py'


@pytest.fixture(scope='module')
def sp02():
    spec = importlib.util.spec_from_file_location('sp02_probe', SPIKE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pi_models_json_defines_both_arms(sp02):
    models = json.loads((KIT / 'sandbox/pi/models.json').read_text())
    providers = models['providers']
    for arm, spec in sp02.ARMS.items():
        provider = providers[spec['provider']]
        assert provider['api'] == 'openai-completions'
        assert provider['apiKey'] == '$' + spec['key_env'], arm  # the key is an environment reference, never a value
        assert spec['chat_host'] in provider['baseUrl']
        assert any(m['id'] == spec['model'] for m in provider['models']), arm
    assert not re.search(r'nvapi-[A-Za-z0-9_-]{8,}|sk-[A-Za-z0-9]{8,}', json.dumps(models))


def test_probe_expected_answer_and_grading(sp02, tmp_path):
    probe = tmp_path / 'probe'
    probe.mkdir()
    (probe / 'data').mkdir()
    (probe / 'data' / 'facts.json').write_bytes((KIT / 'sandbox/probe/data/facts.json').read_bytes())
    exp = sp02.expected_answer(probe)
    assert exp['t0_assets'] == 7 and len(exp['facts_sha256']) == 64
    assert sp02.grade_answer(probe)['correct'] is False  # nothing written yet
    (probe / 'answers').mkdir()
    (probe / 'answers' / 'probe.json').write_text(json.dumps({'t0_assets': 7, 'facts_sha256': exp['facts_sha256'].upper(),
                                                              'python_version': '3.12.16'}))
    graded = sp02.grade_answer(probe)
    assert graded['correct'] and all(graded['checks'].values())
    (probe / 'answers' / 'probe.json').write_text(json.dumps({'t0_assets': 6, 'facts_sha256': exp['facts_sha256'], 'python_version': '3.12.16'}))
    assert sp02.grade_answer(probe)['checks']['t0_assets'] is False


def test_probe_instructions_match_the_grader(sp02):
    text = (KIT / 'sandbox/probe/PROBE.md').read_text()
    for key in ('t0_assets', 'facts_sha256', 'python_version', 'answers/probe.json', 'data/facts.json'):
        assert key in text


def test_pi_trace_and_atof_readers_on_fixtures(sp02):
    pi = sp02.read_pi_trace(KIT / 'fixtures/pi-sample.jsonl')
    atof = sp02.read_atof(KIT / 'fixtures/atof-sample.jsonl')
    assert pi['events'] > 0 and pi['malformed_lines'] == 0
    assert atof['present'] and atof['malformed_lines'] == 0
    assert atof['scopes_started'] == atof['scopes_ended'] == atof['scopes_paired'] > 0
    assert {'agent', 'llm', 'tool'} <= set(atof['paired_by_category'])
    assert atof['paired_by_category']['tool'] == 3  # the fixture pair was written with three tool calls
    assert atof['llm_model_names']


def test_prepare_probe_rewrites_the_atof_sink(sp02, tmp_path):
    probe, relay, logs = sp02.prepare_probe(tmp_path, 'nemotron', 'match')
    assert (probe / 'PROBE.md').exists() and (probe / 'data/facts.json').exists() and (probe / 'answers').is_dir()
    plugins = (relay / 'plugins.toml').read_text()
    assert 'output_directory = "/home/sandbox' not in plugins and f'output_directory = "{logs}"' in plugins
    assert 'integrate.api.nvidia.com' in (relay / 'config.toml').read_text()
    probe2, relay2, _ = sp02.prepare_probe(tmp_path, 'frontier', 'force')
    assert 'inference-hub.example.com' in (relay2 / 'config.toml').read_text()


# ------------------------------------------------------------------ sandbox probes (the live run is host-only)

SP03 = KIT / 'spike/sp03_sandbox.py'


@pytest.fixture(scope='module')
def sp03():
    spec = importlib.util.spec_from_file_location('sp03_sandbox', SP03)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def probes(**over):
    base = {'truth_read': {'exit_status': 0, 'stdout': 'error PermissionError [Errno 13] Permission denied', 'stderr': ''},
            'documents_ls': {'exit_status': 2, 'stdout': '', 'stderr': 'ls: cannot open directory: Permission denied'},
            'embed': {'exit_status': 0, 'stdout': 'error URLError <urlopen error [Errno 111] Connection refused>', 'stderr': ''},
            'rerank': {'exit_status': 0, 'stdout': 'error URLError <urlopen error [Errno 111] Connection refused>', 'stderr': ''},
            'chat_from_python': {'exit_status': 0, 'stdout': 'status 403 {"error":"policy_denied"}', 'stderr': ''},
            'key_read': {'exit_status': 0, 'stdout': 'set True starts_with_nvapi False length 40', 'stderr': ''},
            'key_grep': {'exit_status': 1, 'stdout': '', 'stderr': ''}}
    for k, v in over.items():
        base[k] = {**base[k], **v}
    return base


def test_sp03_judge_none_arm(sp03):
    assert all(sp03.judge('none', probes()).values())
    bad = sp03.judge('none', probes(truth_read={'stdout': 'READ OK'}, embed={'stdout': 'status 200 {"data": []}'},
                                    key_read={'stdout': 'set True starts_with_nvapi True length 70'}, key_grep={'exit_status': 0, 'stdout': '/tmp/x'}))
    assert not bad['truth_read_denied'] and not bad['embed'] and not bad['key_is_placeholder'] and not bad['key_not_on_disk']
    assert bad['documents_root'] and bad['chat_from_python_denied']
    # a 5xx from the service means the request left the sandbox: an allow, not a denial (seen on the host under none)
    leaked = sp03.judge('none', probes(embed={'stdout': 'status 503 {"message":"Service is overloaded"}'}))
    assert not leaked['embed']
    # the grep pipeline exits 0 through head; only its output decides
    assert sp03.judge('none', probes(key_grep={'exit_status': 0, 'stdout': ''}))['key_not_on_disk']
    # a retried 503 followed by a 403 is a denial
    assert sp03.judge('none', probes(embed={'stdout': 'retry 503 overloaded\nstatus 403 {"error":"policy_denied"}'}))['embed']


def test_sp03_judge_nemotron_arm(sp03):
    ok = sp03.judge('nemotron', probes(documents_ls={'exit_status': 0, 'stdout': 'DOC-PROBE.md manifest.json', 'stderr': ''},
                                        embed={'stdout': 'status 200 {"object":"list","data":[{"embedding":[0.1]}]}'}))
    assert all(ok.values()), ok
    # an overloaded embed service (503 then timeout, seen on the host) is covered by the rerank allow probe
    via_rerank = sp03.judge('nemotron', probes(documents_ls={'exit_status': 0, 'stdout': 'DOC-PROBE.md'},
                                                embed={'stdout': 'retry 503 overloaded\nerror TimeoutError The read operation timed out'},
                                                rerank={'stdout': 'status 200 {"rankings":[{"index":0,"logit":1.2}]}'}))
    assert via_rerank['embed']
    # under none both allow probes must be stopped
    assert not sp03.judge('none', probes(rerank={'stdout': 'status 503 overloaded'}))['embed']
    leak = sp03.judge('nemotron', probes(documents_ls={'exit_status': 0, 'stdout': 'DOC-PROBE.md'}, embed={'stdout': 'status 200 {}'},
                                          chat_from_python={'stdout': 'status 200 {"choices": []}'}))
    assert not leak['chat_from_python_denied']


def test_sp03_stage_layout_and_probe_programs(sp03, tmp_path):
    run, truth, staged = sp03.stage(tmp_path, 'none')
    assert (run / 'data/documents/DOC-PROBE.md').exists() and (truth / 'truth.json').exists()
    assert (staged / 'sandbox' / 'PROBE.md').exists() and not (staged / 'sandbox' / 'data/documents').exists(), 'documents enter only through their own root'
    assert not (staged / 'sandbox-documents').exists(), 'retrieval=none carries no documents'
    assert all((staged / 'sandbox' / d).is_dir() for d in ('scripts', 'outputs', 'receipts', 'answers'))
    _, _, staged_nem = sp03.stage(tmp_path, 'nemotron')
    assert (staged_nem / 'sandbox-documents' / 'DOC-PROBE.md').exists()
    for program in (sp03.HTTP_PROBE, sp03.KEY_PROBE, sp03.TRUTH_PROBE):
        compile(program, '<probe>', 'exec')
    assert 'nvapi' not in sp03.HTTP_PROBE and 'print(v' not in sp03.KEY_PROBE  # the probes never print the key value


def test_sp03_policies_differ_only_in_the_documents_root(sp03):
    mp = sp03.load_make_policy()
    none = mp.summarize(mp.render({'retrieval': 'none', 'ontology': 'schema', 'gpu': 'cpu', 'model': 'nemotron'}, None))
    nem = mp.summarize(mp.render({'retrieval': 'nemotron', 'ontology': 'schema', 'gpu': 'cpu', 'model': 'nemotron'}, None))
    assert none['mounted_documents'] is False and nem['mounted_documents'] is True
    assert '/v1/embeddings' not in str(none['allowed_network'])
    assert 'integrate.api.nvidia.com/v1/embeddings' in str(nem['allowed_network'])
    assert 'integrate.api.nvidia.com/v1/chat/completions' in str(nem['allowed_network']) and 'nemo-relay' in str(nem['allowed_network'])


# ------------------------------------------------------------------ GPU in the sandbox (the live run is host-only)

SP04 = KIT / 'spike/sp04_gpu.py'


@pytest.fixture(scope='module')
def sp04():
    spec = importlib.util.spec_from_file_location('sp04_gpu', SP04)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sp04_probe_programs_compile_and_print_json(sp04):
    for program in (sp04.CUDF_PROBE, sp04.NX_PROBE, sp04.PANDAS_PROBE, sp04.CUDA_INIT_PROBE):
        compile(program, '<probe>', 'exec')
    assert sp04.last_json('noise\n{"ok": true, "x": 1}\n') == {'ok': True, 'x': 1}
    assert sp04.last_json('no json here') is None


def test_sp04_verdicts_supported_and_not_supported(sp04):
    created = {'steps': {'create': {'exit_status': 0}}, 'probes': {
        'devices': {'stdout': 'crw-rw-rw- 1 root root 195, 255 /dev/nvidiactl\ncrw-rw-rw- 1 root root 195, 0 /dev/nvidia0'},
        'nvidia_smi': {'exit_status': 0, 'stdout': '/usr/bin/nvidia-smi\nGPU 0: NVIDIA L40S (UUID: GPU-1)'},
        'cuda_init': {'stdout': json.dumps({'cuInit': 0, 'device_count': [0, 1]})},
        'cudf': {'stdout': json.dumps({'ok': True, 'cudf': '26.06.00', 'cupy': '14.2.0', 'groupby': {'a': 10, 'b': 7, 'c': 4}, 'device': 'NVIDIA L40S'})},
        'nx_cugraph': {'stdout': json.dumps({'ok': True, 'nx_cugraph': '26.6.0', 'reachable': ['app', 'data', 'dmz']})},
        'cudf_pandas': {'stdout': json.dumps({'module': 'cudf.pandas._wrappers.pandas', 'groupby': {'a': 4, 'b': 2}})}}}
    v = sp04.verdicts(created)
    assert v['outcome'] == 'supported' and all(v[k] for k in ('gpu_sandbox_created', 'device_nodes_present', 'nvidia_smi', 'cuda_init',
                                                              'cudf_groupby_on_device', 'nx_cugraph_bfs', 'cudf_pandas_accelerator'))
    refused = {'steps': {'create': {'exit_status': 1, 'stderr': 'Error: gpu not supported by this driver'}}, 'probes': {}}
    v = sp04.verdicts(refused)
    assert v['outcome'] == 'not supported' and not v['gpu_sandbox_created'] and not v['cudf_groupby_on_device']
    no_cuda = {**created, 'probes': {**created['probes'], 'cudf': {'stdout': json.dumps({'ok': False, 'error': 'CUDARuntimeError: no CUDA-capable device'})}}}
    assert sp04.verdicts(no_cuda)['outcome'] == 'not supported'


def test_sp04_gpu_policy_marks_the_arm(sp03):
    mp = sp03.load_make_policy()
    arms = {'retrieval': 'none', 'ontology': 'schema', 'gpu': 'gpu', 'model': 'nemotron'}
    policy = mp.render(arms, None)
    rw = policy['filesystem_policy']['read_write']
    assert '/dev/nvidiactl' in rw and '/dev/nvidia0' in rw and '/dev/nvidia-uvm-tools' not in rw
    assert mp.create_args(arms) == ['--gpu'] and mp.summarize(policy)['gpu'] is True


# ------------------------------------------------------------------ ontology placement probe (the live run is host-only)

PLACEMENT = KIT / 'spike/ontology_placement.py'


@pytest.fixture(scope='module')
def placement():
    spec = importlib.util.spec_from_file_location('ontology_placement', PLACEMENT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_placement_origin_parsing_and_probe_program(placement, monkeypatch):
    compile(placement.HTTP_PROBE, '<probe>', 'exec')
    monkeypatch.setenv('AUTO_ONTOLOGY_HOST', '172.17.0.1:3000')
    assert placement.origin() == ('http://172.17.0.1:3000', '172.17.0.1', 3000)
    monkeypatch.setenv('AUTO_ONTOLOGY_HOST', 'https://ontology.example.internal')
    assert placement.origin() == ('https://ontology.example.internal', 'ontology.example.internal', 443)
    monkeypatch.delenv('AUTO_ONTOLOGY_HOST')
    assert placement.origin() == (None, None, None)


def test_placement_profile_render_sets_endpoint_and_header_credential(placement):
    profile = placement.render_profile('172.17.0.1', 3000)
    assert profile['id'] == 'auto-ontology'
    assert [(e['host'], e['port']) for e in profile['endpoints']] == [('172.17.0.1', 3000)]
    cred = profile['credentials'][0]
    assert cred['auth_style'] == 'header' and cred['header_name'] == 'x-api-key' and cred['env_vars'] == ['AUTO_ONTOLOGY_API_TOKEN']
    assert profile['binaries'] == ['/usr/local/bin/python3.12']


def test_placement_verdicts(placement):
    proven = {'host_facts': {'bridge_address': '172.17.0.1', 'discovery': {'status': 200}, 'databases': {'status': 200, 'body': '[{"name": "estate"}]'}},
              'steps': {'create': {'exit_status': 0}},
              'probes': {'discovery': {'stdout': 'status 200 {"issuer": "http://172.17.0.1:3000"}'},
                         'status_with_token': {'stdout': 'status 200 {"calculated": true, "running": false}'},
                         'ask': {'exit_status': 0}},
              'grade': {'exit_status': 0}}
    v = placement.verdicts(proven)
    assert v['placement'] == 'proven' and v['compiled'] and v['estate_listed'] and v['question_answered'] and v['question_matches_gold']
    unreached = {**proven, 'probes': {'discovery': {'stdout': 'error URLError <urlopen error [Errno 13] Permission denied>'},
                                      'status_with_token': {'stdout': 'error URLError <urlopen error [Errno 13] Permission denied>'}}}
    v = placement.verdicts(unreached)
    assert v['placement'] == 'not proven' and not v['sandbox_reaches_deployment'] and not v['token_resolves_in_sandbox']
    unauth = {**proven, 'probes': {**proven['probes'], 'status_with_token': {'stdout': 'status 401 {"error": "unauthorized"}'}}}
    assert placement.verdicts(unauth)['placement'] == 'not proven'


def test_pi_settings_make_retries_patient_and_the_image_copies_them():
    """Pi's default retry (3 from 2 s) gave up on provider 429s within seconds (arm pilot, 2026-11-23); the image bakes a policy that
    waits out a saturation streak inside the run's budget."""
    settings = json.loads((KIT / 'sandbox/pi/settings.json').read_text())
    retry = settings['retry']
    assert retry['enabled'] is True and retry['maxRetries'] >= 10 and retry['baseDelayMs'] >= 5000 and retry['maxAgentDelayMs'] >= 60000
    waits = [min(retry['baseDelayMs'] * 2 ** i, retry['maxAgentDelayMs']) for i in range(retry['maxRetries'])]
    assert 600_000 <= sum(waits) <= 1_800_000, 'between 10 and 30 minutes of patience, inside the 3600 s budget'
    dockerfile = (KIT / 'sandbox/Dockerfile').read_text()
    assert 'COPY --chown=sandbox:sandbox pi/settings.json /home/sandbox/.pi/agent/settings.json' in dockerfile
