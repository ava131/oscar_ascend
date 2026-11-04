"""Archive #175–#178: offline scorer gates, owned multi-arm orchestration.

Model calls in these tests are doubles; no NPU/quality acceptance is claimed.
"""
import ast
import copy
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import shutil
from types import SimpleNamespace

import pytest
import torch

from tools import accuracy_diagnosis as diagnosis
from tools import accuracy_saved_benchmark as saved
from tools import collect_benchmark_regression as collect
from tools import probe_model_regression as probe


POST = '''def first_option_postprocess(text: str, options: str, cushion=True) -> str:
    patterns = [rf"answer is ([{options}])"]
    cushion_patterns = [rf"([{options}])"]
    if cushion:
        patterns.extend(cushion_patterns)
    for pattern in patterns:
        text = text.strip()
        match = re.search(pattern, text, re.DOTALL)
        if match:
            if match.group(1) is not None and match.group(1) != '':
                outputs = match.group(1)
            else:
                outputs = match.group(0)
            for i in options:
                if i in outputs:
                    return i
    return ''
'''
EVAL = '''class LongBenchv2Evaluator:
    def score(self, predictions, references, test_set):
        return {'accuracy': 100 * sum(a == b for a, b in zip(predictions, references)) / len(predictions)}
'''
CONFIG = "eval_cfg=dict(evaluator=dict(type=LongBenchv2Evaluator), pred_postprocessor=dict(type=first_option_postprocess, options='ABCD'))"
MODEL_CONFIG = "models=[dict(abbr='vllm-api-stream-chat', type=VLLMCustomAPIChat, pred_postprocessor=dict(type=extract_non_reasoning_content))]"


def test_algorithm_fingerprint_is_stable_in_real_python_312_and_current():
    python312 = shutil.which('python3.12')
    if not python312:
        pytest.skip('Python 3.12 not installed; current interpreter is covered by scorer fixtures')
    code = ('import ast,json,sys; from tools.accuracy_saved_benchmark import algorithm_digest; '
            'source=sys.stdin.read(); print(json.dumps([algorithm_digest(ast.parse(source).body[0]),'
            'algorithm_digest(ast.parse(source.replace("return i", "return text")).body[0])]))')
    results = [subprocess.run([python, '-c', code], input=POST, capture_output=True, text=True, check=True)
               for python in (python312, sys.executable)]
    fingerprints = [json.loads(r.stdout) for r in results]
    assert fingerprints[0] == fingerprints[1]
    assert fingerprints[0][0] == saved.ALGORITHMS['first_option_postprocess']
    assert fingerprints[0][0] != fingerprints[0][1]


@pytest.fixture
def benchmark(tmp_path, monkeypatch):
    root = tmp_path / 'benchmark/ais_bench/benchmark'
    post = root / 'utils/postprocess/text_postprocessors.py'
    post.parent.mkdir(parents=True)
    post.write_text("raise RuntimeError('MUST NOT EXECUTE')\n" + POST)
    evaluator = root / 'datasets/longbenchv2.py'
    evaluator.parent.mkdir(parents=True)
    evaluator.write_text(EVAL)
    model_post = root / 'utils/postprocess/model_postprocessors.py'
    model_post.write_text("raise RuntimeError('MUST NOT EXECUTE')\ndef extract_non_reasoning_content(text):\n    return text\n")
    # The pattern-independent postprocessor control flow is the real supported
    # algorithm. Evaluator fixture is reduced; its admission is test-local.
    assert saved.algorithm_digest(ast.parse(POST).body[0]) == saved.ALGORITHMS['first_option_postprocess']
    monkeypatch.setitem(saved.ALGORITHMS, 'score', saved.algorithm_digest(ast.parse(EVAL).body[0].body[0]))
    # The model postprocessor fixture is also source-admission-only. The local
    # reconstruction is tested independently on closed/open/repeated markers.
    monkeypatch.setitem(saved.ALGORITHMS, 'extract_non_reasoning_content',
                        saved.algorithm_digest(ast.parse(model_post.read_text()).body[1]))
    return root


def test_local_source_is_parsed_never_imported_and_cushion_is_identified(benchmark):
    profile = saved.scorer_profile(benchmark, ('first_option_postprocess', 'ABCD', True))
    assert saved.extract('B is tempting, but the answer is C', profile)['answer'] == 'C'
    assert saved.extract('B is tempting', profile)['cushion']
    assert saved.extract('none', profile)['answer'] == ''
    assert not saved.extract('answer is D', profile)['cushion']
    assert len(profile['source_sha256']) == 2


def test_unknown_algorithm_and_dynamic_pattern_are_not_executed(benchmark):
    path = benchmark / 'utils/postprocess/text_postprocessors.py'
    path.write_text(POST.replace("return ''", "return 'A'"))
    with pytest.raises(ValueError, match='unrecognized'):
        saved.scorer_profile(benchmark, ('first_option_postprocess', 'ABCD', True))
    path.write_text(POST.replace('rf"answer is ([{options}])"', 'dangerous_call()'))
    with pytest.raises(ValueError, match='pattern expression'):
        saved.scorer_profile(benchmark, ('first_option_postprocess', 'ABCD', True))


def test_archived_config_contract_and_no_execution(tmp_path):
    marker = tmp_path / 'not-created'
    assert saved.config_spec(f"open({str(marker)!r}, 'w').write('BAD')\n" + CONFIG) == {('first_option_postprocess', 'ABCD', True)}
    assert not marker.exists()
    for text in (CONFIG.replace('LongBenchv2Evaluator', 'OtherEvaluator'),
                 CONFIG.replace("'ABCD'", "'AB'"), CONFIG.replace("options='ABCD'", "options=unknown()")):
        with pytest.raises((ValueError, TypeError)):
            saved.config_spec(text)


def test_full_model_and_dataset_config_resolves_aliases_without_conflating_processors(benchmark):
    text = MODEL_CONFIG + '\n' + CONFIG
    specs, models = saved.config_contract(text)
    assert specs == {('first_option_postprocess', 'ABCD', True)}
    assert models == {('extract_non_reasoning_content', '<think>', '</think>')}
    aliased = "model_post=dict(type='ais_bench.benchmark.utils.postprocess.model_postprocessors.extract_non_reasoning_content')\n" + text.replace('dict(type=extract_non_reasoning_content)', 'model_post')
    assert saved.config_contract(aliased) == (specs, models)
    profile = saved.scorer_profile(benchmark, next(iter(specs)), next(iter(models)))
    assert saved.extract('<think>answer is B</think>answer is A', profile)['answer'] == 'A'
    assert saved.extract('answer is B</think>answer is C', profile)['answer'] == 'C'
    assert saved.extract('<think>answer is B</think><think>answer is C</think>answer is D', profile)['answer'] == 'D'
    # The historical processor does NOT discard an unfinished reasoning block.
    assert saved.extract('<think>answer is B', profile)['answer'] == 'B'
    assert len(profile['source_sha256']) == 3
    for bad in (text.replace('extract_non_reasoning_content', 'unknown_processor'),
                text.replace('type=extract_non_reasoning_content', "type=extract_non_reasoning_content, think_end_token='END'"),
                text.replace('type=extract_non_reasoning_content', 'type=extract_non_reasoning_content, **unknown'),
                text.replace('type=LongBenchv2Evaluator', 'type=LongBenchv2Evaluator, **unknown')):
        with pytest.raises(ValueError): saved.config_contract(bad)
    (benchmark / 'utils/postprocess/model_postprocessors.py').write_text('def extract_non_reasoning_content(text): return "A"')
    with pytest.raises(ValueError, match='unrecognized local model'):
        saved.scorer_profile(benchmark, next(iter(specs)), next(iter(models)))


def make_archive(root, name, right):
    folder = root.parents[1] / 'outputs/default' / name
    pred = folder / 'predictions/vllm-api-stream-chat/LongBenchv2.jsonl'
    pred.parent.mkdir(parents=True)
    pred.write_text(''.join(json.dumps(dict(origin_prompt='问题 ' + str(i), gold='A', prediction='<think>answer is D</think>answer is ' + ('A' if i < right else 'B'))) + '\n' for i in range(127)))
    (folder / 'config.py').write_text(MODEL_CONFIG + '\n' + CONFIG)
    return collect.collect_run(folder)


def test_all_twenty_saved_scores_reproduce_without_model_and_unknown_remains_unknown(benchmark, tmp_path):
    shared = tmp_path / 'shared'; shared.mkdir()
    output = tmp_path / 'output'; output.mkdir()
    runs = [make_archive(benchmark, name, round(score * 127 / 100))
            for side in collect.RUNS.values() for name, score in side.items()]
    probe.save(shared / 'oscar-benchmark-evidence-fixture.json', dict(schema=1, plan_sha256=collect.PLAN, runs=runs))
    result, cases = saved.collect(shared, output)
    assert result['reproduced_runs'] == 20 and len(result['per_question']) == 127
    assert sum(r['change'] for r in result['per_question']) == -32
    assert len(cases) == 127 and all(collect.digest(v['prompt']) == k for k, v in cases.items())
    # Different scores cannot be admitted by selecting an alternative parser.
    modified = runs[0]
    # Mutate the prediction file explicitly (file ordering is not relied on).
    file = Path(modified['folder']) / 'predictions/vllm-api-stream-chat/LongBenchv2.jsonl'
    file.write_text(file.read_text().replace('answer is A', 'answer is B'))
    fresh = tmp_path / 'fresh'; fresh.mkdir()
    fresh_out = tmp_path / 'fresh-out'; fresh_out.mkdir()
    runs[0] = collect.collect_run(Path(modified['folder']))
    probe.save(fresh / 'oscar-benchmark-evidence-fixture.json', dict(schema=1, plan_sha256=collect.PLAN, runs=runs))
    result, _ = saved.collect(fresh, fresh_out)
    assert result['runs'][0]['status'] == 'score_mismatch' and result['reproduced_runs'] == 19


def test_missing_other_namespace_files_do_not_hide_local_scoring_errors(benchmark, tmp_path):
    shared = tmp_path / 'shared'; shared.mkdir()
    output = tmp_path / 'output'; output.mkdir()
    runs = [make_archive(benchmark, name, round(score * 127 / 100))
            for side in collect.RUNS.values() for name, score in side.items()]
    probe.save(shared / 'oscar-benchmark-evidence-fixture.json', dict(schema=1, plan_sha256=collect.PLAN, runs=runs))
    for row in runs[:10]:
        (Path(row['folder']) / 'predictions/vllm-api-stream-chat/LongBenchv2.jsonl').unlink()
    post = benchmark / 'utils/postprocess/text_postprocessors.py'
    post.write_text(POST.replace("return ''", "return 'B'"))
    result, cases = saved.collect(shared, output)
    assert result['namespace_missing_runs'] == {'old': 10, 'new': 0}
    assert result['local_issues']['old'] == [] and len(result['local_issues']['new']) == 2
    assert all('canonical_sha256=' in r['error'] for r in result['local_issues']['new'])
    assert len(cases) == 127 and result['reproduced_runs'] == 0


def record(ids=(1,), values=(-.1, -.2), tokens=('A', 'B')):
    top = [{t: v, 'X': -5.} for t, v in zip(tokens, values)]
    return dict(prompt_sha256=probe.digest(list(ids)), tokens=list(tokens), logprobs=list(values), top_logprobs=top,
                text=''.join(tokens), output_sha256=probe.digest([tokens, values]))


def test_pointwise_uses_identical_positions_and_stops_at_divergence():
    a, b, c = record(), record(values=(-.5, -.3)), record(values=(-.15, -.25))
    points = diagnosis.pointwise(a, b, c)
    assert points[0]['outside_observed_old_range'] == pytest.approx(.35)
    assert points[0]['old_restart_abs'] == pytest.approx(.05)
    b['tokens'][1] = 'C'
    assert len(diagnosis.pointwise(a, b, c)) == 1
    b['prompt_sha256'] = 'changed'
    with pytest.raises(ValueError, match='input'):
        diagnosis.pointwise(a, b, c)


def test_real_prompt_adaptation_is_explicit_and_never_truncates():
    class Tokenizer:
        def encode(self, text, **kwargs): return [1, 2]
        def apply_chat_template(self, messages, **kwargs): return [3] * int(messages[0]['content'])
    cases = {str(i): dict(prompt=str(length), gold='A') for i, length in enumerate((40000, 2000, 5000))}
    prompts, evidence, rejected = diagnosis.make_prompts(Tokenizer(), cases)
    assert len(prompts) == 5 and len(evidence) == 2 and len(rejected) == 1
    assert sorted(len(v) for k, v in prompts.items() if k.startswith('retained')) == [2000, 5000]
    assert diagnosis.prompt_messages([dict(role='HUMAN', prompt='text')]) == [dict(role='user', content='text')]
    with pytest.raises(ValueError): diagnosis.prompt_messages([dict(role='unknown', prompt='text')])


def test_six_arm_plan_contains_native_and_both_pt_repeats():
    assert diagnosis.ARMS == (('native_first', None), ('old_first', probe.OLD), ('new_first', probe.NEW),
                              ('new_repeat', probe.NEW), ('old_repeat', probe.OLD), ('native_repeat', None))


def test_dependency_identity_hashes_without_importing_native_packages(tmp_path, monkeypatch):
    root = tmp_path / 'native_package'; root.mkdir()
    (root / '__init__.py').write_text("raise RuntimeError('MUST NOT IMPORT')")
    (root / 'kernel.so').write_bytes(b'not a loadable library')
    (root / 'ignored.txt').write_text('not executable source')
    monkeypatch.setattr(diagnosis.importlib.util, 'find_spec',
                        lambda name: None if name == 'vllm_ascend' else SimpleNamespace(submodule_search_locations=[str(root)]))
    monkeypatch.setattr(diagnosis.importlib.metadata, 'version', lambda name: 'fixture')
    result = diagnosis.dependency_identity(tmp_path)
    evidence = json.loads((tmp_path / 'dependencies.json').read_text())
    assert result['torch']['files_hashed'] == 0
    assert result['torch_npu']['files_hashed'] == 2
    assert result['vllm_ascend']['status'] == 'unavailable'
    assert evidence['packages']['torch_npu']['files']['kernel.so'] == probe.sha(root / 'kernel.so')
    assert 'ignored.txt' not in evidence['packages']['vllm']['files']


def test_bad_saved_reports_do_not_prevent_independent_checks(tmp_path, monkeypatch):
    from tools import inspect_accuracy_pipeline
    def bad(*args): raise ValueError('damaged saved evidence')
    monkeypatch.setattr(diagnosis, 'saved_models', bad)
    monkeypatch.setattr(saved, 'collect', bad)
    monkeypatch.setattr(diagnosis, 'dependency_identity', lambda p: {})
    monkeypatch.setattr(inspect_accuracy_pipeline, 'inspect', lambda *a: dict(cross_build={}, runs=[]))
    args = SimpleNamespace(output=tmp_path, shared_dir=tmp_path, repo=Path(__file__).parents[1], saved_only=True)
    assert diagnosis.worker(args) == 1
    phases = json.loads((tmp_path / 'report.json').read_text())['phases']
    assert phases['saved_models']['status'] == phases['benchmark']['status'] == 'partial'
    assert phases['pipeline']['status'] == 'completed'


def test_git_worktree_preserves_historical_source_and_current_checkout(tmp_path):
    from tools.environment import file_fingerprint
    repo = tmp_path / 'repo'; repo.mkdir()
    def git(*args):
        return subprocess.run(['git', '-C', str(repo), '-c', 'user.name=Diagnostic Test',
            '-c', 'user.email=diagnostic@example.invalid', *args], capture_output=True, text=True, check=True).stdout.strip()
    git('init', '-q')
    (repo / 'csrc').mkdir(); (repo / 'csrc/a.cpp').write_text('old source')
    git('add', 'csrc'); git('commit', '-qm', 'old')
    old = git('rev-parse', 'HEAD'); old_source = file_fingerprint(repo / 'csrc')
    (repo / 'csrc/a.cpp').write_text('new source')
    git('commit', '-qam', 'new'); new = git('rev-parse', 'HEAD')
    manifest = tmp_path / 'build_manifest.json'; manifest.write_text('{}')
    manifest.with_name('oscar_build_signature.json').write_text(json.dumps(dict(configuration=dict(source=old_source))))
    output = tmp_path / 'out'; output.mkdir()
    selected = diagnosis.service_checkout(repo, output, manifest, (old, new))
    assert selected['revision'] == old
    assert file_fingerprint(Path(selected['root']) / 'csrc') == old_source
    assert git('rev-parse', 'HEAD') == new and git('status', '--porcelain') == ''
    assert (repo / 'csrc/a.cpp').read_text() == 'new source'
    manifest.with_name('oscar_build_signature.json').write_text(json.dumps(dict(configuration=dict(source={'bad': 'hash'}))))
    with pytest.raises(ValueError, match='does not match'):
        diagnosis.service_checkout(repo, output, manifest, (old, new))


def test_historical_child_keeps_sdk_paths_and_preflight_reports_all_missing_modules(tmp_path, monkeypatch):
    root = tmp_path / 'historical'; root.mkdir()
    (root / 'oscar_ascend').mkdir(); (root / 'oscar_ascend/__init__.py').write_text('')
    original = tmp_path / 'original'; original.mkdir()
    sdk = original / 'sdk'; sdk.mkdir()
    (sdk / 'diagnostic_acl_fixture.py').write_text('AVAILABLE=True')
    monkeypatch.chdir(original)
    monkeypatch.setenv('PYTHONPATH', 'sdk' + os.pathsep + '')
    inherited = os.environ['PYTHONPATH']
    checkout = dict(root=str(root))
    pythonpath = diagnosis.service_pythonpath(checkout)
    assert pythonpath.split(os.pathsep) == [str(root), str(sdk), str(original)]
    output = tmp_path / 'check'; output.mkdir()
    # Old replacement loses the SDK; new environment prepends project while
    # preserving SDK resolution in a real fresh process with the changed cwd.
    with pytest.raises(RuntimeError, match='before model startup'):
        diagnosis.check_service_imports(checkout, output, dict(os.environ, PYTHONPATH=str(root)),
                                       required=('diagnostic_acl_fixture', 'diagnostic_missing_second'))
    failure = json.loads((output / 'service-imports.json').read_text())
    assert set(failure['modules']) == {'diagnostic_acl_fixture', 'diagnostic_missing_second'}
    assert all(v['status'] == 'failed' for v in failure['modules'].values())
    result = diagnosis.check_service_imports(checkout, output, dict(os.environ, PYTHONPATH=pythonpath),
                                            required=('diagnostic_acl_fixture',))
    assert result['status'] == 'passed' and result['phase']['cleanup_complete']
    assert result['modules']['diagnostic_acl_fixture']['origin'] == str(sdk / 'diagnostic_acl_fixture.py')
    assert os.environ['PYTHONPATH'] == inherited


def test_service_wrapper_uses_isolated_package_and_checks_argv(tmp_path):
    root = tmp_path / 'historical'; root.mkdir()
    for package in ('tools', 'oscar_ascend'):
        (root / package).mkdir(); (root / package / '__init__.py').write_text('')
    (root / 'tools/target_cli.py').write_text('''import json,os
from pathlib import Path
def serve_argv(config): return ['serve']
def main(argv):
    config=json.loads(Path(argv[1]).read_text())
    Path(config['receipt']).write_text(json.dumps({'cwd':os.getcwd(),'argv':argv}))
    return 0
''')
    config = tmp_path / 'config.json'; receipt = tmp_path / 'receipt.json'
    config.write_text(json.dumps(dict(receipt=str(receipt))))
    command = diagnosis.service_command(dict(root=str(root)), config, True, ['serve'])
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert json.loads(receipt.read_text()) == dict(cwd=str(root), argv=['--config', str(config), '--native'])
    result = subprocess.run(diagnosis.service_command(dict(root=str(root)), config, False, ['WRONG']),
                            cwd=tmp_path, capture_output=True, text=True, timeout=15)
    assert result.returncode != 0 and 'historical argv drift' in result.stderr


def test_real_entry_saved_only_keeps_missing_evidence_partial_and_starts_no_service(tmp_path):
    shared = tmp_path / 'shared'; shared.mkdir()
    output = tmp_path / 'report'
    root = Path(__file__).parents[1]
    result = subprocess.run(['bash', str(root / 'scripts/diagnose_accuracy.sh'), '--saved-only',
                             '--shared-dir', str(shared), '--output', str(output)],
                            cwd=tmp_path, env=dict(os.environ, OSCAR_PYTHON=sys.executable,
                                TORCH_DEVICE_BACKEND_AUTOLOAD='0'), capture_output=True, text=True, timeout=45)
    assert result.returncode == 1, result.stderr
    report = json.loads((output / 'report.json').read_text())
    assert report['status'] == 'partial' and 'model' not in report['phases']
    assert not (output / 'service-source').exists()
    assert (output / 'summary.txt').is_file() and 'DIAG_DONE' in result.stdout
    assert len(result.stdout.encode()) < 16384


@pytest.mark.parametrize('fail_arm', [None, 'new_first', 'imports'])
@pytest.mark.parametrize('question_mode', [False, True, 'completion'])
def test_six_services_repeat_mix_and_independent_failure_cleanup(monkeypatch, tmp_path, fail_arm, question_mode):
    from tools import service_probe, npu_resources, target_cli
    from tools import accuracy_question_controls as questions
    completion = question_mode == 'completion'
    if completion:
        from tools import accuracy_completion_controls as questions
        monkeypatch.delenv('OSCAR_STARTUP_CPU_THREADS', raising=False)
    from oscar_ascend import rotations
    from oscar_ascend.ops import loader
    output = tmp_path / 'output'; output.mkdir()
    shared = tmp_path / 'shared'; shared.mkdir()
    target = tmp_path / 'target.json'; target.write_text('{}')
    manifest = tmp_path / 'build_manifest.json'; manifest.write_text('{}')
    manifest.with_name('oscar_build_signature.json').write_text('{}')
    monkeypatch.setenv('OSCAR_BUILD_MANIFEST', str(manifest))
    monkeypatch.setattr(diagnosis, 'service_checkout', lambda *a: dict(root=str(tmp_path), revision='test'))
    def import_check(*a):
        if fail_arm == 'imports': raise RuntimeError('service import check failed before model startup')
        return dict(status='passed')
    monkeypatch.setattr(diagnosis, 'check_service_imports', import_check)
    for matrix in (probe.OLD, probe.NEW): (shared / f'oscar-{matrix}.pt').write_text(matrix)
    config = dict(model='m', served_model_name='m', devices=[0,1,2,3], port=1, max_model_len=262144)
    monkeypatch.setattr(probe, 'diagnostic_config', lambda args: (target, config, {}))
    monkeypatch.setattr(loader, 'validate_build_artifacts', lambda: dict(signature='test', sha256={}))
    monkeypatch.setattr(torch, 'load', lambda p, **kw: p.read_text())
    monkeypatch.setattr(rotations, 'rotation_matrix_digest', lambda x: x)
    monkeypatch.setattr(rotations, 'checkpoint_identity', lambda m: ([], None, 'model'))
    monkeypatch.setattr(probe, 'repackage', lambda a, p, c: p)
    monkeypatch.setattr(service_probe, 'load_tokenizer', lambda m: None)
    prompts = {k: [1,2] for k in ('synthetic_128','synthetic_8192','synthetic_20000','retained_a','retained_b')}
    monkeypatch.setattr(diagnosis, 'make_prompts', lambda *x: (prompts, {'a':{},'b':{}}, []))
    question_prompts = {k: [1, 2] for k in ('drop_a', 'drop_b', 'gain_c', 'stable_d')}
    if completion:
        question_prompts['gained_terminal_e'] = [1, 2]
    profile = dict(name='first_option_postprocess', options='ABCD', patterns=['answer is ([ABCD])'],
                   cushion_start=1, model_postprocessor=dict(name='identity'))
    evidence = dict(profile=profile, profile_id='test', sources={}, categories={}, net_correct_change=-32, question_changes={})
    monkeypatch.setattr(questions, 'historical', lambda p: evidence)
    monkeypatch.setattr(questions, 'prepare', lambda *x: (question_prompts,
        {k: dict(gold='A', old=8, new=2, tokens=2) for k in question_prompts}, []))
    monkeypatch.setattr(target_cli, 'serve_argv', lambda c: ['same'])
    monkeypatch.setattr(npu_resources, 'read_npu_resources', lambda *a, **k: dict(memory=[dict(free_bytes=100,total_bytes=100)]))
    released = []
    def release(*a, **kw): released.append(kw['log_dir'].name); return dict(status='passed')
    monkeypatch.setattr(npu_resources, 'wait_for_release', release)
    launched, ended, requests = [], [], []
    @contextmanager
    def server(config, path, *, log_dir, lifecycle, native, quiet, command):
        launched.append((log_dir.name, native))
        assert command[-1] == '--native' if native else command[-1] != '--native'
        lifecycle['cleanup_complete'] = False
        try:
            yield SimpleNamespace(name=log_dir.name, trace_dir=log_dir, base_url='unused')
        finally:
            lifecycle['cleanup_complete'] = True
            ended.append(log_dir.name)
    monkeypatch.setattr(service_probe, 'managed_server', server)
    monkeypatch.setattr(service_probe, '_http', lambda *a, **k: '')
    monkeypatch.setattr(service_probe, 'parse_mtp_metrics', lambda text: {})
    monkeypatch.setattr(service_probe, 'evaluate_mtp_metrics', lambda *x: dict(status='passed'))
    monkeypatch.setattr(service_probe, 'read_telemetry', lambda p: [])
    monkeypatch.setattr(probe, 'allocation_records', lambda p: [])
    monkeypatch.setattr(probe, 'evaluate_model_routes', lambda *a: dict(status='passed'))
    monkeypatch.setattr(probe, 'payload', lambda config, ids: dict(prompt=ids))
    def request(server, payload, *, label, **kw):
        requests.append((server.name, label))
        if server.name == fail_arm: raise RuntimeError('injected independent arm failure')
        if question_mode:
            assert payload['max_tokens'] == (4096 if completion else 1024) and payload['ignore_eos'] is False
            assert payload['temperature'] == .01 and 'min_tokens' not in payload
            return dict(usage=dict(prompt_tokens=2, completion_tokens=1), choices=[dict(
                text='answer is A', finish_reason='stop', logprobs=dict(
                    tokens=['A'], token_logprobs=[-.1], top_logprobs=[{'A': -.1}]))])
        return {}
    monkeypatch.setattr(service_probe, 'request_with_deadline', request)
    monkeypatch.setattr(probe, 'response_record', lambda body, ids: record(ids))
    args = SimpleNamespace(output=output, shared_dir=shared, repo=Path(__file__).parents[1],
                           question_controls=question_mode, completion_controls=completion)
    if fail_arm == 'imports':
        with pytest.raises(RuntimeError, match='before model startup'):
            diagnosis.model_controls(args, {})
        assert not launched and not requests and not released
        return
    result = diagnosis.model_controls(args, {})
    arms = questions.ARMS if completion else diagnosis.ARMS
    assert launched == [(a, p is None) for a, p in arms]
    assert ended == released == [a for a,p in arms]
    assert len(requests) == ((25 if fail_arm else 30) if completion else (41 if fail_arm else 48) if question_mode else (76 if fail_arm else 90))
    assert result['status'] == ('partial' if fail_arm else 'completed')
    assert result['inputs_unchanged'] and result['model_accuracy'] == 'not_measured'
    assert any(r['contrast'] == ('within_service_mixed_repeat' if completion else 'native_restart') for r in result['comparisons'])
    if completion:
        assert (output / 'completion-controls.json').exists() and not (output / 'question-controls.json').exists()
        assert all(k.startswith(('mixed_a_', 'mixed_b_')) for a in result['arms'] for k in a['responses'])
        assert questions.summary(result)['by_arm']['native_first']['requests'] == 10
        assert len(json.dumps(questions.summary(result))) < 24000
    elif question_mode:
        assert (output / 'question-controls.json').exists() and not (output / 'model-controls.json').exists()
        assert all('serial_b' not in k for a in result['arms'] for k in a['responses'])
        assert questions.summary(result)['selected_questions'][0]['observations']['native_first']['serial_a']['correct']
