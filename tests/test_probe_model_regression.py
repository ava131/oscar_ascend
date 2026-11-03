"""Archive #175/#176/#177: model diagnostic isolation; all service calls are doubles.

CPU bundle publication/production-loader validation is real. No NPU/model
inference, numerical quality or serving-performance evidence is generated.
"""
import copy
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
import torch

from tools import probe_model_regression as probe
from tools.serving_variants import variant_config
from test_center_prepare import environment, publish_old, frozen_files


def body(ids, *, change_at=None):
    n = probe.OUTPUT_TOKENS
    tokens = ['A'] * n
    tops = [{'A': -.1, 'B': -2.}] * n
    if change_at is not None:
        tokens[change_at:] = ['B'] * (n - change_at)
        tops = tops[:change_at] + [{'A': -.3, 'B': -.2}] + [{'A': -100., 'B': -.1}] * (n - change_at - 1)
    return dict(usage=dict(prompt_tokens=len(ids), completion_tokens=n), choices=[dict(
        text=''.join(tokens), finish_reason='length', logprobs=dict(tokens=tokens,
        token_logprobs=[row[token] for token, row in zip(tokens, tops)], top_logprobs=tops))])


def test_repackage_preserves_original_files_and_uses_real_active_loader(environment, tmp_path):
    _, config, fingerprint = environment
    path, _ = publish_old(config, fingerprint)
    before = frozen_files(path)
    original = torch.load(path, weights_only=True, map_location='cpu')
    # Synthetic CPU fixture with production admission flags, solely to exercise
    # the exact default repackage call used by worker; not a real calibration.
    original['test_only'] = False
    original['calibration']['test_only'] = False
    destination = tmp_path / 'diagnostic'
    result = probe.repackage(original, destination, config)
    from oscar_ascend.rotations import load_active_artifact, rotation_matrix_digest
    recovered = load_active_artifact(config, path=result, device='cpu', testing=True)
    assert rotation_matrix_digest(recovered) == rotation_matrix_digest(original)
    assert recovered['calibration'] == original['calibration']
    published = torch.load(result, weights_only=True, map_location='cpu')
    assert published['test_only'] is False and published['calibration']['test_only'] is False
    assert all(p.read_bytes() == value for p, value in before.items())
    assert json.loads((destination / 'diagnostic-provenance.json').read_text())['fitting_executed'] is False
    with pytest.raises(ValueError, match='must be new'):
        probe.repackage(original, destination, config)


@pytest.mark.parametrize('fault', ['artifact_test_only', 'calibration_test_only', 'bad_matrix'])
def test_cpu_validation_cannot_admit_test_artifacts_or_bad_constants(environment, tmp_path, fault):
    _, config, fingerprint = environment
    path, _ = publish_old(config, fingerprint)
    artifact = torch.load(path, weights_only=True, map_location='cpu')
    artifact['test_only'] = fault == 'artifact_test_only'
    artifact['calibration']['test_only'] = fault == 'calibration_test_only'
    if fault == 'bad_matrix':
        next(iter(artifact['layers'].values()))['Rk'].mul_(2)
    with pytest.raises(ValueError, match='test-only|not orthogonal'):
        probe.repackage(artifact, tmp_path / 'rejected', config)
    assert not (tmp_path / 'rejected').exists()


def test_compare_stops_at_first_divergence_before_conditional_trajectories_differ():
    a = probe.response_record(body([5, 6]), [5, 6])
    b = probe.response_record(body([5, 6], change_at=3), [5, 6])
    result = probe.compare(a, b)
    assert result['common_token_string_prefix'] == 3
    assert result['common_prefix_steps'] == 4
    assert result['max_common_prefix_logprob_abs'] == pytest.approx(1.8)
    assert not result['output_fields_equal']
    assert probe.compare(a, a)['output_fields_equal']
    b['prompt_sha256'] = 'other'
    assert probe.compare(a, b) == {'status': 'input_mismatch'}


@pytest.mark.parametrize('fault', ['usage', 'missing_logprobs', 'nan', 'early_stop'])
def test_bad_responses_fail_instead_of_becoming_quality_evidence(fault):
    value = body([1, 2])
    if fault == 'usage': value['usage']['completion_tokens'] -= 1
    if fault == 'missing_logprobs': value['choices'][0].pop('logprobs')
    if fault == 'nan': value['choices'][0]['logprobs']['token_logprobs'][0] = float('nan')
    if fault == 'early_stop': value['choices'][0]['finish_reason'] = 'stop'
    with pytest.raises(ValueError): probe.response_record(value, [1, 2])


def test_environment_is_restored_after_exception(monkeypatch):
    monkeypatch.setenv('OSCAR_COMPILE_CACHE_ROOT', 'production')
    monkeypatch.delenv('VLLM_CACHE_ROOT', raising=False)
    with pytest.raises(RuntimeError):
        with probe.environment({'VLLM_CACHE_ROOT': 'diagnostic'}, remove=('OSCAR_COMPILE_CACHE_ROOT',)):
            assert 'OSCAR_COMPILE_CACHE_ROOT' not in os.environ
            raise RuntimeError('simulated request failure')
    assert os.environ['OSCAR_COMPILE_CACHE_ROOT'] == 'production'
    assert 'VLLM_CACHE_ROOT' not in os.environ


def test_config_and_payload_preserve_candidate_windows_budget_graph_mtp():
    from tools.target_cli import serve_argv
    config = variant_config(json.loads((Path(__file__).parents[1] / 'configs/target.json').read_text()), 'candidate')
    before = copy.deepcopy(config)
    probe.validate_config(config)
    assert serve_argv({**config, 'rotation_artifact': '/diagnostic/calibrated.pt'}) == serve_argv(config)
    value = probe.payload(config, [1, 3, 5])
    assert config == before
    assert value['temperature'] == 0 and value['logprobs'] == 5
    assert value['max_tokens'] == value['min_tokens'] == 16
    with pytest.raises(ValueError, match='recent_tokens'):
        probe.validate_config({**config, 'recent_tokens': 256})


@pytest.mark.parametrize('historical_window', [False, True])
def test_window_mismatch_reports_all_values_and_only_explicit_option_changes_copy(tmp_path, historical_window):
    config = json.loads((Path(__file__).parents[1] / 'configs/target.json').read_text())
    config.update(sink_tokens=32, recent_tokens=256)
    (tmp_path / 'configs').mkdir()
    target = tmp_path / 'configs/target.json'
    target.write_text(json.dumps(config))
    before = target.read_bytes()
    archived = tmp_path / 'logs/20261028T082415.987705Z/effective-target.json'
    archived.parent.mkdir(parents=True)
    archived.write_text(json.dumps({**config, 'sink_tokens': 1024, 'recent_tokens': 2048}))
    args = SimpleNamespace(repo=tmp_path, output=tmp_path, historical_window=historical_window)
    if historical_window:
        _, selected, _ = probe.diagnostic_config(args)
        assert selected == variant_config({**config, 'sink_tokens': 1024, 'recent_tokens': 2048}, 'candidate')
        from tools.target_cli import serve_argv
        assert serve_argv(selected) == serve_argv(variant_config(config, 'candidate'))
    else:
        with pytest.raises(ValueError, match='sink_tokens.*actual 32.*recent_tokens.*actual 256'):
            probe.diagnostic_config(args)
    assert target.read_bytes() == before
    report = json.loads((tmp_path / 'configuration.json').read_text())
    assert report['current_candidate']['sink_tokens'] == 32
    assert report['archived_configs'][0]['status'] == 'available'
    assert report['archived_configs'][1]['status'] == 'unavailable'
    assert bool(report['window_overrides']) == historical_window


def test_historical_window_does_not_mask_other_config_mismatches(tmp_path):
    config = json.loads((Path(__file__).parents[1] / 'configs/target.json').read_text())
    config.update(sink_tokens=32, recent_tokens=256, k_clip_ratio=.5, v_clip_ratio=.6)
    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs/target.json').write_text(json.dumps(config))
    args = SimpleNamespace(repo=tmp_path, output=tmp_path, historical_window=True)
    with pytest.raises(ValueError, match='k_clip_ratio.*actual 0.5.*v_clip_ratio.*actual 0.6'):
        probe.diagnostic_config(args)


def test_cross_environment_pairing_requires_same_plan_and_prompt(tmp_path):
    response = probe.response_record(body([2]), [2])
    arms = [dict(name=name, matrix_sha256=matrix, status='completed', responses={
        f'{mode}_{n}': response for mode in ('serial', 'mixed') for n in probe.LENGTHS}) for name, matrix in probe.ARMS]
    report = dict(status='completed', run_id='current', comparison_identity={'plan': 1}, arms=arms, devices=[4, 5, 6, 7])
    for name, plan in (('old', 1), ('wrong', 2)):
        folder = tmp_path / ('oscar-model-regression-' + name)
        folder.mkdir()
        probe.save(folder / 'report.json', {**report, 'run_id': name, 'comparison_identity': {'plan': plan}})
    paired = probe.cross_reports(tmp_path, report)
    assert len(paired) == 1
    summary = paired[0]['summary']['same_pt_across_environments']
    assert summary['compared'] == summary['exact'] == 18
    own = probe.compact(probe.comparisons(report))
    assert own['repeatability']['exact'] == 6
    assert own['serial_vs_mixed']['exact'] == 9


@pytest.mark.parametrize('fail_request', [False, 'serial', 'mixed'])
def test_worker_orders_arms_releases_on_failure_and_preserves_input_files(tmp_path, monkeypatch, fail_request):
    from tools import service_probe, npu_resources
    from oscar_ascend import rotations
    from oscar_ascend.ops import loader
    repo = tmp_path / 'repo'; (repo / 'configs').mkdir(parents=True)
    shared = tmp_path / 'shared'; shared.mkdir()
    output = shared / 'oscar-model-regression-test'; output.mkdir()
    base = json.loads((Path(__file__).parents[1] / 'configs/target.json').read_text())
    base.update(sink_tokens=32, recent_tokens=256)
    (repo / 'configs/target.json').write_text(json.dumps(base))
    for matrix in (probe.OLD, probe.NEW):
        torch.save(dict(matrix=matrix, model_fingerprint='model', calibration_profile={}, head_dim=256, global_kv_heads=4),
                   shared / f'oscar-{matrix}.pt')
    before = {p: p.read_bytes() for p in list(shared.glob('*.pt')) + [repo / 'configs/target.json']}
    monkeypatch.setattr(rotations, 'rotation_matrix_digest', lambda a: a['matrix'])
    monkeypatch.setattr(rotations, 'checkpoint_identity', lambda _: (['layer'], 256, 'model'))
    monkeypatch.setattr(loader, 'validate_build_artifacts', lambda: dict(signature='build', sha256={}))
    monkeypatch.setattr(probe, 'repackage', lambda a, d, c: d / 'calibrated.pt')
    monkeypatch.setattr(service_probe, 'load_tokenizer', lambda _: object())
    monkeypatch.setattr(service_probe, 'exact_prompt', lambda _, n: [7] * n)
    monkeypatch.setattr(service_probe, 'read_telemetry', lambda _: [])
    monkeypatch.setattr(service_probe, 'evaluate_telemetry', lambda *a, **k: dict(status='passed'))
    monkeypatch.setattr(probe, 'evaluate_model_routes', lambda *a, **k: dict(status='passed'))
    events, calls = [], []
    monkeypatch.setattr(npu_resources, 'read_npu_resources', lambda *a, **k: dict(memory=[dict(free_bytes=99, total_bytes=100)] * 4))
    def released(*a, **k):
        events.append('release')
        return dict(status='passed')
    monkeypatch.setattr(npu_resources, 'wait_for_release', released)
    @contextmanager
    def server(config, config_path, **kwargs):
        assert kwargs['quiet'] is True
        assert config['sink_tokens'] == 1024 and config['recent_tokens'] == 2048
        assert json.loads(config_path.read_text()) == config
        events.append(('start', str(config['rotation_artifact']), os.environ['VLLM_CACHE_ROOT']))
        lifecycle = kwargs['lifecycle']
        try:
            yield SimpleNamespace(trace_dir='trace')
        finally:
            lifecycle['cleanup_complete'] = True
            events.append('stop')
    monkeypatch.setattr(service_probe, 'managed_server', server)
    def request(server, payload, **kwargs):
        calls.append(payload)
        if fail_request and kwargs['label'].startswith(fail_request):
            raise RuntimeError('synthetic request failed')
        return body(payload['prompt'])
    monkeypatch.setattr(service_probe, 'request_with_deadline', request)
    args = SimpleNamespace(repo=repo, shared_dir=shared, output=output, historical_window=True)
    if fail_request:
        with pytest.raises(RuntimeError, match='synthetic request failed'): probe.worker(args)
        assert events[-2:] == ['stop', 'release']
        assert len(calls) == 1 if fail_request == 'serial' else 3 < len(calls) <= 6
    else:
        probe.worker(args)
        assert len(calls) == 18
        assert len({e[2] for e in events if isinstance(e, tuple)}) == 3
        assert [e[1].split('/')[-2] for e in events if isinstance(e, tuple)] == ['bundle-' + m for _, m in probe.ARMS]
        assert events.count('stop') == events.count('release') == 3
    assert all(p.read_bytes() == data for p, data in before.items())
    report = json.loads((output / 'report.json').read_text())
    assert report['status'] == ('failed' if fail_request else 'completed')
    assert report['model_accuracy'] == report['performance'] == 'not_measured'


def test_standalone_help_needs_no_project_or_torch_import(tmp_path):
    path = tmp_path / 'probe_model_regression.py'
    shutil.copyfile(probe.__file__, path)
    result = subprocess.run([sys.executable, '-I', str(path), '--help'], cwd=tmp_path,
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0 and '--shared-dir' in result.stdout


def test_external_missing_pt_fails_with_saved_log_and_real_exit_status(tmp_path):
    path = tmp_path / 'probe_model_regression.py'
    shutil.copyfile(probe.__file__, path)
    output = tmp_path / 'result'
    result = subprocess.run([sys.executable, str(path), '--repo', str(Path(__file__).parents[1]),
                            '--shared-dir', str(tmp_path), '--output', str(output), '--historical-window'], cwd=tmp_path,
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 1 and 'FileNotFoundError' in result.stdout
    record = json.loads((output / 'model_regression.json').read_text())
    assert '--historical-window' in record['command']
    assert record['returncode'] == 1 and record['cleanup_complete'] and not record['timed_out']
    assert 'FileNotFoundError' in (output / 'model_regression.log').read_text()
    report = json.loads((output / 'report.json').read_text())
    assert report['status'] == 'failed' and report['service_started'] is False
    assert 'MODEL_DONE' in result.stdout and 'MODEL_CONFIG' in result.stdout


def test_worker_sigterm_unwinds_and_stops_separately_owned_process(tmp_path):
    """A real OS process exercises the deadline handler; no service/NPU imports."""
    root = Path(__file__).parents[1]
    runner = tmp_path / 'signal_fixture.py'
    runner.write_text('''import json, pathlib, subprocess, sys, time
sys.path.insert(0, sys.argv[1])
from tools import probe_model_regression as probe
from tools.phase import cleanup_group
folder = pathlib.Path(sys.argv[2])
def worker(args):
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True)
    (folder / 'child.pid').write_text(str(child.pid))
    try:
        time.sleep(60)
    finally:
        (folder / 'cleaned.json').write_text(json.dumps({'cleaned': cleanup_group(child, 2)}))
probe.worker = worker
sys.argv = ['probe', '--repo', sys.argv[1], '--shared-dir', str(folder), '--output', str(folder), '--worker']
probe.main()
''')
    proc = subprocess.Popen([sys.executable, str(runner), str(root), str(tmp_path)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 10
        while not (tmp_path / 'child.pid').exists() and proc.poll() is None and time.monotonic() < deadline:
            time.sleep(.02)
        assert (tmp_path / 'child.pid').exists()
        child = int((tmp_path / 'child.pid').read_text())
        proc.send_signal(signal.SIGTERM)
        _, error = proc.communicate(timeout=10)
        assert proc.returncode != 0 and b'diagnostic interrupted by signal' in error
        assert json.loads((tmp_path / 'cleaned.json').read_text())['cleaned']
        with pytest.raises(ProcessLookupError): os.kill(child, 0)
    finally:
        if proc.poll() is None:
            proc.kill(); proc.wait(timeout=5)
