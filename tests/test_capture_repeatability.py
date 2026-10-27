"""CPU fixtures exercise orchestration; no model or device is used."""
import json
import os
from pathlib import Path
import sys

import pytest
import torch

from tests.test_center_calibration import ranks, fit, artifact, profile, NAME
from oscar_ascend.rotation_calibration import publish_checkpoint_pair
from tools import check_capture_repeatability as runner


def capture(directory, changed=False):
    directory.mkdir(parents=True)
    data = ranks()
    if changed:
        data[0]['layers'][3]['k'][0, 0, 0] += 1
    paths = []
    for row in data:
        path = directory / f"rank{row['rank']}.pt"
        torch.save(row, path)
        paths.append(str(path))
    manifest = {'status': 'native_post_rope_capture_complete', 'model_fingerprint': 'model',
                'prompt_sha256': 'prompt', 'token_count': 37, 'tp_size': 2,
                'global_q_heads': 8, 'global_kv_heads': 4, 'head_dim': 8,
                'layer_ids': [3], 'prompt_lengths': [37], 'calibration_profile': profile(),
                'rank_paths': paths, 'rank_sha256': {p: runner.sha(p) for p in paths}}
    runner.write_json(directory / 'capture-manifest.json', manifest)
    return data, manifest


def test_elementwise_comparison_and_identity_checks(tmp_path):
    _, a = capture(tmp_path / 'A')
    _, b = capture(tmp_path / 'B', changed=True)
    result = runner.compare_captures(a, b)
    assert result['exact'] is False
    assert result['first_difference'] == (3, 0, 'k')
    assert result['components']['k']['different'] == 1
    assert result['components']['k']['max_abs'] > 0.9
    assert result['components']['v']['different'] == 0
    assert runner.compare_captures(a, a)['exact'] is True
    b['prompt_sha256'] = 'wrong'
    with pytest.raises(ValueError, match='identity changed'):
        runner.compare_captures(a, b)


@pytest.mark.parametrize('mode', ['success', 'different', 'fail_A', 'timeout_A'])
def test_runner_preserves_artifacts_and_stops_after_failed_capture(tmp_path, monkeypatch, capsys, mode):
    data, old = capture(tmp_path / 'old-capture')
    k, v = fit(data)
    a = artifact(k, v)
    a['capture_manifest'] = old
    cache = tmp_path / 'cache'
    cache.mkdir()
    pt = publish_checkpoint_pair(k, v, cache, artifact=a)
    before = {p.name: p.read_bytes() for p in cache.iterdir()}
    config_path = tmp_path / 'config.json'
    config_path.write_text(json.dumps({'model': '/model', 'tensor_parallel_size': 2,
                                       'devices': [0, 1, 2, 3], 'phase_timeout_seconds': 10,
                                       'shutdown_timeout_seconds': 1}))
    from tools import model_config
    from oscar_ascend import rotations
    monkeypatch.setattr(model_config, 'apply_model_options', lambda config, **kwargs: config)
    monkeypatch.setattr(rotations, 'checkpoint_identity', lambda _: ([NAME], 8, 'model'))
    monkeypatch.setattr(rotations, 'calibration_cache_identity', lambda *args: profile())
    calls = []

    def fake_run(command, repo, env, logfile, timeout, grace, emit):
        calls.append(command)
        assert command[1:3] == ['-m', 'tools.calibrate_model_rotations']
        assert env['OSCAR_ENABLED'] == '0' and env['VLLM_WORKER_MULTIPROC_METHOD'] == 'spawn'
        logfile.write_text('ERROR fixture failure\n' if mode == 'fail_A' else 'capture fixture\n')
        rc = 7 if mode == 'fail_A' else 0
        timed_out = mode == 'timeout_A'
        if rc == 0 and not timed_out:
            capture(Path(command[-1]), changed=mode == 'different' and len(calls) == 2)
        return {'returncode': rc, 'timed_out': timed_out, 'cleanup_complete': True}

    monkeypatch.setattr(runner, 'run_capture', fake_run)
    output = tmp_path / 'result'
    rc = runner.main(['--repo', str(tmp_path), '--config', str(config_path),
                      '--artifact', str(pt), '--output', str(output)])
    expected = {'fail_A': 7, 'timeout_A': 124}.get(mode, 0)
    assert rc == expected
    assert len(calls) == (1 if expected else 2)
    assert before == {p.name: p.read_bytes() for p in cache.iterdir()}
    report = json.loads((output / 'report.json').read_text())
    assert report['production_artifacts_unchanged'] is True
    if not expected:
        assert report['comparisons']['A_vs_B']['exact'] == (mode == 'success')
        assert report['comparisons']['old_vs_A']['exact'] is True
    stdout = capsys.readouterr().out
    assert len(stdout.splitlines()) <= 48 and len(stdout.encode()) <= 16000


@pytest.mark.parametrize('timeout', [False, True])
def test_capture_child_exit_timeout_and_owned_cleanup(tmp_path, timeout):
    command = [sys.executable, '-c', 'import time; time.sleep(30)' if timeout else
               'import sys; print("native failure"); sys.exit(7)']
    result = runner.run_capture(command, tmp_path, os.environ.copy(), tmp_path / 'child.log',
                                0.1 if timeout else 10, 0.1, lambda _: None)
    assert result['timed_out'] is timeout
    assert result['cleanup_complete'] is True
    if not timeout:
        assert result['returncode'] == 7


def test_terminal_is_bounded(capsys):
    emit = runner.Terminal()
    for _ in range(100):
        emit('x' * 5000)
    text = capsys.readouterr().out
    assert len(text.splitlines()) <= 48 and len(text.encode()) <= 16000


def test_existing_output_is_never_overwritten(tmp_path):
    marker = tmp_path / 'marker.txt'
    marker.write_text('keep')
    assert runner.main(['--output', str(tmp_path)]) == 2
    assert marker.read_text() == 'keep'
