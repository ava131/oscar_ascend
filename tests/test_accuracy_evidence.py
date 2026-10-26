# 档案 trace: bounded accuracy-evidence regression (2026-10-24); see docs/optimization_ledger.md.
"""Standalone collector works against old checkouts without project imports."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from test_center_calibration import fit, artifact, ranks
from oscar_ascend.rotation_calibration import publish_checkpoint_pair
from tools.collect_accuracy_evidence import inspect_samples, sha

SCRIPT = Path(__file__).resolve().parents[1] / 'tools/collect_accuracy_evidence.py'


@pytest.mark.parametrize('fault', [None, 'pair_mismatch', 'missing_artifact'])
def test_standalone_bounded_evidence(tmp_path, fault):
    k, v = fit()
    combined = artifact(k, v)
    if fault == 'pair_mismatch':
        k['layers'][3]['rotation'] = k['layers'][3]['rotation'].clone()
        k['layers'][3]['rotation'].flatten()[0] += 1
    publish_checkpoint_pair(k, v, tmp_path, artifact=combined)
    before = (tmp_path / 'calibrated.pt').read_bytes()
    result = subprocess.run(
        [sys.executable, str(SCRIPT), '--repo', str(tmp_path), '--artifact',
         'absent.pt' if fault == 'missing_artifact' else 'calibrated.pt',
         '--output', str(tmp_path / 'out')], cwd=tmp_path,
        env={**os.environ, 'TORCH_DEVICE_BACKEND_AUTOLOAD': '0', 'PYTHONPATH': ''},
        capture_output=True, text=True, timeout=60)
    assert result.returncode == (0 if fault is None else 1), result.stderr + result.stdout
    assert len(result.stdout.encode()) <= 16384
    assert len(result.stdout.splitlines()) <= 48
    assert 'Traceback' not in result.stdout
    assert 'full_evidence=' in result.stdout
    assert before == (tmp_path / 'calibrated.pt').read_bytes()
    evidence = json.loads((tmp_path / 'out/evidence.json').read_text())
    if fault == 'missing_artifact':
        assert 'error' in evidence
        assert 'Traceback' in (tmp_path / 'out/diagnostic.log').read_text()
    else:
        assert set(evidence['components']) == {'Rk', 'Rv', 'k_mean'}
        assert evidence['checks_passed'] == (fault is None)
        assert evidence['retained_samples_rehashed'] is False
        assert evidence['config_is_run_evidence'] is False


def sample_artifact(tmp_path):
    data = ranks()
    combined = artifact(*fit(data))
    paths, hashes = [], {}
    for rank in data:
        path = tmp_path / f"rank{rank['rank']}.pt"
        torch.save(rank, path)
        paths.append(str(path))
        hashes[str(path)] = sha(path)
    combined['capture_manifest'] = {
        **{key: data[0][key] for key in ('model_fingerprint', 'prompt_sha256',
                                       'tp_size', 'global_q_heads', 'global_kv_heads')},
        'token_count': 37, 'rank_paths': paths, 'rank_sha256': hashes}
    return combined


def test_retained_values_and_mean_replay(tmp_path):
    a = sample_artifact(tmp_path)
    before = torch.get_num_threads()
    result = inspect_samples(a)
    assert torch.get_num_threads() == before
    assert result['authenticated']
    assert result['mean_fp32_different'] == result['mean_bf16_different'] == 0
    a['capture_manifest']['rank_paths'].reverse()
    assert inspect_samples(a)['tensor_sha256'] == result['tensor_sha256']
    a['layers']['model.layers.3.self_attn.attn']['k_mean'][0, 0] += 1
    changed = inspect_samples(a)
    assert changed['mean_bf16_different'] == 1
    assert changed['tensor_sha256'] == result['tensor_sha256']


@pytest.mark.parametrize('fault', ['missing', 'tampered', 'identity'])
def test_retained_capture_faults(tmp_path, fault):
    a = sample_artifact(tmp_path)
    path = Path(a['capture_manifest']['rank_paths'][0])
    if fault == 'missing':
        path.unlink()
    elif fault == 'tampered':
        with path.open('ab') as stream:
            stream.write(b'changed')
    else:
        state = torch.load(path, weights_only=True)
        state['prompt_sha256'] = 'wrong-prompt'
        torch.save(state, path)
        a['capture_manifest']['rank_sha256'][str(path)] = sha(path)
        with pytest.raises(ValueError, match='identity differs'):
            inspect_samples(a)
        return
    report = inspect_samples(a)
    assert not report['authenticated'] and report['errors']
    assert all(value is None for value in report['tensor_sha256'].values())


def test_standalone_samples_summary_is_bounded(tmp_path):
    a = sample_artifact(tmp_path)
    k, v = fit()
    publish_checkpoint_pair(k, v, tmp_path, artifact=a)
    result = subprocess.run(
        [sys.executable, str(SCRIPT), '--repo', str(tmp_path), '--artifact',
         'calibrated.pt', '--samples', '--output', str(tmp_path / 'out')],
        cwd=tmp_path, env={**os.environ, 'TORCH_DEVICE_BACKEND_AUTOLOAD': '0', 'PYTHONPATH': ''},
        capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(result.stdout.splitlines()) <= 48 and len(result.stdout.encode()) <= 16384
    assert 'samples_authenticated=True' in result.stdout
    assert 'mean_replay fp32_different=0 bf16_different=0' in result.stdout
    report = json.loads((tmp_path / 'out/evidence.json').read_text())
    assert report['retained_samples_rehashed'] is True
    assert set(report['sample_checks']['tensor_sha256']) == {'q_gram', 'k', 'v'}
