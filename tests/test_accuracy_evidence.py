# 档案 trace: bounded accuracy-evidence regression (2026-10-24); see docs/optimization_ledger.md.
"""Standalone collector works against old checkouts without project imports."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from test_center_calibration import fit, artifact, ranks
from oscar_ascend.rotation_calibration import publish_checkpoint_pair
from tools.collect_accuracy_evidence import inspect_samples, sha, weight_shard_hashes, tree_identity
from tools.compare_accuracy_evidence import (digest_lines, diff_evidence, diff_lines,
                                              stats_rows, weight_differences)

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


def test_inspect_samples_stats_quantify_first_layer(tmp_path):
    a = sample_artifact(tmp_path)
    result = inspect_samples(a, stats=True)
    assert result['authenticated']
    stats = result['numeric_stats']
    assert stats['first_layer'] == 3 and set(stats['ranks']) == {'r0', 'r1'}
    entry = stats['ranks']['r0']
    assert set(entry) == {'k', 'v', 'k_head1000_mean', 'k_tail1000_mean', 'first', 'qgram'}
    payload = torch.load(a['capture_manifest']['rank_paths'][0], weights_only=True)
    data = payload['layers'][3]
    assert entry['k']['mean'] == pytest.approx(float(data['k'].float().mean()), rel=1e-9)
    assert entry['k_head1000_mean'] == pytest.approx(entry['k_tail1000_mean'], rel=1e-9)
    assert entry['first']['k000'] == float(data['k'][0, 0, 0])
    assert inspect_samples(a).get('numeric_stats') is None


def test_weight_shard_hashes_follow_index_order(tmp_path):
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'model.safetensors.index.json').write_text(json.dumps(
        {'weight_map': {'w.b': 'shard1.safetensors', 'w.a': 'shard0.safetensors'}}))
    (model / 'shard0.safetensors').write_bytes(b'zero')
    (model / 'shard1.safetensors').write_bytes(b'one')
    (model / 'unused.safetensors').write_bytes(b'extra')
    hashes = weight_shard_hashes(model, 2)
    assert list(hashes) == ['shard0.safetensors', 'shard1.safetensors']
    assert hashes['shard0.safetensors'] == sha(model / 'shard0.safetensors')
    assert len(weight_shard_hashes(model, 0)) == 0
    empty = tmp_path / 'empty'
    empty.mkdir()
    with pytest.raises(ValueError, match='no model weight shards'):
        weight_shard_hashes(empty, 2)
    with pytest.raises(ValueError, match='no model weight shards'):
        weight_shard_hashes(empty, 'all')
    assert weight_shard_hashes(model, 'all') == hashes
    (model / 'shard1.safetensors').unlink()
    with pytest.raises(FileNotFoundError):
        weight_shard_hashes(model, 'all')


@pytest.mark.parametrize('shards', ['2', 'all'])
def test_standalone_stats_and_weight_shards_cli(tmp_path, shards):
    a = sample_artifact(tmp_path)
    k, v = fit()
    publish_checkpoint_pair(k, v, tmp_path, artifact=a)
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'model.safetensors.index.json').write_text(json.dumps(
        {'weight_map': {'w.a': 'shard0.safetensors', 'w.b': 'shard1.safetensors'}}))
    (model / 'shard0.safetensors').write_bytes(b'0' * 1024)
    (model / 'shard1.safetensors').write_bytes(b'1' * 1024)
    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs' / 'target.json').write_text(json.dumps({'model': str(model)}))
    result = subprocess.run(
        [sys.executable, str(SCRIPT), '--repo', str(tmp_path), '--artifact',
         'calibrated.pt', '--stats', '--shards', shards, '--output', str(tmp_path / 'out')],
        cwd=tmp_path, env={**os.environ, 'TORCH_DEVICE_BACKEND_AUTOLOAD': '0', 'PYTHONPATH': ''},
        capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(result.stdout.splitlines()) <= 48 and len(result.stdout.encode()) <= 16384
    assert 'stats L3 r0 k mean=' in result.stdout and 'qdiag=' in result.stdout
    assert 'weight_shard shard0.safetensors sha256=' in result.stdout
    report = json.loads((tmp_path / 'out/evidence.json').read_text())
    assert report['retained_samples_rehashed'] is True
    assert set(report['weight_shards']) == {'shard0.safetensors', 'shard1.safetensors'}
    assert report['weight_hash_scope'] == ('all_indexed_shards' if shards == 'all' else 'selected_shards')
    assert report['numeric_stats']['first_layer'] == 3
    assert set(report['numeric_stats']['ranks']) == {'r0', 'r1'}


def evidence_report(rank_hashes, kmean_hashes=None, eigen=None, descriptors=None, host='h'):
    """Minimal report shaped like collect_accuracy_evidence output."""
    layers = {}
    for (layer, head), digest in (kmean_hashes or {}).items():
        name = f'model.layers.{layer}.self_attn.attn'
        layers.setdefault(name, {'k_mean': {'heads': []}})
        while len(layers[name]['k_mean']['heads']) <= head:
            layers[name]['k_mean']['heads'].append({})
        layers[name]['k_mean']['heads'][head] = {'sha256': digest}
    ranks = []
    for (rank, layer, component), digest in rank_hashes.items():
        while len(ranks) <= rank:
            ranks.append({'rank': len(ranks), 'layers': {}})
        ranks[rank]['layers'].setdefault(str(layer), {})[component] = {'sha256': digest}
    pair_eigen = {'Rk': {'eigenvalues': {}}, 'Rv': {'eigenvalues': {}}}
    if eigen:
        for (layer, key), digest in eigen.items():
            pair_eigen[key]['eigenvalues'][f'model.layers.{layer}.self_attn.attn'] = {'sha256': digest}
    return {'environment': {'host': host, 'machine': 'x86', 'python': '3.10 (test)',
                            'packages': {'torch': '2'}, 'torch_build': 'build-test',
                            'variables': {'OMP_NUM_THREADS': '1'}},
            'model_descriptors': descriptors or {},
            'git_head': {'text': 'deadbeef'}, 'layers': layers,
            'sample_checks': {'ranks': ranks}, 'pair_checks': pair_eigen}


BASE_SAMPLES = {(rank, layer, key): f'{key}-{rank}-{layer}'
                for rank in range(2) for layer in (3, 6) for key in ('q_gram', 'k', 'v')}


def test_digest_lines_are_bounded_and_stable():
    report = evidence_report(BASE_SAMPLES,
                             {(3, 0): 'mean0', (3, 1): 'mean1'},
                             {(3, 'Rk'): 'eigk', (3, 'Rv'): 'eigv'},
                             {'config.json': 'a' * 64})
    lines = digest_lines(report)
    assert len(lines) <= 48 and all(len(line) <= 2000 for line in lines)
    assert lines == digest_lines(json.loads(json.dumps(report)))
    joined = '\n'.join(lines)
    assert 'r0 q_gram L3=q_gram' in joined and 'kmean L3 h0=mean0' in joined
    assert 'eig_Rk L3=eigk' in joined and 'torch_build_sha=' in joined


def test_diff_finds_first_sample_and_kmean_divergence():
    mine = evidence_report(BASE_SAMPLES, {(3, 0): 'm0', (3, 1): 'm1'},
                           {(3, 'Rk'): 'e0', (3, 'Rv'): 'e1'}, {'config.json': 'a' * 64})
    theirs = evidence_report(BASE_SAMPLES, {(3, 0): 'm0', (3, 1): 'CHANGED'},
                             {(3, 'Rk'): 'e0', (3, 'Rv'): 'other'}, {'config.json': 'a' * 64})
    result = diff_evidence(mine, theirs)
    assert result['first_sample_divergence'] is None
    assert result['first_kmean_divergence'] == (3, 1)
    assert result['eigenvalue_divergent_layers']['Rv']['count'] == 1
    lines = diff_lines(mine, theirs, result)
    assert any('first_kmean_divergence layer=3 head=1' in line for line in lines)
    changed = evidence_report({**BASE_SAMPLES, (0, 3, 'k'): 'different'},
                              {(3, 0): 'm0', (3, 1): 'm1'},
                              {(3, 'Rk'): 'e0', (3, 'Rv'): 'e1'})
    result = diff_evidence(mine, changed)
    assert result['first_sample_divergence'] == (0, 3, 'k')
    lines = diff_lines(mine, changed, result)
    assert any('first_sample_divergence rank=0 layer=3 component=k' in line for line in lines)
    assert any('samples k:' in line for line in lines)
    assert diff_evidence(mine, json.loads(json.dumps(mine)))['identical'] is True


def test_diff_reports_environment_and_descriptor_differences():
    mine = evidence_report(BASE_SAMPLES, descriptors={'config.json': 'a' * 64, 'tokenizer.json': 'b' * 64})
    theirs = evidence_report(BASE_SAMPLES, host='other', descriptors={'config.json': 'a' * 64, 'tokenizer.json': 'c' * 64})
    theirs['environment']['packages'] = {'torch': '3'}
    result = diff_evidence(mine, theirs)
    assert set(result['environment_differences']) == {'packages', 'model_descriptors'}
    lines = diff_lines(mine, theirs, result)
    joined = '\n'.join(lines)
    assert 'env model_descriptors differs on' in joined
    assert 'tokenizer.json' in joined and 'bbbbbbbb' in joined and 'cccccccc' in joined
    assert 'env packages differs on' in joined and '"torch": "3"' in joined
    assert result['sample_divergences'] == []


def test_diff_counts_each_component_and_orders_first_by_layer():
    mine = evidence_report(BASE_SAMPLES, {(3, 0): 'old'})
    changed_samples = {**BASE_SAMPLES, (0, 6, 'k'): 'changed-late',
                       (1, 3, 'v'): 'changed-early'}
    theirs = evidence_report(changed_samples, {(3, 0): 'old'})
    result = diff_evidence(mine, theirs)
    assert result['first_sample_divergence'] == (1, 3, 'v')
    text = '\n'.join(diff_lines(mine, theirs, result))
    assert 'samples k: 1 entries differ (layers=[6])' in text
    assert 'samples v: 1 entries differ (layers=[3])' in text
    means_only = evidence_report(BASE_SAMPLES, {(3, 0): 'new'})
    assert diff_evidence(mine, means_only)['identical'] is False


STATS = {'first_layer': 3, 'ranks': {
    'r0': {'k': {'mean': 1.0, 'std': 0.5, 'min': -1.0, 'max': 1.0},
           'v': {'mean': 2.0, 'std': 1.0},
           'first': {'k000': 0.1, 'k001': 0.2, 'v000': 0.3, 'v001': 0.4},
           'qgram': {'diag_mean': 5.0, 'abs_mean': 2.0},
           'k_head1000_mean': 1.0, 'k_tail1000_mean': 1.1}}}


def test_stats_rows_rank_relative_divergence_and_weight_differences():
    mine = {**evidence_report(BASE_SAMPLES), 'numeric_stats': copy.deepcopy(STATS),
            'weight_shards': {'shard0.safetensors': 'x', 'shard1.safetensors': 'y'}}
    theirs = {**evidence_report(BASE_SAMPLES), 'numeric_stats': copy.deepcopy(STATS),
              'weight_shards': {'shard0.safetensors': 'x', 'shard1.safetensors': 'z'}}
    theirs['numeric_stats']['ranks']['r0']['v']['mean'] = 4.0
    rows = stats_rows(mine, theirs)
    assert rows[0][2] == 'v.mean' and rows[0][0] == pytest.approx(0.5)
    assert stats_rows(mine, copy.deepcopy(mine))[0][0] == 0.0
    weights = weight_differences(mine, theirs)
    assert weights == {'compared': 2, 'differing': ['shard1.safetensors'],
                       'only_mine': [], 'only_theirs': []}
    result = diff_evidence(mine, theirs)
    lines = diff_lines(mine, theirs, result)
    joined = '\n'.join(lines)
    assert 'stats_max_rel=0.5 (r0 v.mean)' in joined
    assert 'stats r0 v.mean mine=2 theirs=4 rel=0.5' in joined
    assert 'weight_shards compared=2 differing=1' in joined
    assert 'weight_shard_differs shard1.safetensors' in joined
    missing = diff_evidence(evidence_report(BASE_SAMPLES), evidence_report(BASE_SAMPLES))
    joined = '\n'.join(diff_lines(evidence_report(BASE_SAMPLES),
                                  evidence_report(BASE_SAMPLES), missing))
    assert 'stats=unavailable' in joined and 'weights=not_compared' in joined


def test_native_tree_content_identity_ignores_paths_and_bytecode(tmp_path):
    for name in ('mine', 'theirs'):
        root = tmp_path / name
        root.mkdir()
        (root / 'model.py').write_text('WEIGHT = 1\n')
        (root / 'ops.so').write_bytes(b'native-binary')
        (root / '__pycache__').mkdir()
        (root / '__pycache__' / 'model.pyc').write_bytes(name.encode())
    left = tree_identity(tmp_path / 'mine')
    right = tree_identity(tmp_path / 'theirs')
    assert left['sha256'] == right['sha256'] and left['file_count'] == 2
    (tmp_path / 'theirs' / 'ops.so').write_bytes(b'different-native-binary')
    changed = tree_identity(tmp_path / 'theirs')
    mine = {**evidence_report(BASE_SAMPLES), 'native_code': {'vllm': left}}
    theirs = {**evidence_report(BASE_SAMPLES), 'native_code': {'vllm': changed}}
    result = diff_evidence(mine, theirs)
    assert result['identical'] is False
    assert result['native_code_differences']['vllm']['files'] == ['ops.so']
    assert 'native_file_differs vllm/ops.so' in '\n'.join(diff_lines(mine, theirs, result))
