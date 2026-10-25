# 档案 trace: regression coverage; see the evidence index in docs/optimization_ledger.md.
"""Per-head constants must preserve global-head/TP identity and mean binding."""
import copy
import hashlib
import json

import pytest
import torch

from oscar_ascend.rotations import (build_hadamard_artifact, validate_artifact,
    prepare_device_rotations, calibration_cache_identity, rotation_matrix_digest,
    load_rotation_reference, rotation_reference_status)

NAME = 'model.layers.3.self_attn.attn'
OPTIONS = dict(layer_names=[NAME], head_dim=64, model_fingerprint='model', device='cpu', testing=True)


def artifact():
    value = build_hadamard_artifact(**OPTIONS)
    value.update(format_version=2, source_grouping='layer_kv_head', global_kv_heads=4,
                 rotation_variant='perhead_center', objective='qqt_sst_r_h_pbr')
    base = value['layers'][NAME]['Rk']
    value['layers'][NAME].update(Rk=torch.stack([base.roll(i,0) for i in range(4)]),
        Rv=torch.stack([base.roll(i,1) for i in range(4)]),
        k_mean=torch.arange(256,dtype=torch.float32).reshape(4,64))
    return value


def test_global_per_head_constants_are_selected_by_tp_rank():
    valid = validate_artifact(artifact(), **OPTIONS)
    for rank in range(4):
        selected = prepare_device_rotations(valid, device='cpu', testing=True, tp_rank=rank, tp_size=4)[NAME]
        assert torch.equal(selected.key_transposed.T, valid['layers'][NAME]['Rk'][rank])
        assert torch.equal(selected.inverse_value_transposed, valid['layers'][NAME]['Rv'][rank])
        assert torch.equal(selected.key_mean, valid['layers'][NAME]['k_mean'][rank])
        assert selected.key_mean.is_contiguous()
    with pytest.raises(ValueError, match='one KV head'):
        prepare_device_rotations(valid, device='cpu', testing=True, tp_rank=0, tp_size=2)


@pytest.mark.parametrize('fault',['missing_mean','nan_mean','wrong_heads','bad_matrix'])
def test_center_artifact_rejects_incomplete_or_mismatched_constants(fault):
    value=artifact(); layer=value['layers'][NAME]
    if fault=='missing_mean':del layer['k_mean']
    if fault=='nan_mean':layer['k_mean'][0,0]=float('nan')
    if fault=='wrong_heads':value['global_kv_heads']=3
    if fault=='bad_matrix':layer['Rk'][2,0,0]=5
    with pytest.raises(ValueError):validate_artifact(value, **OPTIONS)


def test_center_has_new_cache_recipe_without_relabelling_old_v1():
    config=dict(mamba_cache_dtype='bfloat16',mamba_ssm_cache_dtype='bfloat16')
    before=copy.deepcopy(config)
    old=calibration_cache_identity(config,'model')
    new=calibration_cache_identity({**config,'rotation_variant':'perhead_center'},'model')
    assert config==before and old['recipe_version']==2 and 'rotation_variant' not in old
    assert new['recipe_version']==3 and new['rotation_variant']=='perhead_center'
    assert {k:v for k,v in new.items() if k not in ('recipe_version','rotation_variant')} == {k:v for k,v in old.items() if k!='recipe_version'}


def test_matrix_digest_binds_matrices_not_machine_local_metadata():
    valid = validate_artifact(artifact(), **OPTIONS)
    twin = copy.deepcopy(valid)
    twin['capture_manifest'] = {'rank_paths': ['/machine/local/rank0.pt'], 'pid': 48247}
    twin['layers'][NAME]['layer_id'] = 999
    assert rotation_matrix_digest(valid) == rotation_matrix_digest(twin)
    for key in ('Rk', 'Rv', 'k_mean'):
        changed = copy.deepcopy(valid)
        tensor = changed['layers'][NAME][key].flatten()
        tensor[tensor.numel() // 2] += 0.5
        assert rotation_matrix_digest(valid) != rotation_matrix_digest(changed), key
    reordered = {'layers': {name: valid['layers'][name] for name in reversed(list(valid['layers']))}}
    assert rotation_matrix_digest(valid) == rotation_matrix_digest(reordered)
    with pytest.raises(ValueError):
        rotation_matrix_digest({'artifact': 'no layers mapping'})


def test_rotation_reference_loader_and_status(tmp_path):
    digest = 'a' * 64
    profile = {'recipe_version': 3, 'model_fingerprint': 'model'}
    reference = {'schema': 1, 'model_fingerprint': 'model',
                 'calibration_profile': profile, 'matrix_sha256': digest}
    path = tmp_path / 'rotation_reference.json'
    path.write_text(json.dumps(reference))
    assert load_rotation_reference(path) == reference
    assert load_rotation_reference(tmp_path / 'missing.json') is None
    assert rotation_reference_status(reference, 'model', profile, digest) == 'matches'
    assert rotation_reference_status(reference, 'model', profile, 'b' * 64) == 'mismatch'
    assert rotation_reference_status(reference, 'other-model', profile, digest) is None
    assert rotation_reference_status(reference, 'model', None, digest) is None
    assert rotation_reference_status(reference, 'model', {'recipe_version': 2}, digest) is None
    assert rotation_reference_status(None, 'model', profile, digest) is None
    for bad in ('not json', json.dumps({'schema': 2}),
                json.dumps({'schema': 1, 'model_fingerprint': 'model',
                            'calibration_profile': {}, 'matrix_sha256': 'xyz'})):
        (tmp_path / 'bad.json').write_text(bad)
        with pytest.raises(ValueError):
            load_rotation_reference(tmp_path / 'bad.json')


def test_committed_rotation_reference_binds_the_real_model_identity():
    """The frozen reference is evidence; accidental edits must fail a test."""
    reference = load_rotation_reference()
    assert reference is not None
    assert reference['model_fingerprint'] == 'a7b5defbf8558637d2de5bb4a03c7c28d4ff73d1556cd4378f2fbfebebe5bfeb'
    assert reference['matrix_sha256'] == 'fcacf588248fed067dc42d3c2f4d4e9ef0cd17eb725b3add2f2c40ff070d09b2'
    identity = hashlib.sha256(json.dumps(reference['calibration_profile'],
        sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    # Both real machines resolved this exact identity dir for their PT cache.
    assert identity[:20] == '626c88fcd0ea10c9564c'


def test_rotation_digest_cli_reports_frozen_reference_status(tmp_path, monkeypatch, capsys):
    from tools import rotation_digest
    value = artifact()
    value['model_fingerprint'] = OPTIONS['model_fingerprint']
    value['calibration_profile'] = {'recipe_version': 3}
    path = tmp_path / 'calibrated.pt'
    torch.save(value, path)
    reference = {'schema': 1, 'model_fingerprint': OPTIONS['model_fingerprint'],
                 'calibration_profile': {'recipe_version': 3},
                 'matrix_sha256': 'f' * 64}
    monkeypatch.setattr('oscar_ascend.rotations.load_rotation_reference', lambda: reference)
    assert rotation_digest.main([str(path)]) == 0
    record = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert record['rotation_matrix_reference'] == 'mismatch'
    assert record['expected_matrix_sha256'] == 'f' * 64
    assert record['matrix_sha256'] == rotation_matrix_digest(value)


def test_provenance_separates_means_from_rotation_changes():
    from tools.rotation_digest import provenance_summary
    value = artifact()
    value['calibration'] = {'prompt_sha256': 'rendered-token-ids', 'tokens': 37}
    value['capture_manifest'] = {'token_count': 37, 'rank_sha256': {'/absent/rank0.pt': 'hash'}}
    value['refit_provenance'] = {'operation': 'refit_authenticated_retained_native_samples'}
    original = provenance_summary(value)
    assert original['refit_present'] is True
    assert original['fit_metadata']['prompt_sha256'] == 'rendered-token-ids'
    assert original['capture_rank_files'] == [{'name': 'rank0.pt', 'file_sha256': 'hash'}]
    changed = copy.deepcopy(value)
    changed['layers'][NAME]['k_mean'][0, 0] += 1
    other = provenance_summary(changed)
    assert original['component_sha256']['Rk'] == other['component_sha256']['Rk']
    assert original['component_sha256']['Rv'] == other['component_sha256']['Rv']
    assert original['component_sha256']['k_mean'] != other['component_sha256']['k_mean']
    assert original['bf16_component_sha256']['k_mean'] != other['bf16_component_sha256']['k_mean']
    subtle = copy.deepcopy(value)
    tensor = subtle['layers'][NAME]['Rk']
    tensor.flatten()[0] = torch.nextafter(tensor.flatten()[0], torch.tensor(float('inf')))
    summary = provenance_summary(subtle)
    assert summary['component_sha256']['Rk'] != original['component_sha256']['Rk']
    assert summary['bf16_component_sha256']['Rk'] == original['bf16_component_sha256']['Rk']
