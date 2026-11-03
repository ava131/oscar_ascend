"""#178: real snapshot geometry, saved HTTP evidence; no NPU/model execution."""
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tools import probe_model_regression as probe
from tools.serving_variants import variant_config
from tools.service_probe import evaluate_telemetry
from oscar_ascend.layout import HybridPageLayout, SlotLayout
from oscar_ascend.lifecycle import SnapshotLayout


NAMES = [f'model.layers.{i}.self_attn.attn' for i in range(3, 64, 4)]


def fixture():
    config = variant_config(json.loads((Path(__file__).parents[1] / 'configs/target.json').read_text()), 'candidate')
    page = HybridPageLayout(SlotLayout(256, metadata_bytes=4), 15360, 393216, 768,
                            native_page_size_bytes=801792)
    snapshot = SnapshotLayout(page, 1024, 2048, 3)
    assert snapshot.storage_mode == 'separate' and snapshot.required_bytes > page.page_size_bytes
    records, allocations = [], []
    for rank in range(4):
        owners = []
        for i, name in enumerate(NAMES + ['mtp.layers.0.self_attn.attn']):
            records.append(dict(event='cache_layout', pid=100+rank, rank=rank, layer=name,
                gdn_reshape='native', physical_blocks=2, physical_block_tokens=page.block_size,
                page_bytes=page.page_size_bytes, snapshot_bytes_per_page=snapshot.required_bytes,
                raw_storage_ptr=32*(i+1), request_window_sidecar_bytes=0, cache_format='striped_rotated_fp32_v3'))
            records.append(dict(event='attention_dispatched', pid=100+rank, rank=rank, layer=name, route='ascendc_int2_cv'))
            owners.append(dict(storage_mode=snapshot.storage_mode, sink_tokens=1024, recent_tokens=2048,
                sink_max=page.block_size, recent_max=page.block_size-3, speculative_tokens=3,
                snapshot_bytes_per_page=snapshot.required_bytes, snapshot_stride_bytes=snapshot.page_stride_bytes,
                snapshot_storage_layout='component_slabs', key_page_stride_bytes=snapshot.key_bytes,
                value_page_stride_bytes=snapshot.value_bytes, tag_page_stride_bytes=snapshot.rows*8,
                physical_blocks=2))
        native = 17*2*page.page_size_bytes
        extra = 17*2*snapshot.extra_bytes_per_page
        allocations.append(dict(event='snapshot_allocation', pid=100+rank, owners=owners,
            allocation_completed=True, native_bytes=native, separate_snapshot_bytes=extra,
            total_allocated_bytes=native+extra))
        for event in ('graph_capture_return', 'graph_replay_launch_return'):
            records.append(dict(event=event, rank=rank, pid=100+rank, mode='FULL', descriptor='batch=4'))
    return config, records, allocations


def test_actual_window_layout_reproduces_obsolete_page_bound_and_verifies_separate_slabs():
    config, records, allocations = fixture()
    old = evaluate_telemetry(records, tensor_parallel_size=4, expected_layers=NAMES)
    assert len(old['errors']) == 68
    assert all('invalid native cache layout' in e for e in old['errors'])
    result = probe.evaluate_model_routes(records, allocations, config, NAMES)
    assert result['status'] == 'passed' and result['original_validator_errors'] == old['errors']
    assert len(result['snapshot_allocation']['ranks']) == 4
    assert result['snapshot_allocation']['ranks'][0]['snapshot_bytes_per_page'] == 3173400


@pytest.mark.parametrize('fault', ['missing_receipt', 'wrong_pid', 'wrong_stride', 'extra_owner',
                                   'wrong_total', 'bad_reshape', 'bad_blocks', 'wrong_snapshot', 'missing_graph'])
def test_reassessment_does_not_waive_invalid_allocations_or_graph_evidence(fault):
    config, records, allocations = fixture()
    if fault == 'missing_receipt': allocations.pop()
    if fault == 'wrong_pid': allocations[0]['pid'] = 999
    if fault == 'wrong_stride': allocations[0]['owners'][0]['tag_page_stride_bytes'] += 8
    if fault == 'extra_owner': allocations[0]['owners'].append(copy.deepcopy(allocations[0]['owners'][0]))
    if fault == 'wrong_total': allocations[0]['total_allocated_bytes'] += 32
    if fault == 'bad_reshape': records[0]['gdn_reshape'] = 'other'
    if fault == 'bad_blocks': records[0]['physical_blocks'] = 0
    if fault == 'wrong_snapshot': records[0]['snapshot_bytes_per_page'] -= 8
    if fault == 'missing_graph': records = [r for r in records if r['event'] != 'graph_replay_launch_return']
    result = probe.evaluate_model_routes(records, allocations, config, NAMES)
    assert result['status'] == 'failed' and result['errors']
    if fault == 'missing_graph':
        assert result['snapshot_allocation']['status'] == 'passed'
        assert all('graph replay' in e for e in result['errors'])


@pytest.mark.parametrize('keep_journal', [False, True])
def test_allocation_receipts_survive_temporary_config_cleanup_in_server_log(tmp_path, keep_journal):
    config, records, allocations = fixture()
    log = tmp_path / 'server.log'
    log.write_text('unrelated server output\n' + ''.join(
        f'\x1b[36m(Worker_TP{i} pid={r["pid"]})\x1b[0m [oscar] {json.dumps(r)}\n'
        for i, r in enumerate(allocations)))
    if keep_journal:
        (tmp_path / 'snapshot-storage.jsonl').write_text('unused filename\n')
        (tmp_path / 'snapshot-storage-100.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in allocations))
    recovered = probe.allocation_records(tmp_path)
    assert len(recovered) == 4  # same receipt in journal and log must not be ambiguous
    assert all(len(r['_evidence_sources']) == (2 if keep_journal else 1) for r in recovered)
    result = probe.evaluate_model_routes(records, recovered, config, NAMES)
    assert result['status'] == 'passed'


def test_real_target_cli_resolution_moves_receipt_to_temporary_directory(tmp_path, monkeypatch, capsys):
    from tools import target_cli
    from oscar_ascend.integration import snapshot_budget
    config, _, allocations = fixture()
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'config.json').write_text(json.dumps({'architectures': ['Qwen3_5ForConditionalGeneration']}))
    config['model'] = str(model)
    target = tmp_path / 'target.json'
    target.write_text(json.dumps(config))
    original = target.read_bytes()
    locations = []
    def service(selected, config_path, command, *, native):
        assert config_path != target and selected != config
        locations.append(config_path.parent)
        monkeypatch.setenv('OSCAR_TARGET_CONFIG', str(config_path))
        fields = {k: v for k, v in allocations[0].items() if k not in ('pid', 'event')}
        snapshot_budget.report('snapshot_allocation', **fields)
        assert list(config_path.parent.glob('snapshot-storage-*.jsonl'))
        return 0
    monkeypatch.setattr(target_cli, '_run_service', service)
    assert target_cli.main(['--config', str(target)]) == 0
    assert locations and not locations[0].exists()
    assert target.read_bytes() == original
    (tmp_path / 'server.log').write_text(capsys.readouterr().out)
    recovered = probe.allocation_records(tmp_path)
    assert len(recovered) == 1 and recovered[0]['allocation_completed']
    assert recovered[0]['separate_snapshot_bytes'] == allocations[0]['separate_snapshot_bytes']


def saved_run(root, name, *, tamper=False, different_plan=False):
    config, records, allocations = fixture()
    folder = root / ('oscar-model-regression-' + name)
    directory = folder / 'old_first'
    trace = directory / 'trace-retained'
    trace.mkdir(parents=True)
    (trace / 'worker-all.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    (directory / 'snapshot-storage-all.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in allocations))
    prompts = {str(n): [7]*n for n in probe.LENGTHS}
    probe.save(folder / 'prompt-token-ids.json', prompts)
    responses = {}
    for mode in ('serial', 'mixed'):
        for n in probe.LENGTHS:
            key = f'{mode}_{n}'
            ids = prompts[str(n)]
            body = dict(usage=dict(prompt_tokens=n, completion_tokens=16), choices=[dict(text='A'*16,
                finish_reason='length', logprobs=dict(tokens=['A']*16, token_logprobs=[-.1]*16,
                top_logprobs=[{'A': -.1, 'B': -2.}]*16))])
            responses[key] = probe.response_record(body, ids)
            request_dir = directory / 'requests' / (key + '-uuid')
            request_dir.mkdir(parents=True)
            probe.save(request_dir / 'request.json', dict(payload=probe.payload(config, ids)))
            if tamper and key == 'serial_128': body['choices'][0]['text'] = 'TAMPER'
            probe.save(request_dir / 'response.json', dict(status='passed', body=body))
    report = dict(status='failed', run_id=folder.name, config=config, devices=[0,1,2,3],
        artifact_signature=name, comparison_identity={'plan': 2 if different_plan else 1},
        arms=[dict(name='old_first', matrix_sha256=probe.OLD, status='running', responses=responses,
                   server=dict(cleanup_complete=True), release=dict(status='passed'))])
    probe.save(folder / 'report.json', report)
    probe.save(folder / 'configuration.json', dict(current_candidate={**config, 'sink_tokens': 2024},
        diagnostic=config, archived_configs=[dict(path='old/effective-target.json', status='available', config=config)]))
    return folder


@pytest.mark.parametrize('fault', [None, 'tamper', 'different_plan'])
def test_inspect_recovers_partial_runs_checks_raw_http_and_preserves_original_failure(tmp_path, capsys, fault):
    folders = [saved_run(tmp_path, 'old'), saved_run(tmp_path, 'new', tamper=fault=='tamper', different_plan=fault=='different_plan')]
    before = {p: p.read_bytes() for f in folders for p in f.rglob('*') if p.is_file()}
    assert probe.inspect_saved(SimpleNamespace(shared_dir=tmp_path)) == 0
    assert all(p.read_bytes() == b for p, b in before.items())
    result = json.loads(next(tmp_path.glob('oscar-model-inspection-*.json')).read_text())
    assert result['inputs_unchanged'] and result['original_failures_preserved']
    assert all(r['original_status'] == 'failed' for r in result['runs'])
    assert len(result['pairs']) == (1 if fault is None else 0)
    if fault is None:
        assert result['pairs'][0]['summary']['same_pt_saved_observations']['exact'] == 6
        assert all(r['arms'][0]['verified_responses'] == 6 for r in result['runs'])
    if fault == 'tamper':
        assert any('original HTTP response' in r['arms'][0].get('inspection_error', '') for r in result['runs'])
    output = capsys.readouterr().out
    assert 'SAVED_DONE' in output and len(output) < 10000
    assert all(r['windows']['current']['sink_tokens'] == 2024 for r in result['runs'])


def test_transferred_inspector_cli_reads_saved_runs_without_launching_worker(tmp_path):
    saved_run(tmp_path, 'old')
    script = tmp_path / 'probe_model_regression.py'
    shutil.copyfile(probe.__file__, script)
    result = subprocess.run([sys.executable, '-I', str(script), '--repo', str(Path(__file__).parents[1]),
        '--shared-dir', str(tmp_path), '--inspect-saved'], cwd=tmp_path, text=True,
        capture_output=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert 'SAVED_DONE' in result.stdout and '"verified_responses": 6' in result.stdout
    assert 'MODEL_ARM_START' not in result.stdout and 'START phase=' not in result.stdout
    assert not list(tmp_path.glob('oscar-model-regression-*/model_regression.log'))


def test_failed_layout_retains_http_pair_and_prints_actual_allocation_error(tmp_path, capsys):
    old = saved_run(tmp_path, 'old')
    saved_run(tmp_path, 'new')
    (old / 'old_first/snapshot-storage-all.jsonl').unlink()
    assert probe.inspect_saved(SimpleNamespace(shared_dir=tmp_path)) == 0
    result = json.loads(next(tmp_path.glob('oscar-model-inspection-*.json')).read_text())
    assert len(result['pairs']) == 1
    pair = result['pairs'][0]
    assert {pair['left_evidence']['route_status'], pair['right_evidence']['route_status']} == {'passed', 'failed'}
    assert pair['summary']['same_pt_saved_observations']['exact'] == 6
    assert all(r['original_status'] == 'failed' for r in result['runs'])
    output = capsys.readouterr().out
    assert 'missing or ambiguous snapshot allocation receipt' in output
    assert 'allocation_errors' in output and 'allocation_evidence' in output


def test_chosen_token_scores_are_separate_from_top_candidate_difference():
    a = dict(prompt_sha256='same', tokens=['A', 'A'], logprobs=[-.1, -.2], text='AA', output_sha256='a',
             top_logprobs=[{'A': -.1, 'B': -10.}, {'A': -.2, 'B': -4.}])
    b = copy.deepcopy(a)
    b['output_sha256'] = 'b'
    b['top_logprobs'][0]['B'] = -7.
    b['logprobs'][1] = b['top_logprobs'][1]['A'] = -.25
    comparison = probe.compare(a, b)
    assert comparison['first_different_token_string'] is None
    assert comparison['max_common_prefix_logprob_abs'] == 3.
    assert comparison['max_common_chosen_logprob_abs'] == pytest.approx(.05)
    assert comparison['max_first_step_top_logprob_abs'] == 3.
    assert comparison['worst_top_candidate']['token'] == 'B'
    summary = probe.compact([dict(contrast='test', request='serial_128', **comparison)])['test']
    assert summary['worst_top_candidate']['request'] == 'serial_128'
    assert summary['max_common_chosen_logprob_abs'] == pytest.approx(.05)
