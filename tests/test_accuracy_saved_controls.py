"""#180: retained HTTP consistency, matched-prefix statistics and CPU prompts."""
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from tools import accuracy_saved_controls as saved
from tools import probe_model_regression as probe


def completion(ids, score):
    return dict(usage=dict(prompt_tokens=len(ids), completion_tokens=16), choices=[dict(
        text='A'*16, finish_reason='length', logprobs=dict(tokens=['A']*16,
        token_logprobs=[score]*16, top_logprobs=[{'A': score, 'B': -5.}]*16))])


@pytest.fixture
def archive(tmp_path):
    run = tmp_path / 'oscar-accuracy-diagnosis-fixture'
    run.mkdir()
    prompts = {'synthetic_128': [1, 2, 3]}
    probe.save(run / 'prompt-token-ids.json', prompts)
    report = dict(status='partial', config=dict(served_model_name='test', model='absent'),
        prompts={k: dict(tokens=len(v), sha256=probe.digest(v)) for k, v in prompts.items()},
        devices=[0, 1, 2, 3], artifact_signature='build', arms=[],
        rejected_prompts=[dict(prompt_sha256='x', reason='tokenizer did not return token IDs')])
    scores = dict(old_first=-.1, old_repeat=-.2, new_first=-.4, new_repeat=-.5,
                  native_first=-.1, native_repeat=-.6)
    for name, matrix in saved.ARMS.items():
        arm = dict(name=name, native=matrix is None, matrix_sha256=matrix, status='completed',
            server=dict(cleanup_complete=True), release=dict(status='passed'),
            route_evidence=dict(status='passed'), responses={})
        report['arms'].append(arm)
        for mode in ('serial_a', 'serial_b', 'mixed'):
            key = mode + '_synthetic_128'
            ids = prompts['synthetic_128']
            body = completion(ids, scores[name])
            folder = run / name / 'requests' / (key + '-id')
            folder.mkdir(parents=True)
            probe.save(folder / 'request.json', dict(payload=probe.payload(report['config'], ids)))
            probe.save(folder / 'response.json', dict(status='passed', body=body))
            arm['responses'][key] = probe.response_record(body, ids)
    probe.save(run / 'model-controls.json', report)
    out = tmp_path / 'out'; out.mkdir()
    return tmp_path, run, out, report


def test_partial_original_can_supply_verified_six_arm_points_without_status_rewrite(archive):
    shared, run, out, report = archive
    old_hash = probe.sha(run / 'model-controls.json')
    summary = saved.inspect(shared, out)
    assert summary['status'] == 'completed' and summary['inputs_unchanged']
    row = summary['runs'][0]
    assert row['original_status'] == 'partial' and row['matched_requests'] == 3 and row['matched_steps'] == 48
    assert row['rejected_prompt_reasons'] == {'tokenizer did not return token IDs': 1}
    point = row['worst_matched_points'][0]
    assert point['observed_range_gap'] == pytest.approx(.2)
    assert point['restart_abs'] == pytest.approx(dict(native=.5, old=.1, new=.1))
    assert point['pt_first'] == pytest.approx(-.3) and point['pt_repeat'] == pytest.approx(-.3)
    assert probe.sha(run / 'model-controls.json') == old_hash


@pytest.mark.parametrize('what', ['http', 'payload', 'prompt', 'matrix', 'missing'])
def test_saved_tampering_is_not_silently_admitted(archive, what):
    shared, run, out, report = archive
    folder = run / 'new_first/requests/serial_a_synthetic_128-id'
    if what == 'http':
        data = json.loads((folder / 'response.json').read_text())
        data['body']['choices'][0]['logprobs']['token_logprobs'][0] = -.9
        probe.save(folder / 'response.json', data)
    elif what == 'payload':
        data = json.loads((folder / 'request.json').read_text())
        data['payload']['temperature'] = .5
        probe.save(folder / 'request.json', data)
    elif what == 'prompt':
        probe.save(run / 'prompt-token-ids.json', dict(synthetic_128=[3, 2, 1]))
    elif what == 'matrix':
        next(a for a in report['arms'] if a['name'] == 'new_first')['matrix_sha256'] = probe.OLD
        probe.save(run / 'model-controls.json', report)
    else:
        (folder / 'response.json').unlink()
    summary = saved.inspect(shared, out)
    assert summary['status'] == 'partial'
    assert not summary['runs'][0]['matched_steps']


def test_changed_prefix_and_inputs_limit_point_comparison(archive):
    records = {a['name']: copy.deepcopy(a['responses']['serial_a_synthetic_128']) for a in archive[3]['arms']}
    records['native_repeat']['tokens'][2] = 'B'
    assert len(saved.matched_points(records)) == 2
    records['old_repeat']['prompt_sha256'] = 'different'
    with pytest.raises(ValueError, match='input mismatch'):
        saved.matched_points(records)


def test_no_response_failure_and_corrupt_run_do_not_hide_completed_run(archive):
    shared, _, out, _ = archive
    for name, data in [('empty', dict(status='failed', arms=[])), ('bad', '{')]:
        path = shared / ('oscar-accuracy-diagnosis-' + name)
        path.mkdir()
        if isinstance(data, dict): probe.save(path / 'model-controls.json', data)
        else: (path / 'model-controls.json').write_text(data)
    summary = saved.inspect(shared, out)
    assert summary['status'] == 'partial' and summary['runs'][0]['matched_steps'] == 48
    assert summary['skipped_without_responses'] == 1 and len(summary['inspection_errors']) == 1


def test_prompt_audit_observes_default_return_type_and_unsupported_structure(archive, monkeypatch):
    shared, run, out, report = archive
    model = shared / 'tokenizer'; model.mkdir()
    report['config']['model'] = str(model)
    probe.save(run / 'model-controls.json', report)
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            ids = [2]*int(messages[0]['content'])
            return ids if kwargs.get('return_dict') is False else {'input_ids': ids}
    class Auto:
        @staticmethod
        def from_pretrained(path, **kwargs):
            assert path == str(model) and kwargs == dict(local_files_only=True, trust_remote_code=False)
            return Tokenizer()
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(AutoTokenizer=Auto))
    cases = {str(i): dict(prompt=v) for i, v in enumerate(['2000', '40000', [[dict(role='HUMAN', prompt='secret question')]]])}
    result = saved.audit_prompts(cases, shared, out)
    assert result['eligible'] == 1 and result['default_return_types'] == {'dict': 2}
    assert result['adaptation_counts'] == {'accepted': 2, 'unsupported archived prompt role': 1}
    assert 'secret question' not in json.dumps(result)
    rows = json.loads((out / 'prompt-audit.json').read_text())['rows']
    assert rows[1]['tokens'] == 40000 and not rows[1]['eligible']
