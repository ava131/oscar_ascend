"""Archive #180: same-trajectory cutoff, immutable scoring and three-service controls."""
import copy
import json
import sys
from types import SimpleNamespace

import pytest

from tools import accuracy_completion_controls as completion
from tools import accuracy_diagnosis as diagnosis
from tools import probe_model_regression as probe
from test_accuracy_question_controls import Tokenizer


PROFILE = dict(name='first_option_postprocess', options='ABCD',
    patterns=[r'[Tt]he correct answer is:?\s+\(?([ABCD])\)?', r'([ABCD]):', r'([ABCD])'],
    cushion_start=1, model_postprocessor=dict(name='extract_non_reasoning_content',
        think_start_token='<think>', think_end_token='</think>'))


def response(tokens=None, text=None, finish='stop'):
    tokens = ['Article '] * 1024 + ['</think>\nThe correct answer is (B)'] if tokens is None else tokens
    return dict(usage=dict(prompt_tokens=3, completion_tokens=len(tokens)), choices=[dict(
        text=''.join(tokens) if text is None else text, finish_reason=finish,
        logprobs=dict(tokens=tokens, token_logprobs=[-.1]*len(tokens), top_logprobs=[{'A': -.1}]*len(tokens)))])


def test_cutoff_and_full_keep_original_scorer_with_distinct_text_evidence():
    body = response()
    original = copy.deepcopy(body)
    r = completion.response_record(body, [1,2,3], 'B', PROFILE)
    assert body == original
    assert r['cutoff']['status'] == 'verified' and r['cutoff']['tokens'] == 1024
    before = r['cutoff']['observation']
    assert before['answer'] == 'A' and before['option_word'] == 'Article' and before['correct'] == 0
    assert before['stage'] == 'no_end_no_terminal'
    assert r['full']['answer'] == 'B' and r['full']['stage'] == 'end_present_terminal'
    assert r['correct'] and r['finish_reason'] == 'stop' and r['completion_tokens'] == 1025
    assert r['text'].startswith(r['cutoff']['text'])
    assert r['cutoff']['text_sha256'] == probe.digest(r['cutoff']['text'])


def test_short_completion_uses_actual_text_and_unreconstructable_prefix_is_unavailable():
    r = completion.response_record(response(['B', '<eos>'], 'The correct answer is (B)'), [1,2,3], 'B', PROFILE)
    assert r['cutoff']['status'] == 'verified' and r['cutoff']['text'] == r['text']
    for text, tokens in [('different text', ['a']*1025), ('\ufffd'*1025, ['\ufffd']*1025)]:
        r = completion.response_record(response(tokens, text), [1,2,3], 'B', PROFILE)
        assert r['cutoff']['status'] == 'unavailable' and 'observation' not in r['cutoff']
        assert 'full' in r


@pytest.mark.parametrize('fault', ['counts', 'nan', 'short_length', 'finish', 'too_long'])
def test_invalid_response_is_not_scored_as_wrong(fault):
    body = response()
    if fault == 'counts': body['usage']['prompt_tokens'] = 9
    if fault == 'nan': body['choices'][0]['logprobs']['token_logprobs'][0] = float('nan')
    if fault == 'short_length': body['choices'][0]['finish_reason'] = 'length'
    if fault == 'finish': body['choices'][0]['finish_reason'] = 'cancelled'
    if fault == 'too_long': body = response(['a']*4097)
    with pytest.raises(ValueError):
        completion.response_record(body, [1,2,3], 'B', PROFILE)


def selection():
    specs = [(0, 10, 0, 0, 0), (1, 6, 0, 0, 0), (2, 10, 5, 10, 5),
             (3, 8, 2, 0, 7), (4, 1, 7, 0, 1), (5, 10, 10, 10, 10)]
    rows = []
    for i, old, new, ot, nt in specs:
        row = dict(prompt_sha256=str(i)*64, gold='B', net_original_correct=new-old,
            marker_cohort='all_20_end_present_terminal' if ot+nt == 20 else 'mixed_marker_coverage' if ot+nt else 'no_end_present_terminal')
        for side, correct, terminal in [('old', old, ot), ('new', new, nt)]:
            row[side] = dict(original_correct=correct, end_present_terminal=dict(n=terminal, original_correct=min(terminal, correct)))
        rows.append(row)
    return dict(completion_pool=rows, completion_source='audit', sources={},
        cases={r['prompt_sha256']: dict(gold='B', prompt='40000' if i == 0 else '2000') for i,r in enumerate(rows)})


def test_selection_covers_five_categories_without_truncating_or_changing_scoring(tmp_path):
    evidence = selection()
    prompts, meta, rejected = completion.prepare(Tokenizer(), evidence, tmp_path)
    assert len(prompts) == 5 and {len(p) for p in prompts.values()} == {2000}
    assert [r['category'] for r in meta.values()] == ['no_terminal_drop', 'lost_terminal_drop', 'gained_terminal_drop', 'gain', 'stable_terminal']
    assert '40000' in rejected[0]['error']
    evidence['completion_pool'].reverse()
    assert completion.prepare(Tokenizer(), evidence, tmp_path) == (prompts, meta, rejected)
    evidence['completion_pool'] = [r for r in evidence['completion_pool'] if r['net_original_correct'] <= 0]
    with pytest.raises(ValueError, match='category gain'):
        completion.prepare(Tokenizer(), evidence, tmp_path)
    assert json.loads((tmp_path / 'completion-selection.json').read_text())['status'] == 'failed'


def test_parallel_hashes_are_exact_and_detect_mutation(tmp_path):
    paths = [tmp_path / str(i) for i in range(4)]
    for i,p in enumerate(paths): p.write_bytes(bytes([i])*10000)
    original = completion.hashes(paths + paths)
    assert original == {str(p): probe.sha(p) for p in paths}
    paths[0].write_bytes(b'changed')
    assert completion.hashes(paths) != original


def test_real_saved_sources_are_jointly_verified_without_original_prediction_files(tmp_path):
    from tools import accuracy_score_audit as audit
    from tools import collect_benchmark_regression as collector
    from test_accuracy_score_audit import fixtures
    from pathlib import Path
    shared, collections, _ = fixtures(tmp_path)
    output = shared / 'oscar-accuracy-diagnosis-z-score-audit'; output.mkdir()
    audit.audit(shared, output)
    for run in collections:
        (Path(run['folder']) / collector.select_predictions(run)['path']).unlink()
    moved = tmp_path / 'shared at another mount'; shared.rename(moved)
    evidence = completion.historical(moved)
    assert len(evidence['completion_pool']) == 127 and evidence['net_correct_change'] == -32
    assert completion.hashes(evidence['sources']) == evidence['sources']
    source = moved / output.name / 'score-audit.json'
    report = json.loads(source.read_text())
    next(iter(report['historical'].values()))['details'][0]['flags']['no_end_marker'] = False
    probe.save(source, report)
    with pytest.raises(ValueError, match='differs from its hashed receipt'):
        completion.historical(moved)


def test_full_length_and_prefix_unavailable_do_not_become_quality_passes():
    r = completion.response_record(response(['a']*4096, finish='length'), [1,2,3], 'B', PROFILE)
    assert not r['correct'] and r['finish_reason'] == 'length'
    assert r['cutoff']['tokens'] == 1024 and r['full']['stage'] == 'no_end_no_terminal'


@pytest.mark.parametrize('problem', ['context', 'startup_override'])
def test_incompatible_settings_fail_before_any_service(tmp_path, monkeypatch, problem):
    from tools import service_probe
    monkeypatch.setattr(probe, 'diagnostic_config', lambda *a: (tmp_path/'target',
        dict(model='fixture', max_model_len=2048 if problem == 'context' else 32768), {}))
    monkeypatch.setattr(completion, 'historical', lambda *a: dict(categories={}, net_correct_change=-32, question_changes={}))
    monkeypatch.setattr(service_probe, 'load_tokenizer', lambda *a: None)
    monkeypatch.setattr(completion, 'prepare', lambda *a: ({'case': [1]*2000}, {}, []))
    def forbidden(*a, **kw): raise AssertionError('service preparation should not begin')
    monkeypatch.setattr(diagnosis, 'service_checkout', forbidden)
    if problem == 'startup_override':
        monkeypatch.setenv('OSCAR_STARTUP_CPU_THREADS', '48')
    with pytest.raises(ValueError, match='model context' if problem == 'context' else 'STARTUP_CPU_THREADS'):
        diagnosis.model_controls(SimpleNamespace(completion_controls=True, shared_dir=tmp_path, output=tmp_path), {})


def test_cli_forwards_mode_requires_native_stack_and_does_not_repeat_cpu_phases(tmp_path, monkeypatch):
    from tools import discover_python, phase
    def discover(root, required, explicit):
        assert 'torch_npu' in required
        return dict(executable=sys.executable)
    monkeypatch.setattr(discover_python, 'discover', discover)
    called = []
    monkeypatch.setattr(phase, 'run_phase', lambda name, cmd, **kw:
        called.append(cmd) or SimpleNamespace(returncode=1, cleanup_complete=True, timed_out=False))
    assert diagnosis.main(['--completion-controls', '--shared-dir', str(tmp_path), '--output', str(tmp_path/'out')]) == 1
    assert '--completion-controls' in called[0]
    with pytest.raises(SystemExit):
        diagnosis.main(['--completion-controls', '--score-breakdown', '--shared-dir', str(tmp_path)])
    def forbidden(*args): raise AssertionError('redundant saved/dependency phase')
    monkeypatch.setattr(diagnosis, 'dependency_identity', forbidden)
    monkeypatch.setattr(diagnosis, 'saved_models', forbidden)
    monkeypatch.setattr(diagnosis, 'model_controls', lambda *a: dict(cross_environment=[]))
    monkeypatch.setattr(completion, 'summary', lambda *a: dict(status='completed'))
    assert diagnosis.worker(SimpleNamespace(completion_controls=True, output=tmp_path, shared_dir=tmp_path)) == 0
    assert set(json.loads((tmp_path/'report.json').read_text())['phases']) == {'completion'}
    monkeypatch.setattr(completion, 'summary', lambda *a: dict(status='partial'))
    assert diagnosis.worker(SimpleNamespace(completion_controls=True, output=tmp_path, shared_dir=tmp_path)) == 1
