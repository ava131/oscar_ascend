"""Archive #180: selected real questions, original scorer and bounded responses."""
import json
import sys
from types import SimpleNamespace

import pytest

from tools import accuracy_diagnosis as diagnosis
from tools import accuracy_question_controls as questions
from tools import accuracy_saved_benchmark as saved
from tools import collect_benchmark_regression as collector
from tools import probe_model_regression as probe
from test_accuracy_diagnosis import benchmark, make_archive


def test_historical_merge_and_category_accounting_require_all_twenty_scores(benchmark, tmp_path):
    shared = tmp_path / 'shared'; shared.mkdir()
    output = tmp_path / 'out'; output.mkdir()
    runs = [make_archive(benchmark, n, round(s*127/100)) for side in collector.RUNS.values() for n, s in side.items()]
    probe.save(shared / 'oscar-benchmark-evidence-test.json', dict(schema=1, plan_sha256=collector.PLAN, runs=runs))
    saved.collect(shared, output)
    evidence = questions.historical(shared)
    assert len(evidence['changes']) == len(evidence['cases']) == 127
    assert evidence['net_correct_change'] == -32
    assert evidence['categories']['old']['explicit_correct'] == 551
    assert evidence['categories']['new']['explicit_correct'] == 519
    source = next(shared.glob('oscar-scored-evidence-*.json'))
    data = json.loads(source.read_text())
    data['runs'][0]['details'][0]['correct'] ^= 1
    probe.save(source, data)
    with pytest.raises(ValueError, match='correctness'):
        questions.historical(shared)
    data['runs'].pop(0)
    probe.save(source, data)
    with pytest.raises(ValueError, match='all 20'):
        questions.historical(shared)


def selection():
    rows = [dict(prompt_sha256=str(i)*64, old=a, new=b, change=b-a)
            for i, a, b in [(0, 10, 0), (1, 8, 2), (2, 7, 2), (3, 2, 6), (4, 10, 10)]]
    return dict(changes=rows, cases={r['prompt_sha256']: dict(gold='A', prompt='40000' if i == 0 else '2000')
                                   for i, r in enumerate(rows)}, sources={}, categories={}, profile_id='profile',
                net_correct_change=-32, question_changes={})


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == dict(tokenize=True, add_generation_prompt=True, return_dict=False)
        return [1]*int(messages[0]['content'])


def test_selection_is_reproducible_length_bounded_and_has_controls(tmp_path):
    evidence = selection()
    prompts, metadata, rejected = questions.prepare(Tokenizer(), evidence, tmp_path)
    assert len(prompts) == 4 and all(len(v) == 2000 for v in prompts.values())
    assert [v['category'] for v in metadata.values()] == ['drop', 'drop', 'gain', 'stable']
    assert '40000' in rejected[0]['reason'] and 'drop_0000000000000000' not in prompts
    evidence['changes'].reverse()
    assert questions.prepare(Tokenizer(), evidence, tmp_path) == (prompts, metadata, rejected)
    evidence['changes'] = [r for r in evidence['changes'] if r['change'] <= 0]
    with pytest.raises(ValueError, match='not enough eligible gain'):
        questions.prepare(Tokenizer(), evidence, tmp_path)


def response(text='answer is A', count=2, finish='stop'):
    return dict(usage=dict(prompt_tokens=3, completion_tokens=count), choices=[dict(
        text=text, finish_reason=finish, logprobs=dict(tokens=['A']*count,
            token_logprobs=[-.1]*count, top_logprobs=[{'A': -.1, 'B': -2.}]*count))])


PROFILE = dict(name='first_option_postprocess', options='ABCD', patterns=['answer is ([ABCD])', '([ABCD])'],
               cushion_start=1, model_postprocessor=dict(name='identity'))


def test_response_keeps_eos_length_missing_and_cushion_distinct():
    good = questions.response_record(response(), [1, 2, 3], 'A', PROFILE)
    assert good['correct'] and not good['answer']['cushion'] and good['finish_reason'] == 'stop'
    missing = questions.response_record(response('no answer', 1024, 'length'), [1, 2, 3], 'A', PROFILE)
    assert not missing['correct'] and missing['answer']['answer'] == '' and missing['finish_reason'] == 'length'
    cushion = questions.response_record(response('B is tempting'), [1, 2, 3], 'A', PROFILE)
    assert cushion['answer']['cushion'] and not cushion['correct']


@pytest.mark.parametrize('mutation', ['nan', 'counts', 'short_length', 'finish', 'choice', 'empty'])
def test_invalid_question_response_is_not_counted_as_a_wrong_answer(mutation):
    value = response()
    if mutation == 'nan': value['choices'][0]['logprobs']['token_logprobs'][0] = float('nan')
    if mutation == 'counts': value['usage']['prompt_tokens'] = 4
    if mutation == 'short_length': value['choices'][0]['finish_reason'] = 'length'
    if mutation == 'finish': value['choices'][0]['finish_reason'] = 'abort'
    if mutation == 'choice': value['choices'] = []
    if mutation == 'empty': value = response(count=0)
    with pytest.raises(ValueError): questions.response_record(value, [1, 2, 3], 'A', PROFILE)


def test_cli_forwards_question_mode_and_disallows_saved_only_together(tmp_path, monkeypatch):
    from tools import discover_python, phase
    monkeypatch.setattr(discover_python, 'discover', lambda *a: dict(executable=sys.executable))
    called = []
    def run(name, command, **kwargs):
        called.append(command)
        return SimpleNamespace(returncode=0, timed_out=False, cleanup_complete=True)
    monkeypatch.setattr(phase, 'run_phase', run)
    assert diagnosis.main(['--shared-dir', str(tmp_path), '--output', str(tmp_path/'out'), '--question-controls']) == 0
    assert '--question-controls' in called[0] and '--saved-only' not in called[0]
    with pytest.raises(SystemExit): diagnosis.main(['--saved-only', '--question-controls'])
