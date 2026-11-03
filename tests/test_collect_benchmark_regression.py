"""Archive #175/#176: saved benchmark provenance, no invented answer parser."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tools import collect_benchmark_regression as collect


def test_rows_keep_missing_correctness_unknown_and_hash_text_only():
    payload = {'0': {'origin_prompt': 'PRIVATE_PROMPT', 'prediction': 'SECRET_RESPONSE', 'gold': 'A'},
               '1': {'origin_prompt': 'second', 'prediction': 'B', 'gold': 'B', 'correct': True}}
    rows = [collect.normalize(*r) for r in collect.records(payload)]
    assert len(rows) == 2 and rows[0]['correct'] is None and rows[1]['correct'] == 1
    assert 'PRIVATE_PROMPT' not in json.dumps(rows) and 'SECRET_RESPONSE' not in json.dumps(rows)


def test_openai_saved_finish_reason_and_usage_are_preserved():
    row = {'prompt': 'p', 'response': {'choices': [{'message': {'content': 'A'}, 'finish_reason': 'length'}],
            'usage': {'prompt_tokens': 20000, 'completion_tokens': 8192}}}
    normalized = collect.normalize('0', row, 'response')
    assert normalized['finish_reason'] == 'length'
    assert normalized['completion_tokens'] == 8192
    assert normalized['correct'] is None


def test_column_records_require_matched_lengths():
    payload = {'predictions': ['A', 'B'], 'golds': ['A', 'D'], 'prompts': ['x', 'y'], 'scores': [1, 0]}
    rows = [collect.normalize(*r) for r in collect.records(payload)]
    assert [r['correct'] for r in rows] == [1, 0]
    payload['golds'].pop()
    assert list(collect.records(payload)) == []


def test_python_settings_never_execute_code_or_export_credentials(tmp_path):
    marker = tmp_path / 'must-not-exist'
    text = f"open({str(marker)!r}, 'w').write('executed')\nmodels=[dict(api_key='API_SECRET', generation_kwargs=dict(temperature=0, max_new_tokens=8192))]"
    values = collect.python_settings(text)
    assert not marker.exists()
    assert {v['key']: v['value'] for v in values} == {'temperature': 0, 'max_new_tokens': 8192}
    assert 'API_SECRET' not in json.dumps(values)


def test_discovery_scans_both_run_dates_and_reports_missing_root(tmp_path):
    old = next(iter(collect.RUNS['old'])); new = next(iter(collect.RUNS['new']))
    for name in (old, new): (tmp_path / 'benchmark/outputs/default' / name).mkdir(parents=True)
    found, errors = collect.find_runs([tmp_path, tmp_path / 'missing'])
    assert {p.name for p in found} == {old, new}
    assert errors[0]['status'] == 'unavailable'


def test_inconsistent_copies_are_never_silently_selected():
    name = next(iter(collect.RUNS['old']))
    first = {'run': name, 'bundle_sha256': 'a', 'files': []}
    second = {**first, 'bundle_sha256': 'b'}
    report = collect.overview([{'runs': [first]}, {'runs': [second]}])
    assert report['runs'][0]['status'] == 'conflicting_saved_copies'


def test_external_script_merges_two_namespace_collections_without_rerunning(tmp_path):
    shared = tmp_path / 'shared'; shared.mkdir()
    script = shared / 'collect_benchmark_regression.py'
    shutil.copyfile(Path(collect.__file__), script)
    last = None
    for side in ('old', 'new'):
        root = tmp_path / side
        for run_id in collect.RUNS[side]:
            folder = root / 'benchmark/outputs/default' / run_id / 'predictions/model'
            folder.mkdir(parents=True)
            data = {str(i): {'origin_prompt': 'QUESTION_' + str(i), 'prediction': 'B' if side == 'new' and i < 3 else 'A',
                             'gold': 'A', 'correct': int(side == 'old' or i >= 3)} for i in range(127)}
            (folder / 'LongBenchv2.json').write_text(json.dumps(data))
        before = {p: p.read_bytes() for p in root.rglob('*.json')}
        result = subprocess.run([sys.executable, str(script), '--shared-dir', str(shared), '--search-root', str(root)],
                                cwd=tmp_path, capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stderr
        assert all(p.read_bytes() == value for p, value in before.items())
        line = next(line for line in result.stdout.splitlines() if line.startswith('BENCH_DONE '))
        last = json.loads(Path(json.loads(line.split(' ', 1)[1])['report']).read_text())
        assert len(result.stdout.encode()) < 48 * 1024
        assert len(result.stdout.splitlines()) == 23
    assert last['collections'] == 2
    assert last['cross_run']['full_question_comparison']
    assert last['cross_run']['stored_correctness_change_histogram'] == {'-10': 3, '0': 124}
    assert all(row['status'] == 'records_available' for row in last['runs'])
    assert not any(row['matches_client_score'] for row in last['runs'])
