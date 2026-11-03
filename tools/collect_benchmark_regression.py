"""Archive #175/#176: discover saved artifacts for the original 20 runs.

Standalone standard-library collector. No model, NPU, package imports or
benchmark rerun. Reads archived files only; never executes saved Python.
Raw prompts/responses/secrets are not exported. Missing fields stay unknown;
stored correctness is never replaced by an invented answer parser.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import uuid

RUNS = {
    'old': {'20261028_083249': 43.30708661417323, '20261028_085941': 41.732283464566926,
            '20261028_092503': 40.15748031496063, '20261028_095247': 42.51968503937008,
            '20261028_101929': 47.24409448818898, '20261028_104707': 44.09448818897638,
            '20261028_111210': 41.732283464566926, '20261028_113944': 44.09448818897638,
            '20261028_120444': 42.51968503937008, '20261028_122914': 46.45669291338583},
    'new': {'20261030_011044': 37.79527559055118, '20261030_013638': 40.15748031496063,
            '20261030_020250': 38.582677165354326, '20261030_022659': 43.30708661417323,
            '20261030_025541': 38.582677165354326, '20261030_032131': 44.09448818897638,
            '20261030_034812': 40.94488188976378, '20261030_041608': 43.30708661417323,
            '20261030_044214': 40.94488188976378, '20261030_050902': 40.94488188976378}}
SETTINGS = {'temperature', 'top_p', 'top_k', 'seed', 'max_tokens', 'max_new_tokens',
            'max_out_len', 'min_tokens', 'do_sample', 'ignore_eos', 'stop', 'stop_token_ids',
            'repetition_penalty', 'presence_penalty', 'frequency_penalty', 'enable_thinking',
            'truncate_mode', 'max_seq_len', 'max_input_len', 'concurrency', 'request_rate'}
SKIP = {'.git', '__pycache__', '.cache', 'node_modules', 'site-packages', 'references',
        'artifacts', 'build', 'checkpoints', 'models_directory', '.venv', 'venv'}
EXPECTED = {name for group in RUNS.values() for name in group}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()


PLAN = digest(RUNS)


def find_runs(roots):
    found, problems = set(), []
    for root in roots:
        if not root.is_dir():
            problems.append({'root': str(root), 'status': 'unavailable'}); continue
        visited = 0
        for directory, subdirs, _ in os.walk(root, followlinks=False,
                onerror=lambda e: problems.append({'scan_error': str(e)})):
            visited += 1
            path = Path(directory)
            if path.name in EXPECTED:
                found.add(path.resolve()); subdirs[:] = []; continue
            depth = len(path.relative_to(root).parts)
            if visited > 50000:
                problems.append({'root': str(root), 'status': 'directory_limit_reached'}); break
            if depth >= 7:
                if subdirs:
                    problems.append({'path': str(path), 'status': 'depth_limit_reached'})
                subdirs[:] = []
            else:
                subdirs[:] = sorted(d for d in subdirs if d not in SKIP and not d.startswith('oscar-pipeline-'))
    return sorted(found), problems


def records(value, location='root'):
    if isinstance(value, dict):
        pred_key = next((k for k in ('prediction', 'pred', 'response', 'generated_text') if k in value), None)
        if pred_key is not None:
            yield location, value, pred_key
            return
        predictions = value.get('predictions')
        golds = value.get('golds', value.get('references'))
        if isinstance(predictions, list) and isinstance(golds, list) and len(predictions) == len(golds):
            prompts, scores = value.get('prompts'), value.get('scores')
            for index, (prediction, gold) in enumerate(zip(predictions, golds)):
                row = {'prediction': prediction, 'gold': gold}
                if isinstance(prompts, list) and len(prompts) == len(predictions): row['prompt'] = prompts[index]
                if isinstance(scores, list) and len(scores) == len(predictions): row['score'] = scores[index]
                yield f'{location}/predictions/{index}', row, 'prediction'
            return
        for key, item in value.items():
            yield from records(item, f'{location}/{key}')
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from records(item, f'{location}/{index}')


def response_text(value):
    if isinstance(value, str): return value
    if isinstance(value, list) and len(value) == 1: return response_text(value[0])
    if isinstance(value, dict):
        choices = value.get('choices')
        if isinstance(choices, list) and choices:
            return response_text(choices[0].get('message', choices[0]))
        for key in ('content', 'text', 'generated_text'):
            if isinstance(value.get(key), str): return value[key]
    return None


def normalize(location, row, pred_key):
    prompt_key = next((k for k in ('origin_prompt', 'prompt', 'messages', 'input', 'question') if k in row), None)
    gold_key = next((k for k in ('gold', 'reference', 'label', 'answer') if k in row), None)
    pred = row[pred_key]
    text = response_text(pred)
    finish = row.get('finish_reason')
    usage = row.get('usage', {})
    if isinstance(pred, dict):
        usage = pred.get('usage', usage)
        choices = pred.get('choices')
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            finish = choices[0].get('finish_reason', finish)
    if not isinstance(usage, dict): usage = {}
    correct_key = next((k for k in ('correct', 'is_correct', 'score')
                        if type(row.get(k)) in (bool, int, float) and row[k] in (0, 1)), None)
    result = dict(location=location, keys=sorted(row), prompt_field=prompt_key,
                  prompt_sha256=digest(row[prompt_key]) if prompt_key else None,
                  gold_sha256=digest(row[gold_key]) if gold_key else None,
                  response_sha256=digest(text if text is not None else pred),
                  response_chars=len(text) if text is not None else None,
                  correct_field=correct_key, correct=int(row[correct_key]) if correct_key else None,
                  finish_reason=finish if isinstance(finish, str) and len(finish) < 40 else None)
    for field in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
        val = usage.get(field, row.get(field))
        result[field] = val if type(val) is int and val >= 0 else None
    return result


def python_settings(text):
    tree = ast.parse(text)
    result = []
    for node in ast.walk(tree):
        items = []
        if isinstance(node, ast.keyword): items = [(node.arg, node.value)]
        elif isinstance(node, ast.Dict):
            items = [(k.value, v) for k, v in zip(node.keys, node.values) if isinstance(k, ast.Constant) and isinstance(k.value, str)]
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            items = [(t.id, node.value) for t in targets if isinstance(t, ast.Name)]
        for key, value in items:
            if key not in SETTINGS: continue
            try: literal = ast.literal_eval(value)
            except (ValueError, TypeError, SyntaxError):
                result.append({'key': key, 'line': node.lineno, 'literal': False}); continue
            encoded = json.dumps(literal, default=lambda _: '<non-json-literal>')
            result.append({'key': key, 'line': node.lineno, 'literal': True,
                           'value': json.loads(encoded) if len(encoded) <= 500 else {'sha256': digest(encoded), 'chars': len(encoded)}})
    return result


def collect_run(folder):
    result = {'run': folder.name, 'folder': str(folder), 'files': [], 'errors': []}
    total = 0
    for path in sorted(folder.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in ('.json', '.jsonl', '.py', '.csv', '.txt', '.yaml', '.yml'): continue
        if any(p in SKIP for p in path.relative_to(folder).parts): continue
        size = path.stat().st_size
        if size > 128 * 1024**2 or total + size > 512 * 1024**2:
            result['errors'].append({'path': str(path), 'error': 'read-size limit'}); continue
        total += size
        data = path.read_bytes()
        file = {'path': str(path.relative_to(folder)), 'bytes': len(data),
                'sha256': hashlib.sha256(data).hexdigest()}
        try:
            if path.suffix.lower() in ('.json', '.jsonl'):
                payload = json.loads(data) if path.suffix.lower() == '.json' else [json.loads(x) for x in data.splitlines() if x.strip()]
                file['schema'] = sorted(payload)[:32] if isinstance(payload, dict) else {'type': type(payload).__name__, 'length': len(payload)}
                file['records'] = [normalize(*row) for row in records(payload)]
            elif path.suffix.lower() == '.py':
                file['archived_config_literals'] = python_settings(data.decode('utf-8'))
        except (ValueError, UnicodeError, SyntaxError, TypeError, AttributeError) as error:
            file['parse_error'] = str(error)
        if hashlib.sha256(path.read_bytes()).hexdigest() != file['sha256']:
            raise RuntimeError('saved artifact changed while read: ' + str(path))
        result['files'].append(file)
    result['bundle_sha256'] = digest([(f['path'], f['sha256']) for f in result['files']])
    return result


def select_predictions(run):
    candidates = [f for f in run['files'] if len(f.get('records', [])) == 127]
    # Prefer the archived raw predictions directory. Multiple inconsistent
    # files stay ambiguous rather than choosing one by filename order.
    direct = [f for f in candidates if 'predictions' in Path(f['path']).parts]
    candidates = direct or candidates
    fingerprints = {digest([(r['prompt_sha256'], r['gold_sha256'], r['response_sha256']) for r in f['records']]) for f in candidates}
    if len(fingerprints) != 1: return None
    return candidates[0]


def overview(collections):
    by_run = {}
    for collection in collections:
        for run in collection['runs']:
            by_run.setdefault(run['run'], {})[run['bundle_sha256']] = run
    rows, comparable, settings = [], {}, {}
    for side, runs in RUNS.items():
        for run_id, score in runs.items():
            versions = list(by_run.get(run_id, {}).values())
            row = {'side': side, 'run': run_id, 'client_accuracy': score, 'copies': len(versions)}
            if len(versions) != 1:
                row['status'] = 'missing' if not versions else 'conflicting_saved_copies'
                rows.append(row); continue
            run = versions[0]
            selected = select_predictions(run)
            row['json_schemas'] = [{k: f[k] for k in ('path', 'schema') if k in f} for f in run['files'] if f.get('schema') is not None][:6]
            row['records_per_file'] = {f['path']: len(f['records']) for f in run['files'] if f.get('records')}
            row['read_errors'] = len(run['errors'])
            for file in run['files']:
                for setting in file.get('archived_config_literals', []):
                    settings.setdefault(setting['key'], {}).setdefault(side, set()).add(json.dumps(setting.get('value', '<nonliteral>'), sort_keys=True))
            if selected is None:
                row['status'] = 'prediction_schema_missing_or_ambiguous'; rows.append(row); continue
            records_ = selected['records']
            row.update(status='records_available', file=selected['path'],
                       prompt_hashes=sum(r['prompt_sha256'] is not None for r in records_),
                       empty_responses=sum(r['response_chars'] == 0 for r in records_),
                       recorded_finish_reasons=dict(Counter(r['finish_reason'] for r in records_ if r['finish_reason'] is not None)),
                       stored_correct_count=sum(r['correct'] is not None for r in records_))
            if row['stored_correct_count'] == 127:
                row['stored_accuracy'] = 100 * sum(r['correct'] for r in records_) / 127
                row['matches_client_score'] = abs(row['stored_accuracy'] - score) < 1e-8
            for field in ('response_chars', 'completion_tokens', 'prompt_tokens'):
                vals = [r[field] for r in records_ if r[field] is not None]
                row[field] = {'known': len(vals), 'min': min(vals), 'max': max(vals), 'mean': sum(vals) / len(vals)} if vals else {'known': 0}
            keys = [(r['prompt_sha256'], r['gold_sha256']) for r in records_]
            if row['prompt_hashes'] == 127 and len(set(keys)) == 127:
                comparable[run_id] = dict(zip(keys, records_))
            rows.append(row)
    cross = {'prompt_comparable_runs': len(comparable), 'full_question_comparison': False}
    if len(comparable) == 20:
        sets = [set(v) for v in comparable.values()]
        cross['same_prompt_gold_set_all_runs'] = all(s == sets[0] for s in sets)
        if cross['same_prompt_gold_set_all_runs']:
            cross['full_question_comparison'] = True
            for side, run_ids in RUNS.items():
                cross[side + '_questions_with_varying_response'] = sum(len({comparable[r][key]['response_sha256'] for r in run_ids}) > 1 for key in sets[0])
            scored = all(r['correct'] is not None for run in comparable.values() for r in run.values())
            if scored:
                differences = [sum(comparable[r][key]['correct'] for r in RUNS['new']) - sum(comparable[r][key]['correct'] for r in RUNS['old']) for key in sets[0]]
                cross['stored_correctness_change_histogram'] = dict(sorted(Counter(differences).items()))
    return {'runs': rows, 'cross_run': cross,
            'archived_config_literals_not_effective_request_proof': {k: {side: sorted(vals) for side, vals in v.items()} for k, v in sorted(settings.items())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shared-dir', type=Path, required=True)
    parser.add_argument('--search-root', type=Path, action='append')
    args = parser.parse_args()
    shared = args.shared_dir.resolve(strict=True)
    roots = args.search_root or [Path('/workspace'), shared]
    found, problems = find_runs(roots)
    evidence = {'schema': 1, 'plan_sha256': PLAN, 'hostname': socket.gethostname(),
                'mount_namespace': os.readlink('/proc/self/ns/mnt') if Path('/proc/self/ns/mnt').exists() else None,
                'collected_at': datetime.now(timezone.utc).isoformat(), 'roots': list(map(str, roots)),
                'discovery_problems': problems, 'runs': [collect_run(p) for p in found]}
    target = shared / ('oscar-benchmark-evidence-' + uuid.uuid4().hex + '.json')
    temp = target.with_suffix('.tmp'); temp.write_text(json.dumps(evidence, indent=2) + '\n'); temp.replace(target)
    collections, rejected = [], []
    for path in sorted(shared.glob('oscar-benchmark-evidence-*.json')):
        try:
            data = json.loads(path.read_text())
            if data.get('schema') != 1 or data.get('plan_sha256') != PLAN:
                raise ValueError('different evidence schema/run identity')
            collections.append(data)
        except (OSError, ValueError) as error: rejected.append({'path': str(path), 'error': str(error)})
    result = overview(collections)
    result.update(snapshot=str(target), collections=len(collections), rejected=rejected,
                  found_this_namespace=len(found), discovery_problems=len(problems),
                  scope='saved benchmark artifacts; no model/NPU/rerun; no invented answer parsing')
    output = shared / ('oscar-benchmark-regression-' + uuid.uuid4().hex + '.json')
    output.write_text(json.dumps(result, indent=2) + '\n')
    print('BENCH_COLLECTION', json.dumps({k: result[k] for k in ('snapshot', 'collections', 'found_this_namespace', 'discovery_problems', 'cross_run')}))
    for row in result['runs']:
        compact = {k: v for k, v in row.items() if row['status'] != 'records_available'
                   or k not in ('json_schemas', 'records_per_file')}
        print('BENCH_RUN', json.dumps(compact))
    print('BENCH_SETTINGS', json.dumps(result['archived_config_literals_not_effective_request_proof']))
    print('BENCH_DONE', json.dumps({'report': str(output), 'rejected_collections': len(rejected)}))


if __name__ == '__main__':
    main()
