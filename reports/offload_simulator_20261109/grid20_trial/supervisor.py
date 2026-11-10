# Archive #83/#94/#126-128/#145/#148/#164: isolated simulator qualification;
# production kernels, binary fixtures and frozen numerical acceptance unchanged.
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path('/home/luxinliang/hw_projects/new_oscar_ascend')
sys.path.insert(0, str(ROOT))
from tools.phase import atomic_json, run_phase
from tools.test_offload_simulator import sdk_paths, environments

baseline = ROOT / 'reports/offload_simulator_20261109/run5_ca_extended'
trial = ROOT / 'reports/offload_simulator_20261109/grid20_trial'
record = json.loads((baseline / 'report.json').read_text())
source_hashes = record['source_sha256']
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert all(sha(ROOT / path) == value for path, value in source_hashes.items())
library = Path(record['library']['path'])
assert sha(library) == record['library']['sha256']
assert record['cases']['c4']['status'] == 'passed'
baseline_phase = next(row for row in record['phases'] if row['phase'] == 'simulate_c4')
assert baseline_phase['returncode'] == 0 and not baseline_phase['timed_out']

trial.mkdir(parents=True, exist_ok=False)
fixture = trial / 'fixture'
fixture.mkdir()
original_fixture = baseline / 'fixtures/c4'
original_manifest = json.loads((original_fixture / 'manifest.json').read_text())
manifest = json.loads(json.dumps(original_manifest))
assert manifest['geometry']['cores'] == 2
manifest['geometry']['cores'] = 20
for path in original_fixture.iterdir():
    if path.name == 'manifest.json':
        continue
    assert path.is_file()
    (fixture / path.name).write_bytes(path.read_bytes())
    assert sha(fixture / path.name) == sha(path)
atomic_json(fixture / 'manifest.json', manifest)
check_manifest = json.loads((fixture / 'manifest.json').read_text())
check_manifest['geometry']['cores'] = 2
assert check_manifest == original_manifest

config = trial / 'config'
config.mkdir()
detail = (baseline / 'config/config.json').read_bytes()
(config / 'config.json').write_bytes(detail)
original_stars = json.loads((baseline / 'config/config_stars.json').read_text())
stars = json.loads(json.dumps(original_stars))
assert stars['pem'] == {'parsim': 0, 'parsim_thd_limit': 0}
stars['pem'] = {'parsim': 1, 'parsim_thd_limit': 24}
atomic_json(config / 'config_stars.json', stars)
check_stars = json.loads((config / 'config_stars.json').read_text())
check_stars['pem'] = original_stars['pem']
assert check_stars == original_stars

report = {'status': 'running', 'scope': 'local simulator host wall time; not NPU or serving performance',
          'baseline_report': str(baseline / 'report.json'), 'baseline_phase': baseline_phase,
          'baseline_elapsed_seconds': baseline_phase['elapsed_seconds'],
          'source_sha256': source_hashes, 'library': record['library'],
          'fixture_change': {'geometry.cores': {'before': 2, 'after': 20}},
          'config_change': {'pem.parsim': {'before': 0, 'after': 1},
                            'pem.parsim_thd_limit': {'before': 0, 'after': 24}},
          'all_binary_fixture_files_identical': True,
          'fixture_source_manifest_sha256': sha(original_fixture / 'manifest.json'),
          'fixture_trial_manifest_sha256': sha(fixture / 'manifest.json'),
          'config_sha256': {name: sha(config / name) for name in ('config.json', 'config_stars.json')},
          'deadline_seconds': 900, 'real_npu': 'not_run', 'production_sources_changed': False}
atomic_json(trial / 'report.json', report)
paths = sdk_paths(Path(record['sdk']['home']), 'ca')
_, child = environments(paths, config)
command = [sys.executable, str(ROOT / 'csrc/experiments/offload_910b4/replay.py'),
           '--family', 'c4', '--fixture', str(fixture), '--library', str(library),
           '--output', str(trial / 'case')]
phase = run_phase('simulate_c4_grid20_parsim24', command, cwd=trial,
                  log_dir=trial / 'logs', timeout=900, env=child)
report['phase'] = asdict(phase)
report['sources_still_identical'] = all(sha(ROOT / path) == value for path, value in source_hashes.items())
report['library_still_identical'] = sha(library) == record['library']['sha256']
case_path = trial / 'case/report.json'
case = json.loads(case_path.read_text()) if case_path.exists() else {}
report['case'] = case
passed = (phase.returncode == 0 and case.get('status') == 'passed'
          and case.get('library_sha256') == record['library']['sha256']
          and report['sources_still_identical'] and report['library_still_identical'])
if passed:
    names = [f'{stage}_{name}.bin' for stage in ('before', 'after')
             for name in ('partial', 'lse', 'status', 'output', 'output_lse', 'merge_status')]
    equality = {name: (trial / 'case' / name).read_bytes() == (baseline / 'cases/c4' / name).read_bytes()
                for name in names}
    report['cross_grid_output_bytes_exact'] = equality
    passed = all(equality.values())
report['status'] = 'passed' if passed else 'failed'
if passed:
    report['host_wall_speedup'] = baseline_phase['elapsed_seconds'] / phase.elapsed_seconds
atomic_json(trial / 'report.json', report)
print(json.dumps({'status': report['status'], 'seconds': phase.elapsed_seconds,
                  'host_wall_speedup': report.get('host_wall_speedup'),
                  'report': str(trial / 'report.json')}), flush=True)
raise SystemExit(0 if passed else 1)
