"""Isolated unchanged C16 qualification after the grid20 C4 gate passes."""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path('/home/luxinliang/hw_projects/new_oscar_ascend')
sys.path.insert(0, str(ROOT))
from tools.phase import atomic_json, run_phase

base = ROOT / 'reports/offload_simulator_20261109/run5_ca_extended'
gate = ROOT / 'reports/offload_simulator_20261109/grid20_trial'
trial = ROOT / 'reports/offload_simulator_20261109/grid20_c16_trial'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
gate_record = json.loads((gate / 'report.json').read_text())
assert gate_record['status'] == 'passed'
assert all(gate_record['cross_grid_output_bytes_exact'].values())
base_record = json.loads((base / 'report.json').read_text())
library = Path(gate_record['library']['path'])
assert sha(library) == gate_record['library']['sha256']

trial.mkdir(parents=True, exist_ok=False)
fixture = trial / 'fixture'
fixture.mkdir()
original = base / 'fixtures/c16'
manifest = json.loads((original / 'manifest.json').read_text())
assert manifest['geometry']['cores'] == 2
manifest['geometry']['cores'] = 20
binary_hashes = {}
for item in original.iterdir():
    if item.name == 'manifest.json':
        continue
    assert item.is_file()
    target = fixture / item.name
    target.write_bytes(item.read_bytes())
    binary_hashes[item.name] = sha(item)
    assert sha(target) == binary_hashes[item.name]
atomic_json(fixture / 'manifest.json', manifest)
reversed_manifest = json.loads((fixture / 'manifest.json').read_text())
reversed_manifest['geometry']['cores'] = 2
assert reversed_manifest == json.loads((original / 'manifest.json').read_text())

config = trial / 'config'
config.mkdir()
for name in ('config.json', 'config_stars.json'):
    (config / name).write_bytes((gate / 'config' / name).read_bytes())
assert json.loads((config / 'config_stars.json').read_text())['pem'] == {'parsim': 1, 'parsim_thd_limit': 24}

# Execute the bound replay copy, so unrelated runner/fixture CLI edits cannot
# invalidate or alter this already-generated numerical case. The source fixture
# is retained as provenance only: it is not executed in this child process.
bound = trial / 'bound_sources'
bound.mkdir()
source_hashes = {}
for name, expected in base_record['source_sha256'].items():
    if name == 'tools/test_offload_simulator.py':
        continue
    source = ROOT / name
    if sha(source) != expected:
        source = base / 'harness_snapshot' / name
    assert sha(source) == expected, name
    target = bound / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(source.read_bytes())
    assert sha(target) == expected
    source_hashes[name] = expected
phase_source = ROOT / 'tools/phase.py'
(bound / 'tools/phase.py').write_bytes(phase_source.read_bytes())
source_hashes['tools/phase.py'] = sha(phase_source)

sdk = {key: Path(value) for key, value in base_record['sdk'].items()}
env = dict(os.environ)
for name in ('LD_PRELOAD', 'CAMODEL_CONFIG_PATH', 'CAMODEL_LOG_PATH', 'STARS_LOG_PATH'):
    env.pop(name, None)
env.update(ASCEND_HOME_PATH=str(sdk['home']), ASCEND_CANN_PACKAGE_PATH=str(sdk['home']),
           ASCEND_TOOLKIT_HOME=str(sdk['home']), TORCH_DEVICE_BACKEND_AUTOLOAD='0',
           OSCAR_TERMINAL_LOG_MODE='full', PYTHONUNBUFFERED='1',
           LD_PRELOAD=str(sdk['runtime']), CAMODEL_CONFIG_PATH=str(config),
           ASCEND_RT_VISIBLE_DEVICES='0', ASCEND_VISIBLE_DEVICES='0',
           OSCAR_OFFLOAD_SIMULATOR_MODE='ca', TMPDIR=str(trial / 'tmp'))
(trial / 'tmp').mkdir()
env['PYTHONPATH'] = os.pathsep.join([str(ROOT), env.get('PYTHONPATH', '')])
env['LD_LIBRARY_PATH'] = os.pathsep.join([str(sdk['simulator']), str(sdk['arch'] / 'lib64'),
    str(sdk['home'] / 'lib64'), str(sdk['home'] / 'compiler/lib64'), str(sdk['home'] / 'devlib'),
    env.get('LD_LIBRARY_PATH', '')])

report = {'status': 'running', 'scope': 'unchanged full C16 numerical/offload fixture on local simulator; no NPU or service performance claim',
          'qualification_gate': str(gate / 'report.json'), 'source_sha256': source_hashes,
          'bound_source_root': str(bound), 'fixture_source': str(original),
          'fixture_change': {'geometry.cores': {'before': 2, 'after': 20}},
          'all_binary_fixture_files_identical': True, 'binary_fixture_sha256': binary_hashes,
          'manifest_sha256': sha(fixture / 'manifest.json'),
          'config_sha256': {name: sha(config / name) for name in ('config.json', 'config_stars.json')},
          'library': gate_record['library'], 'deadline_seconds': 3600,
          'real_npu': 'not_run', 'production_sources_changed': False,
          'simulation_mode': 'ca', 'kernel_cores': 20, 'parsim_thd_limit': 24}
atomic_json(trial / 'report.json', report)
command = [sys.executable, str(bound / 'csrc/experiments/offload_910b4/replay.py'),
           '--family', 'c16', '--fixture', str(fixture), '--library', str(library),
           '--output', str(trial / 'case')]
phase = run_phase('simulate_c16_grid20_parsim24', command, cwd=trial,
                  log_dir=trial / 'logs', timeout=3600, env=env)
report['phase'] = asdict(phase)
report['bound_sources_still_identical'] = all(sha(bound / name) == expected for name, expected in source_hashes.items())
report['binary_fixtures_still_identical'] = all(sha(fixture / name) == expected for name, expected in binary_hashes.items())
report['library_still_identical'] = sha(library) == gate_record['library']['sha256']
# The only production Python imported by the replay must also stay bound.
report['payload_source_still_identical'] = sha(ROOT / 'oscar_ascend/integration/offload_payload.py') == source_hashes['oscar_ascend/integration/offload_payload.py']
case_path = trial / 'case/report.json'
case = json.loads(case_path.read_text()) if case_path.exists() else {}
report['case'] = case
passed = (phase.returncode == 0 and case.get('status') == 'passed'
          and case.get('library_sha256') == gate_record['library']['sha256']
          and all(report[name] for name in ('bound_sources_still_identical',
              'binary_fixtures_still_identical', 'library_still_identical', 'payload_source_still_identical')))
report['status'] = 'passed' if passed else 'failed'
atomic_json(trial / 'report.json', report)
print(json.dumps({'status': report['status'], 'seconds': phase.elapsed_seconds,
                  'report': str(trial / 'report.json')}), flush=True)
raise SystemExit(0 if passed else 1)
