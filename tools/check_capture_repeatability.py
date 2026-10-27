"""Run two isolated native captures and compare retained CPU tensors.

Standalone orchestration for an existing OSCAR checkout. Explicitly loads the
model twice using that checkout's unchanged tools.calibrate_model_rotations.
Never invokes PT preparation/fitting or changes an existing cache. Only process
groups created here may be terminated. Use idle configured NPUs.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from typing import Any

DEFAULT_PT = ('artifacts/rotations/'
              'a7b5defbf8558637d2de5bb4a03c7c28d4ff73d1556cd4378f2fbfebebe5bfeb/'
              'qqt_sst_626c88fcd0ea10c9564c/calibrated.pt')
IDENTITY = ('model_fingerprint', 'prompt_sha256', 'token_count', 'tp_size',
            'global_q_heads', 'global_kv_heads', 'head_dim', 'layer_ids',
            'prompt_lengths', 'calibration_profile')


class Terminal:
    def __init__(self):
        self.lines, self.size = 0, 0
        self.messages = []

    def __call__(self, message):
        text = str(message).replace('\n', ' ')[:1500]
        if self.lines < 48 and self.size + len(text.encode()) + 1 <= 16000:
            print(text, flush=True)
            self.lines += 1
            self.size += len(text.encode()) + 1
            self.messages.append(text)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temporary.replace(path)


def load_cpu_artifact(path, logfile):
    """Keep native import warnings out of the bounded terminal summary."""
    sys.stdout.flush(); sys.stderr.flush()
    saved = (os.dup(1), os.dup(2))
    with logfile.open('a') as stream:
        try:
            os.dup2(stream.fileno(), 1); os.dup2(stream.fileno(), 2)
            import torch
            torch.set_num_threads(1)
            return torch.load(path, map_location='cpu', weights_only=True)
        finally:
            sys.stdout.flush(); sys.stderr.flush()
            os.dup2(saved[0], 1); os.dup2(saved[1], 2)
            os.close(saved[0]); os.close(saved[1])


def group_exists(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


def cleanup_owned(proc, grace):
    """Reap only this new session's group, including failed capture workers."""
    if group_exists(proc.pid):
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + grace
        while group_exists(proc.pid) and time.monotonic() < deadline:
            proc.poll()
            time.sleep(0.05)
        if group_exists(proc.pid):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    proc.wait(timeout=max(1, grace))
    deadline = time.monotonic() + max(1, grace)
    while group_exists(proc.pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    if group_exists(proc.pid):
        raise RuntimeError('owned capture process group still exists; refusing the next run')


def run_capture(command, repo, env, logfile, timeout, grace, emit) -> dict[str, Any]:
    start = time.monotonic()
    timed_out = False
    with logfile.open('w') as stream:
        proc = subprocess.Popen(command, cwd=repo, env=env, stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            heartbeats = 0
            while True:
                remaining = timeout - (time.monotonic() - start)
                if remaining <= 0:
                    timed_out = True
                    break
                try:
                    proc.wait(timeout=min(300, remaining))
                    break
                except subprocess.TimeoutExpired:
                    if heartbeats < 5:
                        emit(f'capture still running elapsed={time.monotonic()-start:.0f}s log={logfile}')
                        heartbeats += 1
        finally:
            cleanup_owned(proc, grace)
    return {'returncode': proc.returncode, 'timed_out': timed_out,
            'seconds': time.monotonic() - start, 'log': str(logfile),
            'command': command, 'cleanup_complete': True}


def validate_manifest(manifest, reference=None):
    if manifest.get('status') != 'native_post_rope_capture_complete':
        raise ValueError('capture did not finish')
    if reference is not None:
        for key in IDENTITY:
            if manifest.get(key) != reference.get(key):
                raise ValueError(f'capture identity changed: {key}')
    paths = manifest.get('rank_paths', [])
    if len(paths) != manifest['tp_size'] or len(set(paths)) != len(paths):
        raise ValueError('incomplete or repeated rank paths')
    for path in paths:
        if sha(path) != manifest.get('rank_sha256', {}).get(path):
            raise ValueError(f'capture file changed: {path}')


def tensor_error(left, right):
    import torch
    if left.shape != right.shape or left.dtype != right.dtype:
        raise ValueError('capture tensor shape/dtype changed')
    x, y = left.reshape(-1), right.reshape(-1)
    count, maximum, squares = 0, 0.0, 0.0
    for start in range(0, x.numel(), 262144):
        a = x[start:start+262144].double()
        b = y[start:start+262144].double()
        if not bool(torch.isfinite(a).all() & torch.isfinite(b).all()):
            raise ValueError('nonfinite capture tensor')
        error = a - b
        count += int((a != b).sum())
        maximum = max(maximum, float(error.abs().max()) if error.numel() else 0.0)
        squares += float((error * error).sum())
    return {'different': count, 'elements': x.numel(), 'max_abs': maximum,
            'squared_error': squares, 'rmse': math.sqrt(squares / max(1, x.numel()))}


def compare_captures(left, right):
    """Exact and elementwise differences, one pair of CPU rank payloads at a time."""
    import torch
    validate_manifest(left)
    validate_manifest(right, left)
    result: dict[str, Any] = {'exact': True, 'components': {}, 'layers': {}, 'first_difference': None}
    left_paths = {Path(p).name: p for p in left['rank_paths']}
    right_paths = {Path(p).name: p for p in right['rank_paths']}
    if set(left_paths) != set(right_paths):
        raise ValueError('rank filenames differ')
    seen = set()
    for filename in sorted(left_paths):
        a = torch.load(left_paths[filename], map_location='cpu', weights_only=True)
        b = torch.load(right_paths[filename], map_location='cpu', weights_only=True)
        rank = a['rank']
        if rank != b['rank'] or rank in seen or rank not in range(left['tp_size']):
            raise ValueError('rank identity changed')
        seen.add(rank)
        for payload in (a, b):
            for key in ('model_fingerprint', 'prompt_sha256', 'tp_size', 'global_q_heads', 'global_kv_heads'):
                if payload[key] != left[key]:
                    raise ValueError(f'rank identity differs: {key}')
            if set(payload['layers']) != set(left['layer_ids']):
                raise ValueError('rank layer coverage changed')
        for layer in sorted(a['layers']):
            for data in (a['layers'][layer], b['layers'][layer]):
                if data['count'] != left['token_count'] or data['token_budget'] != left['token_count']:
                    raise ValueError('rank sample count changed')
            for key in ('q_gram', 'k', 'v'):
                error = tensor_error(a['layers'][layer][key], b['layers'][layer][key])
                result['layers'][f'L{layer}/r{rank}/{key}'] = error
                total = result['components'].setdefault(key, {'different': 0, 'elements': 0,
                                                              'max_abs': 0.0, 'squared_error': 0.0})
                for field in ('different', 'elements', 'squared_error'):
                    total[field] += error[field]
                total['max_abs'] = max(total['max_abs'], error['max_abs'])
                if error['different']:
                    result['exact'] = False
                    location = (layer, rank, key)
                    first = result['first_difference']
                    if first is None or location < tuple(first):
                        result['first_difference'] = location
        del a, b
    for total in result['components'].values():
        total['rmse'] = math.sqrt(total['squared_error'] / max(1, total['elements']))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    parser.add_argument('--config', type=Path, help='historical effective-target.json; default configs/target.json')
    parser.add_argument('--artifact', type=Path, default=Path(DEFAULT_PT))
    parser.add_argument('--output', type=Path, help='new diagnostic directory (must not already exist)')
    parser.add_argument('--timeout', type=float, help='per-capture seconds; default config phase timeout')
    args = parser.parse_args(argv)
    emit = Terminal()
    emit(f'Capture interpreter: {sys.executable}')
    repo = args.repo.resolve()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    output = (args.output or repo / 'logs' / ('capture-repeatability-' + stamp)).resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        emit(f'CAPTURE_REPEATABILITY FAIL creating fresh output: {error}')
        return 2
    report: dict[str, Any] = {'status': 'running', 'scope': 'native capture repeatability, not quality/performance acceptance',
              'runs': {}, 'comparisons': {}, 'production_artifacts_unchanged': False}
    originals = {}
    rc = 0
    try:
        config_path = args.config or repo / 'configs/target.json'
        if not config_path.is_absolute():
            config_path = repo / config_path
        config = json.loads(config_path.read_text())
        artifact_path = args.artifact if args.artifact.is_absolute() else repo / args.artifact
        # Keep the original environment for native children. Only this CPU-only
        # orchestration process disables Torch backend autoload.
        native_env = dict(os.environ)
        os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD'] = '0'
        artifact = load_cpu_artifact(artifact_path, output / 'runner.log')
        old = artifact['capture_manifest']
        validate_manifest(old)
        originals = {str(artifact_path.parent / name): sha(artifact_path.parent / name)
                     for name in (artifact_path.name, 'k_rotation_qqt_r_h_pbr.pt',
                                  'v_rotation_sst_r_h_pbr.pt', '.oscar.complete.json')}
        sys.path.insert(0, str(repo))
        from tools.model_config import apply_model_options
        from oscar_ascend.rotations import checkpoint_identity, calibration_cache_identity
        config = apply_model_options(config, require_model=True)
        config.setdefault('rotation_variant', artifact.get('rotation_variant', 'shared_v1'))
        _, _, fingerprint = checkpoint_identity(config['model'])
        if fingerprint != artifact['model_fingerprint']:
            raise ValueError('current model identity differs from retained capture')
        if calibration_cache_identity(config, fingerprint) != artifact['calibration_profile']:
            raise ValueError('selected calibration profile differs from retained PT; use its historical effective config')
        if old['calibration_profile'] != artifact['calibration_profile']:
            raise ValueError('retained capture was refitted from a different recipe; this runner requires matching profiles')
        if config['tensor_parallel_size'] != old['tp_size']:
            raise ValueError('TP count differs from retained capture')
        timeout = args.timeout if args.timeout is not None else config.get('phase_timeout_seconds', 1800)
        grace = config.get('shutdown_timeout_seconds', 30)
        if not math.isfinite(timeout) or not math.isfinite(grace) or timeout <= 0 or grace <= 0:
            raise ValueError('capture timeout/grace must be positive')
        resolved_config = output / 'capture-config.json'
        write_json(resolved_config, config)
        native_env.update(OSCAR_ENABLED='0', VLLM_WORKER_MULTIPROC_METHOD='spawn',
                          OSCAR_TARGET_CONFIG=str(resolved_config), PYTHONUNBUFFERED='1')
        report.update(repo=str(repo), source_config=str(config_path), artifact=str(artifact_path),
                      source_profile=artifact['calibration_profile'], devices=config['devices'],
                      old_capture=old, config=config)
        report['source_sha256'] = {name: sha(repo / name) for name in
                                  ('tools/calibrate_model_rotations.py',
                                   'oscar_ascend/integration/rotation_capture.py',
                                   'oscar_ascend/rotation_calibration.py') if (repo / name).is_file()}
        report['inherited_capture_environment'] = {name: native_env.get(name) for name in
                                                  ('HCCL_DETERMINISTIC', 'HCCL_ALGO', 'ASCEND_LAUNCH_BLOCKING',
                                                   'ASCEND_HOME_PATH', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                                                   'PYTHONHASHSEED', 'LD_PRELOAD', 'VLLM_PLUGINS',
                                                   'TORCH_DEVICE_BACKEND_AUTOLOAD')}
        report['git_head'] = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'],
                                            text=True, capture_output=True, timeout=30).stdout.strip()
        emit(f'CAPTURE_REPEATABILITY devices={config["devices"]} TP={old["tp_size"]} tokens={old["token_count"]}')
        emit(f'output={output} (two model loads; existing services are not stopped)')
        captures = {}
        for label in ('A', 'B'):
            directory = output / label
            command = [sys.executable, '-m', 'tools.calibrate_model_rotations',
                       '--config', str(resolved_config), '--output-dir', str(directory)]
            logfile = output / f'capture-{label}.log'
            emit(f'{label}: starting fresh native engine; log={logfile}')
            run = run_capture(command, repo, native_env, logfile, timeout, grace, emit)
            report['runs'][label] = run
            write_json(output / 'report.json', report)
            if run['timed_out'] or run['returncode']:
                rc = 124 if run['timed_out'] else run['returncode']
                raise RuntimeError(f'capture {label} failed rc={run["returncode"]} timeout={run["timed_out"]}; see {logfile}')
            capture = json.loads((directory / 'capture-manifest.json').read_text())
            validate_manifest(capture, old)
            captures[label] = capture
            emit(f'{label}: capture complete; owned engine exited')
        for name, left, right in (('A_vs_B', captures['A'], captures['B']),
                                  ('old_vs_A', old, captures['A']), ('old_vs_B', old, captures['B'])):
            comparison = compare_captures(left, right)
            report['comparisons'][name] = comparison
            emit(f'{name}: exact={comparison["exact"]} first_difference={comparison["first_difference"]}')
            for key, stats in comparison['components'].items():
                emit(f'  {key}: different={stats["different"]}/{stats["elements"]} max_abs={stats["max_abs"]:.9g} rmse={stats["rmse"]:.9g}')
        report['status'] = 'completed'
    except BaseException as error:
        rc = rc or (130 if isinstance(error, KeyboardInterrupt) else 1)
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        (output / 'runner-error.log').write_text(traceback.format_exc())
        emit(f'CAPTURE_REPEATABILITY FAIL: {report["error"]}')
        # Print only the last few useful error lines, not the engine log flood.
        from collections import deque
        for logfile in sorted(output.glob('capture-*.log'))[-1:]:
            with logfile.open(errors='replace') as stream:
                lines = deque((line.strip() for line in stream if any(s in line for s in
                               ('Error', 'Exception', 'Traceback', 'failed', 'ERROR'))), maxlen=6)
            for line in lines:
                emit(line)
    finally:
        if originals:
            try:
                unchanged = all(Path(p).is_file() and sha(p) == digest for p, digest in originals.items())
            except OSError as error:
                unchanged = False
                report['artifact_verification_error'] = str(error)
            report['production_artifacts_unchanged'] = unchanged
            if not unchanged:
                rc = rc or 1
                report['status'] = 'failed'
        report['returncode'] = rc
        write_json(output / 'report.json', report)
        emit(f'production_artifacts_unchanged={report["production_artifacts_unchanged"]}')
        emit(f'status={report["status"]} rc={rc} report={output / "report.json"}')
        (output / 'summary.txt').write_text('\n'.join(emit.messages) + '\n')
    return rc


if __name__ == '__main__':
    sys.exit(main())
