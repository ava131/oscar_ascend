# 档案 trace: offline accuracy-evidence collector; not a production route; see docs/optimization_ledger.md.
"""Standalone CPU-only PT parity collector; usable with old checkouts.

Run from the repository being diagnosed. No project imports, model forward,
calibration, artifact writes, or benchmark execution. Terminal output is capped
at 48 lines / 16 KiB; full evidence and diagnostics are written under --output.
"""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import traceback

DEFAULT_PT = ('artifacts/rotations/'
              'a7b5defbf8558637d2de5bb4a03c7c28d4ff73d1556cd4378f2fbfebebe5bfeb/'
              'qqt_sst_626c88fcd0ea10c9564c/calibrated.pt')
PAIR = {'Rk': 'k_rotation_qqt_r_h_pbr.pt', 'Rv': 'v_rotation_sst_r_h_pbr.pt'}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def tree_identity(root):
    """Installed Python/native extension contents; no package execution."""
    files = {}
    for path in sorted(root.rglob('*')):
        relative = path.relative_to(root)
        if any(part in {'.git', '__pycache__', '.pytest_cache'} for part in relative.parts):
            continue
        if path.is_file() and (path.suffix == '.py' or '.so' in path.name):
            files[str(relative)] = sha(path)
    digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return {'path': str(root), 'files': files, 'file_count': len(files), 'sha256': digest,
            'status': 'hashed' if files else 'empty'}


def native_code_identity():
    result = {}
    # Top-level find_spec locates editable installs without importing vLLM or
    # initializing torch_npu. System CANN/driver libraries are outside scope.
    for name in ('vllm', 'vllm_ascend', 'torch_npu'):
        spec = importlib.util.find_spec(name)
        locations = list(spec.submodule_search_locations or []) if spec else []
        if len(locations) != 1:
            result[name] = {'status': 'unavailable', 'locations': locations}
        else:
            result[name] = tree_identity(Path(locations[0]))
    return result


def git(root, *args):
    result = subprocess.run(['git', '-C', str(root), *args], capture_output=True,
                            text=True, timeout=30)
    return {'rc': result.returncode, 'text': result.stdout.strip(),
            'error': result.stderr.strip()}


def tensor_record(t):
    import torch
    t = t.detach().cpu().contiguous()
    finite = bool(torch.isfinite(t).all())
    return {'shape': list(t.shape), 'dtype': str(t.dtype), 'finite': finite,
            'sha256': hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()}


def matrix_digest(layers, key=None, bf16=False):
    import torch
    h = hashlib.sha256()
    for name in sorted(layers):
        for field in sorted(layers[name]):
            t = layers[name][field]
            if not torch.is_tensor(t) or (key is not None and field != key):
                continue
            if bf16:
                t = t.to(torch.bfloat16)
            h.update(f'{name}\0{field}\0'.encode())
            h.update(t.float().cpu().contiguous().numpy().astype('<f4', copy=False).tobytes())
    return h.hexdigest()


def _first_layer_stats(data):
    """Quantify magnitude for the first FULL layer; hashes alone say only 'differs'.

    Absolute per-machine statistics (mean/std/min/max, first-token exact values,
    head/tail 1000-token means, q_gram diagonal) are comparable across machines
    without transferring raw tensors. These are descriptive summaries, not
    elementwise error bounds: matching moments can hide large pointwise
    differences, and relative errors of near-zero means can be misleading.
    """
    import torch
    k, v = data['k'].float(), data['v'].float()
    n = k.shape[0]
    stats = {'k': {'mean': float(k.mean()), 'std': float(k.std()),
                   'min': float(k.min()), 'max': float(k.max())},
             'v': {'mean': float(v.mean()), 'std': float(v.std())},
             'k_head1000_mean': float(k[:min(1000, n)].mean()),
             'k_tail1000_mean': float(k[max(0, n - 1000):].mean()),
             'first': {'k000': float(data['k'][0, 0, 0]), 'k001': float(data['k'][0, 0, 1]),
                       'v000': float(data['v'][0, 0, 0]), 'v001': float(data['v'][0, 0, 1])}}
    gram = data['q_gram'].float()
    stats['qgram'] = {'diag_mean': float(gram.diagonal(dim1=-2, dim2=-1).mean()),
                      'abs_mean': float(gram.abs().mean())}
    return stats


def inspect_samples(artifact, stats=False):
    """Read one retained rank at a time; replay only the CPU FP64 K mean.

    Digests cover tensor values/shape/dtype, never host paths or PT zip metadata.
    This does not rerun the model or eigensolver, and cannot repair a cache.
    """
    import torch
    capture = artifact.get('capture_manifest') or {}
    paths = capture.get('rank_paths', [])
    expected = capture.get('rank_sha256', {})
    result = {'ranks': [], 'errors': [], 'mean_fp32_different': 0,
              'mean_bf16_different': 0, 'mean_max_abs': 0.0}
    if not paths:
        raise ValueError('--samples requires retained capture paths')
    by_layer = {int(name.split('.')[2]): entry for name, entry in artifact['layers'].items()}
    first_layer = min(by_layer)
    if stats:
        result['numeric_stats'] = {'first_layer': first_layer, 'ranks': {}}
    observed = set()
    prior_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for path in paths:
            p = Path(path)
            if not p.is_file():
                result['errors'].append(f'missing retained file: {p}')
                continue
            actual = sha(p)
            if expected.get(path) != actual:
                result['errors'].append(f'retained file hash differs: {p}')
                continue  # Do not treat unauthenticated contents as capture evidence.
            payload = torch.load(p, map_location='cpu', weights_only=True)
            rank = payload['rank']
            if rank in observed or rank not in range(capture['tp_size']):
                raise ValueError('duplicate/out-of-range retained rank')
            observed.add(rank)
            for key in ('model_fingerprint', 'prompt_sha256', 'tp_size',
                        'global_q_heads', 'global_kv_heads'):
                if payload.get(key) != capture.get(key):
                    raise ValueError(f'retained rank {rank} identity differs: {key}')
            rank_layers = {int(k): v for k, v in payload['layers'].items()}
            if set(rank_layers) != set(by_layer):
                raise ValueError(f'retained rank {rank} layer coverage differs')
            entries = {}
            for layer, data in sorted(rank_layers.items()):
                if data['count'] != data['token_budget'] or data['count'] != capture['token_count']:
                    raise ValueError('retained row count differs from captured budget')
                entry = {key: tensor_record(data[key]) for key in ('q_gram', 'k', 'v')}
                if not all(x['finite'] for x in entry.values()):
                    raise ValueError('nonfinite retained samples')
                # Recipe3 stores the FP32 cast of the FP64 arithmetic K mean.
                # Replaying this cheap step distinguishes different capture data
                # from a difference introduced only by eigensolver fitting.
                if 'k_mean' in by_layer[layer]:
                    hk = data['local_kv_heads']
                    replay = data['k'].double().mean(0).float()
                    stored = by_layer[layer]['k_mean'][rank * hk:(rank + 1) * hk]
                    if replay.shape != stored.shape:
                        raise ValueError('retained K mean head geometry differs')
                    fp32 = int((replay != stored).sum())
                    bf16 = int((replay.bfloat16() != stored.bfloat16()).sum())
                    maximum = float((replay - stored).abs().max())
                    entry['mean_replay'] = {'fp32_different': fp32, 'bf16_different': bf16,
                                             'max_abs': maximum}
                    result['mean_fp32_different'] += fp32
                    result['mean_bf16_different'] += bf16
                    result['mean_max_abs'] = max(result['mean_max_abs'], maximum)
                if stats and layer == first_layer:
                    result['numeric_stats']['ranks'][f'r{rank}'] = _first_layer_stats(data)
                entries[str(layer)] = entry
            result['ranks'].append({'rank': rank, 'layers': entries, 'file_sha256': actual})
            del payload, rank_layers
            data = None
    finally:
        torch.set_num_threads(prior_threads)
    if observed != set(range(capture['tp_size'])):
        result['errors'].append('incomplete authenticated rank coverage')
    result['tensor_sha256'] = {}
    for key in ('q_gram', 'k', 'v'):
        h = hashlib.sha256()
        for row in sorted(result['ranks'], key=lambda r: r['rank']):
            for layer, entry in sorted(row['layers'].items(), key=lambda x: int(x[0])):
                h.update(json.dumps([row['rank'], int(layer), key, entry[key]],
                                    sort_keys=True, separators=(',', ':')).encode())
        result['tensor_sha256'][key] = h.hexdigest() if not result['errors'] else None
    result['authenticated'] = not result['errors']
    return result


def collect(args):
    import torch
    root = args.repo.resolve()
    path = args.artifact if args.artifact.is_absolute() else root / args.artifact
    a = torch.load(path, map_location='cpu', weights_only=True)
    layers = a['layers']
    if not layers:
        raise ValueError('empty artifact layers')
    keys = ('Rk', 'Rv', 'k_mean') if a.get('format_version') == 2 else ('Rk', 'Rv')
    details = {}
    for name, entry in sorted(layers.items()):
        details[name] = {}
        for key in keys:
            t = entry[key]
            record = tensor_record(t)
            if not record['finite']:
                raise ValueError(f'nonfinite constant: {name}/{key}')
            record['bf16'] = tensor_record(t.bfloat16())
            if t.ndim >= 2 and a.get('format_version') == 2:
                record['heads'] = [tensor_record(head) for head in t]
            details[name][key] = record
    packages = {}
    for name in ('torch', 'torch-npu', 'vllm', 'vllm-ascend', 'numpy', 'transformers', 'tokenizers'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    report = {'schema': 1, 'scope': 'current on-disk PT; historical loaded bytes not established',
              'repo': str(root), 'artifact': str(path),
              'git_head': git(root, 'rev-parse', 'HEAD'),
              'tracked_changes': git(root, 'status', '--porcelain', '--untracked-files=no'),
              'environment': {'host': platform.node(), 'python': sys.version,
                              'machine': platform.machine(), 'packages': packages,
                              'torch_threads': torch.get_num_threads(),
                              'torch_build': torch.__config__.show(),
                              'variables': {k: os.environ.get(k) for k in
                                            ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                                             'ASCEND_HOME_PATH', 'LD_PRELOAD')}},
              'matrix_sha256': matrix_digest(layers),
              'components': {key: {'fp32': matrix_digest(layers, key),
                                   'bf16': matrix_digest(layers, key, True)} for key in keys},
              'layers': details, 'format_version': a.get('format_version'),
              'calibration': a.get('calibration'), 'calibration_profile': a.get('calibration_profile'),
              'refit_provenance': a.get('refit_provenance'),
              'import_provenance': a.get('import_provenance'),
              'capture_manifest': a.get('capture_manifest'),
              'pair_checks': {}, 'files': {path.name: sha(path)}}
    if args.native_code:
        report['native_code'] = native_code_identity()
    for key, filename in PAIR.items():
        pair_path = path.parent / filename
        if not pair_path.is_file():
            raise FileNotFoundError(f'required pair file: {pair_path}')
        state = torch.load(pair_path, map_location='cpu', weights_only=True)
        report['files'][filename] = sha(pair_path)
        normalized = {int(n): entry for n, entry in state['layers'].items()}
        checks = {}
        eigenvalues = {}
        for name, entry in layers.items():
            source = normalized[int(name.split('.')[2])]
            checks[name] = torch.equal(entry[key], source['rotation'])
            if key == 'Rk' and 'k_mean' in entry:
                checks[name] &= torch.equal(entry['k_mean'], source['k_mean'])
            if 'eigenvalues' in source:
                eigenvalues[name] = tensor_record(source['eigenvalues'])
        report['pair_checks'][key] = {'matches': all(checks.values()),
                                      'layers': checks, 'eigenvalues': eigenvalues,
                                      'calibration': state.get('calibration')}
    manifest = path.parent / '.oscar.complete.json'
    report['publication_manifest_present'] = manifest.is_file()
    report['publication_manifest_matches'] = False
    if manifest.is_file():
        report['publication_manifest'] = json.loads(manifest.read_text())
        expected = report['publication_manifest'].get('files', {})
        report['publication_manifest_matches'] = expected == report['files']
    report['pending_publication'] = (path.parent / '.oscar.pending.json').exists()
    capture = a.get('capture_manifest') or {}
    report['retained_samples'] = [{'path': p, 'exists': Path(p).is_file(),
                                   'recorded_file_sha256': capture.get('rank_sha256', {}).get(p)}
                                  for p in capture.get('rank_paths', [])]
    # Record existence only: retained samples can be huge. No hidden refit/read.
    report['retained_samples_rehashed'] = False
    if args.samples or args.stats:
        report['sample_checks'] = inspect_samples(a, stats=args.stats)
        report['retained_samples_rehashed'] = True
        if args.stats:
            report['numeric_stats'] = report['sample_checks']['numeric_stats']
    config_path = (args.run_dir / 'effective-target.json' if args.run_dir
                   else root / 'configs/target.json')
    report['config_source'] = str(config_path)
    report['config_is_run_evidence'] = args.run_dir is not None
    report['startup_lines'] = []
    if args.run_dir:
        patterns = ('rotation_prepare', 'rotation_matrix_', 'snapshot_budget',
                    'GPU KV cache size', 'Maximum concurrency', 'Available KV cache')
        for relative in ('prepare-rotations.log', 'server.log', 'serve.log', 'serve/server.log'):
            log = args.run_dir / relative
            if log.is_file():
                with log.open(errors='replace') as stream:
                    for line in stream:
                        if any(pattern in line for pattern in patterns):
                            report['startup_lines'].append({'file': str(log), 'text': line.strip()[:2000]})
                            if len(report['startup_lines']) >= 32:
                                break
            if len(report['startup_lines']) >= 32:
                break
    if config_path.is_file():
        config = json.loads(config_path.read_text())
        report['config'] = config
        model = Path(config.get('model', '/nonexistent-model'))
        report['model_descriptors'] = {name: sha(model / name) for name in
                                      ('config.json', 'tokenizer_config.json', 'tokenizer.json',
                                       'generation_config.json', 'model.safetensors.index.json')
                                      if (model / name).is_file()}
        if args.stats:
            # The model fingerprint matches on path/size/mtime/inode, never on
            # weight content; shard bytes are the missing identity check.
            report['weight_shards'] = weight_shard_hashes(model, args.shards)
            report['weight_hash_scope'] = 'all_indexed_shards' if args.shards == 'all' else 'selected_shards'
    elif args.stats and args.shards == 'all':
        raise FileNotFoundError(f'all-shard hashing requires model configuration: {config_path}')
    report['checks_passed'] = (all(x['matches'] for x in report['pair_checks'].values())
                               and report['publication_manifest_matches']
                               and not report['pending_publication'])
    if args.samples or args.stats:
        report['checks_passed'] &= report['sample_checks']['authenticated']
    return report


def weight_shard_hashes(model, count):
    """Content hashes of N (or all) indexed shards; missing files are errors."""
    names = []
    index = model / 'model.safetensors.index.json'
    if index.is_file():
        weight_map = json.loads(index.read_text()).get('weight_map') or {}
        names = sorted(set(weight_map.values()))
    elif model.is_dir():
        names = sorted(p.name for p in model.glob('*.safetensors'))
    if any(Path(name).is_absolute() or '..' in Path(name).parts for name in names):
        raise ValueError('weight index must name relative model files')
    all_shards = count == 'all'
    count = len(names) if all_shards else int(count)
    if count < 0:
        raise ValueError('shards must be nonnegative or all')
    if not names and (count or all_shards):
        raise ValueError('no model weight shards found')
    return {name: sha(model / name) for name in names[:count]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    parser.add_argument('--artifact', type=Path, default=Path(DEFAULT_PT))
    parser.add_argument('--run-dir', type=Path, help='exact historical run directory; no latest-run guessing')
    parser.add_argument('--samples', action='store_true',
                        help='read/authenticate retained rank files sequentially and replay CPU key means')
    parser.add_argument('--stats', action='store_true',
                        help='add first-FULL-layer numeric summaries and weight-shard content hashes '
                             '(implies the --samples retained-file authentication)')
    parser.add_argument('--shards', default='2',
                        help='leading weight shards to hash with --stats, or all (default 2)')
    parser.add_argument('--native-code', action='store_true',
                        help='hash installed vllm/vllm_ascend/torch_npu Python and shared libraries')
    parser.add_argument('--output', type=Path, default=Path('logs/accuracy-evidence'))
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    diagnostic = args.output / 'diagnostic.log'
    evidence = args.output / 'evidence.json'
    os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD'] = '0'
    # Capture native import warnings as well as Python tracebacks, but restore
    # the terminal descriptors before printing the bounded summary.
    sys.stdout.flush(); sys.stderr.flush()
    saved = (os.dup(1), os.dup(2))
    report = None
    error = None
    with diagnostic.open('w') as stream:
        try:
            os.dup2(stream.fileno(), 1); os.dup2(stream.fileno(), 2)
            report = collect(args)
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
            traceback.print_exc()
        finally:
            sys.stdout.flush(); sys.stderr.flush()
            os.dup2(saved[0], 1); os.dup2(saved[1], 2)
            os.close(saved[0]); os.close(saved[1])
    if error:
        evidence.write_text(json.dumps({'error': error}, indent=2) + '\n')
        lines = ['ACCURACY_EVIDENCE FAIL', error[:1500]]
        rc = 1
    else:
        assert report is not None
        evidence.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
        m = report.get('calibration') or {}
        c = report.get('capture_manifest') or {}
        lines = [f"ACCURACY_EVIDENCE {'PASS' if report['checks_passed'] else 'FAIL'} (artifact checks only)",
                 'scope=current on-disk PT; not a model-quality test',
                 f"host={report['environment']['host']} commit={report['git_head']['text'][:80]}",
                  f"tracked_dirty={bool(report['tracked_changes']['text'])}",
                  f"matrix_sha256={report['matrix_sha256']}"]
        dirty = report['tracked_changes']['text'].splitlines()
        if dirty:
            lines.append('tracked_changes=' + json.dumps(dirty[:12]) +
                         (f' (+{len(dirty)-12} more in JSON)' if len(dirty) > 12 else ''))
        for key, digests in report['components'].items():
            lines.append(f"{key} fp32={digests['fp32']}")
            lines.append(f"{key} bf16={digests['bf16']}")
        lines += [f"pair_equal={all(x['matches'] for x in report['pair_checks'].values())} manifest_ok={report['publication_manifest_matches']} layers={len(report['layers'])}",
                  f"tokens={m.get('tokens')} tp={m.get('tp_size')} prompt_sha256={m.get('prompt_sha256')}",
                  f"capture_tokens={c.get('token_count')} capture_prompt_sha256={c.get('prompt_sha256')}",
                  f"refit={bool(report.get('refit_provenance'))} imported={bool(report.get('import_provenance'))}",
                  f"retained_files_present={sum(x['exists'] for x in report['retained_samples'])}/{len(report['retained_samples'])} rehashed={report['retained_samples_rehashed']}",
                  'packages=' + json.dumps(report['environment']['packages'], sort_keys=True),
                  f"threads_now={report['environment']['torch_threads']} (historical fit threads unknown)",
                  f"config_is_historical_run={report['config_is_run_evidence']}"]
        if 'config' in report:
            lines.append('config=' + json.dumps({k: report['config'].get(k) for k in
                         ('sink_tokens', 'recent_tokens', 'dtype', 'rotation_variant',
                          'experimental_official_math', 'enable_prefix_caching', 'max_num_batched_tokens')}))
        if 'sample_checks' in report:
            s = report['sample_checks']
            lines.append(f"samples_authenticated={s['authenticated']}")
            for key, digest in s['tensor_sha256'].items():
                lines.append(f'sample_{key}={digest}')
            lines.append(f"mean_replay fp32_different={s['mean_fp32_different']} bf16_different={s['mean_bf16_different']} max_abs={s['mean_max_abs']}")
            if s['errors']:
                lines.append('sample_errors=' + json.dumps(s['errors'][:4]))
        if 'numeric_stats' in report:
            n = report['numeric_stats']
            for rank in sorted(n['ranks']):
                s = n['ranks'][rank]
                lines.append(f"stats L{n['first_layer']} {rank} k mean={s['k']['mean']:.10g} std={s['k']['std']:.10g} "
                             f"min={s['k']['min']:.10g} max={s['k']['max']:.10g} head1k={s['k_head1000_mean']:.10g} tail1k={s['k_tail1000_mean']:.10g}")
                lines.append(f"stats L{n['first_layer']} {rank} v mean={s['v']['mean']:.10g} std={s['v']['std']:.10g} "
                             f"k000={s['first']['k000']:.10g} v000={s['first']['v000']:.10g} qdiag={s['qgram']['diag_mean']:.10g}")
        if report.get('weight_shards'):
            shards = report['weight_shards']
            combined = hashlib.sha256(json.dumps(shards, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            lines.append(f"weight_shards count={len(shards)} scope={report['weight_hash_scope']} combined_sha256={combined}")
            for name, digest in sorted(shards.items())[:2]:
                lines.append(f"weight_shard {name} sha256={digest}")
        for name, identity in report.get('native_code', {}).items():
            lines.append(f"native_code {name} status={identity['status']} files={identity.get('file_count')} sha256={identity.get('sha256')}")
        rc = 0 if report['checks_passed'] else 1
    lines += [f'full_evidence={evidence.resolve()}', f'diagnostics={diagnostic.resolve()}']
    summary = '\n'.join(line[:2000] for line in lines[:48])
    summary = summary.encode()[:16000].decode(errors='ignore') + '\n'
    (args.output / 'summary.txt').write_text(summary)
    print(summary, end='', flush=True)
    return rc


if __name__ == '__main__':
    sys.exit(main())
