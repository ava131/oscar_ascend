# 档案 trace: offline evidence comparison; not a production route; see docs/optimization_ledger.md.
"""Bounded digest/diff for collect_accuracy_evidence.py JSON reports.

The full evidence files are too large for log-limited channels. This tool
prints a compact fingerprint of one report, or a first-divergence diff of
two reports, capped at 48 lines / 16 KiB. Standalone; no project imports,
no NPU, no serving path. Read-only over already collected JSON.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

COMPONENTS = ('q_gram', 'k', 'v')


def short(value, size=6):
    return value[:size] if isinstance(value, str) else 'none'


def layer_id(name):
    try:
        return int(str(name).split('.')[2])
    except (IndexError, ValueError):
        return -1


def sorted_layers(mapping):
    return sorted(mapping, key=layer_id)


def build_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16] if isinstance(text, str) else None


def environment_fingerprint(report):
    env = report.get('environment', {})
    return {'machine': env.get('machine'),
            'python': (env.get('python') or '').split()[0] if env.get('python') else None,
            'packages': env.get('packages'),
            'torch_build_sha256': build_sha(env.get('torch_build') or ''),
            'variables': env.get('variables'),
            'model_descriptors': report.get('model_descriptors'),
            'host': env.get('host'), 'commit': report.get('git_head', {}).get('text')}


def sample_hashes(report):
    """{(rank, layer, component): sha256} from authenticated retained samples."""
    result = {}
    for row in report.get('sample_checks', {}).get('ranks', []):
        for layer, entry in row.get('layers', {}).items():
            for component in COMPONENTS:
                digest = entry.get(component, {}).get('sha256')
                if digest:
                    result[(row['rank'], int(layer), component)] = digest
    return result


def kmean_hashes(report):
    """{(layer, head): sha256} for stored k_mean constants."""
    result = {}
    for name, entry in report.get('layers', {}).items():
        heads = entry.get('k_mean', {}).get('heads') or []
        for head, record in enumerate(heads):
            if isinstance(record, dict) and record.get('sha256'):
                result[(layer_id(name), head)] = record['sha256']
    return result


def eigenvalue_hashes(report, key):
    result = {}
    for name, record in (report.get('pair_checks', {}).get(key, {})
                         .get('eigenvalues', {}) or {}).items():
        if isinstance(record, dict) and record.get('sha256'):
            result[layer_id(name)] = record['sha256']
    return result


def digest_lines(report):
    """Compact pasteable fingerprint of one evidence report."""
    env = environment_fingerprint(report)
    lines = [f"host={env['host']} commit={env['commit']}",
             f"machine={env['machine']} python={env['python']} torch_build_sha={env['torch_build_sha256']}",
             'packages=' + json.dumps(env['packages'], sort_keys=True),
             'variables=' + json.dumps(env['variables'], sort_keys=True),
             'descriptors=' + json.dumps({k: short(v, 8) for k, v in
                                          sorted((env['model_descriptors'] or {}).items())}, sort_keys=True)]
    samples = sample_hashes(report)
    ranks = sorted({rank for rank, _, _ in samples})
    layers = sorted({layer for _, layer, _ in samples})
    for rank in ranks:
        for component in COMPONENTS:
            entries = ' '.join(f"L{layer}={short(samples.get((rank, layer, component)))}"
                               for layer in layers)
            lines.append(f"r{rank} {component} {entries}")
    for key in ('Rk', 'Rv'):
        eigen = eigenvalue_hashes(report, key)
        if eigen:
            lines.append(f"eig_{key} " + ' '.join(
                f"L{layer}={short(digest)}" for layer, digest in sorted(eigen.items())))
    means = kmean_hashes(report)
    if means:
        mean_layers = sorted({layer for layer, _ in means})
        for layer in mean_layers:
            heads = ' '.join(f"h{head}={short(means.get((layer, head)))}"
                             for head in sorted({h for l, h in means if l == layer}))
            lines.append(f"kmean L{layer} {heads}")
    return lines


def diff_evidence(mine, theirs):
    """First-divergence comparison; identical structure returns empty lists."""
    result = {'environment_differences': {}, 'sample_divergences': [],
              'first_sample_divergence': None, 'kmean_divergences': [],
              'first_kmean_divergence': None, 'eigenvalue_divergent_layers': {},
              'identical': True}
    left, right = environment_fingerprint(mine), environment_fingerprint(theirs)
    for key in ('machine', 'python', 'packages', 'torch_build_sha256', 'variables',
                'model_descriptors'):
        if left[key] != right[key]:
            result['environment_differences'][key] = {'mine': left[key], 'theirs': right[key]}
            result['identical'] = False
    mine_samples, their_samples = sample_hashes(mine), sample_hashes(theirs)
    for key in sorted(set(mine_samples) & set(their_samples), key=lambda k: (k[1], k[0], k[2])):
        if mine_samples[key] != their_samples[key]:
            result['sample_divergences'].append(key)
            if result['first_sample_divergence'] is None:
                result['first_sample_divergence'] = key
    only = sorted(set(mine_samples) ^ set(their_samples))
    if only:
        result['sample_coverage_differences'] = only[:16]
        result['identical'] = False
    if result['sample_divergences']:
        result['identical'] = False
    mine_means, their_means = kmean_hashes(mine), kmean_hashes(theirs)
    for key in sorted(set(mine_means) & set(their_means)):
        if mine_means[key] != their_means[key]:
            result['kmean_divergences'].append(key)
            if result['first_kmean_divergence'] is None:
                result['first_kmean_divergence'] = key
    if result['kmean_divergences']:
        result['identical'] = False
    for key in ('Rk', 'Rv'):
        left_eigen, right_eigen = eigenvalue_hashes(mine, key), eigenvalue_hashes(theirs, key)
        layers = sorted(layer for layer in set(left_eigen) & set(right_eigen)
                        if left_eigen[layer] != right_eigen[layer])
        if layers:
            result['eigenvalue_divergent_layers'][key] = {'count': len(layers),
                                                           'layers': layers}
            result['identical'] = False
    result['stats_rows'] = stats_rows(mine, theirs)
    result['weight_differences'] = weight_differences(mine, theirs)
    result['native_code_differences'] = native_code_differences(mine, theirs)
    if (any(row[0] > 0 for row in result['stats_rows'])
            or any(result['weight_differences'][k] for k in ('differing', 'only_mine', 'only_theirs'))
            or result['native_code_differences']):
        result['identical'] = False
    return result


def stats_rows(mine, theirs):
    """Relative differences of first-FULL-layer numeric statistics, worst first."""
    left = (mine.get('numeric_stats') or {}).get('ranks') or {}
    right = (theirs.get('numeric_stats') or {}).get('ranks') or {}
    rows = []
    for rank in sorted(set(left) & set(right)):
        a, b = left[rank], right[rank]
        pairs = []
        for section, keys in (('k', ('mean', 'std', 'min', 'max')), ('v', ('mean', 'std')),
                              ('first', ('k000', 'k001', 'v000', 'v001')),
                              ('qgram', ('diag_mean', 'abs_mean'))):
            for key in keys:
                x = (a.get(section) or {}).get(key)
                y = (b.get(section) or {}).get(key)
                if x is not None and y is not None:
                    pairs.append((f'{section}.{key}', x, y))
        for key in ('k_head1000_mean', 'k_tail1000_mean'):
            if a.get(key) is not None and b.get(key) is not None:
                pairs.append((key, a[key], b[key]))
        for name, x, y in pairs:
            rel = abs(x - y) / max(abs(x), abs(y), 1e-30)
            rows.append((rel, rank, name, x, y))
    rows.sort(reverse=True)
    return rows[:16]


def weight_differences(mine, theirs):
    left = mine.get('weight_shards') or {}
    right = theirs.get('weight_shards') or {}
    common = sorted(set(left) & set(right))
    return {'compared': len(common),
            'differing': [name for name in common if left[name] != right[name]],
            'only_mine': sorted(set(left) - set(right)),
            'only_theirs': sorted(set(right) - set(left))}


def native_code_differences(mine, theirs):
    left, right = mine.get('native_code', {}), theirs.get('native_code', {})
    result = {}
    for name in sorted(set(left) | set(right)):
        a, b = left.get(name, {}), right.get(name, {})
        if a.get('status') != 'hashed' or b.get('status') != 'hashed':
            result[name] = {'status': 'not_comparable'}
            continue
        x, y = a['files'], b['files']
        changed = sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))
        if changed:
            result[name] = {'status': 'different', 'count': len(changed), 'files': changed}
    return result


def diff_lines(mine, theirs, result):
    lines = ['EVIDENCE_DIFF (samples/kmean digests compare stored PT and capture data)']
    rows = result.get('stats_rows') or []
    if rows:
        lines.append(f"stats_max_rel={rows[0][0]:.3g} ({rows[0][1]} {rows[0][2]}) "
                     "(summary statistics only; not an elementwise or ULP error bound)")
        for rel, rank, name, x, y in rows[:6]:
            lines.append(f"stats {rank} {name} mine={x:.10g} theirs={y:.10g} rel={rel:.3g}")
    elif mine.get('numeric_stats') is None or theirs.get('numeric_stats') is None:
        lines.append('stats=unavailable (rerun both collectors with --stats)')
    weights = result.get('weight_differences') or {}
    if weights.get('compared'):
        lines.append(f"weight_shards compared={weights['compared']} differing={len(weights['differing'])} "
                     f"scope_mine={mine.get('weight_hash_scope', 'selected_shards')} "
                     f"scope_theirs={theirs.get('weight_hash_scope', 'selected_shards')}")
        for name in weights['differing'][:4]:
            lines.append(f'weight_shard_differs {name}')
        for name in (weights.get('only_mine') or [])[:2]:
            lines.append(f'weight_shard_only_mine {name}')
        for name in (weights.get('only_theirs') or [])[:2]:
            lines.append(f'weight_shard_only_theirs {name}')
    elif mine.get('weight_shards') is None and theirs.get('weight_shards') is None:
        lines.append('weights=not_compared (no shard hashes)')
    for name in sorted(set(mine.get('native_code', {})) | set(theirs.get('native_code', {}))):
        change = result.get('native_code_differences', {}).get(name)
        if change is None:
            lines.append(f'native_code {name}: contents_match (Python/shared libraries only)')
        else:
            lines.append(f"native_code {name}: {change['status']} changed_files={change.get('count')}")
            for path in change.get('files', [])[:3]:
                lines.append(f'  native_file_differs {name}/{path}')
    if result['identical']:
        return lines + ['identical=yes (no divergence in compared fields)']
    lines.append('identical=no')
    if result['first_sample_divergence']:
        rank, layer, component = result['first_sample_divergence']
        lines.append(f"first_sample_divergence rank={rank} layer={layer} component={component}")
    divergent = result['sample_divergences']
    if divergent:
        per_component = {}
        for rank, layer, component in divergent:
            per_component.setdefault(component, []).append((rank, layer))
        common = set(sample_hashes(mine)) & set(sample_hashes(theirs))
        for component, entries in sorted(per_component.items()):
            layers = {layer for _, layer in entries}
            compared = {layer for _, layer, key in common if key == component}
            scope = ('all compared layers' if layers == compared else f"layers={sorted(layers)[:12]}")
            lines.append(f"samples {component}: {len(entries)} entries differ ({scope})")
    if result.get('sample_coverage_differences'):
        lines.append('sample_coverage_differences=' +
                     json.dumps(result['sample_coverage_differences'][:8]))
    if result['first_kmean_divergence']:
        layer, head = result['first_kmean_divergence']
        lines.append(f"first_kmean_divergence layer={layer} head={head} "
                     f"total={len(result['kmean_divergences'])}")
    for key, value in result['eigenvalue_divergent_layers'].items():
        lines.append(f"eigen_{key} divergent_layers={value['count']}")
    for key, value in result['environment_differences'].items():
        mine_value, their_value = value['mine'], value['theirs']
        if isinstance(mine_value, dict) and isinstance(their_value, dict):
            changed = sorted({k for k in set(mine_value) | set(their_value)
                              if mine_value.get(k) != their_value.get(k)})
            line = (f"env {key} differs on {changed[:8]} "
                    f"mine={json.dumps({k: mine_value.get(k) for k in changed[:8]}, sort_keys=True)} "
                    f"theirs={json.dumps({k: their_value.get(k) for k in changed[:8]}, sort_keys=True)}")
        else:
            line = (f"env {key} mine={json.dumps(mine_value)[:400]} "
                    f"theirs={json.dumps(their_value)[:400]}")
        lines.append(line[:2000])
    return lines


def npu_environment_lines():
    """CANN/driver evidence that the collector did not capture."""
    lines = []
    home = os.environ.get('ASCEND_HOME_PATH') or os.environ.get('ASCEND_TOOLKIT_HOME')
    lines.append(f"ascend_home={home}")
    for relative in ('version.cfg', 'latest/version.cfg',
                     'aarch64-linux/ascend_toolkit_install.info'):
        path = Path(home) / relative if home else None
        if path and path.is_file():
            content = path.read_text(errors='replace').strip().splitlines()[:6]
            lines.append(f"{relative}=" + json.dumps(content))
    try:
        completed = subprocess.run(['npu-smi', 'info'], capture_output=True,
                                   text=True, timeout=30)
        lines.extend(f"npu-smi {line}" for line in
                     completed.stdout.splitlines()[:12] if line.strip())
    except (OSError, subprocess.SubprocessError) as error:
        lines.append(f"npu-smi unavailable: {error}")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mine', nargs='?', type=Path, help='first evidence.json')
    parser.add_argument('theirs', nargs='?', type=Path, help='second evidence.json')
    parser.add_argument('--digest', type=Path, help='print compact fingerprint of one report')
    parser.add_argument('--npu-env', action='store_true',
                        help='print CANN/driver version evidence on this machine')
    parser.add_argument('--output', type=Path, help='write the full diff JSON here')
    args = parser.parse_args(argv)
    if args.npu_env:
        print('\n'.join(npu_environment_lines()[:48]))
        return 0
    if args.digest:
        report = json.loads(args.digest.read_text())
        if 'error' in report:
            print('EVIDENCE_DIGEST FAIL', report['error'][:1500])
            return 1
        lines = digest_lines(report)
    elif args.mine and args.theirs:
        mine = json.loads(args.mine.read_text())
        theirs = json.loads(args.theirs.read_text())
        for label, report in (('mine', mine), ('theirs', theirs)):
            if 'error' in report:
                print(f'EVIDENCE_DIFF FAIL {label}: {report["error"][:1500]}')
                return 1
        result = diff_evidence(mine, theirs)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2, sort_keys=True, default=str) + '\n')
        lines = diff_lines(mine, theirs, result)
    else:
        parser.error('provide two reports, --digest REPORT, or --npu-env')
        return 2
    summary = '\n'.join(line[:2000] for line in lines[:48])
    summary = summary.encode()[:16000].decode(errors='ignore') + '\n'
    print(summary, end='', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
