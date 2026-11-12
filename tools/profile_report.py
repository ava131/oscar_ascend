"""Offline bounded text report. Missing evidence is never interpreted as zero cost."""
import argparse
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path


def gauges(text):
    result = {}
    for line in str(text).splitlines():
        match = re.match(r'^(vllm:num_requests_(?:running|waiting))(?:\{[^}]*\})?\s+([0-9.eE+-]+)', line)
        if match:
            result[match[1]] = result.get(match[1], 0) + float(match[2])
    return result


def read(path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def evidence(root, rank=None, skip_trace=False):
    from tools.summarize_timer import parse_csv, _union, _task_key
    from tools.profile_recovery import exclusive_scopes as _exclusive_scopes
    from tools.profile_stages import parse_stages
    root = Path(root)
    captures = root if root.name == 'profiles' else root / 'profiles'
    run = read(captures.parent / 'run.json', {})
    result = dict(run=run, windows=[], missing=[], transfers={})
    if run.get('status') != 'finished':
        result['missing'].append('workload not confirmed finished')
    for path in sorted(captures.glob('rank*/**/window.json')):
        raw = read(path)
        if not isinstance(raw, dict):
            result['missing'].append(f'unreadable manifest: {path}')
            continue
        if rank is not None and raw.get('rank') != rank:
            continue
        print(f'[profile-report] reading {path.parent}', flush=True)
        missing = []
        recorded = [s for s in raw.get('steps', []) if s.get('recorded')]
        tasks = []
        csvs = sorted(path.parent.rglob('kernel_details*.csv'))
        # Multiple exported copies are ambiguous: never sum them.
        if len(csvs) != 1:
            missing.append(f'expected one kernel_details export, found {len(csvs)}')
        else:
            tasks = parse_csv(csvs[0], missing)
        unique = {}
        for index, task in enumerate(tasks):
            unique[_task_key(task) or ('missing_timestamp', index)] = task
        tasks = list(unique.values())
        intervals = [(k['start_ms'], k['start_ms']+k['duration_ms']) for k in tasks if k['start_ms'] is not None]
        devices = {k['device_id'] for k in tasks if k['device_id'] is not None}
        if not tasks or len(intervals) != len(tasks) or len(devices) > 1:
            missing.append('device task/timestamp coverage incomplete or multiple devices')
        if not any(k['counters'] for k in tasks):
            missing.append('numeric PMU counters missing')
        for pattern in ('op_statistic*.csv', 'api_statistic*.csv'):
            files = list(path.parent.rglob(pattern))
            if not any(p.stat().st_size > 0 for p in files):
                missing.append(pattern + ' missing')
        traces = sorted(path.parent.rglob('trace_view.json'))
        stages = defaultdict(float)
        if skip_trace:
            missing.append('trace stage attribution deferred (--skip-trace)')
        elif len(traces) != 1:
            missing.append(f'expected one trace_view export, found {len(traces)}')
        else:
            for task in parse_stages(traces[0], missing):
                stages[task['phase']] += task['duration_ms']
        if not stages:
            missing.append('no device stage correlation evidence')
        elif stages.get('unknown', 0) > 0:
            missing.append('some device tasks have unknown target/draft attribution')
        if raw.get('status') != 'captured' or any(s.get('unexpected_graph_capture') or s.get('error') or s.get('dropped_scopes') for s in raw.get('steps', [])):
            missing.append('capture incomplete, failed, or graph capture contaminated')
        kernels, families, host, exclusive = (defaultdict(float) for _ in range(4))
        for task in tasks:
            kernels[task['name']] += task['duration_ms']
            families[task['phase']] += task['duration_ms']
        for step in recorded:
            for name, value in _exclusive_scopes(step.get('scopes', [])).items():
                exclusive[name] += value
            # Host scopes have independent monotonic timestamps and are not device time.
            for scope in step.get('scopes', []):
                if 'end_ns' in scope:
                    host[scope['phase']] += (scope['end_ns']-scope['start_ns'])/1e6
        window = dict(rank=raw['rank'], window=path.parent.name, status='PARTIAL' if missing else 'captured',
                      batches=[s.get('batch_id') for s in recorded], steps=len(recorded),
                      decode_steps=sum(s['metadata']['bucket'] == 'decode' and s['metadata'].get('scheduled_decode_requests', 0) >= s.get('min_decode_requests', 24) for s in recorded),
                      task_sum_ms=sum(k['duration_ms'] for k in tasks),
                      busy_union_ms=_union(intervals) if len(devices) <= 1 else None,
                      kernels=dict(kernels), families=dict(families), stages=dict(stages),
                      host_inclusive_ms=dict(host), host_exclusive_ms=dict(exclusive), missing=missing,
                      setup_ms=raw.get('setup_ms'), finalize_ms=raw.get('finalize_ms'))
        result['windows'].append(window)
    if run.get('mode') != 'control':
        for name in ('early', 'decode'):
            windows = [w for w in result['windows'] if w['window'] == name]
            if {w['rank'] for w in windows} != set(range(run.get('expected_ranks', 4))):
                result['missing'].append(name + ': incomplete rank coverage')
            if windows and any(w['batches'] != windows[0]['batches'] for w in windows):
                result['missing'].append(name + ': rank batch IDs differ')
    for path in captures.glob('rank*/transfers.json'):
        result['transfers'][path.parent.name] = read(path, {})
    result['transfer_bytes'] = {}
    seen = set()
    cutoff_time = run.get('workload', {}).get('cutoff_wall_time', float('inf'))
    for path in (captures.parent / 'service' / 'offload').glob('*.jsonl'):
        for line in path.open():
            try:
                row = json.loads(line)
            except ValueError:
                result['missing'].append('truncated offload journal')
                continue
            if row.get('event') != 'TRANSFER_COMPLETE' or row.get('wall_time', 0) > cutoff_time:
                continue
            identity = (row.get('rank'), row.get('event_id'))
            if identity in seen:
                continue
            seen.add(identity)
            key = f"rank{row.get('rank')}:{row.get('operation')}"
            value = result['transfer_bytes'].setdefault(key, dict(count=0, bytes=0, file_restore_bytes=0))
            for field in ('bytes', 'file_restore_bytes'):
                value[field] += row.get(field, 0)
            value['count'] += 1
    cutoff = read(captures / 'statistics-cutoff.json')
    stats = captures.parent / 'service' / 'statistics'
    if cutoff and stats.exists():
        combined = captures.parent / 'benchmark-statistics.jsonl'
        cached = {}
        with combined.open('w') as output:
            for path in sorted(stats.glob('*.jsonl')):
                for line in path.open():
                    try:
                        row = json.loads(line)
                    except ValueError:
                        result['missing'].append('truncated statistics journal')
                        continue
                    if row.get('run_id') == cutoff['run_id'] and row.get('sequence', 0) <= cutoff['sequence']:
                        output.write(json.dumps(row)+'\n')
                        if row.get('event') == 'REQUEST_COMPLETE':
                            cached[row.get('request_key')] = row.get('cached_tokens')
        from tools.analyze_cache_reuse import analyze as cache
        from tools.analyze_mtp import analyze as mtp
        result['cache'] = cache(combined)
        result['cache_hit_check'] = dict(status='violated' if any(v and v > 0 for v in cached.values()) else 'verified' if cached and all(v is not None for v in cached.values()) else 'unknown', requests=len(cached), cached_tokens=sum(v or 0 for v in cached.values()))
        result['mtp'] = mtp(combined)
    else:
        result['missing'].append('pre-flush statistics cutoff missing')
    result['status'] = 'PARTIAL' if result['missing'] or any(w['missing'] for w in result['windows']) else 'COMPLETE'
    return result


def report(root, rank=None, top=10, section='all', skip_trace=False):
    result = evidence(root, rank, skip_trace)
    root = Path(root)
    destination = root.parent if root.name == 'profiles' else root
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'profile-report.json').write_text(json.dumps(result, indent=2))
    lines = ['OSCAR_PROFILE_SUMMARY_BEGIN', result['status'] + ': instrumented capture; task sums are not wall time.']
    if rank is not None:
        lines.append(f'ANALYSIS_SCOPE rank={rank}; other ranks not analyzed; full-rank conclusions deferred.')
    if skip_trace:
        lines.append('ANALYSIS_SCOPE trace processing skipped; target/MTP device attribution deferred.')
    run = result['run']
    lines.append('WORKLOAD ' + json.dumps(run.get('workload', {}), separators=(',', ':')))
    config = run.get('config', {})
    lines.append('CONFIG ' + json.dumps({k:config.get(k) for k in ('devices', 'max_num_batched_tokens', 'speculative_config')}, separators=(',', ':')))
    offload = config.get('oscar_kv_offload', {})
    lines.append('OFFLOAD ' + json.dumps({k:offload.get(k) for k in ('load_async', 'host_pool_gib', 'file_cache')}, separators=(',', ':')))
    if section in ('all', 'reuse') and 'cache' in result:
        cache = result['cache']
        if run.get('scene') == 'accuracy':
            lines.append('NO_HIT_ASSUMPTION '+json.dumps(result.get('cache_hit_check', {'status':'unknown'})))
        lines.append('REUSE '+json.dumps(dict(groups=cache['registered_token_groups'], lookup=cache['lookup_attempt_outcomes']))[:1000])
        for name, values in sorted(cache.get('cohorts', {}).items()):
            means = {metric: values.get(metric, {}).get('mean') for metric in ('ttft_s', 'e2e_s', 'tpot_s')}
            lines.append(f"COHORT {name} n={values['N']} mean=" + json.dumps(means))
        mtp = result.get('mtp', {})
        lines.append('MTP '+json.dumps({k:mtp.get(k) for k in ('accepted', 'drafted', 'events', 'acceptance', 'mean_acceptance_length', 'position_acceptance', 'decode_only', 'warnings')})[:1200])
    for item in result['missing']:
        lines.append('MISSING ' + item)
    windows = [w for w in result['windows'] if rank is None or w['rank'] == rank]
    for w in windows:
        lines.append(f"COVERAGE rank={w['rank']} {w['window']} {w['status']} steps={w['steps']} decode={w['decode_steps']}")
        if w['missing']:
            lines.append('  MISSING ' + '; '.join(w['missing']))
    if section in ('all', 'kernels', 'host', 'stages'):
        # Default details: rank with highest task sum per window, never sum ranks.
        selected = windows if rank is not None else [max([w for w in windows if w['window'] == name], key=lambda w:w['task_sum_ms']) for name in sorted({w['window'] for w in windows})]
        for w in selected:
            lines.append(f"DETAIL rank={w['rank']} {w['window']} task_sum_ms={w['task_sum_ms']:.3f} busy_union_ms={w['busy_union_ms']}")
            for key in (['stages', 'families', 'host_exclusive_ms'] if section == 'all' else ['stages'] if section == 'stages' else ['host_exclusive_ms', 'host_inclusive_ms'] if section == 'host' else []):
                lines.append('  '+key+' '+json.dumps({k:round(v,3) for k,v in sorted(w[key].items(), key=lambda x:-x[1])[:top]}))
            if section in ('all', 'kernels'):
                for name, duration in sorted(w['kernels'].items(), key=lambda x:-x[1])[:top]:
                    lines.append(f'  {duration:.3f} task-ms {name[:120]}')
    if section in ('all', 'transfers'):
        lines.append('TRANSFER disabled/not applicable' if not offload.get('enabled') else 'TRANSFER host elapsed; nested/overlapping phases must not be summed.')
        if section == 'transfers':
            lines.append('TRANSFER_BYTES '+json.dumps({k:v for k,v in result['transfer_bytes'].items() if rank is None or k.startswith(f'rank{rank}:')}))
        for name, phases in sorted(result['transfers'].items()):
            if rank is not None and name != f'rank{rank}':
                continue
            for phase, data in sorted(phases.items(), key=lambda x:-x[1]['total_s'])[:(top if section == 'transfers' else 3)]:
                lines.append(f"  {name} {phase} n={data['count']} total_s={data['total_s']:.3f} max_s={data['max_s']:.3f} failures={data['failed']}")
    if len(lines) > 77:
        lines = lines[:76]+['Details omitted; use --section kernels|stages|host|transfers|reuse --rank N.']
    return '\n'.join(lines).encode()[:15800].decode(errors='ignore')+'\nOSCAR_PROFILE_SUMMARY_END'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--rank', type=int, choices=range(4))
    parser.add_argument('--top', type=int, default=10)
    parser.add_argument('--section', choices=['all','kernels','stages','host','transfers','reuse'], default='all')
    parser.add_argument('--analyze', action='store_true')
    parser.add_argument('--skip-trace', action='store_true', help='fast CSV/host report; stage attribution explicitly deferred')
    parser.add_argument('--analysis-timeout', type=int, default=1800, help='seconds per raw capture, not for the whole run')
    args = parser.parse_args()
    captures = args.directory if args.directory.name == 'profiles' else args.directory / 'profiles'
    if args.analyze:
        run = read(captures.parent / 'run.json', {})
        if not run.get('lifecycle', {}).get('cleanup_complete') or run.get('resource_release', {}).get('status') != 'passed':
            parser.error('offline SDK analysis requires confirmed owned-service cleanup and NPU memory release')
        from tools.profile_recovery import resume
        if args.analysis_timeout <= 0:
            parser.error('--analysis-timeout must be positive')
        try:
            resume(captures, rank=args.rank, timeout=args.analysis_timeout)
        except (RuntimeError, subprocess.TimeoutExpired) as error:
            print(f'[profile-analysis] incomplete: {error}; raw data retained; rerun the same command', flush=True)
    print(report(args.directory, args.rank, max(1, min(args.top, 20)), args.section, args.skip_trace))


if __name__ == '__main__':
    main()
