"""Archive #163/#174: reproduce client scores and commit identity, CPU only."""
import ast
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[2]
OLD = 'c87127409da59b0d0b6e70ed3609095353905600'
NEW = '9f29433f46aed58db2089127dcae50fa72f2402e'


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT).decode()


def scores(revision):
    path = ROOT / 'logs' / f'sink1024_recent2048_bench_{revision}.log'
    rows = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if 'Task vllm-api-stream-chat/LongBenchv2: {' in line:
            rows.append(dict(line=number, run=len(rows) + 1,
                scores=ast.literal_eval(line.split('LongBenchv2: ', 1)[1])))
    assert len(rows) == 10
    # Stable tie break: earliest run. Both tied old runs have the same hard
    # score; their easy scores differ, so record the exact selection.
    top = sorted(rows, key=lambda row: row['scores']['accuracy'], reverse=True)[:3]
    metrics = tuple(rows[0]['scores'])
    return dict(path=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        runs=rows, top3_run_ids=[r['run'] for r in top],
        top3_by_overall={k: statistics.mean(r['scores'][k] for r in top) for k in metrics},
        top3_per_metric={k: statistics.mean(sorted((r['scores'][k] for r in rows), reverse=True)[:3])
                         for k in metrics},
        mean_all10={k: statistics.mean(r['scores'][k] for r in rows) for k in metrics})


def candidate(revision):
    ns = {}
    exec(compile(git('show', f'{revision}:tools/serving_variants.py'),
                 f'{revision}:tools/serving_variants.py', 'exec'), ns)
    config = json.loads(git('show', f'{revision}:configs/target.json'))
    return ns['variant_config'](config, 'candidate')


def native_apc_off_mode():
    # Execute the pinned native model config method, with log output captured.
    # Ascend's adapter invokes this method first; only a KV-store connector can
    # subsequently force align. This launch's CLI has no transfer connector.
    path = ROOT / 'references/vllm/vllm/model_executor/models/config.py'
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MambaModelConfig')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'verify_and_update_config')
    method.decorator_list = []
    ns = {'logger': NS(warning=lambda *a: None, info=lambda *a: None)}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), ns)
    cases = []
    for initial in ('none', 'align', 'all'):
        cfg = NS(model_config=NS(max_model_len=262144),
                 cache_config=NS(enable_prefix_caching=False, mamba_cache_mode=initial, mamba_block_size=None))
        ns['verify_and_update_config'](None, cfg)
        assert cfg.cache_config.mamba_cache_mode == 'none'
        cases.append(dict(initial=initial, resolved=cfg.cache_config.mamba_cache_mode,
                          block_size=cfg.cache_config.mamba_block_size))
    return dict(source=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                scope='Pinned reference behavior; historical installed module identity not supplied', cases=cases)


def main():
    old, new = scores(OLD), scores(NEW)
    kernel_files = [f for f in git('ls-tree', '-r', '--name-only', OLD, 'csrc').splitlines()
                    if not f.startswith('csrc/experiments/')]
    identity = {}
    for path in kernel_files:
        a, b = (git('rev-parse', f'{rev}:{path}').strip() for rev in (OLD, NEW))
        assert a == b, path
        identity[path] = a
    # Prove the executable bodies after the predicate are identical. The only
    # differing predicate is true in both versions for APC=False/mode=none/MTP.
    functions = []
    predicates = {}
    for rev in (OLD, NEW):
        tree = ast.parse(git('show', f'{rev}:oscar_ascend/integration/prefill_state_contract.py'))
        predicate = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                         and n.name in ('uncached_mtp', 'mtp_prefill_state'))
        ns = {}
        exec(compile(ast.Module(body=[predicate], type_ignores=[]), rev, 'exec'), ns)
        predicates[rev] = ns[predicate.name](NS(vllm_config=NS(
            cache_config=NS(enable_prefix_caching=False, mamba_cache_mode='none'),
            speculative_config=NS(method='mtp'))))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id == 'uncached_mtp':
                node.id = 'mtp_prefill_state'
        functions.append({n.name: ast.dump(n, include_attributes=False) for n in tree.body
                          if isinstance(n, ast.FunctionDef) and n.name in
                          ('keep_prefill_state', 'force_prefill_eager')})
    assert functions[0] == functions[1]
    assert all(predicates.values())
    report = dict(old=old, new=new,
        delta_new_minus_old_pp={k: new['top3_by_overall'][k] - old['top3_by_overall'][k]
                               for k in old['top3_by_overall']},
        production_csrc_blob_identity=identity,
        candidate_configs_equal=candidate(OLD) == candidate(NEW),
        state_hook_bodies_identical_after_predicate_rename=True,
        apc_off_none_mtp_predicates=predicates,
        native_apc_off_resolution=native_apc_off_mode(),
        source_changes=git('diff', '--name-status', OLD, NEW,
                          '--', 'oscar_ascend', 'configs', 'scripts', 'tools').splitlines(),
        scope='Client log statistics and committed source identity only; loaded runtime/PT identity and device arithmetic unverified.')
    (Path(__file__).parent / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in ('delta_new_minus_old_pp', 'candidate_configs_equal', 'source_changes')}, indent=2))
    print(f'{len(identity)} non-experiment csrc files identical')


if __name__ == '__main__':
    main()
