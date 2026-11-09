"""Archive #175: CPU-only pairwise PT diagnostic; never imports the NPU stack.

Run from the OSCAR checkout. Uses its frozen v4 CPU reference per KV head.
Synthetic and retained-K/V proxy queries are NOT a model accuracy evaluation.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD'] = '0'
sys.path.insert(0, str(Path.cwd()))
import torch
from tools import official_reference as ref
from oscar_ascend.rotations import rotation_matrix_digest

OLD = '9aaebb27f754160c56531538e21a4be52944db45edc058000d3f50926dc3b511'
NEW = 'dcc7720d726b1e3802ee016181c83b23e92eb06cb13b8d43cb8ebdc317ef530a'
ROOT = Path('/softwarePlatform/l00918739')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def error(a, b):
    a, b = a.double(), b.double()
    assert a.shape == b.shape and torch.isfinite(a).all() and torch.isfinite(b).all()
    delta = a - b
    return dict(max_abs=float(delta.abs().max()), rmse=float(delta.square().mean().sqrt()),
                relative_l2=float(delta.norm() / b.norm().clamp_min(1e-30)),
                different=int((a != b).sum()), elements=a.numel())


def raw_error(a, b):
    """Bound scratch memory when comparing complete retained K/V tensors."""
    assert a.shape == b.shape and a.dtype == b.dtype
    x, y = a.reshape(-1), b.reshape(-1)
    squares = reference = maximum = 0.
    different = 0
    for start in range(0, x.numel(), 262144):
        aa, bb = x[start:start+262144].double(), y[start:start+262144].double()
        assert torch.isfinite(aa).all() and torch.isfinite(bb).all()
        diff = aa - bb
        squares += float(diff.square().sum())
        reference += float(bb.square().sum())
        maximum = max(maximum, float(diff.abs().max()))
        different += int((aa != bb).sum())
    return dict(max_abs=maximum, rmse=(squares/max(1, x.numel()))**.5,
                relative_l2=(squares/max(1e-60, reference))**.5,
                different=different, elements=x.numel())


def head_case(q, k, v, entries, head, sink=1024, recent=2048):
    """Fixed per-forward cut; all sources centered/rotated; mode0 metadata.

    Same inputs and visibility for both PTs. q is a four-token suffix, with
    six query heads per KV head. Uses existing per-head v4 CPU primitives.
    Native-space baseline shares v4 KV256 softmax/PV rounding; it is not FIA.
    """
    q, k, v = (x.bfloat16() for x in (q, k, v))
    nq, _, d = q.shape
    context = len(k) - nq
    assert context > sink + recent
    visible = torch.arange(len(k))[None] <= (context + torch.arange(nq))[:, None]
    base = ref.rotated_attention_tiles(q, k, v, visible=visible).output.bfloat16()
    outs = []
    recon = []
    for entry in entries:
        rk, rv, mean = entry['Rk'][head], entry['Rv'][head], entry['k_mean'][head]
        centered = (k - mean.bfloat16()).bfloat16()
        qr = ref.rotate_bf16(q, rk)
        kr, vr = ref.rotate_bf16(centered, rk), ref.rotate_bf16(v, rv)
        results = {}
        for mode in ('exact_rotated', 'window_int2', 'history_int2_stress'):
            kk, vv = kr, vr
            if mode != 'exact_rotated':
                begin, end = (sink, context - recent) if mode == 'window_int2' else (0, context)
                kk, vv = kr.clone(), vr.clone()
                kk[begin:end] = ref.dequantize_rows(*ref.quantize_rows(kr[begin:end], .96), 0)
                vv[begin:end] = ref.dequantize_rows(*ref.quantize_rows(vr[begin:end], .92), 0)
            part = ref.rotated_attention_tiles(qr, kk, vv, visible=visible)
            results[mode] = ref.finalize_output(part, rv).output
        outs.append(results)
        # Restore the quantized history into natural space for a second proxy.
        kr_hist, vr_hist = kr[sink:context-recent], vr[sink:context-recent]
        kd = ref.dequantize_rows(*ref.quantize_rows(kr_hist, .96), 0)
        vd = ref.dequantize_rows(*ref.quantize_rows(vr_hist, .92), 0)
        recon.append(dict(k=ref.rotate_bf16(kd, rk.T).float() + mean.bfloat16().float(),
                          v=ref.rotate_bf16(vd, rv.T).float()))
    rows = {mode: dict(old_vs_base=error(outs[0][mode], base),
                       new_vs_base=error(outs[1][mode], base),
                       new_vs_old=error(outs[1][mode], outs[0][mode])) for mode in outs[0]}
    rows['reconstruction'] = {key: dict(
        old_vs_input=error(recon[0][key], raw[sink:context-recent]),
        new_vs_input=error(recon[1][key], raw[sink:context-recent]),
        new_vs_old=error(recon[1][key], recon[0][key])) for key, raw in (('k', k), ('v', v))}
    return rows


def summarize(cases):
    result = {}
    for mode in ('exact_rotated', 'window_int2', 'history_int2_stress'):
        result[mode] = {}
        for pair in ('old_vs_base', 'new_vs_base', 'new_vs_old'):
            vals = sorted((c['metrics'][mode][pair]['relative_l2'], c['name']) for c in cases)
            result[mode][pair] = dict(mean_relative_l2=sum(x[0] for x in vals)/len(vals),
                max_relative_l2=vals[-1][0], worst=vals[-1][1],
                max_abs=max(c['metrics'][mode][pair]['max_abs'] for c in cases))
        result[mode]['new_rmse_worse_heads'] = sum(
            c['metrics'][mode]['new_vs_base']['rmse'] > c['metrics'][mode]['old_vs_base']['rmse']
            for c in cases)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--old', type=Path, default=ROOT / ('oscar-' + OLD + '.pt'))
    parser.add_argument('--new', type=Path, default=ROOT / ('oscar-' + NEW + '.pt'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    t0 = time.monotonic()
    paths = [args.old, args.new]
    before = [sha(p) for p in paths]
    pts = [torch.load(p, map_location='cpu', weights_only=True) for p in paths]
    digests = [rotation_matrix_digest(p) for p in pts]
    assert digests == [OLD, NEW], ('Wrong PTs/order', digests)
    for key in ('model_fingerprint', 'calibration_profile', 'head_dim', 'global_kv_heads',
                'rotation_variant', 'source_grouping', 'format_version'):
        assert pts[0][key] == pts[1][key], ('identity mismatch', key)
    assert pts[0]['calibration_profile']['recipe_version'] == 3
    assert pts[0]['head_dim'] == 256 and pts[0]['global_kv_heads'] == 4
    names = sorted(pts[0]['layers'], key=lambda n: int(n.split('.')[2]))
    assert set(names) == set(pts[1]['layers']) and len(names) == 16
    report = dict(scope='CPU sensitivity proxies, not actual queries/NPU/FIA/model accuracy',
        matrix_sha256=digests, input_file_sha256=before,
        reference_sha256=sha(Path(ref.__file__)), torch_version=torch.__version__,
        geometry=dict(context=4096, query_tokens=4, query_heads_per_kv_head=6,
                      sink=1024, recent=2048, tile=256, k_clip=.96, v_clip=.92, dequant_mode=0),
        components={}, cases={}, capture_checks=[])
    print('IDENTITY OK: both tested PTs; CPU only; model accuracy NOT measured', flush=True)
    for key in ('Rk', 'Rv', 'k_mean'):
        a, b = [torch.stack([p['layers'][n][key] for n in names]) for p in pts]
        report['components'][key] = dict(fp32=error(b, a), bf16=error(b.bfloat16(), a.bfloat16()))
        print(key, json.dumps(report['components'][key]), flush=True)
    # Deterministic common inputs: no test side receives a different sample.
    synthetic = []
    for index, name in enumerate(names):
        entries = [p['layers'][name] for p in pts]
        for h in range(4):
            g = torch.Generator().manual_seed(175000 + index * 4 + h)
            q = torch.randn(4, 6, 256, generator=g)
            k = torch.randn(4100, 1, 256, generator=g)
            v = torch.randn(4100, 1, 256, generator=g)
            synthetic.append(dict(name=f'{name}/h{h}', metrics=head_case(q, k, v, entries, h)))
    report['cases']['isotropic_synthetic'] = synthetic
    print('SYNTHETIC', json.dumps(summarize(synthetic)), flush=True)
    # Use authenticated retained data if present. These K/V rows can span
    # prompts; Q is sampled from the captured second moment, NOT real queries.
    seen = set()
    verified_paths = {'old_capture': {}, 'new_capture': {}}
    for label, pt in zip(('old_capture', 'new_capture'), pts):
        manifest = pt.get('capture_manifest', {})
        cases = []
        for path in manifest.get('rank_paths', []):
            path = Path(path)
            check = dict(cohort=label, path=str(path))
            report['capture_checks'].append(check)
            expected = manifest.get('rank_sha256', {}).get(str(path))
            if not path.is_file():
                check['status'] = 'missing'; continue
            actual = sha(path)
            if expected != actual:
                check['status'] = 'hash_mismatch_not_used'; continue
            check['status'] = 'verified'
            payload = torch.load(path, map_location='cpu', weights_only=True)
            h = payload['rank']
            assert h in range(4) and payload['tp_size'] == 4
            assert payload['model_fingerprint'] == pt['model_fingerprint']
            assert payload['prompt_sha256'] == manifest['prompt_sha256']
            assert set(payload['layers']) == {int(n.split('.')[2]) for n in names}
            verified_paths[label][h] = str(path)
            if actual in seen:
                check['status'] = 'already_compared'; del payload; continue
            seen.add(actual)
            for index, name in enumerate(names):
                data = payload['layers'][int(name.split('.')[2])]
                n = data['count']
                assert data['k'].shape == data['v'].shape == (n, 1, 256)
                assert data['q_gram'].shape == (1, 256, 256)
                assert data['gqa_ratio'] == 6 and n >= 4100 and n == manifest['token_count']
                take = torch.linspace(0, n-1, 4100).long()
                k, v = data['k'][take], data['v'][take]
                covariance = data['q_gram'][0].double() / (n * 6)
                assert torch.isfinite(covariance).all()
                values, vectors = torch.linalg.eigh((covariance + covariance.T) / 2)
                assert values.min() >= -1e-8 * max(1., float(values.abs().max()))
                factor = vectors * values.clamp_min(0).sqrt()[None]
                g = torch.Generator().manual_seed(175000 + index * 4 + h)
                q = (torch.randn(24, 256, generator=g, dtype=torch.float64) @ factor.T).float().view(4, 6, 256)
                entries = [p['layers'][name] for p in pts]
                cases.append(dict(name=f'{name}/h{h}', metrics=head_case(q, k, v, entries, h)))
            del payload
        if cases:
            report['cases'][label] = cases
            print(label.upper(), 'heads=' + str(len(cases)), json.dumps(summarize(cases)), flush=True)
        else:
            print(label.upper(), 'no additional authenticated retained inputs available', flush=True)
    print('CAPTURE_FILES', json.dumps({s: sum(c['status'] == s for c in report['capture_checks'])
                                     for s in sorted({c['status'] for c in report['capture_checks']})}), flush=True)
    report['raw_capture_comparison'] = {}
    for h in sorted(set(verified_paths['old_capture']) & set(verified_paths['new_capture'])):
        a, b = [torch.load(verified_paths[label][h], map_location='cpu', weights_only=True)
                for label in ('old_capture', 'new_capture')]
        for key in ('prompt_sha256', 'model_fingerprint', 'tp_size', 'rank'):
            assert a[key] == b[key]
        for layer in sorted(a['layers']):
            for key in ('q_gram', 'k', 'v'):
                report['raw_capture_comparison'][f'r{h}/L{layer}/{key}'] = raw_error(
                    b['layers'][layer][key], a['layers'][layer][key])
        del a, b
    raw_summary = {}
    for key in ('q_gram', 'k', 'v'):
        rows = [v for k, v in report['raw_capture_comparison'].items() if k.endswith('/'+key)]
        if rows:
            raw_summary[key] = dict(compared_layers_ranks=len(rows),
                different=sum(r['different'] for r in rows), elements=sum(r['elements'] for r in rows),
                max_abs=max(r['max_abs'] for r in rows), max_relative_l2=max(r['relative_l2'] for r in rows))
    print('RAW_CAPTURE_COMPARISON', json.dumps(raw_summary or {'status': 'no common authenticated ranks available'}), flush=True)
    report['inputs_unchanged'] = before == [sha(p) for p in paths]
    assert report['inputs_unchanged']
    report['seconds'] = time.monotonic() - t0
    report['summary'] = {label: summarize(cases) for label, cases in report['cases'].items()}
    output = args.output or ROOT / ('oscar-pt-comparison-' + time.strftime('%Y%m%d-%H%M%S') + '.json')
    with output.open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print('DONE inputs_unchanged=true seconds=' + str(round(report['seconds'], 2)), 'report=' + str(output), flush=True)


if __name__ == '__main__':
    main()
