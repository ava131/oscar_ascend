"""CPU-only extraction of saved worker failures and configuration differences."""
import argparse
import hashlib
import json
from pathlib import Path
from tools.service_contract_audit import contract_differences
from tools.probe_model_regression import digest
from tools.phase import atomic_json


def inspect_report(path):
    raw = path.read_bytes()
    report = json.loads(raw)
    contract = report.get('comparison_contract', {})
    if not contract or digest(contract) != report.get('comparison_identity'):
        raise ValueError(f'{path}: missing or invalid comparison contract')
    result = dict(report=str(path), sha256=hashlib.sha256(raw).hexdigest(),
                  status=report.get('status'), config=contract.get('config'), arms=[])
    for arm in report.get('arms', []):
        row = dict(name=arm['name'], errors=arm.get('coverage', {}).get('errors'),
                   error=arm.get('error'), input_diagnostics=[])
        root = path.parent / arm['name']
        for trace in sorted(root.rglob('trace.json')):
            data = json.loads(trace.read_bytes()).get('metadata', {})
            row['input_diagnostics'].append(dict(path=str(trace), errors=data.get('errors'),
                last_input=data.get('last_input_diagnostic'), adapter=data.get('forward_input_adapter')))
        ordinary = root / 'ordinary-client/report.json'
        if ordinary.exists():
            data = json.loads(ordinary.read_bytes())
            row['disabled'] = data.get('modes', {}).get('disabled')
        result['arms'].append(row)
    if path.read_bytes() != raw:
        raise ValueError(f'{path}: changed during inspection')
    return result, contract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shared-dir', type=Path, required=True)
    parser.add_argument('--report', type=Path, action='append', required=True)
    args = parser.parse_args()
    shared = args.shared_dir.resolve(strict=True)
    rows, contracts = zip(*(inspect_report(p.resolve(strict=True)) for p in args.report))
    differences = [contract_differences(contracts[0], c) for c in contracts[1:]]
    output = shared / ('oscar-saved-inspection-' + digest(list(rows))[:16] + '.json')
    atomic_json(output, dict(reports=rows, differences=differences, scope='CPU saved evidence only'))
    summary = dict(report=str(output), differences=differences,
        runs=[dict(report=r['report'], sink_tokens=(r.get('config') or {}).get('sink_tokens'),
                   arms=[dict(name=a['name'], errors=a['errors'], error=a['error']) for a in r['arms']]) for r in rows])
    text = json.dumps(summary, ensure_ascii=False)
    if len(text) > 24000:
        summary['differences'] = [[d for d in group if d['path'] == '/config/sink_tokens'] for group in differences]
        summary['details_omitted'] = True
        for run in summary['runs']:
            for arm in run['arms']:
                arm['errors'] = str(arm['errors'])[:2000]
                arm['error'] = str(arm['error'])[:1000]
        text = json.dumps(summary, ensure_ascii=False)
    print('SAVED_INSPECTION ' + text)

if __name__ == '__main__':
    main()
