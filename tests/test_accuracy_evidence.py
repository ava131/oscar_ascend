# 档案 trace: bounded accuracy-evidence regression (2026-10-24); see docs/optimization_ledger.md.
"""Standalone collector works against old checkouts without project imports."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from test_center_calibration import fit, artifact
from oscar_ascend.rotation_calibration import publish_checkpoint_pair

SCRIPT = Path(__file__).resolve().parents[1] / 'tools/collect_accuracy_evidence.py'


@pytest.mark.parametrize('fault', [None, 'pair_mismatch', 'missing_artifact'])
def test_standalone_bounded_evidence(tmp_path, fault):
    k, v = fit()
    combined = artifact(k, v)
    if fault == 'pair_mismatch':
        k['layers'][3]['rotation'] = k['layers'][3]['rotation'].clone()
        k['layers'][3]['rotation'].flatten()[0] += 1
    publish_checkpoint_pair(k, v, tmp_path, artifact=combined)
    before = (tmp_path / 'calibrated.pt').read_bytes()
    result = subprocess.run(
        [sys.executable, str(SCRIPT), '--repo', str(tmp_path), '--artifact',
         'absent.pt' if fault == 'missing_artifact' else 'calibrated.pt',
         '--output', str(tmp_path / 'out')], cwd=tmp_path,
        env={**os.environ, 'TORCH_DEVICE_BACKEND_AUTOLOAD': '0', 'PYTHONPATH': ''},
        capture_output=True, text=True, timeout=60)
    assert result.returncode == (0 if fault is None else 1), result.stderr + result.stdout
    assert len(result.stdout.encode()) <= 16384
    assert len(result.stdout.splitlines()) <= 48
    assert 'Traceback' not in result.stdout
    assert 'full_evidence=' in result.stdout
    assert before == (tmp_path / 'calibrated.pt').read_bytes()
    evidence = json.loads((tmp_path / 'out/evidence.json').read_text())
    if fault == 'missing_artifact':
        assert 'error' in evidence
        assert 'Traceback' in (tmp_path / 'out/diagnostic.log').read_text()
    else:
        assert set(evidence['components']) == {'Rk', 'Rv', 'k_mean'}
        assert evidence['checks_passed'] == (fault is None)
        assert evidence['retained_samples_rehashed'] is False
        assert evidence['config_is_run_evidence'] is False
