import json
from pathlib import Path
import subprocess
import sys

import pytest

from tools import discover_python as discovery


def test_real_interpreter_imports_required_packages(tmp_path):
    info = discovery.discover(tmp_path, ['torch', 'pytest'], sys.executable)
    assert Path(info['prefix']).is_dir()


def test_failed_explicit_interpreter_does_not_fallback(tmp_path):
    with pytest.raises(RuntimeError, match='No Python imports'):
        discovery.discover(tmp_path, ['oscar_nonexistent_package'], sys.executable)


def test_discovery_skips_unsuitable_preserves_venv_path(tmp_path, monkeypatch):
    bad = tmp_path / 'bad'
    good = tmp_path / 'custom-uv-env/bin/python'
    good.parent.mkdir(parents=True)
    bad.symlink_to(sys.executable)
    good.symlink_to(sys.executable)
    calls = []
    def run(command, **kwargs):
        calls.append(command[0])
        if command[0] == str(bad):
            raise subprocess.CalledProcessError(1, command)
        return subprocess.CompletedProcess(command, 0, json.dumps({'executable': str(good)}))
    monkeypatch.setattr(discovery, 'candidates', lambda root: iter([str(bad), str(bad), str(good)]))
    monkeypatch.setattr(discovery.subprocess, 'run', run)
    assert discovery.discover(tmp_path, ['torch'])['executable'] == str(good)
    assert calls == [str(bad), str(good)]


def test_config_preserves_user_file(tmp_path, monkeypatch):
    monkeypatch.setattr(discovery, 'discover', lambda *a: {'executable': sys.executable, 'prefix': sys.prefix})
    config = tmp_path / 'pyrightconfig.json'
    config.write_text('{"typeCheckingMode":"strict"}')
    assert discovery.main(['--repo', str(tmp_path), '--configure-pyright']) == 1
    assert config.read_text() == '{"typeCheckingMode":"strict"}'
    config.unlink()
    assert discovery.main(['--repo', str(tmp_path), '--configure-pyright']) == 0
    assert discovery.main(['--repo', str(tmp_path), '--configure-pyright']) == 0
    data = json.loads(config.read_text().split('\n', 1)[1])
    assert Path(data['venvPath']) / data['venv'] == Path(sys.prefix)
