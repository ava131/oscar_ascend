import json
from pathlib import Path
import socket
import sys
import pytest
from tools import serve_benchmark as managed


def test_managed_service_runs_client_and_cleans_owned_service(tmp_path, monkeypatch):
    root = tmp_path / 'repo'; scripts = root / 'scripts'; scripts.mkdir(parents=True)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
    config = tmp_path / 'target.json'; config.write_text(json.dumps({'port': port}))
    model = tmp_path / 'model.py'; model.write_text('')
    import shlex
    (scripts / 'install_serve.sh').write_text('exec ' + shlex.quote(sys.executable) + ' -u -c ' + shlex.quote(
        "from http.server import BaseHTTPRequestHandler,HTTPServer\n"
        "class H(BaseHTTPRequestHandler):\n"
        " def do_GET(self):\n  self.send_response(200);self.end_headers()\n"
        f"HTTPServer(('127.0.0.1',{port}),H).serve_forever()") + '\n')
    (scripts / 'rerun_longbenchv2.sh').write_text('exit 0\n')
    monkeypatch.setattr(managed, 'ROOT', root)
    monkeypatch.setattr(sys, 'argv', ['managed', '--shared-dir', str(tmp_path), '--model-config', str(model), '--config', str(config)])
    import signal
    old = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        assert managed.main() == 0
    finally:
        for s, handler in old.items(): signal.signal(s, handler)
    report = json.loads(next(tmp_path.glob('oscar-managed-*/report.json')).read_text())
    assert report['cleanup'] == {'client': True, 'service': True}
    with socket.socket() as sock:
        assert sock.connect_ex(('127.0.0.1', port)) != 0


def test_dead_service_never_reaches_client():
    class Dead:
        returncode = 17
        def poll(self): return 17
    with pytest.raises(RuntimeError, match='17'):
        managed.wait_ready(Dead(), 1, 10)
